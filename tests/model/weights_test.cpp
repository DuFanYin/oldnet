// Tests of reading a model's weights (model/weights.h).
#include "model/weights.h"

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "model/gguf_model.h"
#include "model/tensor_data.h"
#include "tests/check.h"

using namespace model;

namespace {

// A model file of one stack of experts. They are of a type that the CPU repacks, and each is more than half a window of
// a load, so each is read on its own.
struct ExpertsFile {
	static constexpr int64_t rows = 2048, experts = 3;
	std::string path;

	ExpertsFile()
	{
		char name[] = "/tmp/experts-XXXXXX";
		const int file = mkstemp(name);
		CHECK(file >= 0);
		close(file);
		path = name;
		ggml_context *context = ggml_init({ .mem_size = 32 << 20, .mem_buffer = nullptr, .no_alloc = false });
		ggml_tensor *tensor = ggml_new_tensor_3d(context, GGML_TYPE_Q4_0, rows, rows, experts);
		for (size_t i = 0; i < ggml_nbytes(tensor); i++)
			data_at<uint8_t>(tensor)[i] = static_cast<uint8_t>(i * 31 + 7);
		ggml_set_name(tensor, "experts");
		gguf_context *gguf = gguf_init_empty();
		gguf_set_val_str(gguf, "general.architecture", "test");
		gguf_add_tensor(gguf, tensor);
		const bool is_written = gguf_write_to_file(gguf, path.c_str(), false);
		gguf_free(gguf);
		ggml_free(context);
		CHECK(is_written);
	}
	~ExpertsFile() { unlink(path.c_str()); }
	ExpertsFile(const ExpertsFile &) = delete;
	ExpertsFile &operator=(const ExpertsFile &) = delete;
};

// A model file of matrices that a load fills each in another way.
struct MatricesFile {
	static constexpr int64_t columns = 1024, rows = 1536;  // 6 MiB of floats: more than a window of a load
	std::string path;
	std::vector<float> values;  // of each of the three matrices of floats

	MatricesFile()
		: values(static_cast<size_t>(columns * rows))
	{
		char name[] = "/tmp/matrices-XXXXXX";
		const int file = mkstemp(name);
		CHECK(file >= 0);
		close(file);
		path = name;
		for (size_t i = 0; i < values.size(); i++)
			values[i] = static_cast<float>(i % 8191) - 0.25f * static_cast<float>(i % 7);
		ggml_context *context = ggml_init({ .mem_size = 64 << 20, .mem_buffer = nullptr, .no_alloc = false });
		gguf_context *gguf = gguf_init_empty();
		gguf_set_val_str(gguf, "general.architecture", "test");
		for (const char *tensor_name : { "whole", "by_rows", "by_inputs" }) {
			ggml_tensor *tensor = ggml_new_tensor_2d(context, GGML_TYPE_F32, columns, rows);
			memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
			ggml_set_name(tensor, tensor_name);
			gguf_add_tensor(gguf, tensor);
		}
		ggml_tensor *repacked = ggml_new_tensor_2d(context, GGML_TYPE_Q4_0, 2048, 2048);
		for (size_t i = 0; i < ggml_nbytes(repacked); i++)
			data_at<uint8_t>(repacked)[i] = static_cast<uint8_t>(i * 31 + 7);
		ggml_set_name(repacked, "repacked");
		gguf_add_tensor(gguf, repacked);
		const bool is_written = gguf_write_to_file(gguf, path.c_str(), false);
		gguf_free(gguf);
		ggml_free(context);
		CHECK(is_written);
	}
	~MatricesFile() { unlink(path.c_str()); }
	MatricesFile(const MatricesFile &) = delete;
	MatricesFile &operator=(const MatricesFile &) = delete;
};

bool has_values(const ggml_tensor *tensor, const std::vector<float> &values)
{
	return ggml_nbytes(tensor) == values.size() * sizeof(float) &&
		memcmp(tensor->data, values.data(), ggml_nbytes(tensor)) == 0;
}

// stop is asked before the stack, and before each expert but the first.
bool load_experts(Weights &weights, const GgufModel &gguf, const std::function<bool()> &stop = {})
{
	return weights.load(
		gguf.index, { { "experts", { .ranges = {}, .is_repackable = true, .is_routed = true } } }, 2, stop);
}

// What this process writes to its standard error while this lives.
struct CapturedErrors {
	std::string path = "/tmp/errors-XXXXXX";
	int file = mkstemp(path.data()), own = dup(STDERR_FILENO);
	CapturedErrors() { dup2(file, STDERR_FILENO); }
	~CapturedErrors()
	{
		dup2(own, STDERR_FILENO);
		close(own);
		close(file);
		unlink(path.c_str());
	}
	int count_lines(const std::string &with) const
	{
		std::ifstream lines(path);
		int count = 0;
		for (std::string line; std::getline(lines, line);)
			count += line.find(with) != std::string::npos;
		return count;
	}
};

}  // namespace

TEST(weights_load_has_a_repacked_tensor_told_of_once)
{
	const ExpertsFile file;
	GgufModel gguf;
	gguf.open(file.path);
	const CapturedErrors errors;
	Weights weights;
	CHECK(load_experts(weights, gguf));
	CHECK(weights.repacked == weights.bytes && weights.bytes > load_window);
	CHECK(errors.count_lines("repack tensor experts") == 1);
}

// The first load has begun to set its tensor as the second begins with its own, and the first ends before the second.
// Both are of the same weights as a load on its own, and ggml's log is what it was.
TEST(weights_loads_may_overlap)
{
	const ExpertsFile file;
	GgufModel gguf;
	gguf.open(file.path);
	Weights alone, first, second;
	CHECK(load_experts(alone, gguf));
	ggml_log_callback callback_before = nullptr, callback_after = nullptr;
	void *data_before = nullptr, *data_after = nullptr;
	ggml_log_get(&callback_before, &data_before);

	std::promise<void> first_is_in, second_is_in, first_has_ended, may_leave;
	int first_asks = 0, second_asks = 0;
	bool is_first_whole = false, is_second_whole = false;
	std::thread first_thread([&] {
		is_first_whole = load_experts(first, gguf, [&] {
			if (++first_asks == 2) {
				first_is_in.set_value();
				second_is_in.get_future().wait();
			}
			return false;
		});
		first_has_ended.set_value();
		may_leave.get_future().wait();
	});
	first_is_in.get_future().wait();
	std::thread second_thread([&] {
		is_second_whole = load_experts(second, gguf, [&] {
			if (++second_asks == 2) {
				second_is_in.set_value();
				first_has_ended.get_future().wait();
			}
			return false;
		});
	});
	second_thread.join();
	may_leave.set_value();
	first_thread.join();

	ggml_log_get(&callback_after, &data_after);
	CHECK(callback_after == callback_before && data_after == data_before);
	CHECK(is_first_whole && is_second_whole && first_asks == ExpertsFile::experts && second_asks == first_asks);
	for (const Weights *weights : { &first, &second }) {
		const ggml_tensor *tensor = weights->get("experts"), *want = alone.get("experts");
		CHECK(ggml_nbytes(tensor) == ggml_nbytes(want) &&
			memcmp(tensor->data, want->data, ggml_nbytes(want)) == 0);
	}
}

// A whole matrix is set a window at a time. A part of rows, each of its blocks larger than a window, is read a segment
// at a time; a part of every row's inputs is gathered from as many rows as a window holds. A matrix that the CPU
// repacks is set at once. Each has the file's own bytes, and the two buffers of the load are the largest read and the
// largest gathering of them all.
TEST(weights_load_fills_a_part_in_each_way_with_the_files_bytes)
{
	const MatricesFile file;
	const int64_t columns = MatricesFile::columns, rows = MatricesFile::rows;
	GgufModel gguf;
	gguf.open(file.path);
	const TensorRanges of_rows{ 1, { { 0, 256 }, { 512, 768 } } }, of_inputs{ 0, { { 0, 64 }, { 512, 640 } } };
	const HeldTensors held = { { "whole", HeldTensor{} }, { "by_rows", HeldTensor{ .ranges = of_rows } },
		{ "by_inputs", HeldTensor{ .ranges = of_inputs } },
		{ "repacked", HeldTensor{ .ranges = {}, .is_repackable = true } } };
	Weights weights;
	weights.load(gguf.index, held, 2);

	CHECK(has_values(weights.get("whole"), file.values));
	std::vector<float> wanted;
	for (const auto &[lo, hi] : of_rows.segs)
		wanted.insert(wanted.end(), file.values.begin() + lo * columns, file.values.begin() + hi * columns);
	CHECK(weights.get("by_rows")->ne[0] == columns && weights.get("by_rows")->ne[1] == 512 &&
		has_values(weights.get("by_rows"), wanted));
	wanted.clear();
	for (int64_t row = 0; row < rows; row++)
		for (const auto &[lo, hi] : of_inputs.segs)
			wanted.insert(wanted.end(), file.values.begin() + row * columns + lo,
				file.values.begin() + row * columns + hi);
	CHECK(weights.get("by_inputs")->ne[0] == 192 && weights.get("by_inputs")->ne[1] == rows &&
		has_values(weights.get("by_inputs"), wanted));
	CHECK(weights.repacked == ggml_nbytes(weights.get("repacked")) &&
		weights.as_in_file == weights.bytes - weights.repacked);

	LoadBuffers largest;
	for (const auto &[name, tensor] : held)
		largest.update_max(load_buffers(name, gguf.index.get(name), tensor.ranges, name == "repacked"));
	CHECK(weights.buffers.read == largest.read && weights.buffers.gather == largest.gather);
	// A window and the aligned block around it; the two segments of the inputs of the 1024 rows that a window
	// holds.
	CHECK(weights.buffers.read == load_window + 4096 && weights.buffers.gather == sizeof(float) * 1024 * 192);
}
