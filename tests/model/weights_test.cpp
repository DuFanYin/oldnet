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
		ggml_context *context = ggml_init({ 32 << 20, nullptr, false });
		ggml_tensor *tensor = ggml_new_tensor_3d(context, GGML_TYPE_Q4_0, rows, rows, experts);
		for (size_t i = 0; i < ggml_nbytes(tensor); i++)
			((uint8_t *)tensor->data)[i] = (uint8_t)(i * 31 + 7);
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

// stop is asked before the stack, and before each expert but the first.
bool load_experts(Weights &weights, const GgufModel &gguf, const std::function<bool()> &stop = {})
{
	WeightSpec spec;
	spec.want = [](const std::string &) { return true; };
	spec.repackable = [](const std::string &) { return true; };
	spec.is_id = [](const std::string &) { return true; };
	spec.n_used = 2;
	spec.private_mem = true;
	spec.stop = stop;
	return weights.load(gguf, spec);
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
