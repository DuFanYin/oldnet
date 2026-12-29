// Tests of a model file's keys and of the hyper-parameters read from them (model/gguf_model.h, model/hparams.h).
#include "model/gguf_model.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/hparams.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"

using namespace model;

namespace {

constexpr uint64_t above_int64 = 0x9e3779b97f4a7c15ull;

template <class Number> void put(gguf_context *g, const char *key, gguf_type type, const std::vector<Number> &numbers)
{
	gguf_set_arr_data(g, key, type, numbers.data(), numbers.size());
}

}  // namespace

TEST(a_keys_whole_numbers_are_read_whatever_they_are_stored_as)
{
	const TinyModel tiny("", [](gguf_context *g) {
		put<uint64_t>(g, "test.large", GGUF_TYPE_UINT64, { above_int64, 3 });
		put<int16_t>(g, "test.below", GGUF_TYPE_INT16, { 4, -1 });
		put<int32_t>(g, "test.none", GGUF_TYPE_INT32, {});
		gguf_set_val_u64(g, "test.one_large", above_int64);
		gguf_set_val_bool(g, "test.flag", true);
		gguf_set_val_f32(g, "test.floating", 1.5f);
	});
	GgufModel gguf;
	gguf.open(tiny.path);
	CHECK(gguf.key_arr_u("test.large") == (std::vector<uint64_t>{ above_int64, 3 }));
	CHECK(gguf.key_arr_i("test.below") == (std::vector<int64_t>{ 4, -1 }));
	CHECK(gguf.key_arr_i("test.none").empty() && gguf.key_arr_u("test.absent").empty());
	CHECK(gguf.key_i("test.flag") == 1 && gguf.key_i("test.absent", 7) == 7);
	CHECK(gguf.key_arr_i("test.flag") == std::vector<int64_t>{ 1 });  // one number is an array of one
	CHECK_EQ(gguf.key_f("test.floating"), 1.5f);
	// a number that the type asked for cannot hold
	CHECK_THROWS(gguf.key_arr_i("test.large"), std::runtime_error);
	CHECK_THROWS(gguf.key_i("test.one_large"), std::runtime_error);
	CHECK_THROWS(gguf.key_arr_u("test.below"), std::runtime_error);
	// what is no whole number, and an array where one number is asked for
	CHECK_THROWS(gguf.key_arr_i("test.floating"), std::runtime_error);
	CHECK_THROWS(gguf.key_i("general.architecture"), std::runtime_error);
	CHECK_THROWS(gguf.key_i("test.below"), std::runtime_error);
}

TEST(a_files_keys_are_printed_as_they_are_stored)
{
	const TinyModel tiny("", [](gguf_context *g) {
		put<uint64_t>(g, "test.large", GGUF_TYPE_UINT64, { above_int64, 3 });
		put<int16_t>(g, "test.below", GGUF_TYPE_INT16, { 4, -1 });
		put<float>(g, "test.halves", GGUF_TYPE_FLOAT32, { 0.5f, 1.5f });
		gguf_set_val_u64(g, "test.one_large", above_int64);
		gguf_set_val_bool(g, "test.flag", true);
	});
	GgufModel gguf;
	gguf.open(tiny.path);
	char *printed = nullptr;
	size_t length = 0;
	FILE *to = open_memstream(&printed, &length);
	gguf.print_keys(to);
	fclose(to);
	const std::string text(printed, length);
	free(printed);
	for (const char *line : { "general.architecture = qwen4exp\n", "qwen4exp.block_count = 3\n",
		     "qwen4exp.rope.dimension_sections = [4, 2, 2, 0]\n", "test.large = [11400714819323198485, 3]\n",
		     "test.below = [4, -1]\n", "test.halves = [0.5, 1.5]\n", "test.one_large = 11400714819323198485\n",
		     "test.flag = 1\n" })
		CHECK(text.contains(line), line);
}

TEST(hyper_parameters_take_a_large_multiplier_and_refuse_a_head_outside_its_table)
{
	const auto loaded = [](const std::vector<uint64_t> &multipliers, uint64_t offset, uint64_t vocab) {
		const TinyModel tiny("", [&](gguf_context *g) {
			put<uint64_t>(g, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, multipliers);
			put<uint64_t>(g, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, { offset });
			put<uint64_t>(g, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, { vocab });
		});
		GgufModel gguf;
		gguf.open(tiny.path);
		Hparams hp;
		hp.load(gguf);
		return hp;
	};
	const uint64_t rows = TinyModel::vocab;                        // of the tiny model's PLE table
	const Hparams hp = loaded({ above_int64, 1 }, rows - 10, 10);  // the head's last row is the table's last
	CHECK(hp.ple_mult[0] == above_int64 && hp.ple_off[0] == rows - 10 && hp.ple_vocab[0] == 10);
	CHECK_THROWS(loaded({ 1, 1 }, rows - 10, 11), std::runtime_error);
	CHECK_THROWS(loaded({ 1, 1 }, 0, 0), std::runtime_error);
	CHECK_THROWS(loaded({ 1, 1 }, 0, rows + 1), std::runtime_error);
	CHECK_THROWS(loaded({ 1, 1 }, above_int64, 10), std::runtime_error);
}
