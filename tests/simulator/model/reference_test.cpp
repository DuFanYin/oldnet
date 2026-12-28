// Tests of the reference (simulator/model/reference.h): a request's tokens and KV caches are the numbers written down
// here. Every run compares its nodes with the reference, but both produce their values with the made-up model's
// functions. A change of both at once shows only here.
#include <cstdint>
#include <vector>

#include "simulator/model/reference.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

// Request 1: a prompt of 10 tokens in chunks of 4, and 5 tokens to produce. These are steps 0 to 6.
static Reference reference_on(int stages, int shards_per_stage)
{
	const Layout layout = make_block_layout(stages, shards_per_stage, stages * shards_per_stage, 1);
	Settings settings;
	settings.chunk_len = 4;
	FakeModel model;
	model.allreduce_count = 3;
	model.output_bytes_per_token = 4096;
	model.output_bytes_per_token_with_handoff = 4100;
	model.partial_sum_bytes_per_token = 1024;
	model.own_bytes_per_token = 64;
	model.vocab_size = 1000;
	model.head_input_bytes_per_token = 1024;
	const ModelOnLayout model_on_layout(layout, settings, model);
	return compute_reference(model_on_layout, 1, { 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 }, 5);
}

// The first stage has two all-reduces of its own and a handoff. The last has three, and the head's.
TEST(reference_of_two_stages_of_two_shards_is_as_written_down)
{
	const Reference reference = reference_on(2, 2);
	CHECK(reference.last_step() == 6);
	CHECK(reference.tokens == (std::vector<int32_t>{ 792, 490, 932, 113, 932 }));
	CHECK(reference.kv_cache_hashes.size() == 7);
	CHECK(reference.kv_cache_hashes.front() ==
		(std::vector<uint64_t>{
			0x45d0d374e91aca54ULL, 0x7e334eb02fa920c9ULL, 0x72a982cd9dba508eULL, 0x3340d90ea4055113ULL }));
	CHECK(reference.kv_cache_hashes.back() ==
		(std::vector<uint64_t>{
			0x88d9e406b88a0e04ULL, 0xe51a3ad6f2c90840ULL, 0x353ea7f19924f9d2ULL, 0x8124e3aeeef24e0dULL }));
}

// With one shard a stage there is no all-reduce, and a stage gives only its output.
TEST(reference_of_two_stages_of_one_shard_is_as_written_down)
{
	const Reference reference = reference_on(2, 1);
	CHECK(reference.tokens == (std::vector<int32_t>{ 121, 457, 203, 136, 518 }));
	CHECK(reference.kv_cache_hashes.front() ==
		(std::vector<uint64_t>{ 0xa434f62a3f753a1bULL, 0x8e4e19d970aa1100ULL }));
	CHECK(reference.kv_cache_hashes.back() ==
		(std::vector<uint64_t>{ 0x54bcff9f660f5010ULL, 0x35e7568dd82c70d2ULL }));
}

}  // namespace simulator
