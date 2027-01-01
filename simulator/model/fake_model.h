// The numbers of the made-up model: how long a step takes, how large its values are, and what the protocol's own work
// costs. The values themselves are in fake_values.h.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "device/devices.h"
#include "protocol/base/settings.h"

namespace simulator {

// What the protocol's own work costs per input, in instructions. These are averages counted on one run of a layout
// (tests/simulations.py), not the counts of the run itself: virtual time must not depend on the host.
//   message        a datagram that says something
//   tick           a tick
//   answer         an answer of the compute side or the storage
//   noted_answer   an answer of the storage that the node only notes
//   piece          a piece of a value that a step takes
//   bulk_piece     a piece of weights or tables
//   sent_piece     any piece that is sent
struct InputInstructions {
	uint64_t message = 0, tick = 0, answer = 0, piece = 0, bulk_piece = 0, sent_piece = 0, noted_answer = 0;
};

// The made-up model that the nodes compute. The defaults are for tests on small layouts, which no shard of the real
// model would fit. A layout of the real model takes its numbers from a profile (read_model_profile).
struct FakeModel {
	// Counted on the small layout's run of tests/simulations.py; bulk_piece on the same run with a node wiped.
	InputInstructions input_instructions = { .message = 15800,
		.tick = 11800,
		.answer = 53700,
		.piece = 3530,
		.bulk_piece = 2130,
		.sent_piece = 2510,
		.noted_answer = 467 };
	int allreduce_count = 2;  // per step, without the head's
	// By stage: the all-reduces of a step, in bytes per token. Empty: each stage has allreduce_count of
	// partial_sum_bytes_per_token, own_bytes_per_token of them own. On every stage but the last, the last of them
	// is the handoff.
	common::IndexedVector<common::IndexedVector<protocol::AllreduceBytes>> stage_allreduces;
	double step_ms = 260;  // a step of one token, without the head rows
	common::IndexedVector<double>
		stage_read_ms;  // by stage: reading the weights from memory (empty: step_ms on each)
	common::IndexedVector<double> stage_ops_ms;    // by stage: what the ops take beyond that (empty: nothing)
	double token_ms = 13;                          // each further token of a step
	common::IndexedVector<double> stage_token_ms;  // by stage (empty: token_ms on each)
	// By stage, for a step of one token: with a handoff, the part of the step after the stage's output is produced,
	// which computes the handoff's partial sum. Empty: nothing.
	common::IndexedVector<double> stage_after_output_ms;
	size_t output_bytes_per_token = 32768;               // of a stage
	size_t output_bytes_per_token_with_handoff = 32784;  // the same with a handoff, without the handoff's sum
	size_t partial_sum_bytes_per_token = 8192;
	size_t own_bytes_per_token = 0;  // ... of these, the shard's own, which are not added
	int vocab_size = 248320;
	size_t head_input_bytes_per_token = 8192;
	double head_ms = 12;                  // reading a shard's rows of the head from memory
	double max_callback_delay_ms = 0.05;  // an answer of the compute side comes up to this much later, at random
	bool is_first_load_free = true;       // a node's first load at the start of a run takes no time
	double base_memory_mib = 168, memory_per_token_kib = 224, compute_graph_mib = 1,
	       kv_cache_kib = 6;  // of a process
	double shard_mb = 30;     // a shard's weights in a storage
	double tables_mb = 30;    // a stage's tables in a storage
	int embd_rows_per_token = 1, ple_rows_per_token = 16;
	double embd_row_bytes = 2176, ple_row_bytes = 72;
	int row_history_tokens = 2;  // how many earlier tokens a token's n-gram rows depend on
	// A snapshot of a shard's KV cache: its bytes with no position filled, and those of each position.
	double snapshot_bytes = 274472, snapshot_position_bytes = 1348;
	common::IndexedVector<double> stage_snapshot_bytes,
		stage_snapshot_position_bytes;  // by stage (empty: those on each)
	// A KV cache saved or loaded is copied on the node's core: its bytes are read, and written, at this rate.
	double snapshot_copy_gb_s = 0.5;
	// Reading the weights takes the same time for any number of tokens.
	double step_duration_ms(
		int stage, int token_count = 1, const device::DeviceSlowdown &device_slowdown = {}) const
	{
		const auto of_stage = [stage](const common::IndexedVector<double> &by_stage, double each) {
			return by_stage.has(stage) ? by_stage[stage] : each;
		};
		const double read_ms = device_slowdown.read_ratio * of_stage(stage_read_ms, step_ms);
		const double ops_ms = device_slowdown.op_ratio * of_stage(stage_ops_ms, 0);
		const double more_tokens_ms =
			device_slowdown.op_ratio * of_stage(stage_token_ms, token_ms) * (token_count - 1);
		return read_ms + ops_ms + more_tokens_ms;
	}
	// Of both tables, for a step of so many tokens.
	uint64_t row_count(int token_count) const
	{
		return common::narrow<uint64_t>(int64_t{ token_count } * (embd_rows_per_token + ple_rows_per_token));
	}
	uint64_t rows_bytes(int token_count) const
	{
		return static_cast<uint64_t>(
			token_count * (embd_rows_per_token * embd_row_bytes + ple_rows_per_token * ple_row_bytes));
	}
};

// Takes the numbers of a profile (--profile), which model-info --sim-profile writes for a layout of the real model. A
// line is "key value"; # begins a comment. A key by stage takes a list with commas. "stages N" is followed by a line
// "allreduce STAGE OWN ADDED" for each all-reduce of a step, in order, in bytes per token. Throws std::invalid_argument
// if the file cannot be read or a line is not valid.
void read_model_profile(FakeModel &model, const std::string &path);

}  // namespace simulator
