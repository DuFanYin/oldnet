// The numbers of the made-up model: how long a step takes, how large its values are, and what the protocol's own work
// costs. fake_values.h makes the values themselves.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "device/devices.h"
#include "protocol/base/settings.h"

namespace simulator {

// What the protocol's own work costs per input, in instructions. These are averages: the real counts differ from run to
// run, and virtual time must not depend on them. The costs depend on the layout, because an input that can change what
// a node knows makes the node go over all it has to do (Node::reconcile). `simulate --protocol-cost` measures them on a
// layout and shows how they spread; a profile sets them.
//   message           a datagram that says something
//   tick, call        a tick; an answer of the compute side or the storage
//   piece             a piece of a value that a step takes; once the value is whole, the node goes over its work
//   bulk_piece        a piece of weights or tables, which is only put in its place
//   bulk_piece_sent   any piece that is sent
//   note              a storage answer that the node only notes
struct InputCosts {
	uint64_t message = 0, tick = 0, call = 0, piece = 0, bulk_piece = 0, bulk_piece_sent = 0, note = 0;
};

// The made-up model that the nodes compute. The defaults are constants for tests on small layouts, which no real shard
// would fit. The default input_costs were measured with --protocol-cost on the suite's kind of layout: 3 x 3 with two
// nodes a shard, and one request of 40 tokens without a fault. A layout of the real model takes its numbers from a
// profile (written by model-info --sim-profile, read with simulate --profile).
struct FakeModel {
	InputCosts input_costs = { .message = 13900,
		.tick = 11300,
		.call = 35200,
		.piece = 3000,
		.bulk_piece = 1900,
		.bulk_piece_sent = 10900,
		.note = 450 };
	int allreduce_count = 2;  // per step, without the head's
	// By stage, for a layout of the real model: the all-reduces of a step, in bytes per token. Empty: each stage
	// has allreduce_count all-reduces of partial_bytes, own_bytes of them own, and the last of them is the handoff
	// on every stage but the last.
	std::vector<std::vector<protocol::AllreduceBytes>> stage_allreduces;
	double step_ms = 260;  // a step of one token, without the head rows
	// By stage: the time to read the weights from memory. Empty: step_ms on each.
	std::vector<double> stage_ms;
	// By stage, measured: what a step's ops take beyond that time. Empty: nothing.
	std::vector<double> stage_ops_ms;
	double token_ms = 13;                // each further token of a step
	std::vector<double> stage_token_ms;  // by stage, measured (empty: token_ms on each)
	// By stage, measured with one token: with a handoff, the part of a step after the stage's output is made. It
	// computes the partial sum of the handoff. Empty: nothing.
	std::vector<double> stage_tail_ms;
	size_t output_bytes = 32768;               // a stage's output, per token
	size_t output_bytes_with_handoff = 32784;  // the same with a handoff, without the handoff's sum
	size_t partial_bytes = 8192;               // a partial sum, per token
	size_t own_bytes = 0;                      // ... of these, the shard's own, which are not added
	int vocab_size = 248320;
	size_t head_input_bytes = 8192;  // the head's input, per token
	double head_ms = 12;             // reading a shard's rows of the head from memory
	// An answer of the compute side reaches the protocol up to this much later, at random. A real node's takes
	// 0.022 ms on average.
	double max_callback_delay_ms = 0.05;
	bool is_warm = true;  // a node's first load at the start of a run takes no time
	double base_memory_mb = 168, memory_per_token_kb = 224, compute_graph_mb = 1, kv_cache_kb = 6;  // of a process
	// A shard's weights in a storage: read to load the shard, pulled from other nodes.
	double shard_mb = 30;
	double tables_mb = 30;                             // a stage's tables in a storage, pulled in the same way
	int rows_embd = 1, embedding_rows_per_token = 16;  // rows of each table per token; their bytes below
	double row_embd_bytes = 2176, embedding_row_bytes = 72;
	// How many earlier tokens a token's n-gram rows depend on (ple_ngram - 1)
	int rows_history = 2;
	// How long a step takes on a stage. Reading the weights takes the same time for any number of tokens; the rest
	// is ops. slower: how much slower the device is than the nominal one.
	double step_duration_ms(int stage, int token_count = 1, const device::Slower &slower = {}) const
	{
		const auto of_stage = [stage](const std::vector<double> &by_stage, double each) {
			return stage >= 0 && stage < (int)by_stage.size() ? by_stage[(size_t)stage] : each;
		};
		const double reads = slower.reads * of_stage(stage_ms, step_ms);
		const double ops = slower.ops * of_stage(stage_ops_ms, 0);
		const double more_tokens = slower.ops * of_stage(stage_token_ms, token_ms) * (token_count - 1);
		return reads + ops + more_tokens;
	}
	// The rows of both tables that a step of so many tokens reads: how many, and their bytes as stored.
	uint64_t row_count(int token_count) const
	{
		return (uint64_t)token_count * (uint64_t)(rows_embd + embedding_rows_per_token);
	}
	uint64_t rows_bytes(int token_count) const
	{
		return (uint64_t)((double)token_count *
			(rows_embd * row_embd_bytes + embedding_rows_per_token * embedding_row_bytes));
	}
};

// Reads a model's profile on a layout, as model-info --sim-profile writes it. A line is "key value"; # begins a
// comment. A key by stage takes a list with commas. "stages N" is followed by one line "allreduce STAGE OWN ADDED" for
// each all-reduce of a step, in order, in bytes per token. Throws std::invalid_argument, which names the path, if the
// file cannot be read or a line is not valid.
void read_profile(FakeModel &model, const std::string &path);

}  // namespace simulator
