#include "protocol/memory.h"

#include <algorithm>

#include "protocol/datagram.h"
#include "protocol/io.h"

namespace protocol {

namespace {

// what a node keeps of each endpoint it heard of (Evidence's entry, in a map, and its place among the times at which
// what is believed of one is looked at again, a set's: Evidence::turned), and of each lane of it (what it is told and
// its record, its checkpoints: Heard), and of each node in the coordinator's and the shards' maps (its wish, its role,
// the shard it is on off its home) and in the graph's tables (Graph::place: the shard it is a guest of, its place on
// its shard's list, its stage's and those with its shard's weights, and the lists' heads, a shard's two for a node at
// least)
constexpr uint64_t entry_held = 176 + 8 + 48, heard_held = 224, node_held = 3 * 48 + 4 * 4 + 2 * 24;
// a name others asked of it and wait for, by asker (Node::awaited), and the most such names an asker waits for at once:
// a step's inputs and all-reduces' values, and a value it makes for it (the head's part, rows, a checkpoint, weights)
constexpr uint64_t awaited_held = 96, awaited_names = 16;
// a piece given, kept for a timeout (Uplink::gave: its offset, its stamp and when it left, in a map)
constexpr uint64_t gave_held = 64;
// a piece waiting for the link up besides its bytes (Uplink::outbox: its name, its vector, malloc's, the deque's slot, the
// set of those queued)
constexpr uint64_t queued_held = 160;

uint64_t lanes(const Settings &s) { return (uint64_t)std::max(s.requests_at_once, 1); }

}	// namespace

RequestValues request_values_most(const Layout &layout, const Settings &s, const ValueBytes &b)
{
	// the steps whose values it keeps: from the low watermark less retention_steps to steps_in_flight past it (Node::retain,
	// Node::compute_step), each a chunk of C tokens at most
	const uint64_t C = (uint64_t)std::max(s.chunk_len, 1), steps = (uint64_t)std::max(s.retention_steps + s.steps_in_flight, 1);
	const uint64_t P = (uint64_t)layout.P, layer = (uint64_t)std::max(b.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && P > 1 ? b.handoff : 0;
	RequestValues v;
	// kept, each step: its all-reduces' sums; its input from the stage before and what it hands on; the stage before's
	// handoff sum and its own partial sum of its handoff, which the next stage sums; the rows it reads; the token
	v.kept_layer = steps * (C * b.sums + layer * value_held);
	v.kept_ple = steps * (C * b.ple_sum + value_held);
	v.kept = steps * (C * (2 * b.hand + 2 * handoff + b.rows) + 4 + 6 * value_held);
	// in flight, the step it computes: its own partial sum of each all-reduce, kept until its KV cache is past the step
	// (each no larger than its sum); of the all-reduce under way, the others' partial sums (or the stage before's P of
	// its handoff) as they come, and in slices those of its slice and the others' slices of the sum; the head's bests
	v.flight_layer = C * b.sums + layer * value_held;
	v.flight_ple = C * b.ple_sum + value_held;
	if (P > 1)
		v.flight += std::max((P - 1) * C * b.partial_most, P * C * handoff) + 2 * C * b.partial_most + 3 * P * value_held;
	v.flight += 2 * (uint64_t)layout.S * 8 + 2 * value_held;
	for (uint64_t *x : { &v.kept_layer, &v.kept_ple, &v.kept, &v.flight_layer, &v.flight_ple, &v.flight })
		*x *= lanes(s);
	return v;
}

uint64_t serving_most(const Layout &layout, const Settings &s, const ValueBytes &b, uint64_t checkpoint)
{
	const uint64_t C = (uint64_t)std::max(s.chunk_len, 1), steps = (uint64_t)std::max(s.retention_steps + s.steps_in_flight, 1);
	uint64_t m = steps * (8 + value_held);						// of a lane: the head's parts
	m += (uint64_t)layout.table_stages.size() * steps * (C * b.rows + value_held);	// rows read for others
	m += checkpoint + value_held;							// a checkpoint
	const uint64_t window = timing_of(s).window(terms_of(s).link), pieces = (window + piece_bytes - 1) / piece_bytes;
	m += (2 * (uint64_t)layout.P + 1) * (window + pieces * queued_held);		// the outbox
	return lanes(s) * m + 2 * ((uint64_t)s.range_kb * 1024 + value_held);		// two ranges of a shard's weights
}

uint64_t checkpoints_held_most(const Layout &layout, const Settings &s, uint64_t most)
{
	return checkpoints_unwritten_max(s.requests_at_once, layout.store, most) + 3 * lanes(s) * most;
}

uint64_t node_tables_most(const Layout &layout, const Settings &s)
{
	const uint64_t N = (uint64_t)layout.N;
	uint64_t m = N * (entry_held + lanes(s) * (heard_held + awaited_names * awaited_held) + node_held) + (uint64_t)s.requesters_heard * (entry_held + heard_held);
	// the pieces its link up gives in a timeout
	const double pieces = s.up_mbit * 1e6 / 8 * s.failure_timeout_ms / 1e3 / (double)piece_bytes;
	m += (uint64_t)pieces * gave_held;
	return m;
}

}	// namespace protocol
