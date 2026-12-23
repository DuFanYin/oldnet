#include "protocol/memory.h"

#include <algorithm>

#include "protocol/datagram.h"
#include "protocol/evidence.h"
#include "protocol/io.h"

namespace protocol {

namespace {

// what a node keeps of each endpoint it heard of (Evidence's entry, in a map, and its place among the times at which
// what is believed of one is looked at again, a set's: Evidence::turned), and of each lane of it (what it is told and
// its record, its checkpoints: Heard), and of each node in the coordinator's and the shards' maps (its wish, its role,
// at most, and what it made before it let go of a KV cache, made_held each and made_most of them at most), and of each
// node in the coordinator's and the shards' maps (its wish, its role,
// the shard it is on off its home) and in the graph's tables (Graph::place: the shard it is a guest of, its place on
constexpr uint64_t entry_held = 176 + 8 + 48, heard_held = 224, node_held = 3 * 48 + 4 * 4 + 2 * 24;
// its shard's list, its stage's and those with its shard's weights, each list and that with its holders after it, and
// the lists' heads, a shard's two for a node at least; Graph::holders: the shards it holds what it made on, a set's
// head)
constexpr uint64_t entry_held = 176 + 8 + 48, heard_held = 184, stored_held = 8, made_held = 12, node_held = 4 * 48 + 6 * 4 + 2 * 24;
static_assert(sizeof(Heard) <= heard_held);
// a name others asked of it and wait for, by asker (Node::awaited), and the most such names an asker waits for at once:
// a step's inputs and all-reduces' values, and a value it makes for it (the head's part, rows, a checkpoint, weights)
constexpr uint64_t awaited_held = 96, awaited_names = 16;
// a piece given, kept for a timeout (Uplink::gave: its offset, its stamp and when it left, in a map)
constexpr uint64_t gave_held = 64;
// A piece waiting for the link up (Uplink::outbox: whom for, its name and place, its value's bytes shared, the deque's
// slot; and its place in the set of those queued). A run's parity that waits: the deque's slot. A run under way, of
// each name an asker waits for (Uplink::runs: a map's)
constexpr uint64_t queued_held = 56 + 80, parity_held = 56, run_held = 96;

}	// namespace

RequestValues request_values_most(const Layout &layout, const Terms &t, int tokens, const ValueBytes &b)
{
	// the steps whose values it keeps: from the low watermark less retention_steps to steps_in_flight past it (Node::retain,
	// Node::compute_step), each a chunk of C tokens at most
	const uint64_t C = (uint64_t)std::max(tokens, 1), steps = (uint64_t)std::max(t.request.retention_steps + t.request.steps_in_flight, 1);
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
	// its handoff) as they come, and in slices those of its slice and the others' slices of the sum; the head's bests.
	// Of each value that comes, a parity kept of it at most, a piece's bytes (Fetch's Slot::parity)
	v.flight_layer = C * b.sums + layer * value_held;
	v.flight_ple = C * b.ple_sum + value_held;
	if (P > 1)
		v.flight += std::max((P - 1) * C * b.partial_most, P * C * handoff) + 2 * C * b.partial_most + 3 * P * (value_held + piece_bytes);
	v.flight += 2 * (uint64_t)layout.S * 8 + 2 * (value_held + piece_bytes);
	for (uint64_t *x : { &v.kept_layer, &v.kept_ple, &v.kept, &v.flight_layer, &v.flight_ple, &v.flight })
		*x *= (uint64_t)t.lanes;
	return v;
}

uint64_t serving_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b, uint64_t checkpoint)
{
	const uint64_t C = (uint64_t)std::max(tokens, 1), steps = (uint64_t)std::max(t.request.retention_steps + t.request.steps_in_flight, 1);
	uint64_t m = steps * (8 + value_held);						// of a lane: the head's parts
	m += (uint64_t)layout.table_stages.size() * steps * (C * b.rows + value_held);	// rows read for others
	m += checkpoint + value_held;							// a checkpoint
	// The outbox, of each asker: a window's pieces, and the parities that wait of their runs, one of each name it waits
	// for and of every Timing::run pieces. The window's bytes are the values', shared, not the pieces' own: they are
	// held here still for the values the node no longer holds while pieces of them wait
	const uint64_t window = times.window(t.link), pieces = (window + piece_bytes - 1) / piece_bytes;
	const uint64_t runs = awaited_names + pieces / times.run(t.link);
	m += (2 * (uint64_t)layout.P + 1) * (window + pieces * queued_held + runs * (parity_held + run_held));
	return (uint64_t)t.lanes * m + 2 * (t.range_bytes + value_held);			// two ranges of a shard's weights
}

uint64_t checkpoints_held_most(const Layout &layout, const Terms &t, uint64_t most)
{
	return checkpoints_unwritten_max(t.lanes, layout.store, most) + 3 * (uint64_t)t.lanes * most;
}

uint64_t node_tables_most(const Layout &layout, const Terms &t, const Timing &times)
{
	const uint64_t N = (uint64_t)layout.N;
	uint64_t m = N * (entry_held + (uint64_t)t.lanes * (heard_held + awaited_names * awaited_held) + node_held) + (uint64_t)t.requesters_heard * (entry_held + heard_held);
	const uint64_t heard_node = heard_held + stored_held * stored_most(layout, t.request) + made_held * made_most;
	// the pieces its link up gives in a timeout
	const double pieces = t.link.up_mbit * 1e6 / 8 * ((double)times.timeout / 1e6) / 1e3 / (double)piece_bytes;
	m += (uint64_t)pieces * gave_held;
	return m;
}

}	// namespace protocol
