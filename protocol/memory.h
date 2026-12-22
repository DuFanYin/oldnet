// What a node holds of the protocol's at most, item by item, as a node's budget counts it (planning/budget.h), of all
// its lanes (Terms::lanes), each with room of its own, so that no request drops a value or waits for
// another's: the requests' values, kept and in flight; what it makes for others and what waits for its link up; the checkpoints in
// memory; and its tables, which grow with the nodes. They follow from the layout, the group's terms, the timetable, a
// step's most tokens and the bytes a token of each kind of value is, not from a model: the planning gives the model's
// (planning/budget.h).
#pragma once
#include <cstdint>

#include "protocol/layout.h"
#include "protocol/settings.h"

namespace protocol {

// what a value held costs besides its bytes: its entry in the node's map, its name, its vector's header and malloc's
constexpr uint64_t value_held = 192;

// A token's bytes of each kind of value a stage makes or takes
struct ValueBytes {
	uint64_t sums = 0;		// a layer's all-reduces' sums (but the PLE layer's own)
	int allreduces = 0;		// ... how many they are
	uint64_t ple_sum = 0;		// the PLE layer's own all-reduce's sum
	uint64_t partial_most = 0;	// the largest partial sum
	uint64_t hand = 0;		// what the stage hands on, H(g, i)
	uint64_t handoff = 0;		// a partial sum of the handoff (and the handoff's sum, as large)
	uint64_t rows = 0;		// the tables' rows the stage reads, R(g, i) (none: it reads none)
};

// The requests' values on a node of a stage of P shards, most bytes: per layer of the stage, of the PLE layer's own
// all-reduce, and besides; kept (the steps whose values it keeps) and in flight (the step it computes); a step of
// `tokens` tokens at most (a prompt's chunk)
struct RequestValues {
	uint64_t kept_layer = 0, kept_ple = 0, kept = 0, flight_layer = 0, flight_ple = 0, flight = 0;
	uint64_t of_stage(uint64_t layers, bool ple) const
	{
		return layers * (kept_layer + flight_layer) + (ple ? kept_ple + flight_ple : 0) + kept + flight;
	}
};
RequestValues request_values_most(const Layout &layout, const Terms &t, int tokens, const ValueBytes &b);

// What a node makes for others and what waits for its link up, at most, of a checkpoint of `checkpoint` bytes at most:
// the values made for those that ask (Values::Kept::asked: the head's parts, the tables' rows, a checkpoint read of its
// storage, two ranges of a shard's weights), and the pieces given that wait for its link up (Uplink), a window
// (Timing::window) of each node that asks it a step's values at once: its stage's other P - 1 and the next stage's
// P, and a puller of its weights or a checkpoint. (A piece that waits shares its value's bytes: the window's bytes are
// reckoned for the values no longer held otherwise, which stay until their last piece left)
uint64_t serving_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b, uint64_t checkpoint);

// The checkpoints a node holds in memory, of `most` bytes at most: those waiting to be written (within the storage's
// cap, checkpoints_unwritten_max), the snapshot it packs of its KV cache, the one it takes, coming in pieces and then
// restored, and the copy of another shard's it asked for, coming in pieces and then put to its storage
uint64_t checkpoints_held_most(const Layout &layout, const Terms &t, uint64_t most);

// Its tables that grow with the nodes: what it heard of each (Evidence), the coordinator's wishes and the nodes off
// their home, what others asked it and wait for (Node::awaited), and the pieces it gave in a timeout (Node::gave)
uint64_t node_tables_most(const Layout &layout, const Terms &t, const Timing &times);

}	// namespace protocol
