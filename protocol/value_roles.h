// The roles of a request's values: what a value's name (msg.h, ValueName) says of who makes it, who takes it and whom
// to pull it from, which values go together on the link, which sum stands for which partial sums, what it is of (a stage's
// step, the KV cache), and the order a node makes them in. Seen from a node on shard `here` of the layout (-1: on
// none), the answers depend on the layout and the name alone, and on `here` where they say so: no settings, no
// request's KV cache. Every rule that asks one of these questions asks it here, and the variants of a step's values
// (an all-reduce in slices, the head's all-reduce through a partner, the handoff added by the next stage) are known
// here only: which form an all-reduce goes in, of the link, the settings and the bytes the compute side tells, is
// AllreduceForms' (below), and what its values are called in that form, ValueRoles'. Who pushes a value to whom is
// pushing's (protocol/node/pushing/pushing_nodes.h).
#pragma once
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"

namespace protocol {

struct ComputeSide;
struct AllreduceBytes;
struct Link;
struct Settings;

class ValueRoles {
public:
	ValueRoles(const Layout &layout, int32_t here) : layout(layout), here(here) {}
	int32_t shard() const { return here; }

	// ---- what it is of

	// a value of an all-reduce: a partial sum or a sum, whole or a slice
	static bool of_allreduce(const ValueName &n) { return n.kind == v_partial || n.kind == v_sum; }
	// a value of a stage's step, made by the stage's nodes and kept by them within retention: what it hands on, its
	// all-reduces' partial sums and sums. Not a token (every node keeps it for the whole request)
	static bool of_stage_step(const ValueName &n) { return n.kind == v_hidden || of_allreduce(n); }
	// what a stage hands on: to the next stage, and the last stage's input to the head
	static bool handed_on(const ValueName &n) { return n.kind == v_hidden; }
	// a value of a KV cache's size or larger: a checkpoint, the KV cache given a node of the same shard, a range of a
	// shard's weights; it comes in pieces, asked for at the taker's pace (BulkPacing::tick)
	static bool bulk(const ValueName &n) { return n.kind == v_checkpoint || n.kind == v_kv_cache || n.kind == v_shard; }
	// a value that can be larger than a datagram, and come in pieces: all but a token and the request
	static bool in_pieces(const ValueName &n) { return of_stage_step(n) || bulk(n); }
	// a partial sum of the head's all-reduce, of any shard
	static bool head_partial(const ValueName &n) { return n.kind == v_partial && n.allreduce == head_allreduce; }
	// a partial sum of the handoff (handoff_allreduce), of any shard
	static bool handoff_partial(const ValueName &n) { return n.kind == v_partial && n.allreduce == handoff_allreduce; }
	// a value of a step's input that the stage before pushes: what it hands on, and its shards' partial sums of the
	// handoff
	static bool step_input(const ValueName &n) { return handed_on(n) || handoff_partial(n); }
	// stage g hands off: a stage before the last, of several shards a stage
	bool hands_off(int32_t g) const { return g >= 0 && g < layout.G - 1 && layout.P > 1; }
	// this node's stage takes the handoff of the stage before
	bool hands_in() const { return here >= 0 && layout.stage(here) > 0 && hands_off(layout.stage(here) - 1); }

	// the last stage's input to the head, as a node of a stage before the last takes it
	bool head_input(const ValueName &n) const
	{
		return n.kind == v_hidden && n.at == layout.G - 1 && here >= 0 && !layout.last_stage(here);
	}
	// a value of the request's KV cache on this node: all but, on a node of a stage before the last, the head's input
	// and its own partial sum of the head
	bool goes_with_kv_cache(const ValueName &n) const
	{
		return !head_input(n) && !(head_partial(n) && n.at == here && here >= 0 && !layout.last_stage(here));
	}
	// a value of the KV cache of a step up to `done`, the step that KV cache is at: behind it (Retain: nobody needs it of
	// this node's KV cache any more); one of no KV cache (the head's) of a step up to `last_stage_progress`: the last
	// stage is past it (it has the token then)
	bool behind_kv_cache(const ValueName &n, int32_t done) const { return goes_with_kv_cache(n) && n.step <= done; }
	bool head_past(const ValueName &n, int32_t last_stage_progress) const { return !goes_with_kv_cache(n) && n.step <= last_stage_progress; }
	// the stage whose all-reduce a value of one is, the sum's `at`: of a partial sum its shard's (the head's: the last
	// stage's), of a sum its own
	int32_t sum_stage(const ValueName &n) const
	{
		if (n.kind == v_sum)
			return n.at;
		return n.allreduce == head_allreduce ? layout.G - 1 : layout.stage(n.at);
	}
	// the stage whose nodes add it and go on with its sum in their step: its sum stage's, the handoff's the stage after
	int32_t adding_stage(const ValueName &n) const { return adding_stage_of(sum_stage(n), n.allreduce); }
	static int32_t adding_stage_of(int32_t sum_stage, uint32_t j) { return sum_stage + (j == handoff_allreduce ? 1 : 0); }
	// the sum stage of all-reduce j that this node's stage adds: its own, of the handoff the stage before
	int32_t sum_at(uint32_t j) const { return layout.stage(here) - (j == handoff_allreduce ? 1 : 0); }
	// a value of an all-reduce of this node's stage's step: what a node computing that step says of how far it is in it
	// (its all-reduces that have their sum: ValueHeader::allreduces_done), and nothing else does
	bool of_step_here(const ValueName &n) const { return of_allreduce(n) && here >= 0 && adding_stage(n) == layout.stage(here); }
	// where all-reduce j is among a step's, in the order a node computing the step passes them (StepComputation::
	// allreduces_done: those before position p have their sum): the handoff first, then the stage's own by number, the
	// head's last
	static int allreduce_position(uint32_t j) { return j == handoff_allreduce ? 0 : (int)j + 1; }
	// where the all-reduce at position p of step i is in the order a node makes a request's values (order): its partial
	// sum, then the slice of its sum (one after)
	static int64_t allreduce_order(int32_t i, int p) { return ((int64_t)i << 10) | ((int64_t)p << 1); }

	// ---- what it is called: an all-reduce's values whole, or in its stage's P slices (AllreduceForms), slice k the
	// rank k's (msg.h: ValueName::slice); the head's input

	// slice k of the all-reduce value n whole (a partial sum or a sum); all its stage's P slices, in rank order
	static ValueName slice(ValueName n, int k)
	{
		n.slice = (uint8_t)(k + 1);
		return n;
	}
	std::vector<ValueName> slices_of(const ValueName &n) const
	{
		std::vector<ValueName> out;
		for (int k = 0; k < layout.P; k++)
			out.push_back(slice(n, k));
		return out;
	}
	// the slices of this node's partial sum n (or of the sum that stands for it) it pushes, in rank order: all but its own
	// rank's, which it adds itself (of the handoff, all: the next stage adds them)
	std::vector<ValueName> pushed_slices(const ValueName &n) const
	{
		std::vector<ValueName> out;
		for (int k = 0; k < layout.P; k++)
			if (k != layout.rank(here) || adding_stage(n) != layout.stage(here))
				out.push_back(slice(n, k));
		return out;
	}
	// the rank whose slice n is (-1: n is whole)
	static int slice_rank(const ValueName &n) { return (int)n.slice - 1; }
	// n is whole, or this node's rank's slice
	bool whole_or_rank_here(const ValueName &n) const { return !n.slice || slice_rank(n) == layout.rank(here); }
	// the sum whole of the all-reduce that n (a partial sum or a sum, whole or a slice) is of
	ValueName sum_whole(const ValueName &n) const
	{
		return ValueName{ v_sum, n.allreduce, sum_stage(n), n.step };
	}
	// this node's partial sum of all-reduce j of step i, whole
	ValueName partial_here(uint32_t j, int32_t i) const { return ValueName{ v_partial, (uint8_t)j, here, i }; }
	// what this node makes of the sum of all-reduce j of step i that its stage adds (sum_at: of the handoff, the stage
	// before's): the sum whole, or in slices its rank's
	ValueName sum_here(uint32_t j, int32_t i, bool sliced) const
	{
		const ValueName s{ v_sum, (uint8_t)j, sum_at(j), i };
		return sliced ? slice(s, layout.rank(here)) : s;
	}
	// what this node's stage hands on of step i (at the last stage, the input to the head)
	ValueName handed_on_here(int32_t i) const { return ValueName{ v_hidden, 0, layout.stage(here), i }; }
	// the last stage's input to the head of step i (what it hands on of its last position)
	ValueName head_input_of(int32_t i) const { return ValueName{ v_hidden, 0, layout.G - 1, i }; }

	// ---- who makes it

	// the nodes on shard q make values of that name: q is one of making_shards(n)
	bool makes(int32_t q, const ValueName &n) const;
	// the layout's shards whose nodes make values of that name, [first, last): one shard (a partial sum: its own; a
	// slice of a sum: the shard of the slice's rank on the stage that adds it), or a stage's (what it hands on; a
	// token: the last stage's); none (an empty range) for any other value, or a name of no shard of the layout
	std::pair<int32_t, int32_t> making_shards(const ValueName &n) const;
	// the stage whose having done step n.step shows that n is made (-1: none)
	int32_t made_stage(const ValueName &n) const;
	// a value n's makers make only after n, so that it shows n made: of a slice of a shard's partial sum, the slice of
	// the sum that shard's nodes make
	std::optional<ValueName> made_after(const ValueName &n) const;
	// what a node that pulls p from this node has made: of this node's partial sum of the head on a stage before the
	// last, the head's input of that step (its stage's partner, which made the input, pulls the partial sum; this node
	// takes the input only then: head_input_missing)
	std::optional<ValueName> made_by_node_pulling(const ValueName &p) const;

	// ---- who takes it, and whom it is pulled from

	// this shard takes values of that name (from other nodes: what it makes itself it does not)
	bool taken_here(const ValueName &n) const;
	// the shard whose nodes make n and push it to this node (-1: none)
	int32_t sender(const ValueName &n) const;
	// the step of this node's stage that n is the input of (-1: none): what the stage before hands on; at stage 0, the
	// token of the step before
	int32_t input_of_step(const ValueName &n) const;
	// what the stage before hands on of step i to this node's stage (none at stage 0, nor on no shard)
	std::optional<ValueName> handed_in(int32_t i) const
	{
		if (here < 0 || layout.stage(here) == 0)
			return std::nullopt;
		return ValueName{ v_hidden, 0, layout.stage(here) - 1, i };
	}
	// the forms in which this node can have the handoff of step i (hands_in; none else), any one of them whole: its
	// sum; this node's rank's slice of it (the slices of the others come as the step goes); the partial sums whole;
	// their slices of this node's rank. The stage before's nodes push it in one form, as allreduce_in_slices says
	std::vector<std::vector<ValueName>> handoff_forms(int32_t i) const;
	// a value its takers wait for only once they are asked for what they make of it: the head's input, which a node
	// of a stage before the last pulls when its partner pulls its partial sum of the head
	bool waited_when_asked(const ValueName &n) const { return n.kind == v_hidden && n.at == layout.G - 1; }
	// who can have a value, to pull it from (locations, request/locations.h): first, the nodes of this shard and of the shard that
	// pushes it here; wide, every node of this stage and of the stage that makes it (of the head's partial sum of a
	// shard of another stage, that shard's). Of a token and of the request, the request's coordinators too. Not of a
	// checkpoint: its locations are its storage's
	struct Sources {
		std::vector<int32_t> shards, stages;
		bool coordinators = false;
	};
	Sources sources(const ValueName &n, bool wide) const;

	// ---- its forms, and what stands for it

	// the values of one all-reduce (its partial sums, their slices, its sum) go together on the link, as its sum
	// whole; any other value goes alone
	ValueName group(const ValueName &n) const;
	// the sum that stands for partial sum n of a shard: of the same slice (none of any other value)
	std::optional<ValueName> sum_for(const ValueName &n) const;
	// the partial sums sum s stands for: every shard's that its all-reduce adds, of the same slice (none of any
	// other value)
	std::vector<ValueName> stands_for(const ValueName &s) const;
	// the shards whose partial sums all-reduce j of stage g adds, in the order they are added
	std::vector<int32_t> adders(int g, uint32_t j) const;
	// the partial sums of the head a partner gathers before it makes its own of them and its rows' best: those of the
	// shards whose partner it is, of that step (none on any other shard)
	std::vector<ValueName> gathers(int32_t step) const;

	// ---- the order it is made in, and whether it can be lost

	// the order in which a node makes a request's values (-1: out of it)
	int64_t order(const ValueName &n) const;
	// a value that can be lost: one a node's KV cache makes, and no other node will make again
	bool may_be_lost(const ValueName &n) const;

private:
	const Layout &layout;
	int32_t here;
};

// The form each all-reduce of a step goes in: whole, or in slices where they end it sooner on its busiest node than the
// partial sums whole, by more than slices_save_ms (device::allreduce_in_slices, the one rule the model's splits go by
// too): so never with P = 2 (a node's links carry as much, and a trip more), nor a partial sum of a datagram at 16
// shards a stage (a mix's projection down, 1040 bytes: the trip more is longer than what the link up saves); with 16
// shards a stage, a decode step's 8 KB and more. Only what is added word by word (after a node's own bytes:
// Node::partial_out) is sliced: the head's best token, all its own, goes whole, as a value put together of the nodes'
// shares alone. Of the bytes of its partial sums the compute side tells (ComputeSide::allreduce_bytes): every node of
// the stage tells alike, whether it computes the step or waits for its values with no KV cache, and has the same
// layout and link, so they all choose alike; one it tells none of (the head's) goes whole. None with Settings::slices
// off. What the values are called in that form is ValueRoles' (slice, sum_here).
class AllreduceForms {
public:
	AllreduceForms(const Layout &layout, const Link &link, const Settings &set, const ComputeSide &cmp)
		: layout(layout), link(link), set(set), cmp(cmp)
	{
	}

	// the bytes a token of stage g's partial sums of all-reduce j, as the compute side tells them (ComputeSide::
	// allreduce_bytes; of the handoff, handoff_bytes): none of the head's, nor of one it tells none of
	std::optional<AllreduceBytes> bytes_of(int g, uint32_t j) const;
	// stage g's all-reduce j of a step of T tokens goes in slices: every node tells alike, those that make its partial
	// sums, those that add them (of the handoff, the next stage's) and those that wait for its values with no KV cache;
	// one it tells none of (the head's) goes whole
	bool sliced(int g, uint32_t j, int T) const;

private:
	const Layout &layout;
	const Link &link;
	const Settings &set;
	const ComputeSide &cmp;
};

}	// namespace protocol
