// The roles of a request's values: what a value's name (msg.h, ValueName) says of who makes it, who takes it and whom
// to pull it from, which values go together on the link, which sum stands for which partial sums, what it is of (a stage's
// step, the KV cache), and the order a node makes them in. Seen from a node on shard `here` of the layout (-1: on
// none), the answers depend on the layout and the name alone, and on `here` where they say so: no settings, no
// request's KV cache. Every rule that asks one of these questions asks it here, and the variants of a step's values
// (an all-reduce in slices, the head's all-reduce through a partner) are known here only. Who pushes a value to whom is
// pushing's (protocol/node/pushing/pushing_nodes.h).
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"

namespace protocol {

class ValueRoles {
public:
	ValueRoles(const Layout &layout, int32_t here) : layout(layout), here(here) {}

	// ---- what it is of

	// a value of an all-reduce: a partial sum or a sum, whole or a slice
	static bool of_allreduce(const ValueName &n) { return n.kind == v_partial || n.kind == v_sum; }
	// a value of a stage's step, made by the stage's nodes and kept by them within retention: what it hands on, its
	// all-reduces' partial sums and sums. Not a token (every node keeps it for the whole request)
	static bool of_stage_step(const ValueName &n) { return n.kind == v_hidden || of_allreduce(n); }
	// what a stage hands on: to the next stage, and the last stage's input to the head
	static bool handed_on(const ValueName &n) { return n.kind == v_hidden; }
	// a value of a KV cache's size: a checkpoint, or the KV cache given a node of the same shard; it comes in
	// pieces, asked for at the taker's pace (BulkPulling::tick)
	static bool bulk(const ValueName &n) { return n.kind == v_checkpoint || n.kind == v_kv_cache; }
	// a value that can be larger than a datagram, and come in pieces: all but a token and the request
	static bool in_pieces(const ValueName &n) { return of_stage_step(n) || bulk(n); }
	// a partial sum of the head's all-reduce, of any shard
	static bool head_partial(const ValueName &n) { return n.kind == v_partial && n.allreduce == head_allreduce; }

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
	// the stage whose all-reduce a partial sum is of: its shard's, the last stage's of the head's
	int32_t sum_stage(const ValueName &n) const { return n.allreduce == head_allreduce ? layout.G - 1 : layout.stage(n.at); }
	// a value of an all-reduce of this node's stage's step: what a node computing that step says of how far it is in it
	// (its all-reduces that have their sum: ValueHeader::allreduces_done), and nothing else does
	bool of_step_here(const ValueName &n) const { return of_allreduce(n) && here >= 0 && sum_stage(n) == layout.stage(here); }
	// where all-reduce j of step i is in the order a node makes a request's values (order): its partial sum, then the
	// slice of its sum (one after)
	static int64_t allreduce_order(int32_t i, uint32_t j) { return ((int64_t)i << 10) | ((int64_t)j << 1); }

	// ---- who makes it

	// the nodes on shard q make values of that name
	bool makes(int32_t q, const ValueName &n) const;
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
	// a value its takers wait for only once they are asked for what they make of it: the head's input, which a node
	// of a stage before the last pulls when its partner pulls its partial sum of the head
	bool waited_when_asked(const ValueName &n) const { return n.kind == v_hidden && n.at == layout.G - 1; }
	// who can have a value, to pull it from (Pulling::targets): first, the nodes of this shard and of the shard that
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

}	// namespace protocol
