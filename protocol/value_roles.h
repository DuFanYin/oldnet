// The roles of a request's values: what a value's name (msg.h, ValueName) says of who makes it, who takes it and whom
// to pull it from, the forms it is waited for in, which sum stands for which partial sums, what it is of (a stage's
// step, the state), the order a node makes them in, and who pushes it to whom. Seen from a node on shard `here` of the
// layout (-1: on none), the answers depend on the layout and the name alone, and on `here` where they say so: no
// settings, no request's state. Every rule that asks one of these questions asks it here, and the variants that make
// a step faster (an all-reduce in slices, the head's all-reduce through a partner, a pusher in each domain) are known
// here only.
//
// A step's values (msg.h): what a stage hands on (V_HIDDEN, of the stage that makes it), the shards' partial sums of
// an all-reduce (V_PARTIAL, of the shard) and their sum (V_SUM, of the stage), whole or in slices, and the step's token
// (V_TOKEN, of the last stage). The head's all-reduce (HEAD_ALLREDUCE) is a sum in two levels: every shard of a stage
// before the last gives the best of its rows to its stage's partner, a shard of the last stage (Layout::head_from),
// which puts them after its own; the last stage sums its shards' partial sums. The head's input, which the last stage
// makes and its partners give the other stages, and a node's own partial sum of the head, are of no state on a node
// of a stage before the last: whatever state it holds, it makes the partial sum again of the input.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "layout/layout.h"
#include "protocol/msg.h"

namespace protocol {

class ValueRoles {
public:
	ValueRoles(const Layout &lay, int32_t here) : lay(lay), here(here) {}

	// ---- what it is of

	// a value of an all-reduce: a partial sum or a sum, whole or a slice
	static bool of_allreduce(const ValueName &n) { return n.kind == V_PARTIAL || n.kind == V_SUM; }
	// a value of a stage's step, made by the stage's nodes and kept by them for the window: what it hands on, its
	// all-reduces' partial sums and sums. Not a token (every node keeps it for the whole request)
	static bool of_stage_step(const ValueName &n) { return n.kind == V_HIDDEN || of_allreduce(n); }
	// a value of a whole state's size: a checkpoint, or the whole state given a node of the same shard; it comes in
	// pieces, asked for at the taker's pace (BulkPulling::tick)
	static bool bulk(const ValueName &n) { return n.kind == V_CHECKPOINT || n.kind == V_STATE; }
	// a value that can be larger than a datagram, and come in pieces: all but a token and the request
	static bool in_pieces(const ValueName &n) { return of_stage_step(n) || bulk(n); }
	// a partial sum of the head's all-reduce, of any shard
	static bool head_partial(const ValueName &n) { return n.kind == V_PARTIAL && n.allreduce == HEAD_ALLREDUCE; }
	// what a stage hands on and a checkpoint: pushed by its shard's highest-numbered candidate (the rest by the
	// lowest-numbered: pushes_by_record, pushers.h)
	static bool output(const ValueName &n) { return n.kind == V_HIDDEN || n.kind == V_CHECKPOINT; }

	// the last stage's input to the head, as a node of a stage before the last takes it
	bool head_input(const ValueName &n) const
	{
		return n.kind == V_HIDDEN && n.at == lay.G - 1 && here >= 0 && !lay.last_stage(here);
	}
	// a value of the request's state on this node: all but, on a node of a stage before the last, the head's input
	// and its own partial sum of the head
	bool of_state(const ValueName &n) const
	{
		return !head_input(n) && !(head_partial(n) && n.at == here && here >= 0 && !lay.last_stage(here));
	}
	// the stage whose all-reduce a partial sum is of: its shard's, the last stage's of the head's
	int32_t sum_stage(const ValueName &n) const { return n.allreduce == HEAD_ALLREDUCE ? lay.G - 1 : lay.stage(n.at); }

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
	std::optional<ValueName> made_by_puller(const ValueName &p) const;

	// ---- who takes it, and whom it is pulled from

	// this shard takes values of that name (from other nodes: what it makes itself it does not)
	bool taken_here(const ValueName &n) const;
	// the shard whose nodes make n and push it to this node (-1: none)
	int32_t sender(const ValueName &n) const;
	// the step of this node's stage that n is the input of (-1: none): what the stage before hands on; at stage 0, the
	// token of the step before
	int32_t input_of_step(const ValueName &n) const;
	// a value its takers wait for only once they are asked for what they make of it: the head's input, which a node
	// of a stage before the last pulls when its partner pulls its partial sum of the head
	bool waited_when_asked(const ValueName &n) const { return n.kind == V_HIDDEN && n.at == lay.G - 1; }
	// who can have a value, to pull it from (Pulling::targets): first, the nodes of this shard and of the shard that
	// pushes it here; wide, every node of this stage and of the stage that makes it (of the head's partial sum of a
	// shard of another stage, that shard's). Of a token and of the request, the request's clients too. Not of a
	// checkpoint: its holders are its storage's
	struct Sources {
		std::vector<int32_t> shards, stages;
		bool clients = false;
	};
	Sources sources(const ValueName &n, bool wide) const;

	// ---- its forms, and what stands for it

	// the values of one all-reduce (its partial sums, their slices, its sum) go together on the link, as its sum
	// whole; any other value goes alone
	ValueName group(const ValueName &n) const;
	// the other form a partial sum is waited for in by a node that cannot tell whether its all-reduce goes in slices
	// (with no state: first_step_missing): whole, or its slice of this node's rank. Of any other value,
	// n itself
	ValueName other_form(const ValueName &n) const;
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

	// ---- who pushes it, to whom, when

	// the order in which a node makes a request's values (-1: not pushed when made)
	int64_t order(const ValueName &n) const;
	// a value that can be at a dead end: one a node's state makes, and no other node will make again
	bool may_dead_end(const ValueName &n) const;
	// where a value made on this shard is pushed: to the nodes of a shard, in turn, or to each of some stages
	struct Route {
		bool to_shard = false;
		std::vector<int32_t> to;	// the shard, or the stages
	};
	Route route(const ValueName &n) const;
	// value n goes to its takers by multicast (to stages, route()), whichever node makes it: an all-reduce's partial
	// sums whole and its sum, whole or in slices, but a partial sum of the head of a stage before the last (to its
	// partner, in turn); what the last stage hands on (the head's input, to the stages). The rest goes to its takers
	// one by one: a partial sum's slices (each to the nodes of its rank's shard, Pushing::push_slices), what a stage
	// before the last hands on, the head's partial sums to partners, tokens, checkpoints, states
	bool multicast(const ValueName &n) const
	{
		if (n.kind == V_HIDDEN)
			return n.at == lay.G - 1;
		if (head_partial(n))
			return n.at >= 0 && n.at < lay.S && lay.last_stage(n.at);
		if (n.kind == V_PARTIAL && n.slice)
			return false;
		return of_allreduce(n);
	}
	// value n is pushed to each domain by the shard's pusher there (pushers.h, pushes_to): in several domains, of a
	// value that goes by multicast. Otherwise the same nodes push it to every taker
	bool pushed_per_domain(const ValueName &n) const { return lay.several_domains() && multicast(n); }

private:
	const Layout &lay;
	int32_t here;
};

}	// namespace protocol
