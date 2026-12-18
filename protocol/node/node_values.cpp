// Values (node.h): a value that came, taken or not, put together of its pieces and kept; what a node holds of a request
// (ValueStore): its values by name (a sum standing for its partial sums), those coming in pieces, its
// tokens, and how long each is kept. A value is pulled by name, which is Pulling's (pulling.h); the computing puts in
// what it computed and takes out what it used (node_compute.cpp); a whole state the tokens and values it carries
// (node_states.cpp).
//
// A node keeps what it made: each all-reduce's sum and what its stage hands on, until every shard's front is
// steps_kept steps past it (the window, ValueStore::trim). An all-reduce's partial sums are needed only for their sum, so once a node has the sum it keeps that and not the
// partial sums, and gives it to whoever pulls one of them (of partial sums in slices: each slice of the sum, for
// that slice of each). What a node takes (the stage before's output, the other shards' partial sums or their
// slices of its rank, the slices of the sum) it keeps until it has used it.
#include "protocol/node/node.h"

#include <algorithm>

using namespace base;

namespace protocol {

void Node::value_in(NodeRequest &c, Msg &&m, const ReturnPath &from)
{
	const ValueHeader h = value_header(m.h);
	const ValueName &n = h.name;
	if (n.kind == V_TOKEN) {
		set_token(c, n.step, token_in(m.data), h.made_in_attempt ? m.h.attempt : 0, false, from.src);
		advance(c);
		return;
	}
	// A value sent by a node still in an earlier attempt is not taken: that node drops its state
	// when it hears of this attempt, so what it sends says nothing of where this attempt's chain is
	// (a token made in an attempt is to prove that each shard did the step before in that attempt).
	if (ValueRoles::of_allreduce(n))
		counts_.allreduce_in_bytes += m.data.size();
	if (m.h.attempt < c.attempt)
		return;
	if (h.last_stage_step != -1)
		c.peers.heard_top(h.last_stage_step);
	if (!membership_.roles().taken_here(n))	// only what this shard takes
		return;
	pulling_.value_came(c, n, m, from);
	if (!computing_.takes(c, n, m)) {
		counts_.pieces_not_taken += m.h.part != 0;
		return;
	}
	if (!pulling_.piece_in(c, n, m, from, requests_))
		return;
	int32_t M, last;
	if (n.kind == V_HIDDEN && hidden_shape(m.data, M, last))	// what a stage hands on says the request's shape
		computing_.shape_in(c, M, last);
	// kept until it is used or the window lets it go (Keep, trim): a sum takes the place of the partial sums it stands
	// for (a slice of it, for that slice of them), which go
	log.transition("Take", c.id, c.attempt, "value=%s from=%d", trace_name(n).c_str(), from.src);
	c.values.came(n, std::move(m), clock_.now(), membership_.roles(), membership_.shard());
	computing_.head_next(c);
	advance(c);
}

// A token is kept for the whole request. `made`: the attempt in which the last stage is known
// to have done the step; of this attempt, it says how far the last stage is (the steps in flight). from: the endpoint
// that gave it (-1: made here)
void Node::set_token(NodeRequest &c, int32_t step, int32_t token, uint64_t made, bool mine, int from)
{
	const uint64_t now = clock_.now();
	const ValueStore::TokenIn in = c.values.set_token(step, token, made, mine, c.attempt, now);
	if (in.fresh && from >= 0)
		log.transition("Take", c.id, c.attempt, "value=%s from=%d", trace_name(ValueName{ V_TOKEN, 0, 0, step }).c_str(), from);
	if (in.wrong)
		log.logf("WRONG: request %u step %d: token %d, had %d", c.id, step, token, in.had);
	if (in.news) {
		c.peers.heard_top(step);
		pushing_.push_token(c, step);
	}
}

// Keep, every tick and at once when a step is done or a state taken: what goes of the values kept (ValueStore::trim:
// by the window, on a shard or not, with a state or without) and of those coming in pieces, of the steps up to the one
// it works from (a checkpoint coming in pieces stays: it is of no step of this node's). The head's values of no state,
// on a node of a stage before the last, whatever its state (ValueStore::trim_heads): the last stage's input to the head
// goes once the last stage has done its step (it has the token then), as do the promises of that step's partial sum of
// the head; this node's partial sum of the head stays as long as what it made (Keep)
void Node::trim(NodeRequest &c)
{
	const ValueRoles r = membership_.roles();
	c.values.trim(c.peers.least_front(), works_from(c), c.shape.M(), r, set);
	if (membership_.shard() < 0 || lay.last_stage(membership_.shard()))
		return;
	c.values.trim_heads(c.peers.top(c.attempt), c.shape.M(), r, set);
}

// the bytes of values this node has, at their most: at a step's end, and when an all-reduce's partial sums are
// all in (for the simulation: the nodes' memory decides steps_kept and chunk_len)
void Node::measure()
{
	uint64_t all = 0;
	int pre = 0;
	for (const auto &[k, cc] : requests_) {
		const uint64_t one = cc.values.bytes();
		pre += (cc.computing.on() && cc.computing.step() < cc.shape.M()) || cc.values.first_step() < cc.shape.M();
		counts_.held_most_request = std::max(counts_.held_most_request, one);
		all += one;
	}
	counts_.held_most = std::max(counts_.held_most, all);
	counts_.held_now = all;
	counts_.prompts_held_most = std::max(counts_.prompts_held_most, pre);
}

}	// namespace protocol
