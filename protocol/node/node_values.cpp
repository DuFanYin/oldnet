// Values (node.h): a value that came, taken or not, put together of its pieces and kept; what a node holds of a request
// (KeptValues, IncomingValues): its values by name (a sum standing for its partial sums), those coming in pieces, its
// tokens, and how long each is kept. A value is pulled by name, which is Pulling's (pulling.h); the computing puts in
// what it computed and takes out what it used (node_compute.cpp); a whole state the tokens and values it carries
// (node_states.cpp).
//
// A node keeps what it made: each all-reduce's sum and what its stage hands on, for steps_kept steps. An
// all-reduce's partial sums are needed only for their sum, so once a node has the sum it keeps that and not the
// partial sums, and gives it to whoever pulls one of them (of partial sums in slices: each slice of the sum, for
// that slice of each). What a node takes (the stage before's output, the other shards' partial sums or their
// slices of its rank, the slices of the sum) it keeps until it has used it.
#include "protocol/node/node.h"

#include <algorithm>

using namespace base;

namespace protocol {

void Node::value_in(NodeRequest &c, Msg &&m, const ReturnPath &from)
{
	const ValueName n = value_name(m.h);
	if (n.kind == V_TOKEN) {
		set_token(c, n.step, token_in(m.data), made_in_attempt(m.h) ? m.h.attempt : 0, false);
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
	if (top_of(m.h) != -1)
		c.peers.heard_top(top_of(m.h));
	if (!membership_.roles().taken_here(n))	// only what this shard takes
		return;
	pulling_.value_came(c, n, m, from);
	if (!takes(c, n, m)) {
		counts_.pieces_not_taken += m.h.part != 0;
		return;
	}
	if (!piece_in(c, n, m, from))
		return;
	int32_t M, last;
	if (n.kind == V_HIDDEN && hidden_shape(m.data, M, last))	// what a stage hands on says the request's shape
		shape_in(c, M, last);
	keep_value(c, n, std::move(m));
	head_next(c);
	advance(c);
}

// A token is kept for the whole request. `made`: the attempt in which the last stage is known
// to have done the step; of this attempt, it says how far the last stage is (the steps in flight).
void Node::set_token(NodeRequest &c, int32_t step, int32_t token, uint64_t made, bool mine)
{
	const uint64_t now = clock_.now();
	const KeptValues::TokenIn in = c.kept.set_token(step, token, made, mine, c.attempt, now);
	if (in.wrong)
		log.logf("WRONG: request %u step %d: token %d, had %d", c.id, step, token, in.had);
	if (in.news) {
		c.peers.heard_top(step);
		pushing_.push_token(c, step);
	}
}

// Value n, whole, kept while the drop rule keeps it (drop_unneeded_values): a sum takes the place of the partial sums
// it stands for (a slice of it, for that slice of them), which go
void Node::keep_value(NodeRequest &c, const ValueName &n, Msg &&m)
{
	const uint64_t now = clock_.now();
	for (const ValueName &p : c.kept.came(n, std::move(m), now, membership_.roles(), membership_.shard()))
		c.incoming.stood_for(p);
}

// A piece of value n, or of a checkpoint or a whole state (m.h.part; a whole one: true at once): put together with
// those that came (IncomingValues::piece); true once it is whole, m then holding the whole. The pieces it now knows
// lost are pulled at once. A checkpoint's or a state's pieces are of one node's copy: of another's they are not taken
// (node_states.cpp); they come at this node's pace, the rest asked a window at a time as they come (On its way,
// BulkPulling::ask_pieces).
bool Node::piece_in(NodeRequest &c, const ValueName &n, Msg &m, const ReturnPath &from)
{
	const uint64_t now = clock_.now();
	if (!m.h.part) {
		c.incoming.drop(n);
		return true;
	}
	const IncomingValues::PieceCame p = c.incoming.piece(n, m, from, now, link);
	switch (p.outcome) {
	case IncomingValues::PieceCame::OTHER_COPY:
	case IncomingValues::PieceCame::WRONG:
		counts_.pieces_wrong++;
		return false;
	case IncomingValues::PieceCame::AGAIN:
		counts_.pieces_again++;
		if (p.newly_lost)
			pulling_.pull_pieces(c);
		return false;
	case IncomingValues::PieceCame::NEW:
		counts_.pieces_taken++;
		if (ValueRoles::bulk(n))
			bulk_pulling_.piece_came(m.h.src, p.trip, requests_);
		else if (p.newly_lost)
			pulling_.pull_pieces(c);
		return false;
	case IncomingValues::PieceCame::WHOLE:
		break;
	}
	counts_.pieces_taken++;
	counts_.pieces_whole++;
	if (ValueRoles::bulk(n))	// its window is free for the others
		bulk_pulling_.ask_pieces(requests_);
	return true;
}

// Does this node take the value (or a piece of it) now: it holds the state, does not have it, and it is of a
// step to come, not one done (nor, within the step being computed, of an all-reduce that has its sum, or whose partial
// sums the compute side is adding: given away, they are not kept, and a piece of one that came late, the copy
// of its last piece say, would begin it anew, every other piece taken for lost and pulled again).
bool Node::takes(const NodeRequest &c, const ValueName &n, const Msg &m) const
{
	if (membership_.roles().head_input(n))
		return !c.kept.has(n) && takes_head_input(c, n.step);
	if (!c.state.held() || c.kept.has(n))
		return false;
	const int k = KeptValues::keep_of(n.step, value_step(m.h).T, c.shape.M(), set);
	if (n.step <= c.state.done() || n.step > c.state.done() + k + 1)	// of a step done, nothing is taken
		return false;
	if (n.kind == V_HIDDEN)
		return !(c.computing.on() && n.step == c.computing.step());	// the step has its input (a second copy of it)
	const int32_t next = c.computing.on() ? c.computing.step() : c.state.done() + 1;
	const int allreduces_done = c.computing.on() ? c.computing.allreduces_done() : 0;
	if (n.step == next && n.allreduce < allreduces_done)	// that all-reduce has its sum here
		return false;
	if (n.kind != V_PARTIAL && (n.kind != V_SUM || !n.slice))	// a sum whole comes only when pulled
		return true;
	if (n.kind == V_PARTIAL && c.kept.has(membership_.roles().sum_of(n)))
		return false;
	if (n.kind == V_PARTIAL && c.computing.on() && n.step == c.computing.step() && (int)n.allreduce == c.computing.adding())
		return false;
	if ((n.step == next && n.allreduce == allreduces_done) || c.incoming.has(n))	// the next all-reduce's
		return true;
	return early_room(c, m, next, allreduces_done);
}

// A partial sum (a slice of one, of the sum) that came before its all-reduce, m, is kept only while there is room: the
// next all-reduce's always (takes; next: the step computed or to be, allreduces_done: its all-reduces that have their
// sum); of the all-reduces beyond, Settings::early_partials_kb in all, those coming in pieces at their whole size, a
// value let in for its first piece. What is not kept is pulled by name when its all-reduce comes.
bool Node::early_room(const NodeRequest &c, const Msg &m, int32_t next, int allreduces_done) const
{
	auto ahead = [&](const ValueName &o, bool mine) {	// a slice of a sum this node used is its own
		return ((o.kind == V_PARTIAL && o.at != membership_.shard()) || (o.kind == V_SUM && o.slice && !mine)) &&
		       (o.step != next || o.allreduce != allreduces_done);
	};
	size_t bytes = m.h.part ? (size_t)(m.h.part >> 16) * (size_t)link.datagram_max : m.data.size();
	c.kept.each([&](const ValueName &o, const Value &v) {
		if (ahead(o, v.mine))
			bytes += v.data.size();
	});
	for (const auto &[o, k2] : c.incoming.all())
		if (ahead(o, false))
			bytes += (size_t)k2.count * (size_t)link.datagram_max;
	return bytes <= (size_t)set.early_partials_kb * 1024;
}

// The drop rule (drop_rule.h), applied (the model's DropUnneededValues): of the values this node holds, those it must
// keep (must_keep: needed, or a partial sum of the step it is in the middle of) or the cache keeps (cache_keeps: what
// it made, steps_kept steps after the last stage's front) stay, the rest go. What comes in pieces of the steps done
// goes (a checkpoint coming stays: it is of no step of this node's), and on a node of a stage before the last the
// head's input coming and the promises of the head's partial sums of the steps the last stage has done (it has their
// tokens).
void Node::drop_unneeded_values(NodeRequest &c)
{
	const ValueRoles r = membership_.roles();
	const Evidence ev = build_evidence(c);
	const Need need(ev);
	const int32_t M = c.shape.M();
	c.kept.drop_matching([&](const ValueName &n, const Value &v) {
		const int h = n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S ? lay.stage(n.at) : -1;
		const bool sum_here = h >= 0 && n.allreduce != HEAD_ALLREDUCE &&
				      (c.kept.has(ValueName{ V_SUM, n.allreduce, h, n.step }) ||
				       (n.slice && c.kept.has(ValueName{ V_SUM, n.allreduce, h, n.step, n.slice })));
		return !must_keep(ev, need, n, sum_here) && !cache_keeps(ev, n, v.mine, v.T, M, set);
	});
	if (c.state.held())
		c.incoming.trim(c.state.done(), r);
	if (membership_.shard() >= 0 && !lay.last_stage(membership_.shard())) {
		c.incoming.trim_heads(top(c), r);
		c.promises.trim_heads(top(c), r);
	}
}

// The state goes: what this node had of it (all: everything, but the checkpoints coming, which are of no attempt;
// else what is of no state stays, ValueRoles::of_state)
void Node::values_dropped(NodeRequest &c, bool all)
{
	const ValueRoles r = membership_.roles();
	c.kept.state_dropped(all, r);
	c.incoming.state_dropped(all, r);
}

// the bytes of values this node has, at their most: at a step's end, and when an all-reduce's partial sums are
// all in (for the simulation: the nodes' memory decides steps_kept and chunk_len)
void Node::measure()
{
	uint64_t all = 0;
	int pre = 0;
	for (const auto &[k, cc] : requests_) {
		const uint64_t one = cc.kept.bytes();
		pre += (cc.computing.on() && cc.computing.step() < cc.shape.M()) || cc.kept.first_step() < cc.shape.M();
		counts_.held_most_request = std::max(counts_.held_most_request, one);
		all += one;
	}
	counts_.held_most = std::max(counts_.held_most, all);
	counts_.held_now = all;
	counts_.prompts_held_most = std::max(counts_.prompts_held_most, pre);
}

}	// namespace protocol
