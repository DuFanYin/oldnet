// Values (node.h): a value that came, taken or not, put together of its pieces and kept; what a node holds of a request
// (ValueStore): its values by name (a sum standing for its partial sums), its tokens, and how long each is kept; and
// as they go, what is coming of them in pieces (Receiving), the promises of them (Promises) and where they went (Sent). A value is pulled by name, which is Pulling's (pulling.h); the computing puts in
// what it computed and takes out what it used (node_compute.cpp); a KV cache the tokens and values it carries
// (node_kv_cache.cpp). A node keeps what it made until every shard's progress is retention_steps steps past it
// (ValueStore::drop_outside_retention), of an all-reduce the sum and not its partial sums; what it takes, until used.
#include "protocol/node/node.h"

#include <algorithm>


namespace protocol {

void Node::value_in(RequestDelivery &d, Msg &&m, const ReturnPath &from)
{
	NodeRequest &c = d.request;
	const ValueHeader h = value_header(m.h);
	const ValueName &n = h.name;
	if (n.kind == v_token) {
		set_token(d, n.step, token_in(m.data), h.made_in_attempt ? m.h.attempt : 0, false, from.src);
		schedule(d);
		return;
	}
	// A value sent by a node still in an earlier attempt is not taken: that node drops its KV cache
	// when it hears of this attempt, so what it sends says nothing of where this attempt's chain is
	// (a token made in an attempt is to prove that each shard did the step before in that attempt).
	if (ValueRoles::of_allreduce(n))
		counts_.allreduce_in_bytes += m.data.size();
	if (m.h.attempt < c.attempt())
		return;
	if (h.last_stage_step != -1)
		c.heard.peers.raise_last_stage_watermark(h.last_stage_step);
	if (!assignment_.roles().taken_here(n))	// only what this shard takes
		return;
	Pulling(pulling, d).value_came(n, m, from);
	if (const Computing::Takes t = computing.takes(c, n, m);
	    t == Computing::Takes::no || (t == Computing::Takes::ahead && !d.receiving.incoming(n) && !policies_.early_room(d, m))) {
		counts_.pieces_not_taken += m.h.part != 0;
		return;
	}
	const Pulling::PieceIn in = Pulling(pulling, d).piece_in(n, m, from);
	bulk_pacing.piece(in.bulk, requests_);
	if (!in.whole)
		return;
	int32_t M, last;
	if (n.kind == v_hidden && hidden_shape(m.data, M, last))	// what a stage hands on says the request's shape
		actions_.shape_in(c, M, last);
	actions_.take(c, n, std::move(m), from.src);
	for (const ValueName &p : assignment_.roles().stands_for(n))	// what came of the partial sums it stands for goes too
		if (p.at != assignment_.shard())
			d.receiving.drop_incoming(p);
	computing.head_next(d.request);	// the request goes on: the head's rows given, if some are due, then the next step
	schedule(d);
}

// A token that came, taken (RequestActions::take_token: from, the endpoint that gave it); new here, what follows
// (token_made)
void Node::set_token(RequestDelivery &d, int32_t step, int32_t token, uint64_t made, bool mine, int from)
{
	if (actions_.take_token(d.request, step, token, made, mine, from).news)
		token_made(d, step);
}

// A token new here: pushed (the nodes it went to), then the nodes promised it told
void Node::token_made(RequestDelivery &d, int32_t step)
{
	PullServing(pull_serving, d).fulfil_token_promises(step, pushing_.push_token(d, step));
}

// Retain, every tick and at once when a step is done or a KV cache taken (DropValues: RequestActions::drop_values), and
// what goes with what went: of what comes in pieces, of the steps up to the one it works from (a checkpoint coming in
// pieces stays: it is of no step of this node's); on a node of a stage before the last, the head's inputs and the
// promises of its partial sums of the head, once the last stage is past their step; where a value went, once it is
// kept no more (Sent::forget_gone)
void Node::drop_values(RequestDelivery &d)
{
	NodeRequest &c = d.request;
	const ValueRoles r = assignment_.roles();
	const std::optional<int32_t> last_stage_progress = actions_.drop_values(c);
	d.receiving.drop_behind(works_from(c), r);
	if (last_stage_progress) {
		d.receiving.drop_head_inputs(*last_stage_progress, r);
		d.promised.drop_head(*last_stage_progress, r);
	}
	d.sent.forget_gone(c.values());
}

// the bytes of values this node has, at their most: at a step's end, and when an all-reduce's partial sums are
// all in (for the simulation: the nodes' memory decides retention_steps and chunk_len)
void Node::measure()
{
	uint64_t all = 0;
	int pre = 0;
	for (const auto &[k, d] : requests_) {
		const NodeRequest &cc = d.request;
		const uint64_t one = cc.values().bytes();
		pre += (cc.computing().on() && cc.computing().step() < cc.shape().M()) || cc.values().first_step() < cc.shape().M();
		counts_.held_most_request = std::max(counts_.held_most_request, one);
		all += one;
	}
	counts_.held_most = std::max(counts_.held_most, all);
	counts_.held_now = all;
	counts_.prompts_held_most = std::max(counts_.prompts_held_most, pre);
}

}	// namespace protocol
