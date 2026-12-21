// Computing, the node's side (node.h): what the compute side gives back of a request's steps, taken by Computing
// (computing.h), and what follows of it in order: what was made pushed (Pushing), what the request waits for looked at
// (Pulling), the next step begun.
#include "protocol/node/node.h"

#include <algorithm>


namespace protocol {

// The request came: taken (RequestActions::pull_request), the tokens it carries kept, and the request goes on
// The request itself, whole or in pieces (pieces.h): taken once whole (request_in); a piece of it while this node has it
// goes. A piece lost is not asked for: this node pulls the request again while it lacks it (Pulling::pull_request_of).
void Node::request_msg_in(RequestDelivery &d, Msg &&m)
{
	if (m.h.part == 0) {
		request_in(d, m);
		return;
	}
	if (d.request.shape().has_request() ||
	    d.request_pieces.add(clock_.now(), m.h.src, m, (size_t)link.piece_max()) != IncomingValue::PieceOutcome::whole)
		return;
	Msg whole;
	whole.h = m.h;
	whole.h.part = 0;
	whole.data = d.request_pieces.whole();
	d.request_pieces = IncomingValue{};
	request_in(d, whole);
}

void Node::request_in(RequestDelivery &d, const Msg &m)
{
	NodeRequest &c = d.request;
	const std::optional<std::vector<int32_t>> tokens = actions_.pull_request(c, m);
	if (!tokens)
		return;
	for (size_t i = 0; i < tokens->size(); i++)
		set_token(d, c.shape().M() - 1 + (int32_t)i, (*tokens)[i], 0, false, m.h.src);
	schedule(d);
}

// The next step begun, if it can (Computing::begin_step): computing one, its all-reduce gathered; its input not here, what
// it waits for looked at. Stage 0 begins step 0 of a request only while it is admitted to its prompt (the scheduler's
// policy Policies::prompt_room, which reads every request: prompts_at_once)
void Node::schedule(RequestDelivery &d)
{
	NodeRequest &c = d.request;
	switch (computing.begin_step(c, policies_.prompt_room(c), policies_.held_back_by(c, works_from(c) + 1), rows_pulling_)) {
	case Computing::Next::begun:	// caught up, if it was catching up and its input was not pulled whole
		d.catching.step_begins(c.computing().step());
		break;
	case Computing::Next::gather:
		if (gather(d))
			look_at_wait(d);
		break;
	case Computing::Next::wait:
		look_at_wait(d);
		break;
	case Computing::Next::none:
		break;
	}
}

// A value this node made: pushed (an optimization), then the nodes promised it told (the answer to their pulls)
void Node::value_made(RequestDelivery &d, const ValueName &n)
{
	NodeRequest &c = d.request;
	pushing_.push(d, n, c.values().at(n));
	PullServing(pull_serving, d).fulfil_promises(n);
}

// The slices of this node's partial sum of all-reduce `allreduce` of step `step`, made (Computing::Made::slices): pushed,
// then the nodes promised each slice told
void Node::slices_made(RequestDelivery &d, uint32_t allreduce, int32_t step)
{
	pushing_.push_slices(d, allreduce, step);
	PullServing serving(pull_serving, d);
	const ValueRoles r = assignment_.roles();
	for (const ValueName &n : r.slices_of(r.partial_here(allreduce, step)))
		serving.fulfil_promises(n);
}

// The all-reduce being computed (Computing::reduce_begin, reduce_segment): its segments in turn from the first not
// made, what is put together here pushed as it is made. True: there is one (the caller then looks at what is missing of
// it, look_at_wait)
bool Node::gather(RequestDelivery &d)
{
	NodeRequest &c = d.request;
	if (!c.computing().on() || c.computing().allreduce() < 0)
		return false;
	const Computing::Begin b = computing.reduce_begin(c);
	if (b.summed)
		sum_made(d, *b.summed);
	for (size_t at = b.at; at != Computing::no_segment; at++) {
		const Computing::Segment s = computing.reduce_segment(c, at);
		if (s.summed)
			sum_made(d, *s.summed);
		if (!s.made)
			break;
		value_made(d, *s.made);
	}
	return true;
}

// An all-reduce of the step being computed has its sum (MakeSum: Computing::SumMade): what was coming of it goes; the
// sum (each slice of it, but this node's rank's) stands for this node's partial sum (that slice of it) where that was
// pushed (Sent::carry_pushes: pushing to the late), before the sum is pushed itself
void Node::sum_made(RequestDelivery &d, const Computing::SumMade &s)
{
	NodeRequest &c = d.request;
	const ValueRoles r = assignment_.roles();
	const ValueName mine = r.partial_here(s.allreduce, s.step);
	if (!s.slices)
		d.sent.carry_pushes(c.values(), s.sum, mine);
	else
		for (const ValueName &n : r.pushed_slices(mine))
			d.sent.carry_pushes(c.values(), ValueRoles::slice(s.sum, ValueRoles::slice_rank(n)), n);
	d.receiving.allreduce_done(s.step, s.allreduce);
}

// The request the compute side gives back something of, when its KV cache is still the one it was of: of this load,
// and this KV cache of the request (nullptr: a shard left since, a KV cache replaced)
RequestDelivery *Node::request_of_kv_cache(uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version)
{
	auto it = requests_.find(request_id);
	if (load_epoch != assignment_.load_epoch() || it == requests_.end() || kv_cache_version != it->second.request.kv_cache().version())
		return nullptr;
	return &it->second;
}

// The request whose step the compute side gives back, when that step is the one this node computes now (nullptr:
// one given up besides)
RequestDelivery *Node::computing_step(uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step)
{
	RequestDelivery *d = request_of_kv_cache(load_epoch, request_id, kv_cache_version);
	return d && d->request.computing().computing(step) ? d : nullptr;
}

void Node::partial_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step,
		       uint32_t allreduce, std::vector<char> &&partial, size_t own)
{
	const Event e(*this, t);
	RequestDelivery *cp = computing_step(load_epoch, request_id, kv_cache_version, step);
	if (!cp)
		return;
	RequestDelivery &d = *cp;
	NodeRequest &c = d.request;
	switch (computing.make_part(c, allreduce, std::move(partial), own)) {
	case Computing::Made::whole:
		value_made(d, assignment_.roles().partial_here(allreduce, step));
		break;
	case Computing::Made::slices:
		slices_made(d, allreduce, step);
		break;
	case Computing::Made::none:
		break;
	}
	if (gather(d))
		look_at_wait(d);
}

void Node::sum_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step,
		   uint32_t allreduce, std::vector<char> &&s)
{
	const Event e(*this, t);
	RequestDelivery *cp = computing_step(load_epoch, request_id, kv_cache_version, step);
	if (!cp || s.empty())
		return;
	RequestDelivery &d = *cp;
	NodeRequest &c = d.request;
	const Computing::Summed r = computing.sum_out(c, allreduce, std::move(s));
	if (r.summed)
		sum_made(d, *r.summed);
	if (r.slice)	// made here: what was coming of it goes
		d.receiving.drop_incoming(*r.slice);
	if (r.push)
		value_made(d, *r.push);
	if (r.gathered && gather(d))
		look_at_wait(d);
}

void Node::hidden_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step,
		      std::vector<char> &&hidden)
{
	const Event e(*this, t);
	RequestDelivery *cp = computing_step(load_epoch, request_id, kv_cache_version, step);
	if (!cp)
		return;
	if (const std::optional<ValueName> n = computing.hidden_out(cp->request, step, std::move(hidden)))
		value_made(*cp, *n);
}

void Node::head_made(uint64_t t, uint32_t load_epoch, uint32_t request_id, int32_t step, std::vector<char> &&argmax)
{
	const Event e(*this, t);
	auto it = requests_.find(request_id);
	if (load_epoch != assignment_.load_epoch() || it == requests_.end() || it->second.request.head().step() != step)
		return;
	RequestDelivery &d = it->second;
	NodeRequest &c = d.request;
	if (const std::optional<ValueName> n = computing.make_head_part(c, step, std::move(argmax)))
		value_made(d, *n);
	computing.head_input_used(c, step);
	look_at_wait(d);
}

// A step done (Finish: Computing::finish): what delivery learned of what it waited for goes; at the last stage the
// step's token, new, pushed (the nodes promised it told; before the last stage, what it hands on was pushed as it was
// made: hidden_out); the values measured and trimmed; then its checkpoint or a KV cache asked for (a snapshot), or the
// next step
void Node::done(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, StepResult &&result)
{
	const Event e(*this, t);
	RequestDelivery *cp = computing_step(load_epoch, request_id, kv_cache_version, step);
	if (!cp)
		return;
	RequestDelivery &d = *cp;
	NodeRequest &c = d.request;
	const Computing::Finished f = computing.finish(c, step, std::move(result));
	wait_changed(d);
	if (f.token.news)
		token_made(d, step);
	measure();
	drop_values(d);
	// a checkpoint, a KV cache asked for while the step ran: after the snapshot
	if (!kv_cache_chain.snapshot_after(c, step, policies_.checkpoint_due(step, c.shape().M(), c.shape().last()), !d.transfer.asked_by().empty()))
		schedule(d);
}

// the compute side could not keep the KV cache (a blob that is not one of its shard, a step that
// failed): as if it had none
void Node::kv_cache_lost(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version)
{
	const Event e(*this, t);
	RequestDelivery *d = request_of_kv_cache(load_epoch, request_id, kv_cache_version);
	if (!d)
		return;
	actions_.lose_kv_cache(d->request);
	kv_cache_dropped(*d);
}

// prompts_at_once: a request given back to make room for an earlier one waiting (Policies::to_give_back). It
// starts again from the empty KV cache, so nothing but the work done goes.
void Node::give_back()
{
	const std::optional<Policies::GiveBack> g = policies_.to_give_back();
	if (!g)
		return;
	RequestDelivery &back = requests_.at(g->back);
	actions_.give_back(back.request, g->first);
	kv_cache_dropped(back);
}

// This node begins to catch up (it took a KV cache): its neighbours are told its record at once, what it says for
// pushing measured now, so that the groups put another node of its shard in its place. Only after a fault: a node
// that keeps its KV cache never begins to.
void Node::lag_begins(RequestDelivery &d)
{
	if (!d.catching.begins())
		return;
	counts_.catch_ups++;
	pushing_.tells(d);
	record_exchange.tell(rec_periodic, own_record_.neighbours());
}

// What it waits for (wanted), looked at whenever that may have changed: the wait counts from when it began
// (RequestActions::wait_for; the nodes asked are as not asked: AskedPeers::wait_changed), and what the evidence in hand shows
// missing of a wait that begins is pulled now (Pulling::pull_missing: a node catching up waits for values their pushing nodes passed
// long ago). Values known to be made of which nothing came are asked about as soon as nothing more comes on the link
// (ask): waiting for their pushes is waiting for nothing.
void Node::look_at_wait(RequestDelivery &d)
{
	NodeRequest &c = d.request;
	Pulling p(pulling, d);
	if (actions_.wait_for(c, computing.wanted(c, checkpoints_.of(c.id()), policies_.held_back_by(c, works_from(c) + 1)))) {
		wait_changed(d);
		p.pull_missing();
	}
	p.ask_if_all_made();
}

}	// namespace protocol
