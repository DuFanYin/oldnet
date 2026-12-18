// Computing, the node's side (node.h): what the compute side gives back of a request's steps, taken by Computing
// (computing.h), and what follows of it in order: what was made pushed (Pushing), what the request waits for looked at
// (Pulling), the next step begun.
#include "protocol/node/node.h"

#include <algorithm>
#include <cstdio>

using namespace base;

namespace protocol {

// The request came: taken (Computing::request_in), the tokens it carries kept, and the request goes on
void Node::request_in(NodeRequest &c, const Msg &m)
{
	const std::optional<std::vector<int32_t>> tokens = computing_.request_in(c, m);
	if (!tokens)
		return;
	log.transition("PullRequest", c.id, c.attempt);
	for (size_t i = 0; i < tokens->size(); i++)
		set_token(c, c.shape.M() - 1 + (int32_t)i, (*tokens)[i], 0, false, m.h.src);
	advance(c);
}

// The next step begun, if it can (Computing::advance): computing one, its all-reduce gathered; its input not here, what
// it waits for looked at. Stage 0 begins step 0 of a request only while it is admitted to its prompt (prompts_at_once:
// PromptAdmission, which reads every request)
void Node::advance(NodeRequest &c)
{
	const bool admitted = c.state.done() != -1 || set.prompts_at_once <= 0 || admission_.admitted(c);
	switch (computing_.advance(c, admitted)) {
	case Computing::Next::GATHER:
		gather(c);
		break;
	case Computing::Next::WAIT:
		wait_for(c);
		break;
	case Computing::Next::NONE:
		break;
	}
}

// The all-reduce being computed (Computing::reduce_begin, reduce_segment): its segments in turn from the first not
// made, what is put together here pushed as it is made; meanwhile what is missing waited for (wait_for)
void Node::gather(NodeRequest &c)
{
	if (!c.computing.on() || c.computing.allreduce() < 0)
		return;
	for (size_t at = computing_.reduce_begin(c); at != Computing::NO_SEGMENT; at++) {
		const std::optional<ValueName> made = computing_.reduce_segment(c, at);
		if (!made)
			break;
		pushing_.made_value(c, *made, c.values.at(*made));
	}
	wait_for(c);
}

// The request the compute side gives back something of, when its state is still the one it was of: of this load,
// and this state of the request (nullptr: a shard left since, a state replaced)
NodeRequest *Node::of_state(uint32_t load_epoch, uint32_t req_id, uint32_t state_version)
{
	auto it = requests_.find(req_id);
	if (load_epoch != membership_.load_epoch() || it == requests_.end() || state_version != it->second.state.version())
		return nullptr;
	return &it->second;
}

// The request whose step the compute side gives back, when that step is the one this node computes now (nullptr:
// one given up besides)
NodeRequest *Node::computing_step(uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step)
{
	NodeRequest *c = of_state(load_epoch, req_id, state_version);
	return c && c->computing.computing(step) ? c : nullptr;
}

void Node::partial_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
		       uint32_t allreduce, std::vector<char> &&partial, size_t own)
{
	clock_.event_at(t);
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp)
		return;
	NodeRequest &c = *cp;
	switch (computing_.partial_out(c, allreduce, std::move(partial), own)) {
	case Computing::Made::WHOLE: {
		const ValueName n{ V_PARTIAL, (uint8_t)allreduce, membership_.shard(), step };
		pushing_.made_value(c, n, c.values.at(n));
		break;
	}
	case Computing::Made::SLICES:
		pushing_.slices_made(c, allreduce, step);
		break;
	case Computing::Made::NONE:
		break;
	}
	gather(c);
}

void Node::sum_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
		   uint32_t allreduce, std::vector<char> &&s)
{
	clock_.event_at(t);
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp || s.empty())
		return;
	NodeRequest &c = *cp;
	const Computing::Summed r = computing_.sum_out(c, allreduce, std::move(s));
	if (r.push)
		pushing_.push(c, *r.push, c.values.at(*r.push));
	if (r.gathered)
		gather(c);
}

void Node::hidden_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
		      std::vector<char> &&hidden)
{
	clock_.event_at(t);
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp)
		return;
	if (const std::optional<ValueName> n = computing_.hidden_out(*cp, step, std::move(hidden)))
		pushing_.made_value(*cp, *n, cp->values.at(*n));
}

void Node::head_made(uint64_t t, uint32_t load_epoch, uint32_t req_id, int32_t step, std::vector<char> &&best)
{
	clock_.event_at(t);
	auto it = requests_.find(req_id);
	if (load_epoch != membership_.load_epoch() || it == requests_.end() || it->second.head.step() != step)
		return;
	NodeRequest &c = it->second;
	if (const std::optional<ValueName> n = computing_.head_made(c, step, std::move(best)))
		pushing_.made_value(c, *n, c.values.at(*n));
	computing_.head_input_used(c, step);
	wait_for(c);
}

// A step done (Computing::done): what it waited for ends; what the stage hands on pushed, or at the last stage the
// step's token kept (a prompt's chunk before its last gives none; a step run without the head, its token known, the one
// it has); the values measured and trimmed; then its checkpoint or a state asked for (a snapshot), or the next step
void Node::done(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, StepResult &&d)
{
	clock_.event_at(t);
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp)
		return;
	NodeRequest &c = *cp;
	computing_.done(c, step);
	wait_ends(c);
	if (lay.stage(membership_.shard()) < lay.G - 1) {
		const ValueName n = computing_.handed_on(c, step, d.hidden);
		pushing_.made_value(c, n, c.values.at(n));
	} else
		set_token(c, step, d.has_token ? d.token : c.values.token_of(step), c.attempt, true, -1);
	measure();
	trim(c);
	if (!state_chain_.snapshot_after(c, step, !c.transfer.asked_by().empty()))	// a checkpoint, a state asked for while
		advance(c);							// the step ran: after the snapshot
}

// the compute side could not keep the state (a blob that is not one of its shard, a step that
// failed): as if it had none
void Node::lost(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version)
{
	clock_.event_at(t);
	NodeRequest *c = of_state(load_epoch, req_id, state_version);
	if (!c)
		return;
	log.logf("request %u: the compute side lost its state at step %d", req_id, c->state.done());
	log.transition("LoseKvCache", req_id, c->attempt, "step=%d", c->state.done());
	drop_state(*c);
}

// prompts_at_once: a request given back to make room for an earlier one waiting (PromptAdmission::to_give_back). It
// starts again from the empty state, so nothing but the work done goes.
void Node::give_back()
{
	const std::optional<PromptAdmission::GiveBack> g = admission_.to_give_back();
	if (!g)
		return;
	log.logf("gives back request %u for %u (M46)", g->back, g->first);
	NodeRequest &back = requests_.at(g->back);
	log.transition("GiveBackRequest", back.id, back.attempt, "for=%u", g->first);
	drop_state(back);
	back.state.hold_empty();	// the empty state: a prompt is never started from a checkpoint
}

// This node begins to catch up (it took a state): its neighbours are told its record at once, so that another node
// of its shard pushes in its place. Only after a fault: a node that keeps its state never begins to.
void Node::lag_begins(NodeRequest &c)
{
	if (!c.state.catch_up_begins())
		return;
	counts_.catch_ups++;
	record_exchange_.tell(REC_PERIODIC, own_record_.neighbours());
}

// What it waits for (wanted), looked at whenever that may have changed: the wait counts from when it began
// (ValueWait::wait_for; the nodes asked are as not asked: AskedPeers::wait_changed), and what the evidence in hand shows
// lost of a wait that begins is pulled now (Pulling::pull_lost: a node catching up waits for values their pushers passed
// long ago). Values known to be made of which nothing came are asked about as soon as nothing more comes on the link
// (ask): waiting for their pushes is waiting for nothing.
void Node::wait_for(NodeRequest &c)
{
	const uint64_t now = clock_.now();
	if (c.wait.wait_for(wanted(c, checkpoints_.of(c.id), membership_.facts()), now, set, c.values)) {
		c.asked.wait_changed();
		pulling_.pull_lost(c);
	}
	if (!c.wait.values().empty() && !c.asked.asked_made() && pull_timing_.all_made(c))
		pulling_.ask(c);
}

}	// namespace protocol
