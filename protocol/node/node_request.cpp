// What follows from several of a request's things together, on this node (node_request.h).
#include "protocol/node/node_request.h"

#include <algorithm>

using namespace base;

namespace protocol {

int32_t NodeRequest::tokens_held() const
{
	if (shape.M() < 1)
		return 0;
	int32_t k = 0;
	const std::map<int32_t, KeptToken> &ys = kept.tokens();
	for (auto it = ys.lower_bound(shape.M() - 1); it != ys.end() && it->first == shape.M() - 1 + k; ++it)
		k++;
	return k;
}

std::vector<int32_t> NodeRequest::tokens_in_order() const
{
	std::vector<int32_t> out;
	for (int32_t k = 0, n = tokens_held(); k < n; k++)
		out.push_back(kept.token_of(shape.M() - 1 + k));
	return out;
}

// ---- Where its state comes from

// Where this node takes the request's state from now: the farthest of its own checkpoints of its shard, the empty state
// (empty_checkpoint: in an attempt from -1), the checkpoint of the attempt's start or of the common checkpoint, and
// those its client told it holders of (any_holder), from the attempt's start up to the farther of the last stage's
// step and the common checkpoint it heard, and none of a step before the one before the kept line; its own at an equal
// step; one found at a dead end left out. A node with a usable state takes only its own farther on, between two steps
// (Node::advance: at the end of the step it computes, before the next): read from its storage, it saves the steps
// between and loses nothing (it took the state it has before it heard the bound rise, say); one whose state cannot go on
// (stuck_recovers: in the middle of a step too) any farther on than it. A state past that bound is ahead of the rest of
// the request: the stage after waits for outputs of the steps it skips, which nobody makes again. One before the line
// is behind it: the values of the steps after it are gone (kept_line); taken, the shard would get it and then wait at
// its next step for nothing. At the attempt's start the last stage is at the start, and the line not past it.
StateRecovery::Source NodeRequest::best_source(const StoredCheckpoints::Held *held, const NodeFacts &node) const
{
	using Source = StateRecovery::Source;
	Source b;
	const bool stuck = state.held() && wait.stuck();
	if (!node.ready || (computing.on() && !(stuck && node.set.stuck_recovers)))
		return b;
	const int32_t s = attempt_start(attempt), hi = std::max({ s, top(), common.common() });
	const int32_t lo = std::max(state.held() ? std::max(s, state.done() + 1) : s, kept_line(node.set) - 1);
	if (held)
		for (const auto &[k, c] : *held)
			if (k.first == node.shard && k.second >= lo && k.second <= hi && k.second > b.step)
				b = Source{ k.second, true };
	if (node.set.empty_checkpoint && lo <= -1 && b.step == NO_STATE)
		b = Source{ -1, true };
	if (state.held() && !(stuck && node.set.stuck_recovers))	// its own alone
		return b;
	auto pulled = [&](int32_t t) {
		if (t >= 0 && t >= lo && t <= hi && t > b.step && !recovery.dead_checkpoint(t, node))
			b = Source{ t, false };
	};
	pulled(std::max(s, common.common()));
	if (node.set.any_holder)
		for (const auto &[t, x] : recovery.told())
			pulled(t);
	return b;
}

bool NodeRequest::fetching(const StoredCheckpoints::Held *held, const NodeFacts &node) const
{
	if (!node.ready || (state.held() && !wait.stuck()))
		return false;
	const StateRecovery::Source b = best_source(held, node);
	return b.step != NO_STATE && !b.own;
}

// Pieces whose giver is gone, or said it has them not, or sent none and answered no pull for gone_ms, go
// (BulkPulling::review_pieces), and the node asks again.
bool NodeRequest::state_coming(const NodeFacts &node) const
{
	const uint64_t now = node.now();
	if (recovery.coming_from() >= 0 && now < recovery.coming_until() && node.contacts.there(recovery.coming_from(), now) &&
	    takes_state(recovery.coming_step(), node))
		return true;
	for (const auto &[n, k] : incoming.all())
		if (n.kind == V_STATE && takes_state(n.step, node))
			for (const auto &[x, i] : k.from)
				if (node.contacts.there(x, now))
					return true;
	return false;
}

// As its state: a whole state of its shard it takes, or the checkpoint it pulls to take (fetching, best_source); as a
// copy it keeps: one its storage keeps (StoredCheckpoints::keeps), not older than the drop line
int NodeRequest::bulk_class(const ValueName &n, const StoredCheckpoints &stored, const NodeFacts &node) const
{
	if (n.kind == V_STATE)
		return n.at == node.shard && takes_state(n.step, node) ? 0 : -1;
	if (n.kind != V_CHECKPOINT)
		return -1;
	if (n.at == node.shard && node.ready && !(state.held() && !wait.stuck())) {	// it may pull one to take
		const StateRecovery::Source b = best_source(stored.of(id), node);
		if (b.step != NO_STATE && !b.own && n.step == b.step)
			return 0;
	}
	return stored.keeps(id, n.at, n.step, common.drop_line(node.set.keep_level_below)) ? 1 : -1;
}

bool NodeRequest::lags(const NodeFacts &node) const
{
	if (!state.held() || wait.values().empty() || !node.clock.reached(wait.began() + ms_ns(node.set.poll_ms)))
		return false;
	const uint64_t now = node.now();
	for (const auto &[x, p] : peers.all())
		if (x != node.id && node.directory[x].shard == node.shard && node.directory[x].ready && node.contacts.there(x, now) &&
		    p.attempt == attempt && p.usable && p.done > state.done())
			return true;
	return false;
}

// ---- What it waits for

std::vector<ValueName> NodeRequest::wanted(const StoredCheckpoints::Held *held, const NodeFacts &node) const
{
	std::vector<ValueName> out;
	if (node.ready && !(state.held() && !wait.stuck())) {	// the checkpoint it pulls to take (fetching), if one
		const StateRecovery::Source b = best_source(held, node);
		if (b.step != NO_STATE && !b.own)
			out.push_back(ValueName{ V_CHECKPOINT, 0, node.shard, b.step });
	}
	if (!node.ready)
		return out;
	head_input_missing(node, out);	// before the last stage, the head's input: of no state
	if (!state.held())
		return out;
	if (computing.on())
		computing.missing(kept, out);
	else
		next_input_missing(node, out);
	return out;
}

// The head's input of step i is taken while its rows of it are to be computed: the node is ready (its shard's rows
// are there), has not made its partial sum of the head of that step (kept) nor is making it, and the last stage
// has not done the step (top: it has the step's token then, and nobody waits for it)
bool NodeRequest::takes_head_input(int32_t i, const NodeFacts &node) const
{
	return node.ready && head.step() != i && !kept.has(ValueName{ V_PARTIAL, HEAD_ALLREDUCE, node.shard, i }) && top() < i;
}

// What the head's rows wait for, on a node of a stage before the last: the head's input of a step whose partial sum of
// the head this node promised (a node of its stage's partner pulled it from this one), not made nor being made, the
// last stage not past it (top)
void NodeRequest::head_input_missing(const NodeFacts &node, std::vector<ValueName> &out) const
{
	if (node.shard < 0 || node.lay.last_stage(node.shard))
		return;
	for (const auto &[n, by] : promises.all())
		if (ValueRoles::head_partial(n) && n.at == node.shard && n.step > top() && head.step() != n.step && !kept.has(n) &&
		    !kept.has(ValueName{ V_HIDDEN, 0, node.lay.G - 1, n.step }))
			out.push_back(ValueName{ V_HIDDEN, 0, node.lay.G - 1, n.step });
}

// What the next step waits for, the node holding the state after the step before and computing none: on a stage after
// the first, what the stage before hands on of it; on stage 0 the request, then the token before it (a generated
// token's step), or the last stage's step that the steps in flight hold it back for. How far the last stage is (top) is
// worked out only there.
void NodeRequest::next_input_missing(const NodeFacts &node, std::vector<ValueName> &out) const
{
	const int g = node.lay.stage(node.shard);
	const int32_t i = state.done() + 1;
	if (g > 0) {
		if ((shape.last() < 0 || i <= shape.last()) && !kept.has(ValueName{ V_HIDDEN, 0, g - 1, i }))
			out.push_back(ValueName{ V_HIDDEN, 0, g - 1, i });
		return;
	}
	if (!shape.has_request())
		out.push_back(ValueName{ V_REQ, 0, 0, 0 });
	else if (i <= shape.last()) {
		// a generated token's step waits for the token before it. A step held by the steps in
		// flight waits for the last stage to have done step i - steps_in_flight in this attempt:
		// that step's token, made in this attempt, says so
		const int w = StepComputation::in_flight_at(i, shape.M(), node.set, node.lay.G);
		if (i >= shape.M() && kept.token_of(i - 1) == NO_TOKEN)
			out.push_back(ValueName{ V_TOKEN, 0, 0, i - 1 });
		else if (i > top() + w)
			out.push_back(ValueName{ V_TOKEN, 0, 0, i - w });
	}
}

}	// namespace protocol
