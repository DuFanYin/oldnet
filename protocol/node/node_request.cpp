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

// Where this node takes the request's state from now: with none, the attempt's start (Follow the attempt): the empty
// state, its own checkpoint of the start's step, or one it pulls of a holder (Get). A node with a state takes none: one
// that cannot go on says so (its record), and its client recomputes; one behind a node of its shard takes that one's
// whole state (state transfer, BulkPulling::ask_state).
StateRecovery::Source NodeRequest::start_source(const StoredCheckpoints::Held *held, const NodeFacts &node) const
{
	using Source = StateRecovery::Source;
	if (state.held())
		return Source{};
	const int32_t s = attempt_start(attempt);
	if (s < 0 || (held && held->count({ node.shard, s })))
		return Source{ s, true };
	return Source{ s, false };
}

bool NodeRequest::fetching(const StoredCheckpoints::Held *held, const NodeFacts &node) const
{
	const StateRecovery::Source b = start_source(held, node);
	return node.ready && b.step != NO_STATE && !b.own;
}

// Pieces whose giver is gone, or said it has them not, or sent none and answered no pull for gone_ms, go
// (BulkPulling::review_pieces), and the node asks again.
bool NodeRequest::state_coming(const NodeFacts &node) const
{
	const uint64_t now = node.now();
	if (transfer.coming_from() >= 0 && now < transfer.coming_until() && node.contacts.there(transfer.coming_from(), now) &&
	    takes_state(transfer.coming_step(), node))
		return true;
	for (const auto &[n, k] : incoming.all())
		if (n.kind == V_STATE && takes_state(n.step, node))
			for (const auto &[x, i] : k.from)
				if (node.contacts.there(x, now))
					return true;
	return false;
}

// As its state: a whole state of its shard it takes, or the start's checkpoint it pulls to take (fetching); as a copy it
// keeps: one it has not, of a step a recomputation may start from (checkpoints_kept)
int NodeRequest::bulk_class(const ValueName &n, const StoredCheckpoints &stored, const NodeFacts &node) const
{
	if (n.kind == V_STATE)
		return n.at == node.shard && takes_state(n.step, node) ? 0 : -1;
	if (n.kind != V_CHECKPOINT)
		return -1;
	if (n.at == node.shard && fetching(stored.of(id), node) && n.step == attempt_start(attempt))	// the start it pulls
		return 0;
	return checkpoints_kept().keeps(n.step) && !stored.holds(id, n.at, n.step) ? 1 : -1;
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
	if (fetching(held, node))	// the start's checkpoint it pulls to take
		out.push_back(ValueName{ V_CHECKPOINT, 0, node.shard, attempt_start(attempt) });
	if (!node.ready) {
		if (!state.held())	// loading its shard: what the first step from the start needs
			first_step_missing(node, out);
		return out;
	}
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

// What the first step from the attempt's start needs, on a node loading its shard (it has no state): its input
// (next_input_missing), and its stage's other shards' partial sums of its first all-reduce, or their sum, which
// stands for them (the integrated model's CanGoOnFrom of the start). What it asks tells whether the start can go on
// while the shard loads, which takes longest, not once it has the start (a dead end: Pulling::round); what comes of
// them is taken (Node::takes). Once ready it takes the start, or pulls its checkpoint, at once, and asks of its next
// step as any node with a state does: the start's checkpoint is asked of its holders alone then, at their pace
// (AskedPeers), not after those nodes' answers about these values. Whether that all-reduce goes in slices only its
// computing tells (by the bytes of its partial sums: allreduce_in_slices), so it asks of each partial sum whole and
// of its slice of this node's rank: one of them is never held, and only both at a dead end make one
// (Pulling::dead_end). Once one of them is here, neither is waited for.
void NodeRequest::first_step_missing(const NodeFacts &node, std::vector<ValueName> &out) const
{
	if (node.shard < 0)
		return;
	const int32_t i = works_from() + 1;
	if (shape.last() >= 0 && i > shape.last())
		return;
	next_input_missing(node, out);
	const int g = node.lay.stage(node.shard), rank = node.lay.rank(node.shard);
	for (int k = 0; k < node.lay.P; k++) {
		const int32_t q = node.lay.shard(g, k);
		if (q == node.shard)
			continue;
		const ValueName whole{ V_PARTIAL, 0, q, i }, slice{ V_PARTIAL, 0, q, i, (uint8_t)(rank + 1) };
		const ValueRoles r = node.roles();
		if (kept.has(whole) || kept.has(r.sum_of(whole)) || kept.has(slice) || kept.has(r.sum_of(slice)))
			continue;	// one form here: the all-reduce goes as that one
		out.push_back(whole);
		out.push_back(slice);
	}
}

// What the next step waits for, the node holding the state after the step before and computing none: on a stage after
// the first, what the stage before hands on of it; on stage 0 the request, then the token before it (a generated
// token's step), or the last stage's step that the steps in flight hold it back for. How far the last stage is (top) is
// worked out only there.
void NodeRequest::next_input_missing(const NodeFacts &node, std::vector<ValueName> &out) const
{
	const int g = node.lay.stage(node.shard);
	const int32_t i = works_from() + 1;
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
