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

// ---- Who pushes
//
// Pushing, by the records: one node of a shard pushes each value (Settings::pushers; a slice two: pushers_of): of
// those the evidence shows furthest along, its partial sums (their slices, its slices of the sums) the lowest-numbered,
// what its stage hands on the highest-numbered (pushes_by_record). In several domains (Layout) a value that goes by
// multicast (ValueRoles::multicast) goes to the takers of each domain from the shard's pusher in that domain (a
// multicast reaches its domain only), and from the shard's pusher where the shard has none; a value that goes to its
// takers one by one comes from the shard's pushers as with one domain. Each domain's own pusher saves the multicast's
// copies to the other domains; a value sent one by one costs its sender as much from any domain, and from a pusher
// in each domain it would make each domain a pipeline of its own (stage g's copy there feeding stage g + 1's there),
// at its own pace, while how far the last stage is (top) is one for the request: the domains behind the fastest
// would be fed and trimmed by it. So what crosses from a stage to the next, a token, a checkpoint, has one pusher,
// and every copy of the next stage takes the same. So too a partial sum's slices, which go one by one to the nodes of
// their rank's shard: from the shard's two pushers to every copy of the rank, in whatever domain, as with one domain;
// from a pusher in each domain to its own domain's copy alone, each domain's copies would make an all-reduce of
// their own, with no second copy of a slice against its loss, and the domains' all-reduces would drift apart with
// nothing to hold them together. This is the one rule (pushes_to) by which the pushers push and the takers wait.

// Node x is catching up: it took a state, and has not begun a step since whose input came other than pulled whole,
// or has and its record has not said so yet. This node knows it of itself at once; of another node by its latest
// record, and by its asking this node for a state, until a record of it taken later says otherwise.
bool NodeRequest::catching_up(int x, const NodeFacts &node) const
{
	if (x == node.id)
		return state.catching_up();
	const PeerStatus *p = peers.of(x);
	const bool rec = p && p->attempt == attempt;
	if (rec && p->catching)
		return true;
	const std::optional<uint64_t> s = peers.state_asked_at(x);
	return s && (!rec || p->at <= *s);
}

// Node x pushes what its shard makes, by the evidence this node has (of itself: its own state): an all-reduce's
// partial sums and the tokens, when it is one of the lowest-numbered Settings::pushers nodes of its shard whose
// records say usable and that are not behind; what the stage hands on and the checkpoints (output), when it is
// one of the highest-numbered as many. A shard with one such node: it pushes everything, as before; with two, the
// stage's all-reduces do not wait on a link up that carries the stage's output to the next stage's nodes, nor
// a checkpoint, and the other node's link up is used. At an attempt's start, before a node's record of it came, a
// node the load's records say is ready on the shard counts as usable for two poll periods (each node taking part
// tells its record within one): else each would take itself for the only one, and push. In a domain (domain, not
// -1): of the nodes of the shard in it.
// Behind, a node that would push late, so that the nodes that take what it pushes would wait for nothing:
// - more than a step short of another (one that ran again after being stopped). Steps are compared as of one
//   time, as a node's steps done only grow: a record with this node's own step done when it was taken, or with a
//   record taken no later; this node's own step now with any record. A record is told once a poll period, and
//   while the nodes go together it is as many steps short of what they have done since as the steps done in
//   between, several when steps are short: compared with what is newer, every node would take the others for
//   ones catching up, and each would push;
// - catching up (catching_up), while another is not: it took a state, so it starts from a step its shard has
//   passed. An input pulled whole is no such evidence: it shows that the input's push did not come (a cut from its
//   pusher makes a node pull every input whole, level with the others or ahead; a pusher gone makes every taker
//   pull it). Behind by less than a step is not judged otherwise.
// No message more when nothing fails: what tells of a node catching up goes only after a fault.
bool NodeRequest::pushes_by_record(int x, bool output, int most, int domain, const NodeFacts &node) const
{
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard;
	if (q < 0)
		return false;
	auto record = [&](int y) -> const PeerStatus * {	// node y's record in this attempt (none of this node)
		const PeerStatus *p = peers.of(y);
		return y != node.id && p && p->attempt == attempt ? p : nullptr;
	};
	auto short_of = [&](int a, int b) {	// a more than a step short of b as of one time
		const PeerStatus *pa = record(a), *pb = record(b);
		if (a == node.id)
			return pb && pb->done != NO_STATE && state.done() != NO_STATE && pb->done > state.done() + 1;
		if (!pa || pa->done == NO_STATE)
			return false;
		if (b == node.id)
			return pa->mine != NO_STATE && pa->done < pa->mine - 1;
		return pb && pb->done != NO_STATE && pb->at <= pa->at && pa->done < pb->done - 1;
	};
	auto in = [&](int y) { return domain < 0 || node.lay.domain_of(y) == domain; };
	const uint64_t now = node.now();
	std::vector<int> on;	// the others usable on q (in the domain)
	if (q == node.shard && x != node.id && usable(node) && in(node.id))
		on.push_back(node.id);
	const bool young = now - t_attempt < 2 * ms_ns(node.set.poll_ms);
	auto candidate = [&](int y) {	// its record usable and renewed, or none yet at the start
		const PeerStatus *p = record(y);
		return p ? p->usable && now - p->at <= 5 * ms_ns(node.set.poll_ms) / 2 : young && node.contacts.there(y, now);
	};
	if (x != node.id && !candidate(x))	// not a candidate itself
		return false;
	for (int y : node.directory.holders(q))
		if (y != x && y != node.id && candidate(y) && in(y))
			on.push_back(y);
	const bool some_level =
		!catching_up(x, node) || std::any_of(on.begin(), on.end(), [&](int y) { return !catching_up(y, node); });
	auto behind = [&](int a) {
		if (some_level && catching_up(a, node))
			return true;
		if (a != x && short_of(a, x))
			return true;
		for (int b : on)
			if (b != a && short_of(a, b))
				return true;
		return false;
	};
	if (behind(x))
		return false;
	int before = 0, after = 0;
	for (int y : on)
		if (!behind(y)) {
			before += y < x;
			after += y > x;
		}
	return (output ? after : before) < (most < 0 ? node.set.pushers : most);
}

// How many nodes of a shard push value n: Settings::pushers, and a slice (of a partial sum or of the sum) from
// Settings::slice_pushers at least. A slice is mostly one datagram, which has no parity: from one pusher each slice
// lost is pulled, after the evidence or quiet_ms, and a node taking in 30 slices an all-reduce loses one most
// all-reduces at a loss of 1%; from two the other copy comes, and the sooner (a round waits on its slowest sender).
// Every node of its rank takes it in twice, which costs its core (allreduce_ms counts it). Measured at 1120 nodes,
// 1% loss: 6.3 s a decode token from two, about 10.4 s from one; with no loss one saves 3% (docs/protocol.md, Pushing).
int NodeRequest::pushers_of(const ValueName &n, const Settings &set)
{
	return n.slice && set.pushers > 0 ? std::max(set.pushers, set.slice_pushers) : set.pushers;
}

// Node x pushes value n, which its shard makes, to node y, by the records this node has: of a value that goes by
// multicast, x is one of the pushers of the shard in y's domain (pushes_by_record, of the shard's nodes there), or the
// shard has none there and x is one of its pushers. With one domain, or of a value that goes one by one: x is one of
// the shard's pushers. The pushers push by it, and the takers wait by it for a push (pusher_of); x pushes to the takers
// of its own domain whenever it pushes to any (a shard's pusher is one of its domain's).
bool NodeRequest::pushes_to(int x, const ValueName &n, int y, const NodeFacts &node) const
{
	const bool output = ValueRoles::output(n);
	const int most = pushers_of(n, node.set);
	if (!node.lay.several_domains() || !node.roles().multicast(n))
		return pushes_by_record(x, output, most, -1, node);
	const int d = node.lay.domain_of(y);
	if (node.lay.domain_of(x) == d)
		return pushes_by_record(x, output, most, d, node);
	if (!pushes_by_record(x, output, most, -1, node))
		return false;
	const int q = x == node.id ? node.shard : node.directory[x].shard;
	auto pushes_there = [&](int z) { return z != x && node.lay.domain_of(z) == d && pushes_by_record(z, output, most, d, node); };
	if (q == node.shard && pushes_there(node.id))
		return false;
	for (int z : node.directory.holders(q))
		if (z != node.id && pushes_there(z))
			return false;
	return true;
}

// of the takers, those node x pushes value n to (pushes_to: the same for every taker of a domain)
std::vector<int> NodeRequest::pushed_by(int x, const ValueName &n, const std::vector<int> &takers, const NodeFacts &node) const
{
	if (!node.lay.several_domains() || !node.roles().multicast(n))
		return pushes_by_record(x, ValueRoles::output(n), pushers_of(n, node.set), -1, node) ? takers : std::vector<int>{};
	std::map<int, bool> by;	// by domain
	std::vector<int> out;
	for (int y : takers) {
		auto k = by.find(node.lay.domain_of(y));
		if (k == by.end())
			k = by.emplace(node.lay.domain_of(y), pushes_to(x, n, y, node)).first;
		if (k->second)
			out.push_back(y);
	}
	return out;
}

// node x pushes what its shard makes (output: what the stage hands on, the checkpoints), to the takers of its domain
// at least: a node that is busy so, its link up carrying that. In several domains as pushes_to has it for what
// goes by multicast: by its domain's nodes an all-reduce's values and what the last stage hands on, else by all its
// shard's. (Of the node, not of a value: a partial sum's slices, which go one by one, are not told apart here.)
bool NodeRequest::pushes_here(int x, bool output, const NodeFacts &node) const
{
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard;
	const bool multicast = !output || (q >= 0 && node.lay.last_stage(q));
	return pushes_by_record(x, output, -1, node.lay.several_domains() && multicast ? node.lay.domain_of(x) : -1, node);
}

bool NodeRequest::pusher_of(int x, const ValueName &n, const NodeFacts &node) const
{
	return node.lay.is_node(x) && node.directory[x].shard >= 0 && node.roles().makes(node.directory[x].shard, n) &&
	       pushes_to(x, n, node.id, node);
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
