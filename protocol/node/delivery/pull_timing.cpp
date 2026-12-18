// When a value a request waits for is pulled (pull_timing.h).
#include "protocol/node/delivery/pull_timing.h"

#include <algorithm>

#include "protocol/node/delivery/pushers.h"

using namespace base;

namespace protocol {

// A value that has been made in this attempt already, as this node knows: its pushes are behind it. The evidence, each
// below: its maker asked this one for what this one makes of it (asked_by_maker); a node of this stage said the
// all-reduce has its sum (allreduce_told); a node making it passed it (passed_by_maker); what its makers make after it
// is here (made_after_here); a node of this stage told of the step's all-reduce (input_told_of); the last stage, or a node of the
// stage that makes it or of a later one, has done the step (done_by_records).
// "Its pushes are behind it" holds of the nodes that push it here. With one domain, or of a value that goes one by
// one, the same nodes push it to every taker. In several domains a value that goes by multicast is pushed to each
// domain by the shard's pusher there (pushes_to, pushers.h): another domain's copy makes the same value and does
// not push it here, and it may be ahead of this domain's by any number of all-reduces. Of such a value only what
// shows that a node pushing it here made it counts (by_pushers: counts_for): its own progress (made_by, which has the
// all-reduces it said it had done), its record's step, its asking for this node's partial sum of the head. Not what
// tells of no node (the all-reduces a node of the stage said it had done, as one number; the last stage's step):
// taken from another domain, it would have every node of a domain behind ask for every such value as soon as it waits
// for it, before its own domain's push came, from the domain ahead, whose answers tell of the next all-reduce done,
// and so on. Without it such a value is asked for after its wait (ValueWait::wait_of).
bool PullTiming::made(const NodeRequest &c, const ValueName &n) const
{
	const bool by_pushers = node.roles().pushed_per_domain(n);
	return asked_by_maker(c, n, by_pushers) || (!by_pushers && allreduce_told(c, n)) || passed_by_maker(c, n, by_pushers) ||
	       made_after_here(c, n) || input_told_of(c, n) || done_by_records(c, n, by_pushers);
}

// node x's evidence counts of value n: of one only its pushers' count (by_pushers), only if x pushes it here
bool PullTiming::counts_for(const NodeRequest &c, const ValueName &n, bool by_pushers, int x) const
{
	return !by_pushers || pusher_of(c, x, n, node);
}

// A value that a node asked this one for a value of: the node that asked made it (ValueRoles::made_by_puller: the
// head's input, made by the stage's partner, which asks for this node's partial sum of the head)
bool PullTiming::asked_by_maker(const NodeRequest &c, const ValueName &n, bool by_pushers) const
{
	const ValueRoles r = node.roles();
	for (const auto &[p, by] : c.values.all_promised())
		if (r.made_by_puller(p) == n)
			for (const auto &[x, ask] : by)
				if (counts_for(c, n, by_pushers, x))
					return true;
	return false;
}

// A partial sum of an all-reduce that a node of this stage, computing that step, said has its sum (so each slice of its
// sum): its pushes are behind it too. They missed a node that comes to the front of a step that stopped half done, or
// one its pusher did not know of yet: each all-reduce before is waited for otherwise.
bool PullTiming::allreduce_told(const NodeRequest &c, const ValueName &n) const
{
	return ValueRoles::of_allreduce(n) && n.step == c.arrivals.told_step() && n.allreduce < c.arrivals.told_allreduces();
}

// A value that a node making it has passed (made_by: n's place in the making order once, PeerArrivals::passed): it made
// it before what came from it
bool PullTiming::passed_by_maker(const NodeRequest &c, const ValueName &n, bool by_pushers) const
{
	const ValueRoles r = node.roles();
	if (const int64_t o = r.order(n); o >= 0)
		for (const auto &[x, by] : c.arrivals.made())
			if (o < by && r.makes(node.directory[x].shard, n) && counts_for(c, n, by_pushers, x))
				return true;
	return false;
}

// A value whose makers make another only after it (ValueRoles::made_after: of a slice of shard q's partial sum, the
// slice of the sum q's nodes make), that other here (or coming): they had it
bool PullTiming::made_after_here(const NodeRequest &c, const ValueName &n) const
{
	const std::optional<ValueName> s = node.roles().made_after(n);
	return s && (c.values.has(*s) || c.values.coming(*s));
}

// This stage's input of a step whose all-reduce a node of this stage told of: that node had it (at stage 0, the token of
// the step before)
bool PullTiming::input_told_of(const NodeRequest &c, const ValueName &n) const
{
	const int32_t i = node.roles().input_of_step(n);
	return i >= 0 && i <= c.arrivals.told_step();
}

// The last stage has done its step, or the record of a node of the stage that makes it, or of a later stage, says that
// node has done the step (a token: the last stage makes it)
bool PullTiming::done_by_records(const NodeRequest &c, const ValueName &n, bool by_pushers) const
{
	const int32_t g = node.roles().made_stage(n);
	if (g < 0)
		return false;
	if (!by_pushers && c.peers.top(c.attempt) >= n.step)
		return true;
	for (const auto &[x, p] : c.peers.all())
		if (p.attempt == c.attempt && p.done != NO_STATE && p.done >= n.step && node.directory[x].shard >= 0 &&
		    node.lay.stage(node.directory[x].shard) >= g && counts_for(c, n, by_pushers, x))
			return true;
	return false;
}

// What is missing of value t (a value waited for as pulled: pulled_as) is lost, by what came after it from the
// nodes that send it to this node: every node pieces of it came from, and every node that pushes it by the records
// (a slice: Settings::slice_pushers, pushers_of; a copy from one may still come when another's is
// lost), made it and has passed it, none being the node it was last pulled from (its answer leaves when the pull
// comes), and one of them is known to have. That node (which has it), or -1. Passed: something it made after t came from it (made_by), or it said
// straight that it has t, none of it on its way from it (said_has): it says so only once its push of t here has left
// its link up, and its datagrams to this node keep their order, so what came of t came before its answer.
int PullTiming::sender_passed(const NodeRequest &c, const ValueName &t) const
{
	const PiecePull *f = c.values.piece_pull(t);
	const int pulled = f ? f->node : -1;
	auto sent_all = [&](int x) { return x != pulled && (c.arrivals.passed(x, t, node.directory, node.roles()) || c.values.said_has(t, x)); };
	int by = -1;
	if (const IncomingValue *k = c.values.coming_of(t)) {
		if (k->from.empty())
			return -1;
		for (const auto &[x, h] : k->from)
			if (!sent_all(x))
				return -1;
		by = k->from.begin()->first;
	}
	if (const int32_t q = node.roles().sender(t); q >= 0) {
		for (int x : node.directory.holders(q))
			if (pusher_of(c, x, t, node)) {
				if (!sent_all(x))
					return -1;
				if (by < 0)
					by = x;
			}
	}
	return by;
}

// every value waited for is known to be made, and nothing of it came
bool PullTiming::all_made(const NodeRequest &c) const
{
	return std::all_of(c.wait.values().begin(), c.wait.values().end(), [&](const ValueName &n) {
		return made(c, n) && !c.values.coming(pulled_as(n, c.values, node.roles()));
	});
}

// Pull: where value n, waited for or coming in pieces, is in its pulling, by what this node knows of it (PullStage,
// pull_timing.h): worked out each time from the evidence, not kept
PullStage PullTiming::stage_of(const NodeRequest &c, const ValueName &n) const
{
	if (c.values.said_coming(n, node.clock))
		return PullStage::WAY;
	const ValueName t = pulled_as(n, c.values, node.roles());
	const bool has = c.values.one_has(n);
	auto due = [&] { return made(c, n) || node.clock.reached(c.wait.began() + wait_of(n, node.set)); };
	if (!c.values.coming(t) && !has && sender_passed(c, t) < 0)
		return due() ? PullStage::ASK : PullStage::PUSH;
	const PiecePull *f = c.values.piece_pull(t);
	return f && f->round && !has && due() ? PullStage::ROUND : PullStage::PIECES;
}

// What is missing of value t is known lost: a piece of it missing before one that came after it from each node its
// pieces came from (IncomingValue::lost), or the nodes that send it here passed it (sender_passed)
bool PullTiming::known_lost(const NodeRequest &c, const ValueName &t) const
{
	const IncomingValue *k = c.values.coming_of(t);
	return (k && k->lost() > 0) || sender_passed(c, t) >= 0;
}

// Lost by what came after it of value t alone (k: what came of it, all from one node), its parity still to come (from
// that node, not in answer to a pull: Pushing::with_parity): that puts one piece together, and comes after the last;
// what is still lost once it came is pulled then. Waited for while it can be on its way: until quiet_ms after a piece
// of the value last came, or after the time its sender said all of it would have left its link up (in turn)
bool PullTiming::parity_coming(const NodeRequest &c, const ValueName &t, const IncomingValue &k) const
{
	if (!k.parity.empty() || k.from.size() != 1 || node.clock.reached(std::max(k.last, k.until) + ms_ns(node.set.quiet_ms)))
		return false;
	const int x = k.from.begin()->first;
	const PiecePull *pf = c.values.piece_pull(t);
	return (!pf || pf->node != x) && pushing.with_parity(c, t, x, node.id);
}

bool PullTiming::still_coming(const NodeRequest &c) const
{
	const ValueRoles r = node.roles();
	for (const ValueName &n : c.wait.values())
		if (const std::optional<uint64_t> t = c.values.last_in(r.group(n)); t && !node.clock.reached(*t + ms_ns(node.set.quiet_ms)))
			return true;
	return false;
}

ValueName PullTiming::pulled_as(const ValueName &n, const ValueStore &values, const ValueRoles &r)
{
	if (const std::optional<ValueName> s = r.sum_for(n)) {
		const PiecePull *f = values.piece_pull(*s);
		if (values.coming(*s) && (!f || !f->round))
			return *s;
	}
	return n;
}

}	// namespace protocol
