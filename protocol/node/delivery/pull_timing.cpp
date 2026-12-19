// When a value a request waits for is pulled (pull_timing.h).
#include "protocol/node/delivery/pull_timing.h"

#include <algorithm>



namespace protocol {

// A value that has been made in this attempt already, as this node knows: its pushes are behind it. The evidence, each
// below: its maker asked this one for what this one makes of it (asked_by_producer); a node of this stage said the
// all-reduce has its sum (allreduce_told); a node making it passed it (passed_by_producer); what its makers make after it
// is here (made_after_here); a node of this stage told of the step's all-reduce (input_told_of); the last stage, or a node of the
// stage that makes it or of a later one, has done the step (done_by_records).
bool PullTiming::made(const NodeRequest &c, const ValueName &n) const
{
	return asked_by_producer(c, n) || allreduce_told(c, n) || passed_by_producer(c, n) || made_after_here(c, n) ||
	       input_told_of(c, n) || done_by_records(c, n);
}

// A value that a node asked this one for a value of: the node that asked made it (ValueRoles::made_by_node_pulling: the
// head's input, made by the stage's partner, which asks for this node's partial sum of the head)
bool PullTiming::asked_by_producer(const NodeRequest &c, const ValueName &n) const
{
	const ValueRoles r = node.roles();
	for (const auto &[p, by] : c.values.all_promised())
		if (r.made_by_node_pulling(p) == n && !by.empty())
			return true;
	return false;
}

// A partial sum of an all-reduce that a node of this stage, computing that step, said has its sum (so each slice of its
// sum): its pushes are behind it too. They missed a node that comes to the front of a step that stopped half done, or
// one its pushing node did not know of yet: each all-reduce before is waited for otherwise.
bool PullTiming::allreduce_told(const NodeRequest &c, const ValueName &n) const
{
	return ValueRoles::of_allreduce(n) && n.step == c.arrivals.told_step() && n.allreduce < c.arrivals.told_allreduces();
}

// A value that a node making it has passed (made_by: n's place in the making order once, PeerArrivals::passed): it made
// it before what came from it
bool PullTiming::passed_by_producer(const NodeRequest &c, const ValueName &n) const
{
	const ValueRoles r = node.roles();
	if (const int64_t o = r.order(n); o >= 0)
		for (const auto &[x, by] : c.arrivals.made())
			if (o < by && r.makes(node.directory[x].shard, n))
				return true;
	return false;
}

// A value whose makers make another only after it (ValueRoles::made_after: of a slice of shard q's partial sum, the
// slice of the sum q's nodes make), that other here (or coming): they had it
bool PullTiming::made_after_here(const NodeRequest &c, const ValueName &n) const
{
	const std::optional<ValueName> s = node.roles().made_after(n);
	return s && (c.values.has(*s) || c.values.incoming(*s));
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
bool PullTiming::done_by_records(const NodeRequest &c, const ValueName &n) const
{
	const int32_t g = node.roles().made_stage(n);
	if (g < 0)
		return false;
	if (c.peers.last_stage_progress(c.attempt) >= n.step)
		return true;
	for (const auto &[x, p] : c.peers.all())
		if (p.attempt == c.attempt && p.done != no_step && p.done >= n.step && node.directory[x].shard >= 0 &&
		    node.layout.stage(node.directory[x].shard) >= g)
			return true;
	return false;
}

// every value waited for is known to be made, and nothing of it came
bool PullTiming::all_made(const NodeRequest &c) const
{
	return std::all_of(c.wait.values().begin(), c.wait.values().end(), [&](const ValueName &n) {
		return made(c, n) && !c.values.incoming(pulled_as(c, n));
	});
}

// Pull: where value n, waited for or coming in pieces, is in its pulling, by what this node knows of it (PullStage,
// pull_timing.h): worked out each time from the evidence, not kept
PullStage PullTiming::stage_of(const NodeRequest &c, const ValueName &n) const
{
	if (c.values.said_in_flight(n, node.clock))
		return PullStage::way;
	const ValueName t = pulled_as(c, n);
	const bool has = c.values.one_has(n);
	// a sum whole in place of a partial sum comes after it: the partial sums are added first
	const uint64_t wait = (t != n && t.kind == v_sum && !t.slice ? 2 : 1) * wait_of(n, node.set);
	auto due = [&] { return made(c, n) || node.clock.reached(c.wait.began() + wait); };
	if (!c.values.incoming(t) && !has && pushes.missed(c, t) < 0)
		return due() ? PullStage::ask : PullStage::push;
	const PiecePull *f = c.values.piece_pull(t);
	return f && f->round && !has && due() ? PullStage::round : PullStage::pieces;
}

// What has not come of value t is known missing: a piece of it not here before one that came after it from each node its
// pieces came from (IncomingValue::missing), or what should have come of it unasked is missed (Pushes::missed)
bool PullTiming::known_missing(const NodeRequest &c, const ValueName &t) const
{
	const IncomingValue *k = c.values.incoming_of(t);
	return (k && k->n_missing() > 0) || pushes.missed(c, t) >= 0;
}

bool PullTiming::still_incoming(const NodeRequest &c) const
{
	const ValueRoles r = node.roles();
	for (const ValueName &n : c.wait.values())
		if (const std::optional<uint64_t> t = c.values.last_in(r.group(n)); t && !node.clock.reached(*t + ms_ns(node.set.missing_timeout_ms)))
			return true;
	return false;
}

ValueName PullTiming::pulled_as(const NodeRequest &c, const ValueName &n) const
{
	const ValueRoles r = node.roles();
	if (ValueRoles::of_allreduce(n) && (n.kind != v_sum || n.slice)) {
		const ValueName whole{ v_sum, n.allreduce, n.kind == v_sum ? n.at : r.sum_stage(n), n.step };
		const PiecePull *f = c.values.piece_pull(whole);
		if ((!f || !f->round) && (c.values.incoming(whole) || pushes.sum_comes(c, whole)))
			return whole;
	}
	if (const std::optional<ValueName> s = r.sum_for(n)) {
		const PiecePull *f = c.values.piece_pull(*s);
		if (c.values.incoming(*s) && (!f || !f->round))
			return *s;
	}
	return n;
}

}	// namespace protocol
