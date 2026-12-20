// When a value a request waits for is pulled (pull_timing.h).
#include "protocol/node/delivery/pull_timing.h"

#include <algorithm>



namespace protocol {

// A value that has been made in this attempt already, as this node knows: its pushes are behind it. The evidence: its
// maker asked this one for what this one makes of it (the head's input, made by the stage's partner, which asks for
// this node's partial sum of the head: HeadDemands::input_asked); what came straight from the others shows it
// (PeerArrivals::shows_made); what its makers make after it is here (made_after_here); the records show it
// (PeerRecords::done_by).
bool PullTiming::made(const ValueName &n) const
{
	const ValueRoles r = node.roles();
	return c.heard.head_demands.input_asked(n, r) || arrivals.shows_made(n, node.directory, r) || made_after_here(n) ||
	       c.heard.peers.done_by(n, c.attempt(), node.directory, r, node.layout);
}

bool PullTiming::made_after_here(const ValueName &n) const
{
	const std::optional<ValueName> s = node.roles().made_after(n);
	return s && (c.values().has(*s) || receiving.incoming(*s));
}

// every value waited for is known to be made, and nothing of it came
bool PullTiming::all_made() const
{
	return std::all_of(c.wait().values().begin(), c.wait().values().end(), [&](const ValueName &n) {
		return made(n) && !receiving.incoming(pulled_as(n));
	});
}

// Pull: where value n, waited for or coming in pieces, is in its pulling, by what this node knows of it (PullStage,
// pull_timing.h): worked out each time from the evidence, not kept
PullStage PullTiming::stage_of(const ValueName &n) const
{
	if (c.heard.answers.said_in_flight(n, node.clock))
		return PullStage::way;
	const ValueName t = pulled_as(n);
	const HasSaid said = has_said(n, t);
	const bool has = said == HasSaid::yes;
	// a sum whole in place of a partial sum comes after it: the partial sums are added first
	const uint64_t wait = (t != n && t.kind == v_sum && !t.slice ? 2 : 1) * wait_of(n, node.set);
	auto due = [&] { return made(n) || node.clock.reached(c.wait().began() + wait); };
	if (!receiving.incoming(t) && !has && pushes.missed(c.id(), t) < 0)	// a node that does not push it here said it has
		return said == HasSaid::not_yet || !due() ? PullStage::push : PullStage::ask;	// it: its push awaited, as yet
	const PiecePull *f = receiving.piece_pull(t);
	return f && f->round && !has && due() ? PullStage::round : PullStage::pieces;
}

// Whether a node said it has value n (pulled as t: PullReply::has, a promise kept among them), as this node takes it
// now (the word of a node alive: one gone holds nothing): one whose pushes bring t here, at once; another once missing_timeout_ms has passed since it said so (NOT_YET
// meanwhile, and the push awaited: the nodes of a shard make a value within that of each other, later a node is behind,
// pushing_nodes.h; so the word of one that does not push it here comes before the push of the one that does, and
// pulling then, or asking, would bring it twice); any at once where nothing comes here pushed (Pushes::pushed_by: none)
PullTiming::HasSaid PullTiming::has_said(const ValueName &n, const ValueName &t) const
{
	const MissingValue *m = c.heard.answers.missing(n);
	if (!m || !m->one_has())
		return HasSaid::no;
	const std::vector<int> by = pushes.pushed_by(c.id(), t);
	const uint64_t now = node.now();
	for (const auto &[x, a] : m->answers) {
		if (a != PullReply::has || (node.layout.is_node(x) && !node.contacts.alive(x, now)))	// a node gone has nothing
			continue;
		if (by.empty() || std::find(by.begin(), by.end(), x) != by.end())
			return HasSaid::yes;
		const auto h = m->has_at.find(x);
		if (h == m->has_at.end() || node.clock.reached(h->second + ms_ns(node.set.missing_timeout_ms)))
			return HasSaid::yes;
	}
	return HasSaid::not_yet;
}

// What has not come of value t is known missing: a piece of it not here before one that came after it from each node its
// pieces came from (IncomingValue::missing), or what should have come of it unasked is missed (Pushes::missed)
bool PullTiming::known_missing(const ValueName &t) const
{
	const IncomingValue *k = receiving.incoming_of(t);
	return (k && k->n_missing() > 0) || pushes.missed(c.id(), t) >= 0;
}

bool PullTiming::still_incoming() const
{
	const ValueRoles r = node.roles();
	for (const ValueName &n : c.wait().values())
		if (const std::optional<uint64_t> t = receiving.last_in(r.group(n)); t && !node.clock.reached(*t + ms_ns(node.set.missing_timeout_ms)))
			return true;
	return false;
}

ValueName PullTiming::pulled_as(const ValueName &n) const
{
	const ValueRoles r = node.roles();
	if (ValueRoles::of_allreduce(n) && (n.kind != v_sum || n.slice)) {
		const ValueName whole = r.sum_whole(n);
		const PiecePull *f = receiving.piece_pull(whole);
		if ((!f || !f->round) && (receiving.incoming(whole) || pushes.sum_comes(c.id(), whole)))
			return whole;
	}
	if (const std::optional<ValueName> s = r.sum_for(n)) {
		const PiecePull *f = receiving.piece_pull(*s);
		if (receiving.incoming(*s) && (!f || !f->round))
			return *s;
	}
	return n;
}

}	// namespace protocol
