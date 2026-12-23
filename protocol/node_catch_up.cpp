// CatchUp (Settings::catch_up): a node the low watermark has left behind takes its shard's KV cache farther on, no
// farther than a node of the shard has come in the attempt: a checkpoint in its own storage, else the KV cache of a node
// of its shard as that one has it now, which packs it between two steps for who asks. Without it such a node waits for
// the next attempt; one within the retention comes up by computing, which costs the nodes ahead of it nothing.
#include <algorithm>

#include "protocol/node.h"

namespace protocol {

// ---- the node left behind

// what it takes: the farthest snapshot it has (a checkpoint in its storage, or one it holds whole: a node's KV cache it
// asked for), from which it can go on by computing, more than a step past its own, no farther than a node of its shard
// has come in the attempt (the values after it the shard's nodes made in the attempt); with none, the KV cache of a node
// of its shard as it is, asked for (wants)
Node::KvCacheChoice Node::kv_cache_to_catch_up(const Lane &l) const
{
	if (!switches.catch_up)
		return {};
	const Work &work = l.run->work;
	const int32_t lo = kept_after(l.told, l.terms.retention_steps);
	int32_t reach = NONE, best = NONE;
	bool others = false;	// a node of its shard may be there
	for (int32_t x : graph.nodes_on(res.shard)) {
		if (x == id)
			continue;
		others = others || !peers.ev.absent(x, now);
		const Entry *e = peers.ev.fresh_entry(x, now);
		if (const LaneRecord *r = e && e->self.shard == res.shard && !e->self.role ? fresh_record(x, l) : nullptr; r && r->attempt == l.told.attempt)
			reach = std::max(reach, r->cache);
	}
	auto consider = [&](int32_t c) {
		if (c >= lo && c > l.told.attempt.start && c <= reach && (work.kv.cache == NONE || c > work.kv.cache + 1))
			best = std::max(best, c);
	};
	for (auto c = cps.written().lower_bound(CheckpointId{ l.k, l.told.admission, res.shard, 0 });
	     c != cps.written().end() && c->lane == l.k && c->admission == l.told.admission && c->shard == res.shard; ++c)
		consider(c->step);
	for (const auto *p : snapshots_held(l, res.shard))
		consider(p->first.step);
	if (best != NONE)
		return { best };
	return others ? KvCacheChoice{ NONE, true } : KvCacheChoice{};
}

// ---- the node asked

// it gives its KV cache as it is: on its shard, in the attempt, with one of a step made
bool Node::gives_kv_cache(const Lane &l) const
{
	return switches.catch_up && on_shard() && res.loaded == res.shard && l.run->work.attempt == l.told.attempt && l.run->work.kv.cache >= 0;
}

// the snapshot it packed of its KV cache, if it gives it to who asks now: it is of its KV cache as it is, or of a step no
// earlier than the low watermark (who takes it has the whole retention to go on from it)
const std::pair<const Name, Values::Held> *Node::packed_to_give(const Lane &l) const
{
	const auto *p = packed_held(l);
	return p && p->first.step >= std::min(l.told.watermark, l.run->work.kv.cache) ? p : nullptr;
}

// one is to be packed (Node::save): a node asked for it and waits, and none packed will do
bool Node::packing_wanted(const Lane &l) const
{
	return gives_kv_cache(l) && l.run->out.awaited.count(packed_name(l.told.request(), res.shard, NONE, id)) && !packed_to_give(l);
}

// asked its KV cache as it is, or a snapshot it packed and has no more: the one it packed last, if that will do, by its
// name (who asked takes the rest by that name); else the ask is kept until it has packed one
void Node::answer_kv_cache_ask(Lane &l, int32_t from, const Ask &a, const Awaited &wait)
{
	if (a.name.by != id || a.name.at != res.shard || !gives_kv_cache(l))
		return;
	if (const auto *p = packed_to_give(l)) {
		l.run->values.asked(p->first, now);
		up.give(from, Ask{ p->first, 0, a.len }, p->second.bytes, wait.echo, now, ev.link(from));
		up.give(from, Ask{ p->first, 0, a.len }, p->second.shared, wait.echo, now, ev.link(from), precedence(from, &l));
		up.give(from, Ask{ p->first, 0, a.len }, p->second.shared, wait.echo, now, peers.ev.link(from));
		return;
	}
	l.run->out.keep(packed_name(l.told.request(), res.shard, NONE, id), from, Awaited{ 0, a.len, wait.at, wait.echo });
}

}	// namespace protocol
