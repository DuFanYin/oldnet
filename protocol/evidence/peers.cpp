#include "protocol/evidence/peers.h"

#include <iterator>

namespace protocol {

std::vector<int32_t> Peers::hear(const Datagram &d, uint64_t now)
{
	std::vector<int32_t> released;
	const bool node = layout.is_node(d.from);
	// a requester more than it keeps what they said of: it is heard again once another is forgotten
	const auto first = ev.seen.lower_bound(layout.N);
	if (!(node || ev.seen.count(d.from) || std::distance(first, ev.seen.end()) < requesters_heard))
		return released;
	const std::optional<uint64_t> cut_off = node ? ev.refutes_absence(d, now) : std::nullopt;	// the network not cut until then
	// what it is believed to say of each lane, before and after: of a lane alone that is other, the steps it matters to
	const auto believed = [&](size_t k) -> std::optional<LaneRecord> {
		const LaneRecord *r = node ? fresh_record(d.from, (int)k, now) : nullptr;
		if (!r)
			return std::nullopt;
		LaneRecord b;	// (what Graph::steps_other reads of it)
		b.attempt = r->attempt, b.cache = r->cache, b.since = r->since, b.step = r->step, b.round = r->round, b.handed = r->handed;
		b.made = r->made;
		return b;
	};
	std::vector<std::optional<LaneRecord>> before;
	for (size_t k = 0; k < lanes.size(); k++)
		before.push_back(believed(k));
	const Change c = ev.heard(d, now);
	spoke.push_back(d.from);
	if (node && (c.self || c.answers || c.life || (c.lanes && lanes.size() > 64)))
		changed.push_back(Changed{ d.from });
	else if (node && c.lanes)
		for (size_t k = 0; k < lanes.size(); k++)
			if (c.lanes >> k & 1) {
				const std::optional<LaneRecord> after = believed(k);
				const std::optional<LaneRecord> &was = before[k];
				changed.push_back(Changed{ d.from, (int)k, was && after ? graph.steps_other(*was, *after, *lanes[k].told, lanes[k].terms->retention_steps) : Steps::all() });
			}
	if (c && node) {
		on_shard(d.from, d.self.shard, d.self.role);
		note_held(d.from, ev.seen.at(d.from).self.storage, now);
	}
	// one taken as absent answers, its process the same: the network was cut, and those judged absent meanwhile may
	// be there too (one whose timeout had run out while that node still answered was not judged by the cut, and
	// stays). Each is as one never asked: the coordinator asks it at once, and what it decides waits for its
	// answer, or a timeout again (Evidence::settled)
	if (cut_off)
		for (int32_t x : ev.forget_absences(now, *cut_off)) {
			changed.push_back(Changed{ x });
			released.push_back(x);
		}
	if (node && d.stamp == ev.seen.at(d.from).theirs) {	// the latest it said
		if (d.self.role) {
			coordinators[d.from] = d.wish;
			for (const Guest &g : d.guests)
				on_shard(g.node, g.shard, false);
			for (const Guest &g : d.holders)
				holds_on(g.node, g.shard);
			for (const Guest &g : d.storing)
				stores_on(g.node, g.shard);
		} else
			coordinators.erase(d.from);
	}
	// a requester that heard of no coordinator takes it as the one
	listened = listened || (!node && d.self.coordinator == id);
	return released;
}

// the shards it is asked for their values of from here on, with the nodes on them (Graph::holders), and those it is asked
// for the weights and the checkpoints of (Graph::stores); those and no other, by what it says itself (this node: by its
// own records, which the coordinator tells the others of as it does of any node's)
void Peers::note_held(int32_t x, const OffLayout &storage, uint64_t now)
{
	if (!layout.is_node(x))
		return;
	std::vector<int32_t> shards;
	OffLayout besides;
	besides.more = storage.more;
	for (size_t k = 0; k < lanes.size(); k++)
		if (const LaneRecord *r = x == id ? lanes[k].rec : fresh_record(x, (int)k, now)) {
			for (const Made &m : r->made)
				shards.push_back(m.shard);
			for (const auto &[q, c] : r->stored)
				if (!layout.stores_weights(x, OffLayout{}, q))
					besides.hold_besides(q);
		}
	holds_of(x, shards);
	stores_of(x, besides);
}

std::vector<int32_t> Peers::forget_absences(uint64_t now)
{
	std::vector<int32_t> out = ev.forget_absences(now);
	for (int32_t x : out)
		changed.push_back(Changed{ x });
	return out;
}

// whether a node it hears believes a coordinator, and whether it has listened a timeout; a requester not heard for a
// timeout is forgotten, but one whose request is in a lane: whether it is there decides whether the lane is free. One
// forgotten is noted as changed (what turned by time says nothing of it once it is gone)
void Peers::period(uint64_t now)
{
	heard_by_others = others_hear(now);
	listened = listened || now - born > ev.timeout;
	ev.forget_absent_requesters(now, [&](int32_t x) {
		const bool kept = std::any_of(lanes.begin(), lanes.end(), [&](const Lane &l) { return l.told->live() && l.told->request().requester == x; });
		if (!kept)
			changed.push_back(Changed{ x });
		return kept;
	});
}

bool Peers::requester_due(const Told &t, uint64_t now)
{
	const int32_t x = t.request().requester;
	if (!t.live() || ev.fresh(x, now))
		return false;
	if (!ev.heard_of(x)) {
		ev.judge_from(x, now);
		return false;
	}
	return ev.ask_due(x, now);
}

}	// namespace protocol
