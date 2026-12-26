#include "protocol/evidence/peers.h"

#include <iterator>
#include <numeric>

#include "protocol/evidence/vacancies.h"

namespace protocol {

uint32_t Peers::stride_of(int32_t id, int32_t nodes)
{
	if (nodes < 3)
		return 1;
	const uint32_t others = (uint32_t)nodes - 1;
	uint32_t s = 1 + (uint32_t)(((uint64_t)(uint32_t)id * 0x9e3779b97f4a7c15ull) >> 32) % others;
	while (std::gcd(s, others) != 1)
		s = s % others + 1;
	return s;
}

int32_t Peers::meet(uint64_t now, bool period)
{
	if (layout.N < 2)
		return -1;
	if (!period) {
		if (met < 0 || now - met_at < again)	// (none being met, its answer come: met_answers; or it may come yet)
			return -1;
	}
	met = (int32_t)(((uint64_t)id + 1 + (uint64_t)meet_turn++ * stride % ((uint64_t)layout.N - 1)) % (uint64_t)layout.N);
	met_at = now;
	return met;
}

std::vector<int32_t> Peers::hear(const Datagram &d, uint64_t now, bool &back)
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
		b.attempt = r->attempt, b.cache = r->cache, b.since = r->since, b.step = r->step, b.round = r->round, b.handed = r->handed, b.log_to = r->log_to;
		b.made = r->made;
		return b;
	};
	std::vector<std::optional<LaneRecord>> before;
	for (size_t k = 0; k < lanes.size(); k++)
		before.push_back(believed(k));
	const Change c = ev.heard(d, now);
	back = roster.heard(d, ev.life, now);
	spoke.push_back(d.from);
	if (node && (c.self || c.answers || c.life || (c.lanes && lanes.size() > 64)))
		changed.push_back(Changed{ d.from });
	else if (node && c.lanes)
		for (size_t k = 0; k < lanes.size(); k++)
			if (c.lanes >> k & 1) {
				const std::optional<LaneRecord> after = believed(k);
				const std::optional<LaneRecord> &was = before[k];
				changed.push_back(Changed{ d.from, (int)k, was && after ? graph.steps_other(*was, *after, *lanes[k].told) : Steps::all() });
			}
	// one taken as absent answers, its process the same: the network was cut, and those judged absent meanwhile may
	// be there too (one whose timeout had run out while that node still answered was not judged by the cut, and
	// stays). Each is as one never asked: the coordinator asks it at once, and what it decides waits for its
	// answer, or a timeout again (Evidence::settled_on)
	if (cut_off)
		for (int32_t x : ev.forget_absences(now, *cut_off)) {
			changed.push_back(Changed{ x });
			released.push_back(x);
		}
	if (node && d.stamp == ev.seen.at(d.from).theirs) {	// the latest it said
		if (d.self.role)
			coordinators.insert(d.from);
		else
			coordinators.erase(d.from);
	}
	// a requester that heard of no coordinator takes it as the one
	listened = listened || (!node && d.self.coordinator == id);
	return released;
}

std::vector<int32_t> Peers::forget_absences(uint64_t now)
{
	std::vector<int32_t> out = ev.forget_absences(now);
	for (int32_t x : out)
		changed.push_back(Changed{ x });
	return out;
}

Peers::Mates Peers::mates(int32_t q, uint64_t now) const
{
	Mates m;
	for (int32_t x : graph.nodes_on(q)) {
		if (x == id || !graph.on(x, q) || ev.gone(x, now))	// (its home's list has a node that is elsewhere)
			continue;
		const Listing *of = roster.entry(x);
		m.stored = m.stored || layout.stores_weights(x, of ? of->storage : OffLayout{}, q);
		if (x > id)
			continue;
		if (m.lowest < 0 || x < m.lowest)
			m.lowest = x;
		if (const Entry *e = ev.answered(x); e && !e->self.role && e->self.shard == q && (m.said < 0 || x < m.said))
			m.said = x;
	}
	return m;
}

int32_t Peers::vacancy(uint64_t now) const
{
	std::vector<Placed> placed((size_t)layout.N);
	for (int32_t x = 0; x < layout.N; x++)
		if (x == id || !ev.gone(x, now)) {
			const Listing *e = roster.entry(x);	// (none: as the layout has it)
			placed[(size_t)x] = e ? Placed{ e->shard, &e->storage } : Placed{ layout.home(x), nullptr };
		}
	const std::vector<int32_t> to = to_vacant_shards(layout, placed);
	const auto mine = std::find(to.begin(), to.end(), id);
	return mine == to.end() ? -1 : (int32_t)(mine - to.begin());
}

// whether a node it hears believes a coordinator, and whether it has listened a timeout; a requester not heard for a
// timeout is forgotten, but one whose request is in a lane: whether it is there decides whether the lane is free. One
// forgotten is noted as changed (what turned by time says nothing of it once it is gone)
void Peers::period(uint64_t now)
{
	heard_by_others = others_hear(now);
	listened = listened || now - ev.born > ev.timeout;
	ev.forget_absent_requesters(now, [&](int32_t x) {
		const bool kept = std::any_of(lanes.begin(), lanes.end(), [&](const Lane &l) { return l.told->live() && l.told->request().requester == x; });
		if (!kept) {
			changed.push_back(Changed{ x });
			roster.forget(x);
		}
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
