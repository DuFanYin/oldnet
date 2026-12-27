#include "protocol/evidence/vacancies.h"

#include <algorithm>
#include <tuple>

namespace protocol {

namespace {

// a hash of the pair, its bits well mixed (the finalizer of splitmix64)
uint64_t mixed(int32_t x, int32_t q)
{
	uint64_t h = ((uint64_t)(uint32_t)x << 32 | (uint32_t)q) + 0x9e3779b97f4a7c15ull;
	h = (h ^ h >> 30) * 0xbf58476d1ce4e5b9ull;
	h = (h ^ h >> 27) * 0x94d049bb133111ebull;
	return h ^ h >> 31;
}

}	// namespace

std::vector<int32_t> to_vacant_shards(const Layout &layout, const std::vector<Placed> &placed)
{
	static const OffLayout as_layout;
	const auto stores = [&](int32_t x, int32_t q) {
		const OffLayout *o = placed[(size_t)x].storage;
		return layout.stores_weights(x, o ? *o : as_layout, q);
	};
	std::vector<int32_t> out((size_t)layout.S, -1), lowest((size_t)layout.S, -1);
	for (int32_t x = 0; x < (int32_t)placed.size(); x++)
		if (const int32_t q = placed[(size_t)x].shard; q >= 0 && lowest[(size_t)q] < 0)
			lowest[(size_t)q] = x;
	std::vector<int32_t> vacant;
	for (int32_t q = 0; q < layout.S; q++)
		if (lowest[(size_t)q] < 0)
			vacant.push_back(q);
	if (vacant.empty())
		return out;
	std::vector<int32_t> storing((size_t)layout.S);	// by shard: how many of the nodes on it store its weights
	for (int32_t x = 0; x < (int32_t)placed.size(); x++)
		if (const int32_t q = placed[(size_t)x].shard; q >= 0)
			storing[(size_t)q] += stores(x, q);
	struct Spare {
		int32_t x;
		bool leaves_weights;	// a node it leaves on its shard stores the shard's weights
		int32_t to = -1;	// the vacant shard it is matched to
	};
	std::vector<Spare> spare;
	for (int32_t x = 0; x < (int32_t)placed.size(); x++)
		if (const int32_t q = placed[(size_t)x].shard; q >= 0 && lowest[(size_t)q] != x)
			spare.push_back(Spare{ x, storing[(size_t)q] > (int32_t)stores(x, q) });
	// A pair's place in the order. One order ranks the pairs for both sides, so the matching is what this comes to:
	// each vacant shard takes the first node it has not lost yet, and a node keeps the earliest pair that takes it.
	// No list of all the pairs is built.
	using Place = std::tuple<bool, bool, uint64_t, int32_t>;
	const auto place = [&](const Spare &s, int32_t q) { return Place{ !stores(s.x, q), !s.leaves_weights, mixed(s.x, q), s.x }; };
	struct Seeking {
		int32_t q;
		bool any = false;	// it took one before, whose place was `last`: the next comes after it
		Place last{};
	};
	std::vector<Seeking> seeking;
	for (int32_t q : vacant)
		seeking.push_back(Seeking{ q });
	std::vector<Seeking> taken(spare.size());	// by spare node: the shard that has it, as it sought
	while (!seeking.empty()) {
		Seeking s = seeking.back();
		seeking.pop_back();
		Spare *best = nullptr;
		Place at{};
		for (Spare &o : spare)
			if (const Place p = place(o, s.q); (!s.any || p > s.last) && (!best || p < at)) {
				best = &o;
				at = p;
			}
		if (!best)
			continue;	// fewer spare nodes than vacant shards: this one stays vacant
		s.any = true;
		s.last = at;
		Seeking &had = taken[(size_t)(best - spare.data())];
		if (best->to >= 0 && std::pair{ had.last, had.q } < std::pair{ at, s.q }) {
			seeking.push_back(s);	// the node keeps the shard it has, an earlier pair
			continue;
		}
		if (best->to >= 0)
			seeking.push_back(had);
		best->to = s.q;
		had = s;
	}
	for (const Spare &s : spare)
		if (s.to >= 0)
			out[(size_t)s.to] = s.x;
	return out;
}

Mates mates(const Env &env, const Evidence &ev, const Hearsay &hearsay, const Placement &placement, const Roster &roster, int32_t q, uint64_t now,
	    uint64_t since)
{
	Mates m;
	for (int32_t x : placement.nodes_on(q)) {
		// nodes_on lists a node on its home even while it is elsewhere
		if (x == env.id || !placement.on(x, q) || hearsay.gone(x, now))
			continue;
		const Listing *of = roster.entry(x);
		m.stored = m.stored || env.layout.stores_weights(x, of ? of->storage : OffLayout{}, q);
		if (x > env.id)
			continue;
		if (m.lowest < 0 || x < m.lowest)
			m.lowest = x;
		if (const Entry *e = ev.answered(x, since); e && e->self.shard == q && (m.said < 0 || x < m.said))
			m.said = x;
	}
	return m;
}

int32_t vacancy(const Env &env, const Hearsay &hearsay, const Roster &roster, uint64_t now)
{
	std::vector<Placed> placed((size_t)env.layout.N);
	for (int32_t x = 0; x < env.layout.N; x++)
		if (x == env.id || !hearsay.gone(x, now)) {
			const Listing *e = roster.entry(x);	// nullptr: as the layout has it
			placed[(size_t)x] = e ? Placed{ e->shard, &e->storage } : Placed{ env.layout.home(x), nullptr };
		}
	const std::vector<int32_t> to = to_vacant_shards(env.layout, placed);
	const auto mine = std::find(to.begin(), to.end(), env.id);
	return mine == to.end() ? -1 : (int32_t)(mine - to.begin());
}

ToFill shard_to_fill(const Env &env, const Evidence &ev, const Hearsay &hearsay, const Placement &placement, const Roster &roster, int32_t shard, uint64_t now,
		     Matched &matched)
{
	ToFill f;
	if (shard >= 0)
		f.mates = mates(env, ev, hearsay, placement, roster, shard, now, matched.since);
	const int32_t q = f.mates.lowest < 0 ? -1 : vacancy(env, hearsay, roster, now);
	if (q != matched.to) {	// matched anew, or no more: no word answers yet what it sends from now on
		matched = q < 0 ? Matched{} : Matched{ q, ev.stamped() };
		f.mates.said = -1;
	}
	if (q < 0)
		return f;
	if (f.mates.said < 0)
		f.ask = f.mates.lowest;
	else
		f.to = q;
	return f;
}

}	// namespace protocol
