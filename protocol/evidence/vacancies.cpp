#include "protocol/evidence/vacancies.h"

#include <tuple>

namespace protocol {

namespace {

// the bits of the two well mixed (splitmix64's last step)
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
	std::vector<int32_t> storing((size_t)layout.S);	// by shard, how many of the nodes on it have its weights stored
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
	// a pair's place in the order. The same order serves both of a pair, so the matching by it is what the vacant shards
	// come to that each take the first node they have not lost yet, a node keeping the first that takes it: no list of
	// all the pairs is made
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
	std::vector<Seeking> taken(spare.size());	// by node to spare: the shard that has it, as it sought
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
			continue;	// (fewer to spare than shards vacant: this one is left)
		s.any = true;
		s.last = at;
		Seeking &had = taken[(size_t)(best - spare.data())];
		if (best->to >= 0 && std::pair{ had.last, had.q } < std::pair{ at, s.q }) {
			seeking.push_back(s);	// (it has a shard before this one)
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

}	// namespace protocol
