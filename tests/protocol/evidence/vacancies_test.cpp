// Tests of who goes to a shard with no node on it (protocol/evidence/vacancies.h): the matching is the one by the order
// of all the pairs, whatever way it is worked out; as many go as can; no shard is emptied; the order's first terms; and
// what a node more or less changes of it.
#include <algorithm>
#include <cstdint>
#include <set>
#include <tuple>
#include <vector>

#include "protocol/evidence/vacancies.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Rng {
	uint64_t s;
	uint64_t next()
	{
		s = s * 6364136223846793005ull + 1442695040888963407ull;
		return s >> 33;
	}
	int below(int n) { return (int)(next() % (uint64_t)n); }
};

// each of the nodes there with these odds in a hundred, on its home
std::vector<Placed> homes(const Layout &l, Rng &r, int percent)
{
	std::vector<Placed> p((size_t)l.N);
	for (int x = 0; x < l.N; x++)
		if (r.below(100) < percent)
			p[(size_t)x].shard = l.home(x);
	return p;
}

struct Counts {
	int there = 0, vacant = 0, spare = 0;
};
Counts counts(const Layout &l, const std::vector<Placed> &p)
{
	std::vector<int> on((size_t)l.S);
	Counts c;
	for (const Placed &x : p)
		if (x.shard >= 0) {
			c.there++;
			on[(size_t)x.shard]++;
		}
	for (int n : on) {
		c.vacant += n == 0;
		c.spare += std::max(0, n - 1);
	}
	return c;
}

}	// namespace

// two hundred draws of a layout of 12 shards: a node goes to each vacant shard as long as there are nodes to spare, each
// to one, from a shard that keeps a lower node; every node there gone where it is matched, no shard is vacant if they
// are as many as the shards. A node already moved, and one on no shard (shard -1), are as any
TEST(vacancies_are_filled_as_long_as_nodes_are_to_spare)
{
	const Layout l = block_layout(4, 3, 40, 3);
	Rng r{ 7 };
	int filled = 0;
	for (int k = 0; k < 200; k++) {
		std::vector<Placed> p = homes(l, r, 20 + r.below(80));
		for (int x = 0; x < l.N; x++)
			if (p[(size_t)x].shard >= 0 && r.below(5) == 0)
				p[(size_t)x].shard = r.below(l.S);
		const Counts c = counts(l, p);
		const std::vector<int32_t> to = to_vacant_shards(l, p);
		std::set<int32_t> gone;
		std::vector<Placed> after = p;
		for (int q = 0; q < l.S; q++)
			if (const int32_t x = to[(size_t)q]; x >= 0) {
				const int32_t from = p[(size_t)x].shard;
				CHECK(from >= 0 && gone.insert(x).second);
				CHECK(std::none_of(p.begin(), p.end(), [&](const Placed &o) { return o.shard == q; }));
				CHECK(std::any_of(p.begin(), p.begin() + x, [&](const Placed &o) { return o.shard == from; }));
				after[(size_t)x].shard = q;
			}
		CHECK((int)gone.size() == std::min(c.vacant, c.spare));
		CHECK(counts(l, after).vacant == c.vacant - (int)gone.size() && (c.there < l.S || counts(l, after).vacant == 0));
		filled += (int)gone.size();
	}
	CHECK(filled > 200);
}

// the first of all the pairs by what they are of: a node whose storage holds the vacant shard's weights; else one that
// leaves on its shard a node whose storage holds that one's
TEST(vacancies_go_to_who_costs_least)
{
	const Layout l = block_layout(1, 4, 12, 1);	// (each storage its home's shard alone)
	std::vector<Placed> p((size_t)l.N);
	for (int x : { 0, 4, 8, 1, 5, 2, 6 })
		p[(size_t)x].shard = l.home(x);
	OffLayout holds3;
	holds3.hold_besides(3);
	p[6].storage = &holds3;
	CHECK(to_vacant_shards(l, p) == (std::vector<int32_t>{ -1, -1, -1, 6 }));
	// without it: node 5 leaves node 1, whose storage was emptied, and node 6 leaves node 2, as the layout has it; of
	// shard 0, node 4 or 8 leave two such: never node 5
	OffLayout emptied;
	emptied.lacks = 1;
	p[6].storage = nullptr;
	p[1].storage = &emptied;
	const int32_t goes = to_vacant_shards(l, p)[3];
	CHECK(goes == 4 || goes == 8 || goes == 6);
	// only those of shard 1 to spare: node 5 all the same
	for (int x : { 4, 8, 6 })
		p[(size_t)x].shard = -1;
	CHECK(to_vacant_shards(l, p) == (std::vector<int32_t>{ -1, -1, -1, 5 }));
	// nobody to spare: nobody
	p[5].shard = -1;
	CHECK(to_vacant_shards(l, p) == (std::vector<int32_t>(4, -1)));
}

// a node to spare gone, one that was matched, the shard it was to go to takes another, and few of the other pairs change
TEST(vacancies_change_little_with_a_node)
{
	const Layout l = block_layout(8, 4, 100, 2);
	Rng r{ 11 };
	for (int k = 0; k < 50; k++) {
		const std::vector<Placed> p = homes(l, r, 40);
		const std::vector<int32_t> to = to_vacant_shards(l, p);
		// with one node to spare fewer, and it matched, those before it in the order stay as they are: the matching changes
		// only from the pair that is gone on
		std::vector<int32_t> matched;
		for (int32_t x : to)
			if (x >= 0)
				matched.push_back(x);
		if (matched.empty())
			continue;
		std::vector<Placed> less = p;
		const int32_t without = matched[(size_t)r.below((int)matched.size())];
		less[(size_t)without].shard = -1;
		const std::vector<int32_t> then = to_vacant_shards(l, less);
		int changed = 0;
		for (int q = 0; q < l.S; q++)
			changed += to[(size_t)q] >= 0 && to[(size_t)q] != without && then[(size_t)q] != to[(size_t)q];
		CHECK(std::find(then.begin(), then.end(), without) == then.end());
		CHECK(changed <= 6, std::format("{} of {} pairs changed", changed, matched.size()));
	}
}

// a layout of 320 shards and 1601 nodes, three quarters of them gone at once: the shards vacant are all filled, and two
// nodes that differ in whether one node is there agree in nearly all
TEST(vacancies_at_scale)
{
	const Layout l = block_layout(20, 16, 1601, 5);
	Rng r{ 3 };
	std::vector<Placed> p = homes(l, r, 25);
	const Counts c = counts(l, p);
	CHECK(c.there >= l.S && c.vacant > 50);
	const std::vector<int32_t> to = to_vacant_shards(l, p);
	CHECK(std::count_if(to.begin(), to.end(), [](int32_t x) { return x >= 0; }) == c.vacant);
	int x = 0;
	while (p[(size_t)x].shard < 0)
		x++;
	p[(size_t)x].shard = -1;	// (one lowest of its shard: another shard may be vacant for it)
	const std::vector<int32_t> then = to_vacant_shards(l, p);
	int same = 0;
	for (int q = 0; q < l.S; q++)
		same += to[(size_t)q] >= 0 && to[(size_t)q] == then[(size_t)q];
	CHECK(same >= c.vacant * 9 / 10, std::format("{} of {} the same", same, c.vacant));
}
