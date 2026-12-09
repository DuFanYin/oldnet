// Unit tests of the protocol core's pure parts (the design notes, section 3.6). Exits 1 on
// the first failure.
#include <cstdio>
#include <cstdlib>

#include "swarm/core/view.h"

static int checks = 0;

#define CHECK(c)                                                                     \
	do {                                                                         \
		checks++;                                                            \
		if (!(c)) {                                                          \
			fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
			exit(1);                                                     \
		}                                                                    \
	} while (0)

static Entry entry(uint32_t gen, int by, std::vector<int> members, bool loading = false)
{
	Entry e;
	e.gen = gen;
	e.by = by;
	e.members = std::move(members);
	e.loading = loading;
	return e;
}

static void test_order()
{
	CHECK(entry(2, 0, {}).newer_than(entry(1, 9, {})));	// generation first
	CHECK(!entry(1, 9, {}).newer_than(entry(2, 0, {})));
	CHECK(entry(2, 5, {}).newer_than(entry(2, 3, {})));	// then the writer
	CHECK(!entry(2, 3, {}).newer_than(entry(2, 5, {})));
	CHECK(!entry(2, 3, {}).newer_than(entry(2, 3, {})));	// not newer than itself
	CHECK(entry(1, 0, {}).newer_than(entry(1, -1, {})));	// anything written beats the layout's
}

static void test_layout_and_view()
{
	const Layout lay = split_layout(3, 4, 2, 5, 3, 8);	// 12 seats, 24 + 5 nodes
	CHECK(lay.S == 12 && lay.N == 29 && lay.G() == 3);
	CHECK(lay.start[0] == 0 && lay.start[13] == 1 && lay.start[24] == -1);
	CHECK(lay.links[0].next == 4 && lay.links[8].next == -1 && lay.links[0].followers.size() == 3);
	CHECK(lay.links[2].follower && !lay.links[4].follower);
	CHECK(lay.stores[11].count(11) && lay.stores[11].count(0) && lay.stores[11].count(1));
	CHECK(lay.leaf[7] == 0 && lay.leaf[8] == 1);
	View v;
	v.init(lay);
	CHECK(v.seat[1].members == std::vector<int>({ 1, 13 }) && v.seat[1].primary() == 1);
	CHECK(v.where[13] == 1 && v.where[25] == -1);
	CHECK(v.storers(0) == std::vector<int>({ 0, 10, 11, 12, 22, 23, 24 }));	// n mod 12 in {0, 11, 10}
}

static void test_adopt()
{
	const Layout lay = split_layout(1, 2, 2, 2, 2, 0);	// seats 0, 1; nodes 0-3 hold them, 4-5 idle
	View v;
	v.init(lay);
	CHECK(!v.adopt(0, v.seat[0]));				// the same entry: not newer
	CHECK(v.adopt(0, entry(2, 2, { 2 })));			// node 2 took seat 0 over
	CHECK(v.seat[0].primary() == 2 && v.where[0] == -1 && v.where[2] == 0);
	CHECK(!v.adopt(0, entry(2, 0, { 0, 2 })));		// a lower writer of the same generation loses
	CHECK(v.adopt(0, entry(2, 3, { 3 })));			// a higher one wins
	CHECK(v.where[2] == -1 && v.where[3] == 0);
	CHECK(v.adopt(0, entry(3, 4, { 4 }, true)) && v.seat[0].loading && v.where[4] == 0);
	CHECK(!v.adopt(5, entry(9, 9, {})) && !v.adopt(-1, entry(9, 9, {})));	// no such seat
	// two seats' entries listing one node: where it was listed last
	CHECK(v.adopt(1, entry(2, 3, { 1, 3 })));
	CHECK(v.where[3] == 1);
}

static void test_wire()
{
	const Entry e = entry(7, 12, { 12, 3, 40 }, true);
	const std::vector<char> d = pack_entry(9, e);
	int q = -1;
	Entry back;
	size_t used = 0;
	CHECK(unpack_entry(d.data(), d.size(), q, back, &used));
	CHECK(q == 9 && back == e && used == d.size());
	CHECK(!unpack_entry(d.data(), d.size() - 1, q, back));	// cut short
	CHECK(!unpack_entry(d.data(), 3, q, back));
}

// the one rule of recovery: an entry against what its members said
static void test_assess()
{
	const Said D = Said::doing, O = Said::out, U = Said::unknown;
	const Entry e = entry(4, 1, { 1, 2, 3 });
	CHECK(assess(e, { D, D, D }).what == Found::same);
	CHECK(assess(e, { D, U, D }).what == Found::same);		// nothing known to be wrong
	Found f = assess(e, { D, O, D });				// the primary drops a copy
	CHECK(f.what == Found::fix && f.e.members == std::vector<int>({ 1, 3 }));
	f = assess(e, { D, O, U });					// ... and keeps one it cannot ask
	CHECK(f.what == Found::fix && f.e.members == std::vector<int>({ 1, 3 }));
	f = assess(e, { O, D, D });					// the first copy takes over
	CHECK(f.what == Found::fix && f.e.members == std::vector<int>({ 2, 3 }));
	f = assess(e, { O, O, D });					// ... the first one doing the seat
	CHECK(f.what == Found::fix && f.e.members == std::vector<int>({ 3 }));
	f = assess(e, { O, U, D });					// ... with the one that cannot be asked
	CHECK(f.what == Found::fix && f.e.members == std::vector<int>({ 3, 2 }));
	CHECK(assess(e, { U, D, D }).what == Found::wait);		// no primary replaced without evidence
	CHECK(assess(e, { U, O, O }).what == Found::wait);
	CHECK(assess(e, { O, U, O }).what == Found::wait);		// not lost while one cannot be asked
	CHECK(assess(e, { O, O, O }).what == Found::lost);
	CHECK(assess(entry(5, 2, {}), {}).what == Found::lost);		// a claimer gave up: nobody listed
	const Entry l = entry(6, 9, { 9 }, true);			// claimed, its share being read
	CHECK(assess(l, { D }).what == Found::same && assess(l, { O }).what == Found::lost &&
	      assess(l, { U }).what == Found::wait);
	f = assess(e, { O, D, O });
	CHECK(f.e.gen == e.gen && f.e.by == e.by);			// the writer sets those (Membership::write)
}

int main()
{
	test_assess();
	test_order();
	test_layout_and_view();
	test_adopt();
	test_wire();
	printf("core-tests: %d checks passed\n", checks);
	return 0;
}
