// Tests of the layout (layout/layout.h): the stages, shards and nodes, and who stores what.
#include "tests/protocol/harness.h"

using namespace protocol;

void test_layout()
{
	const Layout lay = ring_layout(3, 4, 29, 2, 8);	// 12 shards, 29 nodes, in domains of 8
	CHECK(lay.S == 12 && lay.N == 29 && lay.G == 3 && lay.P == 4);
	CHECK(lay.home(0) == 0 && lay.home(13) == 1 && lay.home(28) == 4);
	// a client endpoint (N + n) is in its device's domain; a requester (2N on) in none
	CHECK(lay.domain_of(7) == 0 && lay.domain_of(8) == 1 && lay.domain_of(28) == 3 && lay.domain_of(29) == 0 && lay.domain_of(57) == 3 &&
	      lay.domain_of(58) == -1);
	CHECK(lay.several_domains() && lay.same_domain(8, 15) && !lay.same_domain(7, 8) && lay.same_domain(29, 0) && !lay.same_domain(58, 58));
	CHECK(lay.homes_in(1, 0) == 4 && lay.homes_in(1, 2) == 4 && lay.homes_in(1, 1) == 0);
	// what a node stores: with one domain its home shard and the next (the shards wrap around)
	const Layout one = ring_layout(3, 4, 29, 2, 0);
	CHECK(!one.several_domains() && one.domain_of(28) == 0);
	CHECK(one.stores[11] == (std::set<int>{ 11, 0 }) && one.stores[13] == (std::set<int>{ 1, 2 }));
	// in domains, along its rank the shards of the stages after its home's of which no home node is in its
	// domain: node 11 (domain 1, home 11, stage 2) not shard 3 (home node 15 in domain 1), shard 7 (nodes 7, 19:
	// domains 0, 2); node 13 (domain 1, home 1) shard 5 (nodes 5, 17)
	CHECK(lay.stores[11] == (std::set<int>{ 11, 7 }) && lay.stores[13] == (std::set<int>{ 1, 5 }));
	// a domain a replica (12 nodes): every shard has a home node in each, as with one domain
	CHECK(ring_layout(3, 4, 24, 2, 12).stores[11] == (std::set<int>{ 11, 0 }));
	// a domain a stage of a replica (4 nodes), 3 stored: the same rank's of the next two stages, each in
	// other domains; every shard stored by as many nodes
	const Layout st = ring_layout(3, 4, 24, 3, 4);
	CHECK(st.stores[5] == (std::set<int>{ 5, 9, 1 }) && st.stores[17] == (std::set<int>{ 5, 9, 1 }));
	std::vector<int> storers(st.S);
	for (int n = 0; n < st.N; n++)
		for (int q : st.stores[n])
			storers[q]++;
	CHECK(std::count(storers.begin(), storers.end(), 6) == st.S);
	// more than the stages after it give: the rest in order after its home
	CHECK(ring_layout(3, 4, 24, 4, 4).stores[5] == (std::set<int>{ 5, 9, 1, 6 }));
	// the tables: stage 0's alone unless set; a node holds those of the stages of the shards it stores, and asks the
	// nodes that hold a stage's in its order (its domain first, round from its place)
	CHECK(one.reads_tables(0) && !one.reads_tables(1) && one.holds_tables(11, 0) && one.holds_tables(13) &&
	      !one.holds_tables(5) && !one.holds_tables(7, 1) && rows_order(one, 0, 1).empty());
	CHECK(rows_order(one, 5, 0) == (std::vector<int>{ 11, 12, 13, 14, 15, 23, 24, 25, 26, 27, 0, 1, 2, 3 }));
	Layout pl = one;
	pl.table_stages = { 0, 1 };	// layer 0 on stage 0, the PLE layer on stage 1
	CHECK(pl.holds_tables(5, 1) && !pl.holds_tables(5, 0) && pl.holds_tables(7, 1) && !pl.holds_tables(8) &&
	      !pl.holds_tables(9, 2) && pl.holds_tables(3, 0) && pl.holds_tables(3, 1));
	CHECK(rows_order(pl, 4, 1) == (std::vector<int>{ 5, 6, 7, 15, 16, 17, 18, 19, 27, 28, 3 }));
	CHECK(lay.stage(7) == 1 && lay.rank(7) == 3 && lay.shard(1, 3) == 7);
	CHECK(lay.shard(3, 2) == 2 && lay.shard(-1, 2) == 10);	// the last stage and stage 0 are neighbours
	CHECK(lay.first_stage(3) && !lay.first_stage(4) && lay.last_stage(8) && !lay.last_stage(7));
	// the head's partner of stage g: the last stage's shard of rank g mod P; the shards it is the partner of
	CHECK(lay.head_from(0) == 8 && lay.head_from(1) == 9);
	CHECK(lay.head_served(8) == (std::vector<int>{ 0, 1, 2, 3 }) && lay.head_served(9) == (std::vector<int>{ 4, 5, 6, 7 }) &&
	      lay.head_served(10).empty() && lay.head_served(1).empty());
	CHECK(lay.head_serves(9, 6) && !lay.head_serves(8, 6) && !lay.head_serves(6, 9) && !lay.head_serves(9, 10));
	// the shards a shard exchanges values with: its stage's, the same rank's of the stages before and after (stage 0
	// is next to the last), and the head's: its stage's partner (here the same rank's of the next stage, or another),
	// or the shards of the stages it is the partner of
	CHECK(lay.neighbour_shards(5) == (std::vector<int>{ 1, 4, 5, 6, 7, 9 }));
	CHECK(lay.neighbour_shards(10) == (std::vector<int>{ 2, 6, 8, 9, 10, 11 }));
	CHECK(lay.neighbour_shards(1) == (std::vector<int>{ 0, 1, 2, 3, 5, 8, 9 }) && !lay.neighbours(1, 6) && !lay.neighbours(1, 10));
	CHECK(lay.neighbour_shards(8) == (std::vector<int>{ 0, 1, 2, 3, 4, 8, 9, 10, 11 }));
	CHECK(lay.neighbour_shards(9) == (std::vector<int>{ 1, 4, 5, 6, 7, 8, 9, 10, 11 }));
	// stages over ranks: a partner of several stages, every shard's neighbours as few whatever the network
	const Layout tall = ring_layout(7, 2, 14, 1, 0);
	CHECK(tall.head_served(12) == (std::vector<int>{ 0, 1, 4, 5, 8, 9 }) && tall.head_served(13) == (std::vector<int>{ 2, 3, 6, 7, 10, 11 }));
	for (int q = 0; q < tall.S; q++)
		CHECK(tall.neighbour_shards(q).size() <= (size_t)(tall.last_stage(q) ? 2 + 2 + 6 : 2 + 2 + 1));
	for (int a = 0; a < lay.S; a++)
		for (int b = 0; b < lay.S; b++) {
			const std::vector<int> na = lay.neighbour_shards(a);
			CHECK(lay.neighbours(a, b) == (std::find(na.begin(), na.end(), b) != na.end()) && lay.neighbours(a, b) == lay.neighbours(b, a));
		}
	CHECK(!lay.neighbours(-1, 0) && !lay.neighbours(0, 12));
	const Layout two = ring_layout(2, 2, 8, 2, 0);	// two stages: before and after are one; stage 0's partner, rank 0's
	CHECK(two.neighbour_shards(1) == (std::vector<int>{ 0, 1, 2, 3 }) && two.neighbour_shards(3) == (std::vector<int>{ 1, 2, 3 }) &&
	      two.neighbours(0, 2) && !two.neighbours(0, 3));
}
