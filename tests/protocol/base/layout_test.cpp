// Tests of the layout (protocol/base/layout.h): the stages, shards and nodes, and who stores what.
#include <algorithm>
#include <set>
#include <vector>

#include "protocol/base/layout.h"
#include "tests/check.h"

using namespace protocol;

// Three stages of four shards. Endpoints past the last node are requesters.
TEST(layout_numbers_stages_shards_and_endpoints)
{
	const Layout layout = make_block_layout(3, 4, 29, 2);  // 12 shards, 29 nodes
	CHECK(layout.S == 12 && layout.N == 29 && layout.G == 3 && layout.P == 4);
	CHECK(layout.is_node(0) && layout.is_node(28) && !layout.is_node(29) && !layout.is_node(-1));
	CHECK(layout.is_requester(29) && !layout.is_requester(28));
	CHECK(layout.is_shard(0) && layout.is_shard(11) && !layout.is_shard(12) && !layout.is_shard(-1));
	CHECK(layout.is_stage(0) && layout.is_stage(2) && !layout.is_stage(3) && !layout.is_stage(-1));
	CHECK(layout.home_shard(0) == 0 && layout.home_shard(13) == 1 && layout.home_shard(28) == 4);
	CHECK(layout.stage(7) == 1 && layout.rank(7) == 3 && layout.shard(1, 3) == 7);
	CHECK(layout.is_last_stage(8) && !layout.is_last_stage(7));
}

// A node stores the shards of its home's block. Blocks are consecutive shards, at most shards_per_node each, as even as
// possible.
TEST(layout_a_node_stores_the_block_of_its_home)
{
	CHECK(block_starts(12, 2) == (std::vector<int>{ 0, 2, 4, 6, 8, 10, 12 }));
	CHECK(block_starts(5, 2) == (std::vector<int>{ 0, 1, 3, 5 }));
	CHECK(block_starts(320, 5).size() == 65 && block_starts(320, 5)[1] == 5);
	CHECK(block_starts(1, 3) == (std::vector<int>{ 0, 1 }));

	const Layout two_stored = make_block_layout(3, 4, 29, 2);
	CHECK(two_stored.assigned_shards_by_node[11] == (std::set<int>{ 10, 11 }));
	CHECK(two_stored.assigned_shards_by_node[13] == (std::set<int>{ 0, 1 }));
	CHECK(two_stored.assigned_shards(13) == two_stored.assigned_shards_by_node[13]);
	CHECK(two_stored.assigned_shards(29).empty() && two_stored.assigned_shards(-1).empty());  // not a node

	// three shards per node: each shard is stored by the six nodes whose home is in its block
	const Layout three_stored = make_block_layout(3, 4, 24, 3);
	CHECK(three_stored.assigned_shards_by_node[5] == (std::set<int>{ 3, 4, 5 }));
	CHECK(three_stored.assigned_shards_by_node[17] == (std::set<int>{ 3, 4, 5 }));
	std::vector<int> copies((size_t)three_stored.S);
	for (const std::set<int> &shards : three_stored.assigned_shards_by_node)
		for (int shard : shards)
			copies[(size_t)shard]++;
	CHECK(std::count(copies.begin(), copies.end(), 6) == three_stored.S);
}

// Only stage 0 reads tables unless set otherwise. A node holds the tables of the stages whose shards it stores.
TEST(layout_a_node_holds_the_tables_of_its_stages)
{
	const Layout one = make_block_layout(3, 4, 29, 2);
	CHECK(one.reads_tables(0) && !one.reads_tables(1));
	CHECK(one.assigned_tables(13) == std::set<int>{ 0 });
	CHECK(!one.assigns_tables(11, 0) && !one.assigns_tables(7, 1));
	CHECK(one.assigned_tables(5).empty());

	Layout two = one;
	two.table_stages = { 0, 1 };  // layer 0 on stage 0, the PLE layer on stage 1
	CHECK(two.assigns_tables(3, 0) && !two.assigns_tables(3, 1));
	CHECK(!two.assigns_tables(5, 0) && two.assigns_tables(5, 1));
	CHECK(two.assigns_tables(7, 1));
	CHECK(two.assigned_tables(8).empty());
	CHECK(!two.assigns_tables(9, 2));
}

// The last-stage shard that gathers the head's partial sums of an earlier stage has rank stage mod P.
// shards_gathered_by is the inverse.
TEST(layout_spreads_the_gathering_shards_over_the_ranks)
{
	const Layout layout = make_block_layout(3, 4, 29, 2);
	CHECK(layout.head_gatherer(0) == 8 && layout.head_gatherer(1) == 9);
	CHECK(layout.shards_gathered_by(8) == (std::vector<int>{ 0, 1, 2, 3 }));
	CHECK(layout.shards_gathered_by(9) == (std::vector<int>{ 4, 5, 6, 7 }));
	CHECK(layout.shards_gathered_by(10).empty() && layout.shards_gathered_by(1).empty());

	// more stages than ranks: one shard gathers for several stages
	const Layout tall = make_block_layout(7, 2, 14, 1);
	CHECK(tall.shards_gathered_by(12) == (std::vector<int>{ 0, 1, 4, 5, 8, 9 }));
	CHECK(tall.shards_gathered_by(13) == (std::vector<int>{ 2, 3, 6, 7, 10, 11 }));
}

// A node reports the weights in its storage shard by shard: the assigned ones it lacks, and the others it holds.
TEST(layout_reports_weights_shard_by_shard)
{
	const Layout layout = make_block_layout(3, 4, 24, 3);  // node 5 is assigned shards 3, 4 and 5
	const StorageDiff as_layout = layout.make_storage_diff(5, { 3, 4, 5 }, layout.assigned_tables(5));
	CHECK(as_layout == StorageDiff{} && as_layout.extra_shards().empty());
	const StorageDiff moved = layout.make_storage_diff(5, { 3, 5, 9, 11 }, layout.assigned_tables(5));
	CHECK(moved.missing_weights == 0b010 && moved.extra_shards() == (std::vector<int32_t>{ 9, 11 }));
	for (int shard = 0; shard < layout.S; shard++) {
		CHECK(layout.stores_weights(5, as_layout, shard) == (shard == 3 || shard == 4 || shard == 5));
		CHECK(layout.stores_weights(5, moved, shard) ==
			(shard == 3 || shard == 5 || shard == 9 || shard == 11));
	}
}

// A node reports each stage's tables separately. A storage that is assigned the tables of two stages and holds only one
// of them is read that way, whichever one it is.
TEST(layout_reports_tables_stage_by_stage)
{
	Layout two = make_block_layout(2, 1, 5, 2);  // two one-shard stages; every node stores both shards
	two.table_stages = { 0, 1 };
	CHECK(two.assigned_tables(4) == (std::set<int>{ 0, 1 }));
	const StorageDiff first = two.make_storage_diff(4, { 0 }, { 0 });
	const StorageDiff second = two.make_storage_diff(4, { 0, 1 }, { 1 });
	const StorageDiff none = two.make_storage_diff(4, { 0, 1 }, {});
	const StorageDiff both = two.make_storage_diff(4, { 0, 1 }, { 0, 1 });
	CHECK(two.holds_tables(4, first, 0) && !two.holds_tables(4, first, 1));
	CHECK(!two.holds_tables(4, second, 0) && two.holds_tables(4, second, 1));
	CHECK(!two.holds_tables(4, none, 0) && !two.holds_tables(4, none, 1));
	CHECK(two.holds_tables(4, both, 0) && two.holds_tables(4, both, 1));
	CHECK(both == StorageDiff{} && !(first == second) && !(none == first) && !(none == second));

	// the same in whatever order the layout lists the stages
	Layout swapped = two;
	swapped.table_stages = { 1, 0 };
	const StorageDiff swapped_first = swapped.make_storage_diff(4, { 0, 1 }, { 0 });
	const StorageDiff swapped_second = swapped.make_storage_diff(4, { 0, 1 }, { 1 });
	CHECK(swapped.holds_tables(4, swapped_first, 0) && !swapped.holds_tables(4, swapped_first, 1));
	CHECK(!swapped.holds_tables(4, swapped_second, 0) && swapped.holds_tables(4, swapped_second, 1));

	// a storage that is assigned one stage's tables reports only on those, and holds no other stage's whatever it
	// reports
	Layout one = make_block_layout(2, 1, 5, 1);
	one.table_stages = { 0, 1 };
	const StorageDiff without_tables = one.make_storage_diff(1, { 1 }, {});
	CHECK(!one.holds_tables(1, without_tables, 1) && !one.holds_tables(1, without_tables, 0));
	CHECK(one.holds_tables(1, {}, 1) && !one.holds_tables(1, {}, 0));
	CHECK(one.make_storage_diff(1, { 1 }, { 1 }) == StorageDiff{});
	CHECK(one.make_storage_diff(1, { 1 }, { 0, 1 }) == StorageDiff{});
}
