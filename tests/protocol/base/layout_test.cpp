// Tests of the layout (protocol/base/layout.h).
#include <algorithm>
#include <set>
#include <vector>

#include "protocol/base/layout.h"
#include "tests/check.h"

using namespace protocol;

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

TEST(layout_a_node_stores_the_block_of_its_home)
{
	CHECK(block_starts(12, 2) == (std::vector<int>{ 0, 2, 4, 6, 8, 10, 12 }));
	CHECK(block_starts(5, 2) == (std::vector<int>{ 0, 1, 3, 5 }));
	CHECK(block_starts(320, 5).size() == 65 && block_starts(320, 5)[1] == 5);
	CHECK(block_starts(1, 3) == (std::vector<int>{ 0, 1 }));

	const Layout two_stored = make_block_layout(3, 4, 29, 2);
	CHECK(two_stored.assigned_shards_by_node[11] == (std::set<int32_t>{ 10, 11 }));
	CHECK(two_stored.assigned_shards_by_node[13] == (std::set<int32_t>{ 0, 1 }));
	CHECK(two_stored.assigned_shards(13) == two_stored.assigned_shards_by_node[13]);
	CHECK(two_stored.assigned_shards(29).empty() && two_stored.assigned_shards(-1).empty());  // not a node

	// three shards per node: each shard is stored by the six nodes whose home is in its block
	const Layout three_stored = make_block_layout(3, 4, 24, 3);
	CHECK(three_stored.assigned_shards_by_node[5] == (std::set<int32_t>{ 3, 4, 5 }));
	CHECK(three_stored.assigned_shards_by_node[17] == (std::set<int32_t>{ 3, 4, 5 }));
	std::vector<int> copies(static_cast<size_t>(three_stored.S));
	for (const std::set<int32_t> &shards : three_stored.assigned_shards_by_node)
		for (int32_t shard : shards)
			copies[static_cast<size_t>(shard)]++;
	CHECK(std::count(copies.begin(), copies.end(), 6) == three_stored.S);
}

// Only stage 0 reads tables unless set otherwise.
TEST(layout_a_node_holds_the_tables_of_its_stages)
{
	const Layout one = make_block_layout(3, 4, 29, 2);
	CHECK(one.reads_tables(0) && !one.reads_tables(1));
	CHECK(one.assigned_tables(13) == std::set<int32_t>{ 0 });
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

TEST(layout_spreads_the_gathering_shards_over_the_ranks)
{
	const Layout layout = make_block_layout(3, 4, 29, 2);
	CHECK(layout.shards_gathered_by(8) == (std::vector<int>{ 0, 1, 2, 3 }));
	CHECK(layout.shards_gathered_by(9) == (std::vector<int>{ 4, 5, 6, 7 }));
	CHECK(layout.shards_gathered_by(10).empty() && layout.shards_gathered_by(1).empty());

	// more stages than ranks: one shard gathers for several stages
	const Layout tall = make_block_layout(7, 2, 14, 1);
	CHECK(tall.shards_gathered_by(12) == (std::vector<int>{ 0, 1, 4, 5, 8, 9 }));
	CHECK(tall.shards_gathered_by(13) == (std::vector<int>{ 2, 3, 6, 7, 10, 11 }));
}

TEST(layout_reports_weights_shard_by_shard)
{
	const Layout layout = make_block_layout(3, 4, 24, 3);  // node 5 is assigned shards 3, 4 and 5
	const StorageDiff as_layout = layout.make_storage_diff(5, { 3, 4, 5 }, layout.assigned_tables(5));
	CHECK(as_layout == StorageDiff{} && as_layout.extra_shards().empty());
	const StorageDiff moved = layout.make_storage_diff(5, { 3, 5, 9, 11 }, layout.assigned_tables(5));
	CHECK(moved.missing_weights == 0b010 && moved.extra_shards() == (std::vector<int32_t>{ 9, 11 }));
	for (int32_t shard = 0; shard < layout.S; shard++) {
		CHECK(layout.stores_weights(5, as_layout, shard) == (shard == 3 || shard == 4 || shard == 5));
		CHECK(layout.stores_weights(5, moved, shard) ==
			(shard == 3 || shard == 5 || shard == 9 || shard == 11));
	}
}

TEST(layout_reports_tables_stage_by_stage)
{
	Layout two = make_block_layout(2, 1, 5, 2);  // two one-shard stages; every node stores both shards
	two.table_stages = { 0, 1 };
	CHECK(two.assigned_tables(4) == (std::set<int32_t>{ 0, 1 }));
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

TEST(layout_counts_and_numbers_the_home_nodes_of_a_shard)
{
	// Of 4 shards: two with a node more than the others; one that is nobody's home; all alike.
	for (int N : { 10, 3, 8 }) {
		Layout layout;
		layout.G = layout.P = 2;
		layout.S = 4;
		layout.N = N;
		IndexedVector<std::vector<int32_t>> homes(layout.S);
		for (int32_t node = 0; node < N; node++)
			homes[layout.home_shard(node)].push_back(node);
		for (int32_t shard = 0; shard < layout.S; shard++) {
			const int32_t count = static_cast<int32_t>(homes[shard].size());
			CHECK_EQ(layout.home_node_count(shard), count);
			for (int32_t index = 0; index < count; index++) {
				const int32_t node = homes[shard][static_cast<size_t>(index)];
				CHECK(layout.home_node(shard, index) == node && layout.home_index(node) == index);
				CHECK_EQ(layout.home_nodes_up_to(shard, node), index + 1);
				CHECK_EQ(layout.home_nodes_up_to(shard, node - 1), index);
			}
		}
		// A span's home nodes, shard by shard.
		for (int32_t first = 0; first < layout.S; first++)
			for (int32_t end = first; end <= layout.S; end++) {
				std::vector<int32_t> of_span;
				for (int32_t shard = first; shard < end; shard++)
					of_span.insert(of_span.end(), homes[shard].begin(), homes[shard].end());
				const ShardSpan span{ first, end };
				CHECK_EQ(layout.home_node_count(span), static_cast<int32_t>(of_span.size()));
				for (int32_t index = 0; index < layout.home_node_count(span); index++)
					CHECK_EQ(layout.home_node_in(span, index), of_span[static_cast<size_t>(index)]);
			}
	}
	const Layout layout = make_block_layout(3, 4, 29, 2);
	const ShardSpan stage_1 = layout.shards_of_stage(1);
	CHECK(stage_1 == (ShardSpan{ 4, 8 }) && stage_1.count() == 4);
	CHECK(stage_1.contains(4) && stage_1.contains(7) && !stage_1.contains(8) && !stage_1.contains(3));
}

TEST(layout_refuses_more_nodes_than_a_datagram_numbers)
{
	CHECK(make_block_layout(1, 1, max_nodes, 1).N == max_nodes);
	CHECK_THROWS(make_block_layout(1, 1, max_nodes + 1, 1), std::invalid_argument);
}
