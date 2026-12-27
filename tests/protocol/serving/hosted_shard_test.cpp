// Tests of HostedShard: what a node pulls into its storage, and in which order.
#include <set>
#include <vector>

#include "protocol/serving/hosted_shard.h"
#include "tests/check.h"

using namespace protocol;

namespace {

// a storage that records which objects it was told it holds
struct Store : NodeStorage {
	std::vector<ValueName> stored_objects;
	void mark_object_stored(const ValueName &object) override { stored_objects.push_back(object); }
};

// each shard's weights and each stage's tables are one range
GroupConfig make_group_config(const Layout &layout)
{
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	for (int stage = 0; stage < layout.G; stage++) {
		group_config.model.stages[(size_t)stage].weights_bytes = group_config.range_bytes;
		group_config.model.stages[(size_t)stage].tables_bytes =
			layout.reads_tables(stage) ? group_config.range_bytes : 0;
	}
	return group_config;
}

// Pulls until there is nothing left to pull, writing each range as soon as it is asked for. Returns the objects in
// order, first the one that was being pulled already.
std::vector<ValueName> finish_pulls(HostedShard &hosted_shard, Store &storage)
{
	std::vector<ValueName> objects;
	for (int i = 0; i < 64 && (hosted_shard.pull_progress() || hosted_shard.start_pull()); i++) {
		objects.push_back(hosted_shard.pull_progress()->object);
		for (const ValueName &range : hosted_shard.ranges_to_fetch(64)) {
			hosted_shard.write_range(range, std::vector<char>(8), storage);
			hosted_shard.mark_range_written(range, storage);
		}
	}
	return objects;
}

}  // namespace

// A node on its home shard, with an empty storage, pulls that shard, then the other shards of its block, then its
// stage's tables.
TEST(hosted_shard_pulls_its_shard_then_its_block_then_its_tables)
{
	const Layout layout = make_block_layout(3, 3, 22, 3);  // node 0 stores shards 0 to 2 and stage 0's tables
	const GroupConfig group_config = make_group_config(layout);
	Store storage;
	const Env env{ 0, layout, group_config, Timing{}, 0 };
	HostedShard hosted_shard(env);
	hosted_shard.move_to_shard(0);
	CHECK(finish_pulls(hosted_shard, storage) ==
		(std::vector<ValueName>{
			weights_name(0, 0), weights_name(1, 0), weights_name(2, 0), tables_name(0, 0) }));
	CHECK(hosted_shard.stored_shards() == (std::set<int32_t>{ 0, 1, 2 }) &&
		hosted_shard.stored_tables() == std::set<int32_t>{ 0 } &&
		hosted_shard.storage_diff() == StorageDiff{} && storage.stored_objects.size() == 4 &&
		!hosted_shard.start_pull());
	// a storage that holds everything the layout assigns to it pulls nothing
	const Env env_whole{ 0, layout, group_config, Timing{}, 0 };
	HostedShard whole(env_whole);
	whole.move_to_shard(0);
	whole.restore({ 0, 1, 2 }, { 0 });
	CHECK(!whole.start_pull() && !whole.pull_progress());
}

// A block over two stages that both read tables. The current shard comes first, then the other shards by number, then
// the tables, those of the node's stage first. A node on no shard pulls the shards and then the tables by number. A
// node that moves to another shard pulls that one first, and begins the interrupted shard again.
TEST(hosted_shard_pulls_the_current_shard_before_all_others)
{
	Layout layout = make_block_layout(3, 2, 6, 3);  // node 2 (home shard 2, on stage 1) stores shards 0 to 2
	layout.table_stages = { 0, 1 };                 // so node 2 stores both stages' tables
	const GroupConfig group_config = make_group_config(layout);
	Store storage;
	const Env env_on_shard{ 2, layout, group_config, Timing{}, 0 };
	HostedShard on_shard(env_on_shard);
	on_shard.move_to_shard(2);
	CHECK(finish_pulls(on_shard, storage) ==
		(std::vector<ValueName>{ weights_name(2, 0), weights_name(0, 0), weights_name(1, 0), tables_name(1, 0),
			tables_name(0, 0) }));
	CHECK(on_shard.storage_diff() == StorageDiff{});
	const Env env_on_no_shard{ 2, layout, group_config, Timing{}, 0 };
	HostedShard on_no_shard(env_on_no_shard);  // on no shard
	CHECK(finish_pulls(on_no_shard, storage) ==
		(std::vector<ValueName>{ weights_name(0, 0), weights_name(1, 0), weights_name(2, 0), tables_name(0, 0),
			tables_name(1, 0) }));
	// The node moves to shard 1 while it pulls shard 0: shard 1 comes first, then shard 0 from its start, shard 2,
	// and the tables, those of shard 1's stage first.
	const Env env_moved{ 2, layout, group_config, Timing{}, 0 };
	HostedShard moved(env_moved);
	CHECK(moved.start_pull() && moved.pull_progress()->object == weights_name(0, 0));
	moved.move_to_shard(1);
	CHECK(moved.start_pull() && moved.pull_progress()->object == weights_name(1, 0) &&
		moved.ranges_to_fetch(64).size() == 1);
	CHECK(finish_pulls(moved, storage) ==
		(std::vector<ValueName>{ weights_name(1, 0), weights_name(0, 0), weights_name(2, 0), tables_name(0, 0),
			tables_name(1, 0) }));
}

// While fewer than HostedShard::max_unwritten_ranges (two) ranges wait to be written, a range that arrives makes room
// for a new one. From then on it does not, and no range on its way is given up. Each range that is written makes room
// for one.
TEST(hosted_shard_asks_for_no_new_range_while_two_wait_to_be_written)
{
	const Layout layout = make_block_layout(1, 1, 2, 1);
	GroupConfig group_config = make_group_config(layout);
	group_config.model.stages[0].weights_bytes = 10 * group_config.range_bytes;  // ten ranges
	const Env env{ 0, layout, group_config, Timing{}, 0 };
	HostedShard hosted_shard(env);
	hosted_shard.move_to_shard(0);
	Store storage;
	CHECK(hosted_shard.start_pull() && hosted_shard.pull_progress()->object == weights_name(0, 0));
	const auto range = [](int32_t index) {
		ValueName name = weights_name(0, 0);
		name.step = index;
		return name;
	};
	const auto missing = [&] {
		std::vector<int32_t> ranges;
		for (const ValueName &name : hosted_shard.ranges_to_fetch(4))
			ranges.push_back(name.step);
		return ranges;
	};
	CHECK(missing() == (std::vector<int32_t>{ 0, 1, 2, 3 }));
	hosted_shard.write_range(
		range(0), std::vector<char>(8), storage);  // one waits to be written: a new one is asked
	CHECK(missing() == (std::vector<int32_t>{ 1, 2, 3, 4 }));
	hosted_shard.write_range(range(1), std::vector<char>(8), storage);  // two wait: no new one
	CHECK(missing() == (std::vector<int32_t>{ 2, 3, 4 }));
	hosted_shard.write_range(range(3), std::vector<char>(8), storage);
	CHECK(missing() == (std::vector<int32_t>{ 2, 4 }));
	hosted_shard.mark_range_written(range(0), storage);  // one is written: a new one is asked
	CHECK(missing() == (std::vector<int32_t>{ 2, 4, 5 }));
}
