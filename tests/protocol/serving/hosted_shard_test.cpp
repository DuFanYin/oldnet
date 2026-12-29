// Tests of HostedShard: what a node pulls into its storage, and in which order, and when it has its compute side load
// a shard.
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/serving/hosted_shard.h"
#include "tests/check.h"
#include "tests/protocol/null_storage.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;

namespace {

struct Storage : tests::NullStorage {
	std::vector<ValueName> stored_objects;
	void record_object_stored(const ValueName &object) override { stored_objects.push_back(object); }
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

// Pulls until nothing is left to pull. Returns the objects in order, first the one that was being pulled already.
std::vector<ValueName> finish_pulls(HostedShard &hosted_shard, Storage &storage)
{
	std::vector<ValueName> objects;
	for (int i = 0; i < 64 && (hosted_shard.pull_progress() || hosted_shard.start_pull()); i++) {
		objects.push_back(hosted_shard.pull_progress()->object);
		for (const ValueName &range : hosted_shard.ranges_to_fetch(64)) {
			hosted_shard.write_range(range, std::vector<char>(8), storage);
			hosted_shard.record_range_written(range, storage);
		}
	}
	return objects;
}

}  // namespace

TEST(hosted_shard_pulls_its_shard_then_its_block_then_its_tables)
{
	const Layout layout = make_block_layout(3, 3, 22, 3);  // node 0 stores shards 0 to 2 and stage 0's tables
	const GroupConfig group_config = make_group_config(layout);
	Storage storage;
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

// After the current shard come the other shards by number, then the tables, those of the node's own stage first. A node
// on no shard pulls its shards and then its tables by number. A node that moves pulls its new shard first, and starts
// the interrupted one again.
TEST(hosted_shard_pulls_the_current_shard_before_all_others)
{
	Layout layout = make_block_layout(3, 2, 6, 3);  // node 2 (home shard 2, on stage 1) stores shards 0 to 2
	layout.table_stages = { 0, 1 };                 // so node 2 stores both stages' tables
	const GroupConfig group_config = make_group_config(layout);
	Storage storage;
	const Env env_on_shard{ 2, layout, group_config, Timing{}, 0 };
	HostedShard on_shard(env_on_shard);
	on_shard.move_to_shard(2);
	CHECK(finish_pulls(on_shard, storage) ==
		(std::vector<ValueName>{ weights_name(2, 0), weights_name(0, 0), weights_name(1, 0), tables_name(1, 0),
			tables_name(0, 0) }));
	CHECK(on_shard.storage_diff() == StorageDiff{});
	const Env env_on_no_shard{ 2, layout, group_config, Timing{}, 0 };
	HostedShard on_no_shard(env_on_no_shard);
	CHECK(finish_pulls(on_no_shard, storage) ==
		(std::vector<ValueName>{ weights_name(0, 0), weights_name(1, 0), weights_name(2, 0), tables_name(0, 0),
			tables_name(1, 0) }));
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

// While two ranges wait to be written, a range that arrives makes no room for a new one, and no range on its way is
// given up. A range that is written makes room for one.
TEST(hosted_shard_asks_for_no_new_range_while_two_wait_to_be_written)
{
	const Layout layout = make_block_layout(1, 1, 2, 1);
	GroupConfig group_config = make_group_config(layout);
	group_config.model.stages[0].weights_bytes = 10 * group_config.range_bytes;  // ten ranges
	const Env env{ 0, layout, group_config, Timing{}, 0 };
	HostedShard hosted_shard(env);
	hosted_shard.move_to_shard(0);
	Storage storage;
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
	hosted_shard.record_range_written(range(0), storage);  // one is written: a new one is asked
	CHECK(missing() == (std::vector<int32_t>{ 2, 4, 5 }));
}

// A node sent to another shard while its compute side reads the weights of the one it was on does not wait for that
// read: the answer of the load that was replaced changes nothing.
TEST(hosted_shard_a_load_of_a_shard_it_has_left_is_replaced)
{
	const Layout layout = make_block_layout(3, 2, 6, 3);  // node 2 stores shards 0 to 2
	const GroupConfig group_config = make_group_config(layout);
	const Env env{ 2, layout, group_config, Timing{}, 0 };
	HostedShard hosted_shard(env);
	hosted_shard.restore(layout.assigned_shards(2), {});
	lane_fixture::Compute compute;
	hosted_shard.move_to_shard(2);
	CHECK(hosted_shard.should_load());
	hosted_shard.start_load(compute);
	const uint32_t replaced_epoch = hosted_shard.load_epoch();
	CHECK(!hosted_shard.should_load(), "its shard is being loaded");
	hosted_shard.move_to_shard(1);
	CHECK(hosted_shard.should_load(), "the load under way is of the shard that it left");
	hosted_shard.start_load(compute);
	CHECK(!hosted_shard.should_load());
	CHECK(!hosted_shard.finish_load(replaced_epoch) && !hosted_shard.is_loaded());
	CHECK(hosted_shard.finish_load(hosted_shard.load_epoch()) && hosted_shard.loaded_shard() == 1);
}
