// Tests of StoredObjects: what a storage holds whole, and what is pulled into it range by range. Weights, tables and
// snapshots go the same way.
#include <cstdint>
#include <vector>

#include "protocol/serving/stored_objects.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::held_snapshot_steps;
using lane_fixture::snapshot_bytes;
using lane_fixture::SnapshotLane;

namespace {

// The numbers of the ranges to ask for now.
std::vector<int32_t> missing_ranges(const StoredObjects &stored_objects, const ValueName &object, int max_ranges)
{
	std::vector<int32_t> ranges;
	for (const ValueName &name : stored_objects.ranges_to_fetch(*stored_objects.find_pull(object), max_ranges))
		ranges.push_back(name.range());
	return ranges;
}

}  // namespace

// While two ranges wait to be written, a range that arrives makes no room for a new one, and no range on its way is
// given up. A range that is written makes room for one. What a pull that is given up handed to the storage is in memory
// until the storage has written it.
TEST(stored_objects_no_new_range_is_asked_for_while_two_wait_to_be_written)
{
	SnapshotLane node;
	StoredObjects &stored_objects = node.stored_objects;
	for (const ValueName &object : { weights_name(2, 0), tables_name(1, 0), node.snapshot(1, 1) }) {
		stored_objects.start_pull(object, 10 * node.group_config.range_bytes);
		const auto missing = [&] { return missing_ranges(stored_objects, object, 4); };
		const auto write = [&](int32_t range) {
			stored_objects.write_range(
				range_name(object, range), std::vector<char>(8), Priority::background);
		};
		const auto finish_write = [&](int32_t range) {
			stored_objects.record_range_written(node.storage.written(range_name(object, range)));
		};
		CHECK(missing() == (std::vector<int32_t>{ 0, 1, 2, 3 }));
		write(0);  // one waits to be written: a new one is asked
		CHECK(missing() == (std::vector<int32_t>{ 1, 2, 3, 4 }));
		write(1);  // two wait: no new one
		CHECK(missing() == (std::vector<int32_t>{ 2, 3, 4 }));
		write(3);
		CHECK(missing() == (std::vector<int32_t>{ 2, 4 }));
		CHECK(stored_objects.unwritten_bytes() == 3 * node.group_config.range_bytes);
		finish_write(0);  // one is written: a new one is asked
		CHECK(missing() == (std::vector<int32_t>{ 2, 4, 5 }));
		stored_objects.give_up_pull(object);
		CHECK(!stored_objects.find_pull(object) && node.storage.given_up_objects.back() == object);
		CHECK(stored_objects.unwritten_bytes() == 2 * node.group_config.range_bytes);
		finish_write(1);
		finish_write(3);
		CHECK(stored_objects.unwritten_bytes() == 0);
	}
}

// The storage's answers for the ranges of a pull that was given up are not of a pull of the same object that was begun
// since: what the first one wrote is dropped, so the second fetches those ranges again. Until the storage answers, they
// take the room of ranges that wait to be written.
TEST(stored_objects_a_pull_begun_again_fetches_what_the_one_given_up_wrote)
{
	SnapshotLane node;
	StoredObjects &stored_objects = node.stored_objects;
	const ValueName object = node.snapshot(1, 1);
	const uint64_t range_bytes = node.group_config.range_bytes;
	const auto missing = [&] { return missing_ranges(stored_objects, object, 4); };
	const auto write = [&](int32_t range) {
		stored_objects.write_range(range_name(object, range), std::vector<char>(8), Priority::background);
	};
	stored_objects.start_pull(object, 4 * range_bytes);
	for (int32_t range : { 0, 1, 2 })
		write(range);
	const std::vector<RangeWritten> of_first = node.storage.writes;
	stored_objects.record_range_written(of_first[0]);
	stored_objects.give_up_pull(object);
	stored_objects.start_pull(object, 4 * range_bytes);
	// two ranges of the first pull wait to be written: one of them takes the room of a new range
	CHECK(stored_objects.unwritten_bytes() == 2 * range_bytes && missing() == (std::vector<int32_t>{ 0, 1, 2 }));
	stored_objects.record_range_written(of_first[1]);
	CHECK(stored_objects.unwritten_bytes() == range_bytes && missing() == (std::vector<int32_t>{ 0, 1, 2, 3 }),
		"range 1 was written by the pull given up: it is fetched again");
	write(1);
	stored_objects.record_range_written(of_first[2]);
	CHECK(missing() == (std::vector<int32_t>{ 0, 2, 3 }) && !stored_objects.holds(object));
	for (int32_t range : { 0, 2, 3 })
		write(range);
	for (int32_t range : { 0, 1, 2, 3 })
		stored_objects.record_range_written(node.storage.written(range_name(object, range)));
	CHECK(stored_objects.holds(object) && stored_objects.unwritten_bytes() == 0 &&
		node.storage.stored_objects == std::vector{ object });
}

TEST(stored_objects_one_pulled_is_held_once_every_range_is_written)
{
	SnapshotLane node;
	StoredObjects &stored_objects = node.stored_objects;
	const ValueName whole = node.snapshot(1, 1);
	stored_objects.start_pull(whole, snapshot_bytes);
	stored_objects.write_range(node.snapshot(1, 1, 1), std::vector<char>(10), Priority::background);
	stored_objects.write_range(
		node.snapshot(0, 1, 0), std::vector<char>(10), Priority::background);  // of another object: not taken
	stored_objects.write_range(
		node.snapshot(1, 1, 1), std::vector<char>(10), Priority::background);  // a second time: not taken
	CHECK(node.storage.writes.size() == 1 && node.storage.writes[0].range == node.snapshot(1, 1, 1));
	stored_objects.record_range_written(node.storage.writes[0]);
	CHECK(!stored_objects.holds(whole) && node.storage.stored_objects.empty());
	stored_objects.start_pull(whole, snapshot_bytes);  // started again, it goes on
	CHECK(missing_ranges(stored_objects, whole, 8) == std::vector<int32_t>{ 0 });
	stored_objects.write_range(whole, std::vector<char>(10), Priority::background);
	stored_objects.record_range_written(node.storage.writes.back());
	CHECK(stored_objects.holds(node.snapshot(1, 1, 1)) && stored_objects.bytes_of(whole) == snapshot_bytes &&
		node.storage.stored_objects == std::vector{ whole } && !stored_objects.find_pull(whole));
	// nothing is left to give up
	stored_objects.give_up_pull(whole);
	CHECK(node.storage.given_up_objects.empty() && stored_objects.holds(whole));
}

// What the other nodes are told of is the weights and the tables alone, so a snapshot changes only the other version.
TEST(stored_objects_versions_grow_with_what_is_held)
{
	SnapshotLane node;
	StoredObjects &stored_objects = node.stored_objects;
	stored_objects.restore({ 0 }, { 0 }, { StoredSnapshot{ .snapshot = node.snapshot(0, 1), .bytes = 100 } });
	CHECK(stored_objects.version() == 0 && stored_objects.weights_and_tables_version() == 0);
	CHECK(stored_objects.holds(weights_name(0, 3)) && stored_objects.holds(tables_name(0, 0)) &&
		!stored_objects.holds(weights_name(1, 0)) && stored_objects.bytes_of(node.snapshot(0, 1)) == 100);
	stored_objects.record_stored(node.snapshot(0, 1), 200);  // it is held already
	CHECK(stored_objects.version() == 0 && stored_objects.bytes_of(node.snapshot(0, 1)) == 100);
	stored_objects.record_stored(node.snapshot(0, 3), 200);
	CHECK(stored_objects.version() == 1 && stored_objects.weights_and_tables_version() == 0);
	stored_objects.record_stored(weights_name(1, 0), 10);
	CHECK(stored_objects.version() == 2 && stored_objects.weights_and_tables_version() == 1);
	stored_objects.drop_snapshot(node.snapshot(0, 1));
	stored_objects.drop_snapshot(node.snapshot(0, 1));  // it is gone already
	CHECK(stored_objects.version() == 3 && stored_objects.weights_and_tables_version() == 1);
	CHECK(node.storage.dropped_objects == std::vector{ node.snapshot(0, 1) });
}

// Of a request on a shard: the steps of the snapshots held, and the step of the one being pulled.
TEST(stored_objects_tell_the_snapshots_of_a_request_on_a_shard)
{
	SnapshotLane node;
	StoredObjects &stored_objects = node.stored_objects;
	stored_objects.record_stored(node.snapshot(0, 3), 200);
	stored_objects.record_stored(node.snapshot(0, 1), 100);
	stored_objects.record_stored(node.snapshot(1, 1), 300);
	stored_objects.record_stored(snapshot_name(RequestId{ 6, 1 }, 0, 5, 0), 100);
	CHECK(held_snapshot_steps(stored_objects, node.request, 0) == (std::vector<int32_t>{ 1, 3 }));
	CHECK(held_snapshot_steps(stored_objects, node.request, 2).empty());
	// They are held apart from the weights and tables, and found by name as those are.
	CHECK(stored_objects.held().size() == 2 && stored_objects.held_snapshots().size() == 3);
	CHECK(stored_objects.holds(node.snapshot(0, 3)) && stored_objects.bytes_of(node.snapshot(0, 3)) == 200 &&
		!stored_objects.holds(node.snapshot(0, 5)) && stored_objects.bytes_of(node.snapshot(1, 3)) == 0);
	CHECK(stored_objects.pulled_snapshot_step(node.request, 1) == no_step);
	stored_objects.start_pull(node.snapshot(1, 3), snapshot_bytes);
	CHECK(stored_objects.pulled_snapshot_step(node.request, 1) == 3 &&
		stored_objects.pulled_snapshot_step(node.request, 0) == no_step);
	stored_objects.give_up_pull(node.snapshot(1, 3));
	CHECK(stored_objects.pulled_snapshot_step(node.request, 1) == no_step);
	// Dropped one by one; a request's last on a shard takes the group with it.
	const uint64_t version = stored_objects.version();
	stored_objects.drop_snapshot(node.snapshot(0, 1));
	stored_objects.drop_snapshot(node.snapshot(0, 1));
	CHECK(held_snapshot_steps(stored_objects, node.request, 0) == (std::vector<int32_t>{ 3 }) &&
		stored_objects.version() == version + 1);
	stored_objects.drop_snapshot(node.snapshot(0, 3));
	CHECK(stored_objects.held_snapshots().size() == 2 && !stored_objects.holds(node.snapshot(0, 3)) &&
		stored_objects.weights_and_tables_version() == 0);
}
