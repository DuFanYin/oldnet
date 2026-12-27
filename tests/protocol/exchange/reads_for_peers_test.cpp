// Tests of what a node reads from its storage for others (protocol/exchange/reads_for_peers.h).
#include <algorithm>
#include <cstdint>
#include <format>
#include <memory>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/exchange/reads_for_peers.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId request{ 9, 1 };
constexpr size_t max_value_bytes = 10000;  // the bytes of the longest value read
constexpr uint64_t retention = 100;        // how long a value is held after its last piece left

ValueName value_name(int32_t k) { return stage_output_name(request, 0, k); }
ValueName range_name(int32_t k) { return weights_name(1, k); }

ReadsForPeers::Bytes make_bytes(size_t n) { return std::make_shared<const std::vector<char>>(n, 'a'); }

// The reads that start now.
struct StartedReads {
	std::vector<ValueName> names;
	void update(ReadsForPeers &reads_for_peers)
	{
		names.clear();
		reads_for_peers.start_reads_that_fit([&](const ValueName &name, Priority, uint64_t) {
			names.push_back(name);
			return true;
		});
	}
};

}  // namespace

// Three of the longest values are read at once, in the order they were first asked for. The fourth starts when one of
// them is dropped, which is at once if nothing of it was given. A read that is refused takes no room.
TEST(reads_for_peers_reads_three_of_the_longest_values_at_once_first_asked_first)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes, arrived);
	StartedReads started;
	for (int32_t k : { 5, 3, 7, 9, 1 })
		reads_for_peers.request_read(value_name(k), Priority::step, 10);
	reads_for_peers.request_read(value_name(3), Priority::step, 50);
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(5), value_name(3), value_name(7) }));
	started.update(reads_for_peers);
	CHECK(started.names.empty());
	reads_for_peers.finish_read(value_name(5), make_bytes(max_value_bytes), 60);
	started.update(reads_for_peers);
	CHECK(started.names.empty());
	reads_for_peers.drop_unused(60, retention, 0);
	std::vector<ValueName> offered;
	reads_for_peers.start_reads_that_fit([&](const ValueName &name, Priority, uint64_t asked) {
		offered.push_back(name);
		return name != value_name(9) && asked == 10;
	});
	CHECK(offered == (std::vector<ValueName>{ value_name(9), value_name(1) }));
	// A read that failed is started again when the value is asked for again.
	reads_for_peers.fail_read(value_name(1));
	reads_for_peers.request_read(value_name(1), Priority::step, 70);
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(1) }) && !reads_for_peers.has_bytes(value_name(1)));
}

// Of short values, as many are read as fit in the room of three of the longest, and never more, though each is held a
// while after it was sent. When those are dropped, the others are read.
TEST(reads_for_peers_fills_the_quota_with_short_values)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes, arrived);
	for (int32_t k = 0; k < 100; k++)
		reads_for_peers.request_read(value_name(k), Priority::background, 10);
	const size_t size = 800, room = 3 * (max_value_bytes + value_overhead_bytes);
	std::vector<ValueName> all;
	uint64_t max_held = 0;
	const auto reads_all = [&](uint64_t now) {
		for (StartedReads started;;) {
			started.update(reads_for_peers);
			if (started.names.empty())
				break;
			CHECK(started.names.size() <= 3);
			for (const ValueName &name : started.names) {
				reads_for_peers.finish_read(name, make_bytes(size), now);
				reads_for_peers.record_provided(name, Priority::background, now);
				all.push_back(name);
			}
			max_held = std::max(max_held, reads_for_peers.memory_bytes());
		}
	};
	reads_all(20);
	const size_t first_count = all.size();
	CHECK(first_count > 8 && first_count * (size + value_overhead_bytes) <= room &&
			(first_count + 1) * (size + value_overhead_bytes) + max_value_bytes > room - max_value_bytes,
		std::format("{} at once", first_count));
	for (uint64_t now = 20 + retention + 1; all.size() < 100 && now < 100 * retention; now += retention + 1) {
		reads_for_peers.drop_unused(now, retention, 0);
		reads_all(now);
	}
	CHECK(all.size() == 100 && all.front() == value_name(0) && all.back() == value_name(99) && max_held <= room);
}

// Extra copies have a quota of their own, and are read only when nothing else waits. A value that is asked for at both
// priorities is read once and held for both.
TEST(reads_for_peers_reads_an_extra_copy_only_when_nothing_else_waits)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes, arrived);
	StartedReads started;
	for (int32_t k : { 5, 6, 7, 8 })
		reads_for_peers.request_read(range_name(k), Priority::extra_copy, 10);
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ range_name(5), range_name(6), range_name(7) }));
	for (int32_t k : { 1, 2, 3, 4 })
		reads_for_peers.request_read(range_name(k), Priority::background, 10);
	reads_for_peers.request_read(range_name(8), Priority::background, 20);
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ range_name(1), range_name(2), range_name(3) }));
	reads_for_peers.request_read(range_name(9), Priority::extra_copy, 20);
	reads_for_peers.finish_read(range_name(5), make_bytes(max_value_bytes), 30);
	reads_for_peers.drop_unused(30, retention, 0);
	started.update(reads_for_peers);
	CHECK(started.names.empty());  // two reads of a higher priority wait
	for (int32_t k : { 1, 2 })
		reads_for_peers.finish_read(range_name(k), make_bytes(max_value_bytes), 40);
	reads_for_peers.drop_unused(40, retention, 0);
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ range_name(4), range_name(8) }));
	reads_for_peers.finish_read(range_name(8), make_bytes(max_value_bytes), 50);  // read once, for both
	CHECK(reads_for_peers.find_bytes(range_name(8), Priority::background) &&
		reads_for_peers.find_bytes(range_name(8), Priority::extra_copy) &&
		ChangeList::take(arrived).back() == range_name(8));
}

// Each priority has a quota of its own: a full one does not keep a value of another from being read.
TEST(reads_for_peers_a_full_quota_does_not_block_another_priority)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes, arrived);
	StartedReads started;
	for (int32_t k = 0; k < 5; k++)
		reads_for_peers.request_read(range_name(k), Priority::background, 10);
	started.update(reads_for_peers);
	CHECK(started.names.size() == 3);
	for (int32_t k = 0; k < 4; k++)
		reads_for_peers.request_read(value_name(k), Priority::step, 20);
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(0), value_name(1), value_name(2) }));
}

// What is read for a priority is given only to its askers. An extra copy whose pieces still wait on the uplink does not
// take the room of the same value read for another priority.
TEST(reads_for_peers_holds_a_value_for_each_priority_apart)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes, arrived);
	StartedReads started;
	for (int32_t k : { 0, 1, 2, 3 })
		reads_for_peers.request_read(range_name(k), Priority::background, 10);
	reads_for_peers.request_read(range_name(0), Priority::extra_copy, 10);
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ range_name(0), range_name(1), range_name(2) }));
	for (int32_t k : { 0, 1, 2 }) {
		reads_for_peers.finish_read(range_name(k), make_bytes(max_value_bytes), 20);
		reads_for_peers.record_provided(range_name(k), Priority::background, 20);
	}
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background) &&
		!reads_for_peers.find_bytes(range_name(0), Priority::extra_copy));
	reads_for_peers.drop_unused(21 + retention, retention, 0);
	started.update(reads_for_peers);  // the fourth, and then the extra copy
	CHECK(started.names == (std::vector<ValueName>{ range_name(3), range_name(0) }));
	reads_for_peers.finish_read(range_name(0), make_bytes(max_value_bytes), 200);
	const ReadsForPeers::Bytes shared_bytes = reads_for_peers.find_bytes(range_name(0), Priority::extra_copy);
	reads_for_peers.record_provided(range_name(0), Priority::extra_copy, 200);
	reads_for_peers.request_read(range_name(0), Priority::background, 200);
	started.update(reads_for_peers);
	CHECK(shared_bytes && started.names == (std::vector<ValueName>{ range_name(0) }) &&
		!reads_for_peers.find_bytes(range_name(0), Priority::background));
	// The same when one read serves both: the extra copy is still held while its pieces wait on the uplink.
	std::vector<ValueName> arrived_together;
	ReadsForPeers served_together(max_value_bytes, arrived_together);
	for (Priority priority : { Priority::background, Priority::extra_copy })
		served_together.request_read(range_name(8), priority, 0);
	started.update(served_together);
	served_together.finish_read(range_name(8), make_bytes(max_value_bytes), 10);
	served_together.record_provided(range_name(8), Priority::background, 10);
	const ReadsForPeers::Bytes extra_copy_bytes = served_together.find_bytes(range_name(8), Priority::extra_copy);
	served_together.record_provided(range_name(8), Priority::extra_copy, 50);
	served_together.drop_unused(11 + retention, retention, 0);
	CHECK(started.names == (std::vector<ValueName>{ range_name(8) }) && extra_copy_bytes &&
		!served_together.find_bytes(range_name(8), Priority::background) &&
		served_together.find_bytes(range_name(8), Priority::extra_copy));
}

// A value is held while pieces of it wait on the uplink (they share its bytes), and for `retention` after they were
// last found waiting or a piece was last given. The next scan then drops it. Scans run at most once per interval.
TEST(reads_for_peers_holds_a_value_for_a_while_after_its_last_piece_left)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes, arrived);
	StartedReads started;
	reads_for_peers.request_read(range_name(0), Priority::background, 0);
	started.update(reads_for_peers);
	reads_for_peers.finish_read(range_name(0), make_bytes(100), 10);
	CHECK(ChangeList::take(arrived) == (std::vector<ValueName>{ range_name(0) }) &&
		ChangeList::take(arrived).empty() && reads_for_peers.memory_bytes() == 100);
	{
		const ReadsForPeers::Bytes shared_bytes =
			reads_for_peers.find_bytes(range_name(0), Priority::background);
		reads_for_peers.record_provided(range_name(0), Priority::background, 20);
		reads_for_peers.drop_unused(1000, retention, 0);
		CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	}
	reads_for_peers.drop_unused(1000 + retention, retention, 0);
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.record_provided(range_name(0), Priority::background, 1050);  // asked for again
	reads_for_peers.drop_unused(1050 + retention, retention, 0);
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.drop_unused(1051 + retention, retention, 0);
	CHECK(!reads_for_peers.find_bytes(range_name(0), Priority::background) && reads_for_peers.memory_bytes() == 0);
	// With a scan every 25: a piece that one scan found waiting may have left just after it.
	reads_for_peers.request_read(range_name(0), Priority::background, 2000);
	started.update(reads_for_peers);
	CHECK(started.names.size() == 1);
	reads_for_peers.finish_read(range_name(0), make_bytes(100), 2000);
	reads_for_peers.record_provided(range_name(0), Priority::background, 2000);
	reads_for_peers.drop_unused(2000 + retention + 25, retention, 25);
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.drop_unused(2000 + retention + 49, retention, 25);  // less than 25 after the last scan
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.drop_unused(2000 + retention + 50, retention, 25);
	CHECK(!reads_for_peers.find_bytes(range_name(0), Priority::background));
}
