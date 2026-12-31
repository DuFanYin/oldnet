// Tests of what a node reads from its storage for others (protocol/exchange/reads_for_peers.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <memory>
#include <vector>

#include "protocol/base/change_list.h"
#include "protocol/exchange/reads_for_peers.h"
#include "tests/check.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

const RequestId request{ 9, 1 };
constexpr size_t max_value_bytes = 10000;  // the bytes of the longest value read
constexpr ByPriority<uint64_t> max_value_bytes_of{ { max_value_bytes, max_value_bytes, max_value_bytes,
	max_value_bytes } };
constexpr uint64_t retention = 100;  // how long a value is held after its last piece left

ValueName value_name(int32_t k) { return stage_output_name(request, 0, k); }
ValueName range_name(int32_t k) { return weights_name(1, k); }

SharedBytes make_bytes(size_t n) { return share(std::vector<char>(n, 'a')); }

// The reads that start at an update.
struct StartedReads {
	std::vector<ValueName> names;
	void update(ReadsForPeers &reads_for_peers)
	{
		names.clear();
		reads_for_peers.start_reads_that_fit([&](const ValueName &name, Priority, Time) {
			names.push_back(name);
			return true;
		});
	}
};

// For how many ms a node holds a range of weights, from the scan that starts its read to the scan that lets go of it.
// The storage reads it for read_ms. Then its pieces are provided and wait on the uplink for sent_ms, sharing its
// bytes. The node scans once a tick.
uint64_t held_ms(uint64_t read_ms, uint64_t sent_ms, const Timing &timing, const Link &link)
{
	constexpr uint64_t ms = 1'000'000, start = 1000 * ms;
	const uint64_t read_end = read_ms * ms, sent_end = (read_ms + sent_ms) * ms;
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes_of, arrived);
	reads_for_peers.queue_read(range_name(0), Priority::background, at(start));
	SharedBytes on_uplink;
	bool has_arrived = false;
	for (uint64_t now = 0;; now += timing.tick_interval.ns()) {
		// what happened since the scan before, which started the read at the earliest
		if (now > 0 && !has_arrived && read_end <= now) {
			reads_for_peers.finish_read(range_name(0), make_bytes(max_value_bytes), at(start + read_end));
			reads_for_peers.record_provided(range_name(0), Priority::background, at(start + read_end));
			on_uplink = reads_for_peers.find_bytes(range_name(0), Priority::background);
			has_arrived = true;
		}
		if (sent_end <= now)
			on_uplink = nullptr;
		reads_for_peers.start_reads(
			at(start + now), timing, link, [](const ValueName &, Priority) { return true; });
		if (has_arrived && !reads_for_peers.has_bytes(range_name(0)))
			return now / ms;
	}
}

}  // namespace

// The fourth starts when one of them is dropped, which is at once if nothing of it was provided. A read that is refused
// takes no room.
TEST(reads_for_peers_reads_three_of_the_longest_values_at_once_first_asked_first)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes_of, arrived);
	StartedReads started;
	for (int32_t k : { 5, 3, 7, 9, 1 })
		reads_for_peers.queue_read(value_name(k), Priority::step, at(10));
	reads_for_peers.queue_read(value_name(3), Priority::step, at(50));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(5), value_name(3), value_name(7) }));
	started.update(reads_for_peers);
	CHECK(started.names.empty());
	reads_for_peers.finish_read(value_name(5), make_bytes(max_value_bytes), at(60));
	started.update(reads_for_peers);
	CHECK(started.names.empty());
	reads_for_peers.drop_unused(at(60), ns(retention), ns(0));
	std::vector<ValueName> offered;
	reads_for_peers.start_reads_that_fit([&](const ValueName &name, Priority, Time asked) {
		offered.push_back(name);
		return name != value_name(9) && asked == at(10);
	});
	CHECK(offered == (std::vector<ValueName>{ value_name(9), value_name(1) }));
	// A read that failed is started again when the value is asked for again.
	reads_for_peers.fail_read(value_name(1));
	reads_for_peers.queue_read(value_name(1), Priority::step, at(70));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(1) }) && !reads_for_peers.has_bytes(value_name(1)));
}

// The quota is never exceeded, though each value is held a while after it was sent. When those are dropped, the others
// are read.
TEST(reads_for_peers_fills_the_quota_with_short_values)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes_of, arrived);
	for (int32_t k = 0; k < 100; k++)
		reads_for_peers.queue_read(value_name(k), Priority::background, at(10));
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
				reads_for_peers.finish_read(name, make_bytes(size), at(now));
				reads_for_peers.record_provided(name, Priority::background, at(now));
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
		reads_for_peers.drop_unused(at(now), ns(retention), ns(0));
		reads_all(now);
	}
	CHECK(all.size() == 100 && all.front() == value_name(0) && all.back() == value_name(99) && max_held <= room);
}

// What waits for room at one priority holds up no read of another. A value being read for an extra copy is read again
// once a first copy is asked for: the storage does the extra copies last. The first read to arrive serves both.
TEST(reads_for_peers_reads_a_value_again_for_a_higher_priority)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes_of, arrived);
	StartedReads started;
	for (int32_t k : { 1, 2, 3, 4 })
		reads_for_peers.queue_read(range_name(k), Priority::background, at(10));
	reads_for_peers.queue_read(range_name(8), Priority::extra_copy, at(10));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ range_name(1), range_name(2), range_name(3), range_name(8) }));
	reads_for_peers.finish_read(range_name(1), make_bytes(max_value_bytes), at(20));
	reads_for_peers.finish_read(range_name(2), make_bytes(max_value_bytes), at(20));
	reads_for_peers.drop_unused(at(20), ns(retention), ns(0));
	reads_for_peers.queue_read(range_name(8), Priority::background, at(20));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ range_name(4), range_name(8) }));
	reads_for_peers.queue_read(range_name(4), Priority::extra_copy, at(30));  // the read under way serves it too
	started.update(reads_for_peers);
	CHECK(started.names.empty());
	ChangeList::take(arrived);
	for (int32_t k : { 8, 8, 4 })
		reads_for_peers.finish_read(range_name(k), make_bytes(max_value_bytes), at(40));
	CHECK(ChangeList::take(arrived) == (std::vector<ValueName>{ range_name(8), range_name(4) }));
	for (Priority priority : { Priority::background, Priority::extra_copy })
		CHECK(reads_for_peers.find_bytes(range_name(8), priority) &&
			reads_for_peers.find_bytes(range_name(4), priority));
}

TEST(reads_for_peers_a_full_quota_does_not_block_another_priority)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes_of, arrived);
	StartedReads started;
	for (int32_t k = 0; k < 5; k++)
		reads_for_peers.queue_read(range_name(k), Priority::background, at(10));
	started.update(reads_for_peers);
	CHECK(started.names.size() == 3);
	for (int32_t k = 0; k < 4; k++)
		reads_for_peers.queue_read(value_name(k), Priority::step, at(20));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(0), value_name(1), value_name(2) }));
}

// What a node only holds, asked for by many, fills the quota of its priority and waits long for the uplink. A value
// that the node is to give is read all the same, also if it is one of those, and counts in a quota of its own length.
TEST(reads_for_peers_reads_what_it_is_to_give_while_what_it_only_holds_fills_its_quota)
{
	std::vector<ValueName> arrived;
	constexpr size_t max_step_bytes = 4000;
	ReadsForPeers reads_for_peers(
		ByPriority<uint64_t>{ { max_step_bytes, max_step_bytes, max_value_bytes, max_value_bytes } }, arrived);
	StartedReads started;
	for (int32_t k = 0; k < 5; k++)
		reads_for_peers.queue_read(value_name(k), Priority::unpaired_step, at(10));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(0), value_name(1), value_name(2) }));
	CHECK(!reads_for_peers.is_waiting_for_room(Priority::unpaired_step));  // they are being read
	std::vector<SharedBytes> on_uplink;
	for (int32_t k = 0; k < 3; k++) {
		reads_for_peers.finish_read(value_name(k), make_bytes(max_step_bytes), at(20));
		on_uplink.push_back(reads_for_peers.find_bytes(value_name(k), Priority::unpaired_step));
		reads_for_peers.record_provided(value_name(k), Priority::unpaired_step, at(20));
	}
	reads_for_peers.drop_unused(at(30), ns(retention), ns(0));
	started.update(reads_for_peers);
	CHECK(started.names.empty() && reads_for_peers.is_waiting_for_room(Priority::unpaired_step) &&
		!reads_for_peers.is_waiting_for_room(Priority::step));
	on_uplink.pop_back();
	CHECK(!reads_for_peers.is_waiting_for_room(Priority::unpaired_step), "one is only held for its lost pieces");
	for (int32_t k : { 0, 7 })
		reads_for_peers.queue_read(value_name(k), Priority::step, at(40));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ value_name(0), value_name(7) }));
}

// An extra copy whose pieces still wait on the uplink does not take the room of the same value read for another
// priority.
TEST(reads_for_peers_holds_a_value_for_each_priority_apart)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes_of, arrived);
	StartedReads started;
	for (int32_t k : { 0, 1, 2, 3 })
		reads_for_peers.queue_read(range_name(k), Priority::background, at(10));
	started.update(reads_for_peers);
	CHECK(started.names == (std::vector<ValueName>{ range_name(0), range_name(1), range_name(2) }));
	for (int32_t k : { 0, 1, 2 }) {
		reads_for_peers.finish_read(range_name(k), make_bytes(max_value_bytes), at(20));
		reads_for_peers.record_provided(range_name(k), Priority::background, at(20));
	}
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background) &&
		!reads_for_peers.find_bytes(range_name(0), Priority::extra_copy));
	reads_for_peers.queue_read(range_name(0), Priority::extra_copy, at(20));
	reads_for_peers.drop_unused(at(21 + retention), ns(retention), ns(0));
	started.update(reads_for_peers);  // the fourth, and then the extra copy
	CHECK(started.names == (std::vector<ValueName>{ range_name(3), range_name(0) }));
	reads_for_peers.finish_read(range_name(0), make_bytes(max_value_bytes), at(200));
	const SharedBytes shared_bytes = reads_for_peers.find_bytes(range_name(0), Priority::extra_copy);
	reads_for_peers.record_provided(range_name(0), Priority::extra_copy, at(200));
	reads_for_peers.queue_read(range_name(0), Priority::background, at(200));
	started.update(reads_for_peers);
	CHECK(shared_bytes && started.names == (std::vector<ValueName>{ range_name(0) }) &&
		!reads_for_peers.find_bytes(range_name(0), Priority::background));
	// The same when one read serves both: the extra copy is still held while its pieces wait on the uplink.
	std::vector<ValueName> arrived_together;
	ReadsForPeers served_together(max_value_bytes_of, arrived_together);
	for (Priority priority : { Priority::background, Priority::extra_copy })
		served_together.queue_read(range_name(8), priority, at(0));
	started.update(served_together);
	served_together.finish_read(range_name(8), make_bytes(max_value_bytes), at(10));
	served_together.record_provided(range_name(8), Priority::background, at(10));
	const SharedBytes extra_copy_bytes = served_together.find_bytes(range_name(8), Priority::extra_copy);
	served_together.record_provided(range_name(8), Priority::extra_copy, at(50));
	served_together.drop_unused(at(11 + retention), ns(retention), ns(0));
	CHECK(started.names == (std::vector<ValueName>{ range_name(8) }) && extra_copy_bytes &&
		!served_together.find_bytes(range_name(8), Priority::background) &&
		served_together.find_bytes(range_name(8), Priority::extra_copy));
}

// Pieces that wait on the uplink share the value's bytes. The time runs from when they were last found waiting or a
// piece was last provided. Scans run at most once per interval.
TEST(reads_for_peers_holds_a_value_for_a_while_after_its_last_piece_left)
{
	std::vector<ValueName> arrived;
	ReadsForPeers reads_for_peers(max_value_bytes_of, arrived);
	StartedReads started;
	reads_for_peers.queue_read(range_name(0), Priority::background, at(0));
	started.update(reads_for_peers);
	reads_for_peers.finish_read(range_name(0), make_bytes(100), at(10));
	CHECK(ChangeList::take(arrived) == (std::vector<ValueName>{ range_name(0) }) &&
		ChangeList::take(arrived).empty() && reads_for_peers.memory_bytes() == 100);
	{
		const SharedBytes shared_bytes = reads_for_peers.find_bytes(range_name(0), Priority::background);
		reads_for_peers.record_provided(range_name(0), Priority::background, at(20));
		reads_for_peers.drop_unused(at(1000), ns(retention), ns(0));
		CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	}
	reads_for_peers.drop_unused(at(1000 + retention), ns(retention), ns(0));
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.record_provided(range_name(0), Priority::background, at(1050));  // asked for again
	reads_for_peers.drop_unused(at(1050 + retention), ns(retention), ns(0));
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.drop_unused(at(1051 + retention), ns(retention), ns(0));
	CHECK(!reads_for_peers.find_bytes(range_name(0), Priority::background) && reads_for_peers.memory_bytes() == 0);
	// With a scan every 25: a piece that one scan found waiting may have left just after it.
	reads_for_peers.queue_read(range_name(0), Priority::background, at(2000));
	started.update(reads_for_peers);
	CHECK(started.names.size() == 1);
	reads_for_peers.finish_read(range_name(0), make_bytes(100), at(2000));
	reads_for_peers.record_provided(range_name(0), Priority::background, at(2000));
	reads_for_peers.drop_unused(at(2000 + retention + 25), ns(retention), ns(25));
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.drop_unused(
		at(2000 + retention + 49), ns(retention), ns(25));  // less than 25 after the last scan
	CHECK(reads_for_peers.find_bytes(range_name(0), Priority::background));
	reads_for_peers.drop_unused(at(2000 + retention + 50), ns(retention), ns(25));
	CHECK(!reads_for_peers.find_bytes(range_name(0), Priority::background));
}

// range_held_s is what planning and the simulation's oracle take a node to do. With a tick of 25 ms, a retry interval
// is 25 ms on a link without delay and 73 ms with 24 ms one way:
// - read at once and sent within the tick: held for 75 ms from the read, which a scan at 75 finds not yet over;
// - on the slow link, the scan at 250 is the last to find a piece waiting, and 171 ms later is 421;
// - the last piece leaves at the scan at 50, so the scan at 25 is the last to find one, and 75 ms later is a scan;
// - a read of 60 ms that is sent between two scans: 75 ms from the read's end is 135;
// - a read that ends at the scan at 50, which finds the pieces waiting, and 75 ms later is a scan.
TEST(reads_for_peers_holds_a_range_as_long_as_range_held_s_says)
{
	struct Range {
		uint64_t read_ms, sent_ms, one_way_ms, held_ms;
	};
	const Timing timing;
	CHECK_EQ(timing.tick_interval.ns(), 25'000'000u);
	for (const Range &range : { Range{ 0, 7, 0, 100 }, Range{ 27, 230, 24, 425 }, Range{ 10, 40, 0, 125 },
		     Range{ 60, 5, 0, 150 }, Range{ 50, 10, 0, 150 } }) {
		Link link;
		link.one_way_delay = ns(range.one_way_ms * 1'000'000);
		const uint64_t held = held_ms(range.read_ms, range.sent_ms, timing, link);
		const double retry_interval_s = static_cast<double>(timing.retry_interval(link).ns()) / 1e9;
		const double held_s = ReadsForPeers::range_held_s(static_cast<double>(range.read_ms) / 1e3,
			static_cast<double>(range.sent_ms) / 1e3, retry_interval_s, 0.025);
		CHECK(held == range.held_ms && std::llround(held_s * 1e3) == static_cast<long long>(held),
			std::format("read {} ms, sent {} ms: held {} ms, range_held_s {} s", range.read_ms,
				range.sent_ms, held, held_s));
	}
}
