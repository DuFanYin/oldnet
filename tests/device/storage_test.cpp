// Tests of the order in which the device's storage does its jobs (device/storage.h).
#include "device/storage.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/io/storage.h"
#include "tests/check.h"

using namespace device;
using protocol::StorageTier;

namespace {

// Adds a job of a tier as whoever runs the queue does.
uint64_t push(StorageQueue &queue, StorageTier tier, uint64_t ready_at)
{
	return queue.push((int)tier, protocol::takes_turns(tier), ready_at);
}

// Which job goes next at `now`, the storage free since then.
uint64_t next_at(const StorageQueue &queue, uint64_t now)
{
	const std::optional<StorageQueue::NextTurn> next = queue.find_next_turn(now, now);
	CHECK(next);
	return next->id;
}

}  // namespace

// Turns of 10 ns. A step's read that is asked for while a read for another node is under way goes before that one's
// next turn.
TEST(storage_queue_chooses_the_most_urgent_job_again_after_each_turn)
{
	StorageQueue queue(10);
	push(queue, StorageTier::write, 0);
	const uint64_t for_other = push(queue, StorageTier::others, 0);
	const std::optional<StorageQueue::NextTurn> next = queue.find_next_turn(0, 0);
	CHECK(next && next->id == for_other && next->starts_at == 0 && !next->has_begun);
	queue.begin(for_other, 15);
	StorageQueue::Turn turn = queue.take_turn(for_other, 0);
	CHECK(turn.ends_at == 10 && !turn.is_last && queue.is_pending(for_other));

	const uint64_t of_step = push(queue, StorageTier::step, 5);
	CHECK(next_at(queue, 10) == of_step);
	queue.begin(of_step, 4);
	turn = queue.take_turn(of_step, 10);
	CHECK(turn.ends_at == 14 && turn.is_last && !queue.is_pending(of_step));

	CHECK(next_at(queue, 14) == for_other && queue.find_next_turn(14, 14)->has_begun);
	turn = queue.take_turn(for_other, 14);
	CHECK(turn.ends_at == 19 && turn.is_last);
}

// A log's values go before ranges of weights, once the turn of a range that is under way has ended. The write that has
// begun goes on before another begins, for what was put after it is written after it.
TEST(storage_queue_does_jobs_of_one_tier_in_the_order_they_were_added)
{
	StorageQueue queue(10);
	const uint64_t range = push(queue, StorageTier::write, 0), next_range = push(queue, StorageTier::write, 0);
	queue.begin(range, 40);
	queue.take_turn(range, 0);
	const uint64_t value = push(queue, StorageTier::log, 1), next_value = push(queue, StorageTier::log, 1),
		       for_other = push(queue, StorageTier::others, 1);
	queue.begin(value, 15);
	queue.take_turn(value, 10);
	for (const uint64_t id : { value, next_value, for_other, range, next_range }) {
		CHECK(next_at(queue, 10) == id);
		queue.cancel(id);
	}
	CHECK(!queue.find_next_turn(10, 10));
}

// A shard is loaded, and two ranges are asked for meanwhile for other nodes.
TEST(storage_queue_gives_the_jobs_that_take_turns_one_turn_each)
{
	StorageQueue queue(10);
	const uint64_t load = push(queue, StorageTier::others, 0);
	queue.begin(load, 100);
	uint64_t now = queue.take_turn(load, 0).ends_at;
	const uint64_t range = push(queue, StorageTier::others, 3), other_range = push(queue, StorageTier::others, 4);
	std::vector<uint64_t> turns;  // of which job each was
	for (int i = 0; i < 7; i++) {
		const std::optional<StorageQueue::NextTurn> next = queue.find_next_turn(now, now);
		CHECK(next);
		if (!next->has_begun)
			queue.begin(next->id, 20);
		turns.push_back(next->id);
		now = queue.take_turn(next->id, now).ends_at;
	}
	CHECK(turns == std::vector<uint64_t>({ load, range, other_range, load, range, other_range, load }));
	CHECK(now == 80 && queue.is_pending(load) && !queue.is_pending(range) && !queue.is_pending(other_range));
}

// A job that may not start yet does not hold up one that may, however urgent it is. It starts when it may, or when
// the storage is free, not when whoever runs the queue gets to it.
TEST(storage_queue_starts_no_job_before_it_may_start)
{
	StorageQueue queue(10);
	const uint64_t later = push(queue, StorageTier::step, 100), ready = push(queue, StorageTier::write, 50);
	std::optional<StorageQueue::NextTurn> next = queue.find_next_turn(60, 19);
	CHECK(next && next->id == ready && next->starts_at == 50);
	CHECK(queue.find_next_turn(60, 55)->starts_at == 55);
	queue.cancel(ready);
	next = queue.find_next_turn(60, 19);
	CHECK(next && next->id == later && next->starts_at == 100);
	const uint64_t sooner = push(queue, StorageTier::write, 70);
	next = queue.find_next_turn(60, 19);
	CHECK(next && next->id == sooner && next->starts_at == 70);
}

// The storage is busy until 20, and the step's read may start at 10: it may by the time that the storage is free.
TEST(storage_queue_chooses_among_all_that_may_start_when_the_storage_is_free)
{
	StorageQueue queue(10);
	push(queue, StorageTier::write, 0);
	const uint64_t of_step = push(queue, StorageTier::step, 10);
	const std::optional<StorageQueue::NextTurn> next = queue.find_next_turn(5, 20);
	CHECK(next && next->id == of_step && next->starts_at == 20);
}

TEST(storage_queue_does_nothing_more_of_a_cancelled_job)
{
	StorageQueue queue(10);
	const uint64_t kept = push(queue, StorageTier::write, 0), cancelled = push(queue, StorageTier::step, 0);
	CHECK(next_at(queue, 0) == cancelled);
	queue.cancel(cancelled);
	CHECK(!queue.is_pending(cancelled) && next_at(queue, 0) == kept);
	queue.begin(cancelled, 10);  // as when it is cancelled between next and begin
	CHECK(next_at(queue, 0) == kept);
	queue.clear();
	CHECK(!queue.is_pending(kept) && !queue.find_next_turn(0, 0));
}

// The read for another node takes 15 ns from 0 and ends at 19. The step's read takes 4 from 5 and ends at 14. The write
// takes no time from 0 and ends at 19, and a turn of no time is not counted.
TEST(storage_queue_counts_how_long_jobs_waited_for_one_another)
{
	StorageQueue queue(10);
	const uint64_t write = push(queue, StorageTier::write, 0), for_other = push(queue, StorageTier::others, 0);
	queue.begin(for_other, 15);
	queue.take_turn(for_other, 0);
	const uint64_t of_step = push(queue, StorageTier::step, 5);
	queue.begin(of_step, 4);
	queue.take_turn(of_step, 10);
	queue.take_turn(for_other, 14);
	queue.begin(write, 0);
	const StorageQueue::Turn turn = queue.take_turn(write, 19);
	CHECK(turn.ends_at == 19 && turn.is_last && !queue.find_next_turn(19, 19));
	CHECK(queue.counts().turns == 3 && queue.counts().waited_ns == 4 + 5 + 19);
}

// A spec with no rate cuts nothing: a job is one turn.
TEST(storage_queue_of_a_storage_without_a_rate_cuts_no_job)
{
	StorageQueue queue(max_storage_turn_ns(StorageSpec{ .latency_ms = 0.5 }));
	const uint64_t job = push(queue, StorageTier::write, 0);
	queue.begin(job, 1000000000);
	const StorageQueue::Turn turn = queue.take_turn(job, 0);
	CHECK(turn.ends_at == 1000000000 && turn.is_last);
}
