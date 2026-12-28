// Tests of the order in which the device's storage does its requests (device/storage.h).
#include "device/storage.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/io/storage.h"
#include "tests/check.h"

using namespace device;
using protocol::StorageTier;

namespace {

// Adds a request of a tier as whoever runs the queue does.
uint64_t push(StorageQueue &queue, StorageTier tier, uint64_t from)
{
	return queue.push((int)tier, protocol::takes_turns(tier), from);
}

// Which request goes next at `now`, the storage free since then.
uint64_t next_at(const StorageQueue &queue, uint64_t now)
{
	const std::optional<StorageQueue::Next> next = queue.next(now, now);
	CHECK(next);
	return next->id;
}

}  // namespace

// Pieces of 10 ns. A step's read that is asked for while a read for another node is under way goes before that one's
// next piece.
TEST(storage_queue_chooses_the_most_urgent_request_again_after_each_piece)
{
	StorageQueue queue(10);
	push(queue, StorageTier::write, 0);
	const uint64_t for_other = push(queue, StorageTier::others, 0);
	const std::optional<StorageQueue::Next> next = queue.next(0, 0);
	CHECK(next && next->id == for_other && next->starts_at == 0 && !next->has_begun);
	queue.begin(for_other, 15);
	StorageQueue::Piece piece = queue.take_piece(for_other, 0);
	CHECK(piece.ends_at == 10 && !piece.is_last && queue.is_pending(for_other));

	const uint64_t of_step = push(queue, StorageTier::step, 5);
	CHECK(next_at(queue, 10) == of_step);
	queue.begin(of_step, 4);
	piece = queue.take_piece(of_step, 10);
	CHECK(piece.ends_at == 14 && piece.is_last && !queue.is_pending(of_step));

	CHECK(next_at(queue, 14) == for_other && queue.next(14, 14)->has_begun);
	piece = queue.take_piece(for_other, 14);
	CHECK(piece.ends_at == 19 && piece.is_last);
}

// A log's values go before ranges of weights, once the piece of a range that is under way has ended. The write that has
// begun goes on before another begins, for what was put after it is written after it.
TEST(storage_queue_does_requests_of_one_tier_in_the_order_they_were_asked)
{
	StorageQueue queue(10);
	const uint64_t range = push(queue, StorageTier::write, 0), next_range = push(queue, StorageTier::write, 0);
	queue.begin(range, 40);
	queue.take_piece(range, 0);
	const uint64_t value = push(queue, StorageTier::log, 1), next_value = push(queue, StorageTier::log, 1),
		       for_other = push(queue, StorageTier::others, 1);
	queue.begin(value, 15);
	queue.take_piece(value, 10);
	for (const uint64_t id : { value, next_value, for_other, range, next_range }) {
		CHECK(next_at(queue, 10) == id);
		queue.cancel(id);
	}
	CHECK(!queue.next(10, 10));
}

// A shard is loaded, and two ranges are asked for meanwhile for other nodes.
TEST(storage_queue_gives_the_requests_that_take_turns_a_piece_each)
{
	StorageQueue queue(10);
	const uint64_t load = push(queue, StorageTier::others, 0);
	queue.begin(load, 100);
	uint64_t now = queue.take_piece(load, 0).ends_at;
	const uint64_t range = push(queue, StorageTier::others, 3), other_range = push(queue, StorageTier::others, 4);
	std::vector<uint64_t> pieces;  // of which request each was
	for (int i = 0; i < 7; i++) {
		const std::optional<StorageQueue::Next> next = queue.next(now, now);
		CHECK(next);
		if (!next->has_begun)
			queue.begin(next->id, 20);
		pieces.push_back(next->id);
		now = queue.take_piece(next->id, now).ends_at;
	}
	CHECK(pieces == std::vector<uint64_t>({ load, range, other_range, load, range, other_range, load }));
	CHECK(now == 80 && queue.is_pending(load) && !queue.is_pending(range) && !queue.is_pending(other_range));
}

// A request that may not start yet does not hold up one that may, however urgent it is. It starts when it may, or when
// the storage is free, not when whoever runs the queue gets to it.
TEST(storage_queue_starts_no_request_before_it_may_start)
{
	StorageQueue queue(10);
	const uint64_t later = push(queue, StorageTier::step, 100), ready = push(queue, StorageTier::write, 50);
	std::optional<StorageQueue::Next> next = queue.next(60, 19);
	CHECK(next && next->id == ready && next->starts_at == 50);
	CHECK(queue.next(60, 55)->starts_at == 55);
	queue.cancel(ready);
	next = queue.next(60, 19);
	CHECK(next && next->id == later && next->starts_at == 100);
	const uint64_t sooner = push(queue, StorageTier::write, 70);
	next = queue.next(60, 19);
	CHECK(next && next->id == sooner && next->starts_at == 70);
}

// The storage is busy until 20, and the step's read may start at 10: it may by the time that the storage is free.
TEST(storage_queue_chooses_among_all_that_may_start_when_the_storage_is_free)
{
	StorageQueue queue(10);
	push(queue, StorageTier::write, 0);
	const uint64_t of_step = push(queue, StorageTier::step, 10);
	const std::optional<StorageQueue::Next> next = queue.next(5, 20);
	CHECK(next && next->id == of_step && next->starts_at == 20);
}

TEST(storage_queue_does_nothing_more_of_a_cancelled_request)
{
	StorageQueue queue(10);
	const uint64_t kept = push(queue, StorageTier::write, 0), cancelled = push(queue, StorageTier::step, 0);
	CHECK(next_at(queue, 0) == cancelled);
	queue.cancel(cancelled);
	CHECK(!queue.is_pending(cancelled) && next_at(queue, 0) == kept);
	queue.begin(cancelled, 10);  // as when it is cancelled between next and begin
	CHECK(next_at(queue, 0) == kept);
	queue.clear();
	CHECK(!queue.is_pending(kept) && !queue.next(0, 0));
}

// The read for another node takes 15 ns from 0 and ends at 19. The step's read takes 4 from 5 and ends at 14. The write
// takes no time from 0 and ends at 19, and a piece of no time is not counted.
TEST(storage_queue_counts_how_long_requests_waited_for_one_another)
{
	StorageQueue queue(10);
	const uint64_t write = push(queue, StorageTier::write, 0), for_other = push(queue, StorageTier::others, 0);
	queue.begin(for_other, 15);
	queue.take_piece(for_other, 0);
	const uint64_t of_step = push(queue, StorageTier::step, 5);
	queue.begin(of_step, 4);
	queue.take_piece(of_step, 10);
	queue.take_piece(for_other, 14);
	queue.begin(write, 0);
	const StorageQueue::Piece piece = queue.take_piece(write, 19);
	CHECK(piece.ends_at == 19 && piece.is_last && !queue.next(19, 19));
	CHECK(queue.counts().pieces == 3 && queue.counts().waited_ns == 4 + 5 + 19);
}

// A spec with no rate cuts nothing: a request is one piece.
TEST(storage_queue_of_a_storage_without_a_rate_cuts_no_request)
{
	StorageQueue queue(storage_piece_ns(StorageSpec{ .latency_ms = 0.5 }));
	const uint64_t request = push(queue, StorageTier::write, 0);
	queue.begin(request, 1000000000);
	const StorageQueue::Piece piece = queue.take_piece(request, 0);
	CHECK(piece.ends_at == 1000000000 && piece.is_last);
}
