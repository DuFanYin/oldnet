// Tests of the order in which the device's storage does its requests (device/storage.h).
#include "device/storage.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/io/storage.h"
#include "tests/check.h"

using namespace device;
using protocol::StorageTier;

// A request of a tier, as whoever runs the queue adds it.
static uint64_t push(StorageQueue &queue, StorageTier tier, uint64_t from)
{
	return queue.push((int)tier, protocol::takes_turns(tier), from);
}

// Of the requests that may start, the first tier first, within one the first asked, from when the storage is free and
// it may (not when the executor gets to it); one that may start only later goes once none may now, from then. A piece
// at a time, the order looked at again between pieces: a step's read asked while another node's is under way goes
// before that one's next piece; loads and what is read for others have a piece each in turn. Cancelled, it does not go
// at all. Counted: the pieces of some time, and how long the requests waited for others'
TEST(storage_queue)
{
	StorageQueue q(10);  // pieces of 10 ns
	const uint64_t w1 = push(q, StorageTier::write, 0), o1 = push(q, StorageTier::others, 0),
		       w2 = push(q, StorageTier::write, 0);
	std::optional<StorageQueue::Next> n = q.next(0, 0);
	CHECK(n && n->id == o1 && n->at == 0 && !n->begun);
	q.begin(o1, 15);
	StorageQueue::Piece p = q.piece(o1, 0);
	CHECK(p.end == 10 && !p.last && q.pending(o1));
	const uint64_t s1 = push(q, StorageTier::step, 5);  // asked meanwhile
	n = q.next(10, 10);
	CHECK(n && n->id == s1);
	q.begin(s1, 4);
	p = q.piece(s1, 10);
	CHECK(p.end == 14 && p.last && !q.pending(s1));
	n = q.next(14, 14);
	CHECK(n && n->id == o1 && n->begun);
	p = q.piece(o1, 14);
	CHECK(p.end == 19 && p.last);
	n = q.next(19, 19);
	CHECK(n && n->id == w1);  // the writes: the first asked first
	q.cancel(w2);
	CHECK(q.next(19, 19)->id == w1);
	q.begin(w1, 0);  // of no time
	p = q.piece(w1, 19);
	CHECK(p.end == 19 && p.last && !q.next(19, 19));
	const uint64_t later = push(q, StorageTier::step, 100), now = push(q, StorageTier::write, 50);
	n = q.next(60, 19);
	CHECK(n && n->id == now && n->at == 50);  // the one that may start goes, from when it may; the step's later
	q.cancel(now);
	n = q.next(60, 19);
	CHECK(n && n->id == later && n->at == 100);
	StorageQueue w(10);  // ranges of weights written, and a log's values after them: next, once a piece of a range
			     // has ended
	const uint64_t r1 = push(w, StorageTier::write, 0), r2 = push(w, StorageTier::write, 0);
	w.begin(r1, 40);
	w.piece(r1, 0);
	const uint64_t l1 = push(w, StorageTier::log, 1), l2 = push(w, StorageTier::log, 1),
		       o2 = push(w, StorageTier::others, 1);
	w.begin(l1, 15);
	w.piece(l1, 10);  // (a write under way goes on: what was put after it is written after it)
	for (const uint64_t id : { l1, l2, o2, r1, r2 }) {
		CHECK(w.next(10, 10)->id == id);
		w.cancel(id);
	}
	StorageQueue s(10);  // a shard loaded, and two ranges asked meanwhile for others: a piece each in turn
	const uint64_t load = push(s, StorageTier::others, 0);
	s.begin(load, 100);
	uint64_t t = s.piece(load, 0).end;
	const uint64_t a = push(s, StorageTier::others, 3), b = push(s, StorageTier::others, 4);
	std::vector<uint64_t> turns;
	for (int i = 0; i < 7; i++) {
		n = s.next(t, t);
		if (!n->begun)
			s.begin(n->id, 20);
		turns.push_back(n->id);
		t = s.piece(n->id, t).end;
	}
	CHECK(turns == std::vector<uint64_t>({ load, a, b, load, a, b, load }) && t == 80 && s.pending(load) &&
		!s.pending(a) && !s.pending(b));
	// s1 asked at 5, done at 14 for 4: 5 waited; o1 at 0, at 19 for 15: 4; w1 at 0, at 19 for none: 19
	CHECK(q.counts().pieces == 3 && q.counts().waited_ns == 28);
}
