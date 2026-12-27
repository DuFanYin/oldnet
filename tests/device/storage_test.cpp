// Tests of the device's storage: its one order (device/storage.h), and the queue run by a thread of the device's
// (device/shared_device.h).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "device/shared_device.h"
#include "device/storage.h"
#include "protocol/io/storage.h"
#include "tests/runtime/harness.h"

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

// The queue run by the device's thread: what threads wait for together takes as long as all of it; a step's read waits
// at most a piece of a write under way; one ahead of the clock waits for it, and another is not behind it; one its
// asker stops goes at once; an owner's reads go and its writes are done when it is forgotten (storage_forget). Not
// emulated, the storage takes no time
TEST(storage_shared)
{
	const uint64_t ms = 1000000;
	const StorageSpec spec = { (double)storage_request / 2e3,
		0 };  // 2 ms a piece (512 KiB at 262.144 MB/s), no latency
	{             // four threads, 20 ms each
		SharedDevice d(CoreCosts{}, spec);
		std::atomic<uint64_t> last{ 0 };
		const uint64_t t0 = device_ns();
		std::vector<std::thread> ts;
		for (int i = 0; i < 4; i++)
			ts.emplace_back([&] {
				d.storage_wait(StorageTier::write, device_ns(), 20 * ms);
				const uint64_t t = device_ns();
				uint64_t was = last.load();
				while (t > was && !last.compare_exchange_weak(was, t)) {
				}
			});
		for (auto &t : ts)
			t.join();
		CHECK(last - t0 >= 79 * ms && last - t0 < 160 * ms);
		CHECK(d.storage_counts().pieces >= 40 && d.storage_counts().pieces <= 44 &&
			d.storage_counts().waited_ns >= 100 * ms);
	}
	{  // a write of 40 ms, and 5 ms on a step's read of 0.4 ms: done before the write, after at most a piece of it
		SharedDevice d(CoreCosts{}, spec);
		uint64_t long_end = 0;
		std::thread a([&] {
			d.storage_wait(StorageTier::write, device_ns(), 40 * ms);
			long_end = device_ns();
		});
		sleep_ns(5 * ms);
		const uint64_t t = device_ns();
		d.storage_wait(StorageTier::step, t, ms * 4 / 10);
		const uint64_t short_end = device_ns();
		a.join();
		CHECK(short_end - t < 2 * ms + ms * 4 / 10 + 10 * ms && short_end < long_end);
	}
	{  // a read 50 ms ahead of the clock (a compute's padding), then one now: the one now is not behind it
		SharedDevice d(CoreCosts{}, spec);
		const uint64_t now = device_ns();
		auto ahead = d.storage_ahead(StorageTier::step, now + 50 * ms, 10 * ms);
		d.storage_wait(StorageTier::step, now, 5 * ms);
		CHECK(device_ns() - now < 30 * ms);
		CHECK(d.storage_end(*ahead) >= now + 60 * ms);
	}
	{  // stopped by its asker: gone at once, and the next is not behind it but for the piece under way
		SharedDevice d(CoreCosts{}, spec);
		int asked = 0;
		const uint64_t t = device_ns();
		CHECK(d.storage_wait(StorageTier::write, t, 200 * ms, [&] { return ++asked < 2; }) == 0);
		d.storage_wait(StorageTier::step, device_ns(), ms);
		CHECK(device_ns() - t < 60 * ms);
	}
	{  // forgotten: its writes are done, its read goes, told of neither but the writes
		SharedDevice d(CoreCosts{}, spec);
		const int owner = 0;
		std::atomic<int> written{ 0 }, read{ 0 };
		const uint64_t t = device_ns();
		d.storage_ask(StorageTier::write, t, [&] { return 10 * ms; }, [&](uint64_t) { written++; }, &owner);
		d.storage_ask(StorageTier::others, t, [&] { return 1000 * ms; }, [&](uint64_t) { read++; }, &owner);
		d.storage_ask(StorageTier::log, t, [&] { return 10 * ms; }, [&](uint64_t) { written++; }, &owner);
		d.storage_forget(&owner);
		CHECK(written == 2 && read == 0 && device_ns() - t >= 10 * ms && device_ns() - t < 500 * ms);
	}
	{  // not emulated: at once, no pieces
		SharedDevice none(CoreCosts{}, StorageSpec{});
		const uint64_t t = device_ns();
		CHECK(none.storage_wait(StorageTier::step, t, 1000 * ms) >= t && device_ns() - t < 100 * ms &&
			none.storage_counts().pieces == 0);
	}
}
