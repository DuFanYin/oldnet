// Tests of a node's storage of checkpoints (runtime/node/disk_storage.h).
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "tests/runtime/harness.h"
#include "device/clock.h"
#include "gguf.h"
#include "runtime/node/budget.h"
#include "model/model.h"
#include "protocol/reduce.h"
#include "protocol/relay.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/fetch.h"
#include "runtime/node/rows.h"
#include "runtime/run_plan.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

SharedDevice none(CoreCosts{}, StorageSpec{});	// a device whose storage is not emulated: as fast as it goes

std::vector<char> bytes(size_t n, char c)
{
	std::vector<char> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = (char)(c + i % 97);
	return v;
}

bool file_is(const std::string &p, const std::vector<char> &want)
{
	std::ifstream f(p, std::ios::binary);
	if (!f)
		return false;
	std::vector<char> got((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
	return got == want;
}

bool gone(const std::string &p)
{
	struct stat sb;
	return stat(p.c_str(), &sb) != 0;
}

// A store's reads (off the caller's thread, but for one not written yet), waited for. Made before the store, so that
// the store, which tells it from its own thread until it goes, goes first.
struct Reads {
	std::mutex m;
	std::condition_variable cv;
	int n = 0;
	bool ok = false;
	std::vector<char> data;
	void watch(DiskStorage &s)
	{
		s.read_done = [this](uint32_t, int, int32_t, bool k, std::vector<char> &&d) {
			std::lock_guard<std::mutex> g(m);
			ok = k;
			data = std::move(d);
			n++;
			cv.notify_all();
		};
	}
	bool get(DiskStorage &s, uint32_t r, int q, int32_t st, std::vector<char> &got)
	{
		std::unique_lock<std::mutex> l(m);
		const int want = n + 1;
		l.unlock();
		s.checkpoint_read(r, q, st);
		l.lock();
		cv.wait(l, [&] { return n >= want; });
		got = data;
		return ok;
	}
};

// A store's checkpoints written, as it tells them (written_done, from the writer's thread): which, and waited for. The
// writer does what it is given in order, so a checkpoint put after a drop is written once the drop is done. Made before
// the store, as Reads.
struct Writes {
	std::mutex m;
	std::condition_variable cv;
	std::vector<int32_t> steps;
	void watch(DiskStorage &s)
	{
		s.written_done = [this](uint32_t, int, int32_t st) {
			std::lock_guard<std::mutex> g(m);
			steps.push_back(st);
			cv.notify_all();
		};
	}
	size_t count()
	{
		std::lock_guard<std::mutex> g(m);
		return steps.size();
	}
	bool has(int32_t st)
	{
		std::lock_guard<std::mutex> g(m);
		return std::find(steps.begin(), steps.end(), st) != steps.end();
	}
	void wait(size_t n)
	{
		std::unique_lock<std::mutex> l(m);
		cv.wait(l, [&] { return steps.size() >= n; });
	}
};

}	// namespace

// A checkpoint not written yet is read from memory, and once written from the file. A read goes before the writes waiting
// to be done. The storage takes 200 ms an access, so the writer is busy with one while the next ones wait.
TEST(checkpoint_read_before_written)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 200 });
	Reads reads;
	Writes w;
	DiskStorage s(d, 0, { 1 }, slow);
	reads.watch(s);
	w.watch(s);
	s.max_unwritten = 8u << 20;		// several may wait
	const std::vector<char> want = bytes(3u << 20, 'b');
	CHECK(s.checkpoint_put(1, 2, 3, std::vector<char>(want)));
	std::vector<char> got;
	CHECK(reads.get(s, 1, 2, 3, got) && got == want && w.count() == 0);	// from memory: not written yet
	w.wait(1);
	CHECK(file_is(d + "/n0/checkpoints/1_2_3", want));
	got.clear();
	CHECK(reads.get(s, 1, 2, 3, got) && got == want);	// from the file now
	CHECK(!reads.get(s, 1, 2, 4, got));
	CHECK(s.checkpoint_put(1, 2, 5, bytes(1000, 'x')) && s.checkpoint_put(1, 2, 6, bytes(1000, 'y')));
	got.clear();
	CHECK(reads.get(s, 1, 2, 3, got) && got == want && !w.has(6));	// a read does not wait for the writes waiting
}

// An incarnation learnt is written at once, and the next start goes on from it
TEST(incarnation_put)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	{
		DiskStorage s(d, 0, { 1 }, none);
		CHECK(s.incarnation == 1);
		s.incarnation_put(7);
		CHECK(s.incarnation == 7);
	}
	DiskStorage s(d, 0, { 1 }, none);
	CHECK(s.incarnation == 8);
}

// A checkpoint dropped, or put again, before it is written is not written; one dropped once written is deleted. The
// storage takes 200 ms an access, one storage piece each.
TEST(checkpoint_dropped_or_put_again)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 200 });
	Reads reads;
	Writes w;
	DiskStorage s(d, 0, { 1 }, slow);
	reads.watch(s);
	w.watch(s);
	s.max_unwritten = 1u << 20;		// several may wait
	CHECK(s.checkpoint_put(1, 9, 0, bytes(10, 'z')));	// the writer busy with it while the next ones come
	CHECK(s.checkpoint_put(1, 0, 2, bytes(1000, 'c')));
	s.checkpoint_drop(1, 0, 2);
	std::vector<char> got;
	CHECK(!reads.get(s, 1, 0, 2, got));		// dropped before it was written: gone
	const std::vector<char> second = bytes(2000, 'd');
	CHECK(s.checkpoint_put(1, 9, 1, bytes(10, 'z')));	// busy again
	CHECK(s.checkpoint_put(1, 0, 3, bytes(1000, 'c')));
	s.checkpoint_drop(1, 0, 3);
	CHECK(s.checkpoint_put(1, 0, 3, std::vector<char>(second)));
	w.wait(3);
	// at most the two it was busy with and the one put again over: neither the dropped one nor the one it replaced (an
	// access whose write took the host 200 ms or more waits for no piece)
	CHECK(slow.storage_counts().pieces <= 3);
	CHECK(gone(d + "/n0/checkpoints/1_0_2"));
	CHECK(file_is(d + "/n0/checkpoints/1_0_3", second));
	CHECK(s.checkpoint_put(1, 0, 1, bytes(1000, 'a')));
	w.wait(4);
	CHECK(!gone(d + "/n0/checkpoints/1_0_1"));
	s.checkpoint_drop(1, 0, 1);				// dropped once written
	CHECK(s.checkpoint_put(1, 9, 2, bytes(10, 'z')));	// written once the drop is done
	w.wait(5);
	CHECK(gone(d + "/n0/checkpoints/1_0_1"));
	CHECK(!reads.get(s, 1, 0, 1, got));
}

// What waits to be written is bounded: a checkpoint that would take it past max_unwritten is not taken (a
// copy less), one put again counts once, and one alone is taken whatever its size. The storage takes 500 ms an access:
// the first one put is being written, and still counts, while the others come.
TEST(checkpoint_bounded)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 500 });
	Reads reads;
	Writes w;
	DiskStorage s(d, 0, { 1 }, slow);
	reads.watch(s);
	w.watch(s);
	const size_t most = s.max_unwritten = 3u << 20;	// a node's own (runtime/node/budget.h)
	CHECK(s.checkpoint_put(1, 0, 1, bytes(most / 2, 'a')));
	CHECK(!s.checkpoint_put(1, 0, 2, bytes(most / 2 + 1, 'b')));
	CHECK(s.checkpoint_put(1, 0, 3, bytes(most / 4, 'c')));
	CHECK(s.checkpoint_put(1, 0, 1, bytes(most * 3 / 4, 'd')));	// put again: in place of its own bytes
	CHECK(!s.checkpoint_put(1, 0, 4, bytes(1, 'e')));
	s.checkpoint_drop(1, 0, 3);
	CHECK(s.checkpoint_put(1, 0, 4, bytes(most / 4, 'e')));
	w.wait(2);
	CHECK(w.has(1) && w.has(4) && !w.has(3));
	std::vector<char> got;
	CHECK(!reads.get(s, 1, 0, 2, got));				// the one not taken
	CHECK(s.checkpoint_put(1, 0, 5, bytes(most * 2, 'f')));		// alone: taken
	w.wait(3);
	CHECK(file_is(d + "/n0/checkpoints/1_0_5", bytes(most * 2, 'f')));
}

// A store that goes writes what was put first (the storage takes 300 ms an access: nothing is written yet when it goes);
// the next incarnation finds the checkpoints, and not one a kill cut short
TEST(checkpoint_written_before_the_end)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const std::vector<char> want = bytes(3u << 20, 'e');
	{
		SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 300 });
		Writes w;
		DiskStorage s(d, 0, { 1 }, slow);
		w.watch(s);
		s.max_unwritten = 4u << 20;		// both may wait
		CHECK(s.checkpoint_put(1, 0, 1, bytes(1u << 20, 'a')));
		CHECK(s.checkpoint_put(1, 4, 5, std::vector<char>(want)));
		CHECK(w.count() == 0);
	}						// the store goes: what was put is written first
	CHECK(file_is(d + "/n0/checkpoints/1_4_5", want));
	FILE *f = fopen((d + "/n0/checkpoints/1_4_6.tmp").c_str(), "w");	// a write a kill cut short
	CHECK(f && fputs("half", f) >= 0 && fclose(f) == 0);
	DiskStorage again(d, 0, { 1 }, none);			// the next incarnation finds it, and not the half
	CHECK(again.incarnation == 2);
	bool found = false;
	for (const StoredCheckpoint &h : again.held)
		found = found || (h.request_id == 1 && h.shard == 4 && h.step == 5);
	CHECK(found && again.held.size() == 2);
	CHECK(gone(d + "/n0/checkpoints/1_4_6.tmp"));
}

// With a storage of a rate and a latency a checkpoint takes the latency and its bytes at that rate to write,
// and to read back from the storage; one not written yet is read from memory at once
TEST(checkpoint_at_rate)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice dev(CoreCosts{}, StorageSpec{ 10, 100 });	// 10 MB/s and 100 ms: 2 MB in 0.3 s
	Reads reads;
	Writes w;
	DiskStorage s(d, 0, { 1 }, dev);
	reads.watch(s);
	w.watch(s);
	const std::vector<char> want = bytes(2000000, 'r');
	const uint64_t put = device_ns();
	CHECK(s.checkpoint_put(1, 0, 1, std::vector<char>(want)));
	std::vector<char> got;
	uint64_t t = device_ns();
	CHECK(reads.get(s, 1, 0, 1, got) && got == want);
	CHECK(device_ns() - t < 100000000);		// from memory
	w.wait(1);
	CHECK(device_ns() - put >= 300000000);		// written
	got.clear();
	t = device_ns();
	CHECK(reads.get(s, 1, 0, 1, got) && got == want);
	CHECK(device_ns() - t >= 300000000);		// read back
}

// A store ended while it reads a checkpoint back at the storage's rate (2 MB at 1 MB/s: 2 s) stops the read at
// once: nobody waits for it (its node is ending); the checkpoint stays as it was
TEST(checkpoint_read_stops_at_the_end)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const std::vector<char> want = bytes(2000000, 'e');
	{
		Writes w;
		DiskStorage s(d, 0, { 1 }, none);
		w.watch(s);
		CHECK(s.checkpoint_put(1, 0, 1, std::vector<char>(want)));
		w.wait(1);
	}
	SharedDevice dev(CoreCosts{}, StorageSpec{ 1, 0 });
	auto *s = new DiskStorage(d, 0, { 1 }, dev);
	CHECK(s->held.size() == 1);
	std::atomic<int> told{ 0 };
	s->read_done = [&](uint32_t, int, int32_t, bool, std::vector<char> &&) { told++; };
	s->checkpoint_read(1, 0, 1);
	usleep(200000);					// reading
	const uint64_t t0 = device_ns();
	delete s;
	// what the end cuts short is the wait for the rate, 1.8 s more; the file's read itself is not, and takes what the
	// host's disk takes (its cache dropped when it was written: 130 ms for 2 MB on a shared host, more at times)
	CHECK(since(t0) < 1.0);
	CHECK(told == 0);
	CHECK(file_is(d + "/n0/checkpoints/1_0_1", want));
}
