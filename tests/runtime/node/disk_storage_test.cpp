// Tests of a node's storage of checkpoints (runtime/node/disk_storage.h).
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
#include "base/clock.h"
#include "base/util.h"
#include "gguf.h"
#include "layout/node_budget.h"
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

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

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

// A store's reads (off the caller's thread, but for one not written yet), waited for
struct Reads {
	std::mutex m;
	std::condition_variable cv;
	int n = 0;
	bool ok = false;
	std::vector<char> data;
	explicit Reads(DiskStorage &s)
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

}	// namespace

void test_checkpoint_read_before_written()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 });
	Reads reads(s);
	s.hold_writer(true);				// nothing is written until it is let go
	const std::vector<char> want = bytes(3u << 20, 'b');
	CHECK(s.checkpoint_put(1, 2, 3, std::vector<char>(want)));
	CHECK(s.waiting() == 1 && gone(d + "/n0/checkpoints/1_2_3"));
	std::vector<char> got;
	CHECK(reads.get(s, 1, 2, 3, got) && got == want);	// from memory
	s.hold_writer(false);
	s.flush();
	CHECK(s.waiting() == 0 && s.written() == 1);
	CHECK(file_is(d + "/n0/checkpoints/1_2_3", want));
	got.clear();
	CHECK(reads.get(s, 1, 2, 3, got) && got == want);	// from the file now
	CHECK(!reads.get(s, 1, 2, 4, got));
	s.hold_writer(true);				// a read does not wait for the writes
	CHECK(s.checkpoint_put(1, 2, 5, bytes(1000, 'x')));
	got.clear();
	CHECK(reads.get(s, 1, 2, 3, got) && got == want && s.waiting() == 1);
	s.hold_writer(false);
	s.flush();
}

// An incarnation learnt is written at once, and the next start goes on from it
void test_incarnation_kept()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	{
		DiskStorage s(d, 0, { 1 });
		CHECK(s.incarnation == 1);
		s.incarnation_kept(7);
		CHECK(s.incarnation == 7);
	}
	DiskStorage s(d, 0, { 1 });
	CHECK(s.incarnation == 8);
}

void test_checkpoint_dropped_or_put_again()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 });
	Reads reads(s);
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 2, bytes(1000, 'c')));
	s.checkpoint_drop(1, 0, 2);
	std::vector<char> got;
	CHECK(!reads.get(s, 1, 0, 2, got));		// dropped before it was written: gone at once
	const std::vector<char> second = bytes(2000, 'd');
	CHECK(s.checkpoint_put(1, 0, 3, bytes(1000, 'c')));
	s.checkpoint_drop(1, 0, 3);
	CHECK(s.checkpoint_put(1, 0, 3, std::vector<char>(second)));
	s.hold_writer(false);
	s.flush();
	CHECK(s.written() == 1);			// neither the dropped one nor the one put again over
	CHECK(gone(d + "/n0/checkpoints/1_0_2"));
	CHECK(file_is(d + "/n0/checkpoints/1_0_3", second));
	CHECK(s.checkpoint_put(1, 0, 1, bytes(1000, 'a')));
	s.flush();
	CHECK(s.written() == 2 && !gone(d + "/n0/checkpoints/1_0_1"));
	s.checkpoint_drop(1, 0, 1);				// dropped once written
	s.flush();
	CHECK(gone(d + "/n0/checkpoints/1_0_1"));
	CHECK(!reads.get(s, 1, 0, 1, got));
}

// What waits to be written is bounded: a checkpoint that would take it past max_unwritten is not taken (a
// copy less), one put again counts once, and one alone is taken whatever its size
void test_checkpoint_bounded()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 });
	Reads reads(s);
	const size_t most = s.max_unwritten = 3u << 20;	// a node's own (layout/node_budget.h)
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 1, bytes(most / 2, 'a')));
	CHECK(!s.checkpoint_put(1, 0, 2, bytes(most / 2 + 1, 'b')));
	std::vector<char> got;
	CHECK(!reads.get(s, 1, 0, 2, got));
	CHECK(s.checkpoint_put(1, 0, 3, bytes(most / 4, 'c')));
	CHECK(s.checkpoint_put(1, 0, 1, bytes(most * 3 / 4, 'd')));	// put again: in place of its own bytes
	CHECK(!s.checkpoint_put(1, 0, 4, bytes(1, 'e')));
	s.checkpoint_drop(1, 0, 3);
	CHECK(s.checkpoint_put(1, 0, 4, bytes(most / 4, 'e')));
	s.hold_writer(false);
	s.flush();
	CHECK(s.written() == 2 && s.waiting() == 0);
	CHECK(s.checkpoint_put(1, 0, 5, bytes(most * 2, 'f')));		// alone: taken
	s.flush();
	CHECK(file_is(d + "/n0/checkpoints/1_0_5", bytes(most * 2, 'f')));
}

void test_checkpoint_written_before_the_end()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const std::vector<char> want = bytes(3u << 20, 'e');
	{
		DiskStorage s(d, 0, { 1 });
		s.max_unwritten = 4u << 20;		// both may wait
		s.hold_writer(true);
		CHECK(s.checkpoint_put(1, 0, 1, bytes(1u << 20, 'a')));
		CHECK(s.checkpoint_put(1, 4, 5, std::vector<char>(want)));
		CHECK(s.written() == 0);
	}						// the store goes: what was put is written first
	CHECK(file_is(d + "/n0/checkpoints/1_4_5", want));
	FILE *f = fopen((d + "/n0/checkpoints/1_4_6.tmp").c_str(), "w");	// a write a kill cut short
	CHECK(f && fputs("half", f) >= 0 && fclose(f) == 0);
	DiskStorage again(d, 0, { 1 });			// the next incarnation finds it, and not the half
	CHECK(again.incarnation == 2);
	bool found = false;
	for (const StoredCheckpoint &h : again.held)
		found = found || (h.req_id == 1 && h.shard == 4 && h.step == 5);
	CHECK(found && again.held.size() == 2);
	CHECK(gone(d + "/n0/checkpoints/1_4_6.tmp"));
}

// With a storage of a rate and a latency a checkpoint takes the latency and its bytes at that rate to write,
// and to read back from the storage; one not written yet is read from memory at once
void test_checkpoint_at_rate()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 }, StorageSpec{ 10, 100 });	// 10 MB/s and 100 ms: 2 MB in 0.3 s
	Reads reads(s);
	const std::vector<char> want = bytes(2000000, 'r');
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 1, std::vector<char>(want)));
	std::vector<char> got;
	uint64_t t = now_ns();
	CHECK(reads.get(s, 1, 0, 1, got) && got == want);
	CHECK(now_ns() - t < 100000000);		// from memory
	t = now_ns();
	s.hold_writer(false);
	s.flush();
	CHECK(now_ns() - t >= 300000000);		// written
	got.clear();
	t = now_ns();
	CHECK(reads.get(s, 1, 0, 1, got) && got == want);
	CHECK(now_ns() - t >= 300000000);		// read back
}

// A store ended while it reads a checkpoint back at the storage's rate (2 MB at 1 MB/s: 2 s) stops the read at
// once: nobody waits for it (its node is ending); the checkpoint stays as it was
void test_checkpoint_read_stops_at_the_end()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const std::vector<char> want = bytes(2000000, 'e');
	{
		DiskStorage s(d, 0, { 1 });
		CHECK(s.checkpoint_put(1, 0, 1, std::vector<char>(want)));
		s.flush();
	}
	auto *s = new DiskStorage(d, 0, { 1 }, StorageSpec{ 1, 0 });
	CHECK(s->held.size() == 1);
	std::atomic<int> told{ 0 };
	s->read_done = [&](uint32_t, int, int32_t, bool, std::vector<char> &&) { told++; };
	s->checkpoint_read(1, 0, 1);
	usleep(200000);					// reading
	const uint64_t t0 = now_ns();
	delete s;
	// what the end cuts short is the wait for the rate, 1.8 s more; the file's read itself is not, and takes what the
	// host's disk takes (its cache dropped when it was written: 130 ms for 2 MB on a shared host, more at times)
	CHECK(since(t0) < 1.0);
	CHECK(told == 0);
	CHECK(file_is(d + "/n0/checkpoints/1_0_1", want));
}
