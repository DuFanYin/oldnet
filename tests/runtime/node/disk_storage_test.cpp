// Tests of a node's storage of checkpoints (runtime/node/disk_storage.h).
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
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
#include "protocol/base/reduce.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/run_plan.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

SharedDevice none(CoreCosts{}, StorageSpec{});	// a device whose storage is not emulated: as fast as it goes

// of the request in lane 0, its first admission: requester 9's second
CheckpointId at(int32_t shard, int32_t step) { return CheckpointId{ 0, Admission{ 1, RequestId{ 9, 2 } }, shard, step }; }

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
	// what the store is to tell of a read (DiskStorage::Done::read)
	auto done()
	{
		return [this](const CheckpointId &, bool k, std::vector<char> &&d) {
			std::lock_guard<std::mutex> g(m);
			ok = k;
			data = std::move(d);
			n++;
			cv.notify_all();
		};
	}
	bool get(DiskStorage &s, const CheckpointId &c, std::vector<char> &got)
	{
		std::unique_lock<std::mutex> l(m);
		const int want = n + 1;
		l.unlock();
		s.checkpoint_read(c, false);
		l.lock();
		cv.wait(l, [&] { return n >= want; });
		got = data;
		return ok;
	}
};

// A store's checkpoints written, as it tells them (Done::written, from the storage's thread): which, and waited for. The
// writes go in the order asked, so a checkpoint put after a drop is written once the drop is done. Made before
// the store, as Reads.
struct Writes {
	std::mutex m;
	std::condition_variable cv;
	std::vector<int32_t> steps;
	// what the store is to tell of a checkpoint written (DiskStorage::Done::written)
	auto done()
	{
		return [this](const CheckpointId &c) {
			std::lock_guard<std::mutex> g(m);
			steps.push_back(c.step);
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
// to be done. The storage takes 200 ms an access, so it is busy with one while the next ones wait.
TEST(checkpoint_read_before_written)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 200 });
	Reads reads;
	Writes w;
	DiskStorage s(d, 0, { 1 }, { 0 }, slow, 8u << 20);	// several may wait
	s.start({ reads.done(), w.done() });
	const std::vector<char> want = bytes(3u << 20, 'b');
	CHECK(s.checkpoint_put(at(2, 3), std::vector<char>(want)));
	std::vector<char> got;
	CHECK(reads.get(s, at(2, 3), got) && got == want && w.count() == 0);	// from memory: not written yet
	w.wait(1);
	CHECK(file_is(d + "/n0/checkpoints/0_1_9_2_2_3", want));
	got.clear();
	CHECK(reads.get(s, at(2, 3), got) && got == want);	// from the file now
	CHECK(!reads.get(s, at(2, 4), got));
	CHECK(s.checkpoint_put(at(2, 5), bytes(1000, 'x')) && s.checkpoint_put(at(2, 6), bytes(1000, 'y')));
	got.clear();
	CHECK(reads.get(s, at(2, 3), got) && got == want && !w.has(6));	// a read does not wait for the writes waiting
}

// An incarnation learnt is written in its turn, before the store ends, and the next start goes on from it
TEST(incarnation_put)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	{
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		CHECK(s.incarnation == 1);
		s.incarnation_put(7);
		CHECK(s.incarnation == 7);
	}
	DiskStorage s(d, 0, { 1 }, { 0 }, none);
	CHECK(s.incarnation == 8);
}

// A checkpoint dropped, or put again, before it is written is not written; one dropped once written is deleted, and
// each drop deletes in its turn. The storage takes 200 ms an access, one storage piece each.
TEST(checkpoint_dropped_or_put_again)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 200 });
	Reads reads;
	Writes w;
	DiskStorage s(d, 0, { 1 }, { 0 }, slow, 1u << 20);	// several may wait
	s.start({ reads.done(), w.done() });
	CHECK(s.checkpoint_put(at(9, 0), bytes(10, 'z')));	// the writer busy with it while the next ones come
	CHECK(s.checkpoint_put(at(0, 2), bytes(1000, 'c')));
	s.checkpoint_drop(at(0, 2));
	std::vector<char> got;
	CHECK(!reads.get(s, at(0, 2), got));		// dropped before it was written: gone
	const std::vector<char> second = bytes(2000, 'd');
	CHECK(s.checkpoint_put(at(9, 1), bytes(10, 'z')));	// busy again
	CHECK(s.checkpoint_put(at(0, 3), bytes(1000, 'c')));
	s.checkpoint_drop(at(0, 3));
	CHECK(s.checkpoint_put(at(0, 3), std::vector<char>(second)));
	w.wait(3);
	// at most the two it was busy with, the one put again over, and the two deletes, an access each: neither the dropped
	// one nor the one it replaced (an access whose write took the host 200 ms or more waits for no piece)
	CHECK(slow.storage_counts().pieces <= 5);
	CHECK(gone(d + "/n0/checkpoints/0_1_9_2_0_2"));
	CHECK(file_is(d + "/n0/checkpoints/0_1_9_2_0_3", second));
	CHECK(s.checkpoint_put(at(0, 1), bytes(1000, 'a')));
	w.wait(4);
	CHECK(!gone(d + "/n0/checkpoints/0_1_9_2_0_1"));
	s.checkpoint_drop(at(0, 1));				// dropped once written
	CHECK(s.checkpoint_put(at(9, 2), bytes(10, 'z')));	// written once the drop is done
	w.wait(5);
	CHECK(gone(d + "/n0/checkpoints/0_1_9_2_0_1"));
	CHECK(!reads.get(s, at(0, 1), got));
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
	const size_t most = 3u << 20;
	DiskStorage s(d, 0, { 1 }, { 0 }, slow, most);
	s.start({ reads.done(), w.done() });	// a node's own (planning/budget.h)
	CHECK(s.checkpoint_put(at(0, 1), bytes(most / 2, 'a')));
	CHECK(!s.checkpoint_put(at(0, 2), bytes(most / 2 + 1, 'b')));
	CHECK(s.checkpoint_put(at(0, 3), bytes(most / 4, 'c')));
	CHECK(s.checkpoint_put(at(0, 1), bytes(most * 3 / 4, 'd')));	// put again: in place of its own bytes
	CHECK(!s.checkpoint_put(at(0, 4), bytes(1, 'e')));
	s.checkpoint_drop(at(0, 3));
	CHECK(s.checkpoint_put(at(0, 4), bytes(most / 4, 'e')));
	w.wait(2);
	CHECK(w.has(1) && w.has(4) && !w.has(3));
	std::vector<char> got;
	CHECK(!reads.get(s, at(0, 2), got));				// the one not taken
	CHECK(s.checkpoint_put(at(0, 5), bytes(most * 2, 'f')));		// alone: taken
	w.wait(3);
	CHECK(file_is(d + "/n0/checkpoints/0_1_9_2_0_5", bytes(most * 2, 'f')));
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
		DiskStorage s(d, 0, { 1 }, { 0 }, slow, 4u << 20);	// both may wait
		s.start({ {}, w.done() });
		CHECK(s.checkpoint_put(at(0, 1), bytes(1u << 20, 'a')));
		CHECK(s.checkpoint_put(at(4, 5), std::vector<char>(want)));
		CHECK(w.count() == 0);
	}						// the store goes: what was put is written first
	CHECK(file_is(d + "/n0/checkpoints/0_1_9_2_4_5", want));
	FILE *f = fopen((d + "/n0/checkpoints/0_1_9_2_4_6.tmp").c_str(), "w");	// a write a kill cut short
	CHECK(f && fputs("half", f) >= 0 && fclose(f) == 0);
	DiskStorage again(d, 0, { 1 }, { 0 }, none);			// the next incarnation finds it, and not the half
	CHECK(again.incarnation == 2);
	bool found = false;
	for (const StoredCheckpoint &h : again.held)
		found = found || h.id == at(4, 5);
	CHECK(found && again.held.size() == 2);
	CHECK(gone(d + "/n0/checkpoints/0_1_9_2_4_6.tmp"));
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
	DiskStorage s(d, 0, { 1 }, { 0 }, dev);
	s.start({ reads.done(), w.done() });
	const std::vector<char> want = bytes(2000000, 'r');
	const uint64_t put = device_ns();
	CHECK(s.checkpoint_put(at(0, 1), std::vector<char>(want)));
	std::vector<char> got;
	uint64_t t = device_ns();
	CHECK(reads.get(s, at(0, 1), got) && got == want);
	CHECK(device_ns() - t < 100000000);		// from memory
	w.wait(1);
	CHECK(device_ns() - put >= 300000000);		// written
	got.clear();
	t = device_ns();
	CHECK(reads.get(s, at(0, 1), got) && got == want);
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
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		s.start({ {}, w.done() });
		CHECK(s.checkpoint_put(at(0, 1), std::vector<char>(want)));
		w.wait(1);
	}
	SharedDevice dev(CoreCosts{}, StorageSpec{ 1, 0 });
	auto *s = new DiskStorage(d, 0, { 1 }, { 0 }, dev);
	CHECK(s->held.size() == 1);
	std::atomic<int> told{ 0 };
	s->start({ [&](const CheckpointId &, bool, std::vector<char> &&) { told++; }, {} });
	s->checkpoint_read(at(0, 1), false);
	usleep(200000);					// reading
	const uint64_t t0 = device_ns();
	delete s;
	// what the end cuts short is the wait for the rate, 1.8 s more; the file's read itself is not, and takes what the
	// host's disk takes (its cache dropped when it was written: 130 ms for 2 MB on a shared host, more at times)
	CHECK(since(t0) < 1.0);
	CHECK(told == 0);
	CHECK(file_is(d + "/n0/checkpoints/0_1_9_2_0_1", want));
}

namespace {

// A store's logs, as it tells of them (Done::log_written, log_read, from the storage's thread, or the caller's for a
// value not written yet), waited for. Made before the store, as Reads
struct LogTold {
	std::mutex m;
	std::condition_variable cv;
	std::vector<Name> written;
	int reads = 0;
	bool ok = false;
	std::vector<char> data;
	DiskStorage::Done done()
	{
		DiskStorage::Done d;
		d.log_written = [this](const LogId &, const Name &n) {
			std::lock_guard<std::mutex> g(m);
			written.push_back(n);
			cv.notify_all();
		};
		d.log_read = [this](const LogId &, const Name &, bool k, std::vector<char> &&b) {
			std::lock_guard<std::mutex> g(m);
			ok = k;
			data = std::move(b);
			reads++;
			cv.notify_all();
		};
		return d;
	}
	void wait(size_t n)
	{
		std::unique_lock<std::mutex> l(m);
		cv.wait(l, [&] { return written.size() >= n; });
	}
	size_t count()
	{
		std::lock_guard<std::mutex> g(m);
		return written.size();
	}
	bool get(DiskStorage &s, const LogId &log, const Name &n, std::vector<char> &got)
	{
		std::unique_lock<std::mutex> l(m);
		const int want = reads + 1;
		l.unlock();
		s.log_read(log, n, false);
		l.lock();
		cv.wait(l, [&] { return reads >= want; });
		got = data;
		return ok;
	}
};

std::shared_ptr<const std::vector<char>> shared(std::vector<char> &&b) { return std::make_shared<const std::vector<char>>(std::move(b)); }

}	// namespace

// A request's log at a stage: a value is read from memory until it is written, then from the log's file; a name put again
// is not written again. The storage takes 200 ms an access, so the first value is being written while the next come
TEST(log_written_and_read)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 200 });
	LogTold told;
	DiskStorage s(d, 0, { 1 }, { 0 }, slow);
	s.start(told.done());
	const RequestId r{ 9, 2 };
	const LogId log{ r, 1 };
	const Name a = handed_name(r, 0, 0), b = slice_name(sum_name(r, 1, 3, 0), 2), c = part_name(r, 4, handoff_round, 1);
	const std::vector<char> va = bytes(5000, 'a'), vb = bytes(10, 'b'), vc = bytes(70000, 'c');
	s.log_put(log, a, shared(std::vector<char>(va)));
	s.log_put(log, b, shared(std::vector<char>(vb)));
	std::vector<char> got;
	CHECK(told.get(s, log, b, got) && got == vb && told.count() == 0);	// from memory
	s.log_put(log, a, shared(bytes(5000, 'x')));				// put again: not written again
	s.log_put(log, c, shared(std::vector<char>(vc)));
	told.wait(3);
	CHECK(told.written == (std::vector<Name>{ a, b, c }));
	for (const auto &[n, v] : { std::pair{ a, va }, std::pair{ b, vb }, std::pair{ c, vc } })
		CHECK(told.get(s, log, n, got) && got == v);			// from the file
	CHECK(!told.get(s, log, part_name(r, 4, handoff_round, 2), got) && !told.get(s, LogId{ r, 0 }, a, got));
	struct stat sb;
	CHECK(stat((d + "/n0/logs/9_2_1").c_str(), &sb) == 0 && (size_t)sb.st_size == 3 * 24 + va.size() + vb.size() + vc.size());
}

// A log dropped: what waits to be written is not written, nor told of; what is written, its file, deleted in its turn.
// The storage takes 200 ms an access
TEST(log_dropped)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 200 });
	LogTold told;
	DiskStorage s(d, 0, { 1 }, { 0 }, slow);
	s.start(told.done());
	const RequestId r{ 9, 2 };
	const LogId log{ r, 0 }, other{ RequestId{ 9, 3 }, 0 };
	s.log_put(log, handed_name(r, 0, 0), shared(bytes(100, 'a')));
	told.wait(1);
	CHECK(!gone(d + "/n0/logs/9_2_0"));
	s.log_put(other, handed_name(other.request, 0, 0), shared(bytes(100, 'o')));	// busy with it while the next ones come
	s.log_put(log, handed_name(r, 0, 1), shared(bytes(100, 'b')));
	s.log_drop(log);
	std::vector<char> got;
	CHECK(!told.get(s, log, handed_name(r, 0, 1), got));
	s.log_put(other, handed_name(other.request, 0, 1), shared(bytes(100, 'p')));	// written once the delete is done
	told.wait(3);
	CHECK(told.written == (std::vector<Name>{ handed_name(r, 0, 0), handed_name(other.request, 0, 0), handed_name(other.request, 0, 1) }));
	CHECK(gone(d + "/n0/logs/9_2_0") && !gone(d + "/n0/logs/9_3_0"));
	CHECK(!told.get(s, log, handed_name(r, 0, 0), got));
}

// A storage that is to be emptied (it could not read what a log of it holds): the process is started again once it is
// marked, and the storage the next process finds is one wiped: no log, no checkpoint, no shard nor tables held, the
// first incarnation; and so again of a process that finds the mark and is cut short. The one after is as any
TEST(storage_emptied_as_the_process_starts_again)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const RequestId r{ 9, 2 };
	const LogId log{ r, 1 };
	int restarts = 0;
	{
		DiskStorage first(d, 0, { 1 }, { 0 }, none);
	}
	{
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		DiskStorage::Done done = told.done();
		done.restart = [&] { restarts++; };
		s.start(std::move(done));
		CHECK(s.incarnation == 2 && s.shards() == std::set<int>{ 1 } && s.tables() == std::set<int>{ 0 });
		s.log_put(log, handed_name(r, 0, 0), shared(bytes(100, 'a')));
		CHECK(s.checkpoint_put(at(1, 2), bytes(100, 'c')));
		told.wait(1);
		s.restart_emptied();
		CHECK(restarts == 1 && !gone(d + "/n0/emptied"));
		s.log_put(log, handed_name(r, 0, 1), shared(bytes(100, 'b')));	// (what it still writes goes with the rest)
	}
	CHECK(!gone(d + "/n0/emptied") && !gone(d + "/n0/logs/9_2_1"));
	{
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		CHECK(s.incarnation == 1 && s.shards().empty() && s.tables().empty() && s.held.empty() && s.logs_held().empty());
		CHECK(gone(d + "/n0/emptied") && gone(d + "/n0/logs/9_2_1") && restarts == 1);
	}
	DiskStorage after(d, 0, { 1 }, { 0 }, none);
	CHECK(after.incarnation == 2 && after.shards().empty());
}

// A write that fails, of a log's value, a mark, the shards or the tables held, the incarnation (a file of another kind is
// in the way of it): the storage is to be emptied and the process started again, once, from the storage's own thread.
// The node is told of nothing written from then on, and nothing more is; the storage the next process finds is empty
TEST(storage_emptied_as_it_cannot_write)
{
	const RequestId r{ 9, 2 };
	const LogId log{ r, 1 };
	const Name a = handed_name(r, 0, 0), b = handed_name(r, 0, 1);
	const std::vector<std::pair<const char *, std::function<void(DiskStorage &)>>> writes = {
		{ "logs", [&](DiskStorage &s) { s.log_put(log, b, shared(bytes(100, 'b'))); } },
		{ "requests", [&](DiskStorage &s) { s.mark_put({ r, 1, false, 1 }); } },
		{ "stores", [&](DiskStorage &s) { s.stored(weights_name(2, 0)); } },
		{ "tables", [&](DiskStorage &s) { s.stored(tables_name(1, 0)); } },
		{ "incarnation", [&](DiskStorage &s) { s.incarnation_put(7); } },
	};
	for (const auto &[file, write] : writes) {
		const RunDir rd;
		const std::string path = rd.d + "/n0/" + file, aside = path + ".aside";
		LogTold told;
		std::atomic<int> restarts{ 0 };
		std::atomic<std::thread::id> by;
		{
			DiskStorage s(rd.d, 0, { 1 }, { 0 }, none);
			DiskStorage::Done done = told.done();
			done.restart = [&] {
				by = std::this_thread::get_id();
				restarts++;
			};
			s.start(std::move(done));
			s.log_put(log, a, shared(bytes(100, 'a')));
			told.wait(1);
			const bool there = rename(path.c_str(), aside.c_str()) == 0;
			CHECK(there == (std::string(file) != "requests"));
			if (std::string(file) == "logs")	// (a file in the directory's place)
				close(open(path.c_str(), O_WRONLY | O_CREAT, 0644));
			else					// (a directory in the file's)
				CHECK(mkdir(path.c_str(), 0755) == 0 && mkdir((path + "/x").c_str(), 0755) == 0);
			write(s);
			for (int i = 0; i < 1000 && !restarts; i++)
				sleep_ns(1000000);
			CHECK(restarts == 1 && by.load() != std::this_thread::get_id() && !gone(rd.d + "/n0/emptied"), file);
			if (std::string(file) == "logs")
				unlink(path.c_str());
			else
				CHECK(rmdir((path + "/x").c_str()) == 0 && rmdir(path.c_str()) == 0);
			if (there)
				CHECK(rename(aside.c_str(), path.c_str()) == 0);
			s.log_put(log, b, shared(bytes(100, 'c')));	// (it could be written now)
			s.mark_put({ r, 2, false, 2 });
		}
		CHECK(told.written == std::vector<Name>{ a } && told.marks.empty() && restarts == 1, file);
		DiskStorage s(rd.d, 0, { 1 }, { 0 }, none);
		CHECK(s.incarnation == 1 && s.shards().empty() && s.tables().empty() && s.logs_held().empty() && s.marks_held().empty(), file);
	}
}

// A store that goes writes what was put first; the next incarnation finds each log with the names written in it, and
// reads them back. A value a kill cut short goes, and so does what follows it
TEST(log_found_at_the_start)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const RequestId r{ 9, 2 };
	const LogId log{ r, 1 }, other{ r, 0 };
	const Name a = handed_name(r, 0, 3), b = sum_name(r, 1, 0, 3), c = handed_name(r, 1, 3);
	{
		SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 100 });
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, slow);
		s.start(told.done());
		s.log_put(log, a, shared(bytes(3000, 'a')));
		s.log_put(log, b, shared(bytes(4000, 'b')));
		s.log_put(other, c, shared(bytes(10, 'c')));
		CHECK(told.count() == 0);
	}							// the store goes: what was put is written first
	{
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		s.start(told.done());
		std::vector<StoredLog> held = s.logs_held();
		std::sort(held.begin(), held.end(), [](const StoredLog &x, const StoredLog &y) { return x.id < y.id; });
		CHECK(held.size() == 2 && held[0].id == other && held[0].names == std::vector<Name>{ c } && held[1].id == log &&
		      held[1].names == (std::vector<Name>{ a, b }));
		std::vector<char> got;
		CHECK(told.get(s, log, b, got) && got == bytes(4000, 'b'));
		s.log_put(log, a, shared(bytes(3000, 'x')));	// written already: not again
		s.log_put(log, c, shared(bytes(500, 'c')));
		told.wait(1);
		CHECK(told.written == std::vector<Name>{ c });
	}
	// a kill cuts the last value short: 100 bytes of its 500 written
	struct stat sb;
	CHECK(stat((d + "/n0/logs/9_2_1").c_str(), &sb) == 0 && truncate((d + "/n0/logs/9_2_1").c_str(), sb.st_size - 400) == 0);
	LogTold told;
	DiskStorage s(d, 0, { 1 }, { 0 }, none);
	s.start(told.done());
	bool found = false;
	for (const StoredLog &h : s.logs_held())
		found = found || (h.id == log && h.names == std::vector<Name>{ a, b });
	CHECK(found);
	CHECK(stat((d + "/n0/logs/9_2_1").c_str(), &sb) == 0 && (size_t)sb.st_size == 2 * 24 + 3000 + 4000);
	std::vector<char> got;
	CHECK(!told.get(s, log, c, got) && told.get(s, log, a, got) && got == bytes(3000, 'a'));
}

// The ranges of a shard's weights and of a stage's tables (protocol/io/storage.h, NodeStorage::range_read, range_write): each read and written in its turn on the
// device's storage, at its rate and latency, reads first; a range read is as many bytes as asked, the same each time
// (they stand for the shard's: the model file has its weights). Once said stored, the shard is held, through a restart
// too. The storage takes 1 MB/s and 200 ms an access here
// A stage's tables' rows read for a node that asked them (NodeStorage::rows_read): as the compute side reads them of the
// model's files (Done::rows_of), on the storage's thread before the writes (a step's read), at the device's storage's time for a read a
// row; told (Done::rows_read) with the run, stage and step they are of; one that cannot be read, told so, not read
TEST(rows_read)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 1, 200 });
	std::mutex m;
	std::condition_variable cv;
	std::vector<std::tuple<uint32_t, int, int32_t, bool, std::vector<char>>> read;
	std::vector<std::pair<int, std::vector<int32_t>>> asked;
	auto until = [&](const std::function<bool()> &f) {
		std::unique_lock<std::mutex> l(m);
		return cv.wait_for(l, std::chrono::seconds(20), f);
	};
	{
		DiskStorage s(d, 0, { 1 }, { 0 }, slow);
		DiskStorage::Done done;
		done.rows_of = [&](int g, int T, const std::vector<int32_t> &tokens, std::vector<char> &out, uint64_t &rows) {
			{
				std::lock_guard<std::mutex> l(m);
				asked.emplace_back(g, tokens);
			}
			if (g != 0)
				return false;
			out.assign((size_t)T * 1000, (char)tokens.back());
			rows = 17 * (uint64_t)T;
			return true;
		};
		done.rows_read = [&](uint32_t r, int g, int32_t i, bool ok, std::vector<char> &&b) {
			std::lock_guard<std::mutex> l(m);
			read.emplace_back(r, g, i, ok, std::move(b));
			cv.notify_all();
		};
		s.start(std::move(done));
		const uint64_t t0 = device_ns();
		s.rows_read(3, 0, 7, 2, { 5, 6, 9 });
		s.rows_read(3, 1, 8, 1, { 4 });
		CHECK(until([&] { return read.size() == 2; }));
		const uint64_t took = device_ns() - t0;
		CHECK(asked == (std::vector<std::pair<int, std::vector<int32_t>>>{ { 0, { 5, 6, 9 } }, { 1, { 4 } } }));
		CHECK(std::get<0>(read[0]) == 3 && std::get<1>(read[0]) == 0 && std::get<2>(read[0]) == 7 && std::get<3>(read[0]) &&
		      std::get<4>(read[0]) == std::vector<char>(2000, (char)9));
		CHECK(std::get<1>(read[1]) == 1 && std::get<2>(read[1]) == 8 && !std::get<3>(read[1]) && std::get<4>(read[1]).empty());
		// 34 rows, 2 KB: at least 34 ms
		CHECK(took >= slow.storage.ns(34, 2000), std::format("{:.3f} s", took / 1e9));
	}
}

TEST(shard_ranges)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 1, 200 });
	std::mutex m;
	std::condition_variable cv;
	std::vector<std::tuple<Name, bool, std::vector<char>>> read;
	std::vector<Name> written;
	auto until = [&](const std::function<bool()> &f) {
		std::unique_lock<std::mutex> l(m);
		return cv.wait_for(l, std::chrono::seconds(20), f);
	};
	{
		DiskStorage s(d, 0, { 1 }, { 0 }, slow);
		DiskStorage::Done done;
		done.range_read = [&](const Name &range, bool ok, std::vector<char> &&b) {
			std::lock_guard<std::mutex> g(m);
			read.emplace_back(range, ok, std::move(b));
			cv.notify_all();
		};
		done.range_written = [&](const Name &range) {
			std::lock_guard<std::mutex> g(m);
			written.push_back(range);
			cv.notify_all();
		};
		s.start(std::move(done));
		const uint64_t t0 = device_ns();
		s.range_write(weights_name(2, 0), 0, bytes(100000, 'w'));
		s.range_write(weights_name(2, 1), 100000, bytes(50000, 'w'));
		s.range_read(weights_name(1, 3), 300000, 100000);
		s.range_read(weights_name(1, 3), 300000, 100000);
		CHECK(until([&] { return written.size() == 2 && read.size() == 2; }));
		const uint64_t took = device_ns() - t0;
		CHECK(std::get<0>(read[0]) == weights_name(1, 3) && std::get<1>(read[0]) && std::get<2>(read[0]).size() == 100000 &&
		      std::get<2>(read[1]) == std::get<2>(read[0]));
		CHECK(written == (std::vector<Name>{ weights_name(2, 0), weights_name(2, 1) }));
		// four accesses, 350 KB: at least 0.8 s and 0.35 s
		CHECK(took >= slow.storage.ns(4, 350000), std::format("{:.3f} s", took / 1e9));
		CHECK(!s.holds(2));
		s.stored(weights_name(2, 0));
		for (int i = 0; i < 2000 && !s.holds(2); i++)
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		CHECK(s.shards() == (std::set<int>{ 1, 2 }));
		// a range of what it does not hold is not read; a stage's tables are held alike, once stored
		CHECK(s.tables() == (std::set<int>{ 0 }) && !s.holds_tables(1));
		s.range_read(tables_name(1, 0), 0, 1000);
		CHECK(until([&] { return read.size() == 3; }) && !std::get<1>(read[2]) && std::get<2>(read[2]).empty());
		s.stored(tables_name(1, 0));
		CHECK(s.holds_tables(1));
	}
	DiskStorage s(d, 0, { 1 }, { 0 }, none);	// a restart: the shards and the tables it held
	CHECK(s.shards() == (std::set<int>{ 1, 2 }));
	for (int i = 0; i < 2000 && s.tables().size() < 2; i++)	// (the file that says so is written in its turn)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
