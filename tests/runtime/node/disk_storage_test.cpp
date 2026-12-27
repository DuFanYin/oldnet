// Tests of a node's storage (runtime/node/disk_storage.h).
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

#include "device/clock.h"
#include "gguf.h"
#include "model/model.h"
#include "protocol/base/reduce.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/budget.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/run_plan.h"
#include "tests/runtime/harness.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

SharedDevice none(CoreCosts{}, StorageSpec{});  // a device whose storage is not emulated: as fast as it goes

std::vector<char> bytes(size_t n, char c)
{
	std::vector<char> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = (char)(c + i % 97);
	return v;
}

bool gone(const std::string &p)
{
	struct stat sb;
	return stat(p.c_str(), &sb) != 0;
}

}  // namespace

// An incarnation learnt is written in its turn, before the store ends, and the next start goes on from it
TEST(incarnation_put)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	{
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		CHECK(s.incarnation == 1);
		s.raise_incarnation(7);
		CHECK(s.incarnation == 7);
	}
	DiskStorage s(d, 0, { 1 }, { 0 }, none);
	CHECK(s.incarnation == 8);
}

namespace {

// A store's logs, as it tells of them (Done::log_written, Done::log_read, from the storage's thread, or the caller's
// for a value not written yet), waited for. Made before the store, so that the store, which tells it from its own
// thread until it goes, goes first
struct LogTold {
	std::mutex m;
	std::condition_variable cv;
	std::vector<ValueName> written;
	std::vector<RequestMark> marks;
	int reads = 0;
	bool ok = false;
	std::vector<char> data;
	DiskStorage::Done done()
	{
		DiskStorage::Done d;
		d.log_written = [this](const LogId &, const ValueName &name) {
			std::lock_guard<std::mutex> g(m);
			written.push_back(name);
			cv.notify_all();
		};
		d.mark_written = [this](const RequestMark &k) {
			std::lock_guard<std::mutex> g(m);
			marks.push_back(k);
			cv.notify_all();
		};
		d.log_read = [this](const LogId &, const ValueName &, bool k, std::vector<char> &&bytes) {
			std::lock_guard<std::mutex> g(m);
			ok = k;
			data = std::move(bytes);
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
	bool get(DiskStorage &s, const LogId &log, const ValueName &name, std::vector<char> &got)
	{
		std::unique_lock<std::mutex> l(m);
		const int want = reads + 1;
		l.unlock();
		s.read_log(log, name, false);
		l.lock();
		cv.wait(l, [&] { return reads >= want; });
		got = data;
		return ok;
	}
};

std::shared_ptr<const std::vector<char>> shared(std::vector<char> &&bytes)
{
	return std::make_shared<const std::vector<char>>(std::move(bytes));
}

}  // namespace

// A request's log at a stage: a value is read from memory until it is written, then from the log's file; a name put
// again is not written again. The storage takes 200 ms an access, so the first value is being written while the next
// come
TEST(log_written_and_read)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 200 });
	LogTold told;
	DiskStorage s(d, 0, { 1 }, { 0 }, slow);
	s.start(told.done());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 0), b = slice_name(sum_name(request, 1, 3, 0), 2),
			c = partial_sum_name(request, 4, handoff_allreduce, 1);
	const std::vector<char> va = bytes(5000, 'a'), vb = bytes(10, 'b'), vc = bytes(70000, 'c');
	s.append_log(log, a, shared(std::vector<char>(va)));
	s.append_log(log, b, shared(std::vector<char>(vb)));
	std::vector<char> got;
	CHECK(told.get(s, log, b, got) && got == vb && told.count() == 0);  // from memory
	s.append_log(log, a, shared(bytes(5000, 'x')));                     // put again: not written again
	s.append_log(log, c, shared(std::vector<char>(vc)));
	told.wait(3);
	CHECK(told.written == (std::vector<ValueName>{ a, b, c }));
	for (const auto &[n, v] : { std::pair{ a, va }, std::pair{ b, vb }, std::pair{ c, vc } })
		CHECK(told.get(s, log, n, got) && got == v);  // from the file
	CHECK(!told.get(s, log, partial_sum_name(request, 4, handoff_allreduce, 2), got) &&
		!told.get(s, LogId{ request, 0 }, a, got));
	struct stat sb;
	CHECK(stat((d + "/n0/logs/9_2_1").c_str(), &sb) == 0 &&
		(size_t)sb.st_size == 3 * 24 + va.size() + vb.size() + vc.size());
}

// With a storage of a rate and a latency a value takes the latency and its bytes at that rate to write, and to read
// back from the storage; one not written yet is read from memory at once
TEST(log_at_rate)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	SharedDevice dev(CoreCosts{}, StorageSpec{ 10, 100 });  // 10 MB/s and 100 ms: 2 MB in 0.3 s
	LogTold told;
	DiskStorage s(d, 0, { 1 }, { 0 }, dev);
	s.start(told.done());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 3);
	const std::vector<char> want = bytes(2000000, 'r');
	const uint64_t put = device_ns();
	s.append_log(log, a, shared(std::vector<char>(want)));
	std::vector<char> got;
	uint64_t t = device_ns();
	CHECK(told.get(s, log, a, got) && got == want);
	CHECK(device_ns() - t < 100000000);  // from memory
	told.wait(1);
	CHECK(device_ns() - put >= 300000000);  // written
	got.clear();
	t = device_ns();
	CHECK(told.get(s, log, a, got) && got == want);
	CHECK(device_ns() - t >= 300000000);  // read back
}

// A store ended while it reads a value back at the storage's rate (2 MB at 1 MB/s: 2 s) stops the read at once: nobody
// waits for it (its node is ending); the log stays as it was
TEST(log_read_stops_at_the_end)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 3);
	const std::vector<char> want = bytes(2000000, 'e');
	{
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		s.start(told.done());
		s.append_log(log, a, shared(std::vector<char>(want)));
		told.wait(1);
	}
	SharedDevice dev(CoreCosts{}, StorageSpec{ 1, 0 });
	{
		LogTold told;
		auto s = std::make_unique<DiskStorage>(d, 0, std::set<int>{ 1 }, std::set<int>{ 0 }, dev);
		CHECK(s->stored_logs().size() == 1);
		s->start(told.done());
		s->read_log(log, a, false);
		usleep(200000);  // reading
		const uint64_t t0 = device_ns();
		s.reset();
		// what the end cuts short is the wait for the rate, 1.8 s more; the file's read itself is not, and
		// takes what the host's disk takes (its cache dropped when it was written: 130 ms for 2 MB on a shared
		// host, more at times)
		CHECK(since(t0) < 1.0);
		CHECK(told.reads == 0);
	}
	LogTold told;
	DiskStorage s(d, 0, { 1 }, { 0 }, none);
	s.start(told.done());
	std::vector<char> got;
	CHECK(told.get(s, log, a, got) && got == want);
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
	const RequestId request{ 9, 2 };
	const LogId log{ request, 0 }, other{ RequestId{ 9, 3 }, 0 };
	s.append_log(log, stage_output_name(request, 0, 0), shared(bytes(100, 'a')));
	told.wait(1);
	CHECK(!gone(d + "/n0/logs/9_2_0"));
	s.append_log(other, stage_output_name(other.request, 0, 0),
		shared(bytes(100, 'o')));  // busy with it while the next ones come
	s.append_log(log, stage_output_name(request, 0, 1), shared(bytes(100, 'b')));
	s.drop_log(log);
	std::vector<char> got;
	CHECK(!told.get(s, log, stage_output_name(request, 0, 1), got));
	s.append_log(other, stage_output_name(other.request, 0, 1),
		shared(bytes(100, 'p')));  // written once the delete is done
	told.wait(3);
	CHECK(told.written ==
		(std::vector<ValueName>{ stage_output_name(request, 0, 0), stage_output_name(other.request, 0, 0),
			stage_output_name(other.request, 0, 1) }));
	CHECK(gone(d + "/n0/logs/9_2_0") && !gone(d + "/n0/logs/9_3_0"));
	CHECK(!told.get(s, log, stage_output_name(request, 0, 0), got));
}

// A storage that is to be emptied (it could not read what a log of it holds): the process is started again once it is
// marked, and the storage the next process finds is one wiped: no log, no shard nor tables held, the first
// incarnation; and so again of a process that finds the mark and is cut short. The one after is as any
TEST(storage_emptied_as_the_process_starts_again)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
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
		s.append_log(log, stage_output_name(request, 0, 0), shared(bytes(100, 'a')));
		told.wait(1);
		s.wipe_and_restart();
		CHECK(restarts == 1 && !gone(d + "/n0/emptied"));
		s.append_log(log, stage_output_name(request, 0, 1),
			shared(bytes(100, 'b')));  // (what it still writes goes with the rest)
	}
	CHECK(!gone(d + "/n0/emptied") && !gone(d + "/n0/logs/9_2_1"));
	{
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		CHECK(s.incarnation == 1 && s.shards().empty() && s.tables().empty() && s.stored_logs().empty());
		CHECK(gone(d + "/n0/emptied") && gone(d + "/n0/logs/9_2_1") && restarts == 1);
	}
	DiskStorage after(d, 0, { 1 }, { 0 }, none);
	CHECK(after.incarnation == 2 && after.shards().empty());
}

// A write that fails, of a log's value, a mark, the shards or the tables held, the incarnation (a file of another kind
// is in the way of it): the storage is to be emptied and the process started again, once, from the storage's own
// thread. The node is told of nothing written from then on, and nothing more is; the storage the next process finds is
// empty
TEST(storage_emptied_as_it_cannot_write)
{
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 0), b = stage_output_name(request, 0, 1);
	const std::vector<std::pair<const char *, std::function<void(DiskStorage &)>>> writes = {
		{ "logs", [&](DiskStorage &s) { s.append_log(log, b, shared(bytes(100, 'b'))); } },
		{ "requests", [&](DiskStorage &s) { s.write_mark({ request, 0, 1 }); } },
		{ "stores", [&](DiskStorage &s) { s.mark_object_stored(weights_name(2, 0)); } },
		{ "tables", [&](DiskStorage &s) { s.mark_object_stored(tables_name(1, 0)); } },
		{ "incarnation", [&](DiskStorage &s) { s.raise_incarnation(7); } },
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
			s.append_log(log, a, shared(bytes(100, 'a')));
			told.wait(1);
			const bool there = rename(path.c_str(), aside.c_str()) == 0;
			CHECK(there == (std::string(file) != "requests"));
			if (std::string(file) == "logs")  // (a file in the directory's place)
				close(open(path.c_str(), O_WRONLY | O_CREAT, 0644));
			else  // (a directory in the file's)
				CHECK(mkdir(path.c_str(), 0755) == 0 && mkdir((path + "/x").c_str(), 0755) == 0);
			write(s);
			for (int i = 0; i < 1000 && !restarts; i++)
				sleep_ns(1000000);
			CHECK(restarts == 1 && by.load() != std::this_thread::get_id() && !gone(rd.d + "/n0/emptied"),
				file);
			if (std::string(file) == "logs")
				unlink(path.c_str());
			else
				CHECK(rmdir((path + "/x").c_str()) == 0 && rmdir(path.c_str()) == 0);
			if (there)
				CHECK(rename(aside.c_str(), path.c_str()) == 0);
			s.append_log(log, b, shared(bytes(100, 'c')));  // (it could be written now)
			s.write_mark({ request, 0, 2 });
		}
		CHECK(told.written == std::vector<ValueName>{ a } && told.marks.empty() && restarts == 1, file);
		DiskStorage s(rd.d, 0, { 1 }, { 0 }, none);
		CHECK(s.incarnation == 1 && s.shards().empty() && s.tables().empty() && s.stored_logs().empty() &&
				s.stored_marks().empty(),
			file);
	}
}

// A store that goes writes what was put first; the next incarnation finds each log with the names written in it, and
// reads them back. A value a kill cut short goes, and so does what follows it
TEST(log_found_at_the_start)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 }, other{ request, 0 };
	const ValueName a = stage_output_name(request, 0, 3), b = sum_name(request, 1, 0, 3),
			c = stage_output_name(request, 1, 3);
	{
		SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 100 });
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, slow);
		s.start(told.done());
		s.append_log(log, a, shared(bytes(3000, 'a')));
		s.append_log(log, b, shared(bytes(4000, 'b')));
		s.append_log(other, c, shared(bytes(10, 'c')));
		CHECK(told.count() == 0);
	}  // the store goes: what was put is written first
	{
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		s.start(told.done());
		std::vector<StoredLog> stored_logs = s.stored_logs();
		std::sort(stored_logs.begin(), stored_logs.end(),
			[](const StoredLog &x, const StoredLog &y) { return x.id < y.id; });
		CHECK(stored_logs.size() == 2 && stored_logs[0].id == other &&
			stored_logs[0].names == std::vector<ValueName>{ c } && stored_logs[1].id == log &&
			stored_logs[1].names == (std::vector<ValueName>{ a, b }));
		std::vector<char> got;
		CHECK(told.get(s, log, b, got) && got == bytes(4000, 'b'));
		s.append_log(log, a, shared(bytes(3000, 'x')));  // written already: not again
		s.append_log(log, c, shared(bytes(500, 'c')));
		told.wait(1);
		CHECK(told.written == std::vector<ValueName>{ c });
	}
	// a kill cuts the last value short: 100 bytes of its 500 written
	struct stat sb;
	CHECK(stat((d + "/n0/logs/9_2_1").c_str(), &sb) == 0 &&
		truncate((d + "/n0/logs/9_2_1").c_str(), sb.st_size - 400) == 0);
	LogTold told;
	DiskStorage s(d, 0, { 1 }, { 0 }, none);
	s.start(told.done());
	bool found = false;
	for (const StoredLog &h : s.stored_logs())
		found = found || (h.id == log && h.names == std::vector<ValueName>{ a, b });
	CHECK(found);
	CHECK(stat((d + "/n0/logs/9_2_1").c_str(), &sb) == 0 && (size_t)sb.st_size == 2 * 24 + 3000 + 4000);
	std::vector<char> got;
	CHECK(!told.get(s, log, c, got) && told.get(s, log, a, got) && got == bytes(3000, 'a'));
}

// A log dropped and put again before its file is deleted is begun anew: what is put after is written after the delete
TEST(log_dropped_and_put_again)
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 3), b = sum_name(request, 1, 0, 3);
	{
		SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 100 });
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, slow);
		s.start(told.done());
		s.append_log(log, a, shared(bytes(30, 'a')));
		s.append_log(log, b, shared(bytes(40, 'b')));
		told.wait(2);
		s.drop_log(log);
		std::vector<char> got;
		CHECK(!told.get(s, log, a, got));
		s.append_log(log, a, shared(bytes(50, 'x')));
		told.wait(3);
		CHECK(told.get(s, log, a, got) && got == bytes(50, 'x') && !told.get(s, log, b, got));
	}
	const DiskStorage s(d, 0, { 1 }, { 0 }, none);
	CHECK(s.stored_logs().size() == 1 && s.stored_logs()[0].names == std::vector<ValueName>{ a });
}

// The marks of the requests: a line each, written after what was put before them and told of in their order; found at
// the start, each requester's last, whatever a kill cut short at the end of the file gone, and appended to from there.
// The file is written again with those alone once it is twice as long, and at least 64 lines. A header is found with
// its bytes. An emptied storage has no mark
TEST(marks_written_and_found)
{
	const RunDir rd;
	const std::string &d = rd.d, file = d + "/n0/requests";
	CHECK(!d.empty());
	const RequestId request{ 9, 2 }, q{ 10, 1 };
	const RequestMark m1{ request, 2, 7 }, m2{ q, 0, 0 }, m3{ { 9, 3 }, 0, 0 }, last{ { 9, 65 }, 0, 0 },
		m4{ { 11, 1 }, 0, 0 };
	const auto size = [&] {
		struct stat sb;
		return stat(file.c_str(), &sb) == 0 ? (size_t)sb.st_size : 0;
	};
	{
		SharedDevice slow(CoreCosts{}, StorageSpec{ 0, 50 });
		std::vector<std::pair<size_t, size_t>> as_written;  // as each value is told written, on the storage's
								    // thread: the file's size, the marks told of
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, slow);
		CHECK(s.stored_marks().empty());
		DiskStorage::Done done = told.done();
		done.log_written = [&, tell = done.log_written](const LogId &log, const ValueName &name) {
			as_written.emplace_back(size(), told.marks.size());
			tell(log, name);
		};
		s.start(std::move(done));
		s.append_log(header_log_id(request), request_name(request), shared(bytes(30, 'r')));
		s.write_mark(m1);
		s.append_log(header_log_id(request), token_name(request, 4), shared(bytes(4, 't')));
		s.write_mark(m2);
		told.wait(2);
		CHECK(as_written == (std::vector<std::pair<size_t, size_t>>{ { 0, 0 }, { request_mark_bytes, 1 } }));
	}  // the store goes: what was put is written first
	CHECK(size() == 2 * request_mark_bytes);
	{
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		CHECK(s.stored_marks() == (std::vector<RequestMark>{ m1, m2 }));
		const std::vector<StoredLog> stored_logs = s.stored_logs();
		CHECK(stored_logs.size() == 1 && stored_logs[0].id == header_log_id(request) &&
			stored_logs[0].names ==
				(std::vector<ValueName>{ request_name(request), token_name(request, 4) }));
		s.start(told.done());
		s.write_mark(m3);
	}
	CHECK(size() == 3 * request_mark_bytes && truncate(file.c_str(), 3 * request_mark_bytes - 5) == 0);
	{  // m3 cut short
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		CHECK(s.stored_marks() == (std::vector<RequestMark>{ m1, m2 }) && size() == 2 * request_mark_bytes);
		s.start(told.done());
		for (uint32_t i = 0; i < 62; i++)
			s.write_mark({ { 9, 4 + i }, 0, 0 });
	}
	CHECK(size() == 64 * request_mark_bytes);
	{
		LogTold told;
		DiskStorage s(d, 0, { 1 }, { 0 }, none);
		s.start(told.done());
		s.write_mark(m4);
	}
	CHECK(size() == 3 * request_mark_bytes);
	DiskStorage s(d, 0, { 1 }, { 0 }, none);
	CHECK(s.stored_marks() == (std::vector<RequestMark>{ last, m2, m4 }));
	s.wipe_and_restart();
	CHECK(DiskStorage(d, 0, { 1 }, { 0 }, none).stored_marks().empty() && size() == 0);
}

// The ranges of a shard's weights and of a stage's tables (protocol/io/storage.h, NodeStorage::read_range,
// write_range): each read and written in its turn on the device's storage, at its rate and latency, reads first; a
// range read is as many bytes as asked, the same each time (they stand for the shard's: the model file has its
// weights). Once said stored, the shard is held, through a restart too. The storage takes 1 MB/s and 200 ms an access
// here A stage's tables' rows read for a node that asked them (NodeStorage::read_table_rows): as the compute side reads
// them of the model's files (Done::rows_of), on the storage's thread before the writes (a step's read), at the device's
// storage's time for a read a row; told (Done::rows_read) with the run, stage and step they are of; one that cannot be
// read, told so, not read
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
		done.rows_of = [&](int stage, int token_count, const std::vector<int32_t> &tokens,
				       std::vector<char> &out, uint64_t &rows) {
			{
				std::lock_guard<std::mutex> l(m);
				asked.emplace_back(stage, tokens);
			}
			if (stage != 0)
				return false;
			out.assign((size_t)token_count * 1000, (char)tokens.back());
			rows = 17 * (uint64_t)token_count;
			return true;
		};
		done.rows_read = [&](uint32_t r, int stage, int32_t i, bool ok, std::vector<char> &&bytes) {
			std::lock_guard<std::mutex> l(m);
			read.emplace_back(r, stage, i, ok, std::move(bytes));
			cv.notify_all();
		};
		s.start(std::move(done));
		const uint64_t t0 = device_ns();
		s.read_table_rows(3, 0, 7, 2, { 5, 6, 9 });
		s.read_table_rows(3, 1, 8, 1, { 4 });
		CHECK(until([&] { return read.size() == 2; }));
		const uint64_t took = device_ns() - t0;
		CHECK(asked == (std::vector<std::pair<int, std::vector<int32_t>>>{ { 0, { 5, 6, 9 } }, { 1, { 4 } } }));
		CHECK(std::get<0>(read[0]) == 3 && std::get<1>(read[0]) == 0 && std::get<2>(read[0]) == 7 &&
			std::get<3>(read[0]) && std::get<4>(read[0]) == std::vector<char>(2000, (char)9));
		CHECK(std::get<1>(read[1]) == 1 && std::get<2>(read[1]) == 8 && !std::get<3>(read[1]) &&
			std::get<4>(read[1]).empty());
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
	std::vector<std::tuple<ValueName, bool, std::vector<char>>> read;
	std::vector<ValueName> written;
	auto until = [&](const std::function<bool()> &f) {
		std::unique_lock<std::mutex> l(m);
		return cv.wait_for(l, std::chrono::seconds(20), f);
	};
	{
		DiskStorage s(d, 0, { 1 }, { 0 }, slow);
		DiskStorage::Done done;
		done.range_read = [&](const ValueName &range, bool ok, std::vector<char> &&bytes) {
			std::lock_guard<std::mutex> g(m);
			read.emplace_back(range, ok, std::move(bytes));
			cv.notify_all();
		};
		done.range_written = [&](const ValueName &range) {
			std::lock_guard<std::mutex> g(m);
			written.push_back(range);
			cv.notify_all();
		};
		s.start(std::move(done));
		const uint64_t t0 = device_ns();
		s.write_range(weights_name(2, 0), 0, bytes(100000, 'w'));
		s.write_range(weights_name(2, 1), 100000, bytes(50000, 'w'));
		s.read_range(weights_name(1, 3), 300000, 100000);
		s.read_range(weights_name(1, 3), 300000, 100000);
		CHECK(until([&] { return written.size() == 2 && read.size() == 2; }));
		const uint64_t took = device_ns() - t0;
		CHECK(std::get<0>(read[0]) == weights_name(1, 3) && std::get<1>(read[0]) &&
			std::get<2>(read[0]).size() == 100000 && std::get<2>(read[1]) == std::get<2>(read[0]));
		CHECK(written == (std::vector<ValueName>{ weights_name(2, 0), weights_name(2, 1) }));
		// four accesses, 350 KB: at least 0.8 s and 0.35 s
		CHECK(took >= slow.storage.ns(4, 350000), std::format("{:.3f} s", took / 1e9));
		CHECK(!s.holds(2));
		s.mark_object_stored(weights_name(2, 0));
		for (int i = 0; i < 2000 && !s.holds(2); i++)
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		CHECK(s.shards() == (std::set<int>{ 1, 2 }));
		// a range of what it does not hold is not read; a stage's tables are held alike, once stored
		CHECK(s.tables() == (std::set<int>{ 0 }) && !s.holds_tables(1));
		s.read_range(tables_name(1, 0), 0, 1000);
		CHECK(until([&] { return read.size() == 3; }) && !std::get<1>(read[2]) && std::get<2>(read[2]).empty());
		s.mark_object_stored(tables_name(1, 0));
		CHECK(s.holds_tables(1));
	}
	DiskStorage s(d, 0, { 1 }, { 0 }, none);  // a restart: the shards and the tables it held
	CHECK(s.shards() == (std::set<int>{ 1, 2 }));
	for (int i = 0; i < 2000 && s.tables().size() < 2; i++)  // (the file that says so is written in its turn)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
