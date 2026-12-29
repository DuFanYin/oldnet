// Tests of a node's storage (runtime/node/disk_storage.h).
#include "runtime/node/disk_storage.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "device/clock.h"
#include "device/spec.h"
#include "runtime/node/storage_thread.h"
#include "tests/check.h"
#include "tests/runtime/harness.h"
#include "tests/waiting.h"

using namespace device;
using namespace protocol;
using namespace runtime;

namespace {

// A test's directory, and the thread its storages work on: it takes only what the host takes, and ends with the test.
struct Run : RunDir {
	mutable StorageThread host_speed;
};

constexpr std::chrono::minutes give_up{ 1 };  // only a test that fails waits for so long

// Node 0's storage in the run's directory. The layout has it store shard 1 and the tables of stage 0.
DiskStorage open_storage(const Run &run, StorageThread &storage_thread)
{
	return DiskStorage(run.path, 0, { 1 }, { 0 }, storage_thread);
}

DiskStorage open_storage(const Run &run) { return open_storage(run, run.host_speed); }

// Has the storage from when it is made until it lets go: nothing else that is asked of the storage is done meanwhile.
// Made after the DiskStorage whose requests are to wait.
class HeldStorage {
public:
	explicit HeldStorage(StorageThread &storage_thread)
	{
		storage_thread.add_job(StorageTier::step, device_ns(), [state = state_] {
			state->has_storage.release();
			state->may_release.acquire();
			return StorageWork{};
		}, [](uint64_t) {});
		CHECK(state_->has_storage.try_acquire_for(give_up));
	}
	~HeldStorage() { release(); }
	HeldStorage(const HeldStorage &) = delete;
	HeldStorage &operator=(const HeldStorage &) = delete;
	void release()
	{
		if (!std::exchange(is_released_, true))
			state_->may_release.release();
	}

private:
	struct State {
		std::binary_semaphore has_storage{ 0 }, may_release{ 0 };
	};
	const std::shared_ptr<State> state_ =
		std::make_shared<State>();  // (the storage's thread may be the last to use it)
	bool is_released_ = false;
};

// So many bytes that begin with this one and are not all the same.
std::vector<char> bytes(size_t size, char first)
{
	std::vector<char> bytes(size);
	for (size_t i = 0; i < size; i++)
		bytes[i] = (char)(first + i % 97);
	return bytes;
}

bool is_gone(const std::string &path)
{
	struct stat about;
	return stat(path.c_str(), &about) != 0;
}

}  // namespace

// The incarnation that the node was told of is written before the storage ends. The next start takes the one after it.
TEST(disk_storage_goes_on_from_an_incarnation_it_was_told)
{
	const Run run;
	{
		DiskStorage storage = open_storage(run);
		CHECK(storage.incarnation() == 1);
		storage.raise_incarnation(7);
		CHECK(storage.incarnation() == 7);
	}
	DiskStorage storage = open_storage(run);
	CHECK(storage.incarnation() == 8);
}

namespace {

// What a storage told of its logs and marks. It is made before the storage, whose thread tells it until the storage
// ends.
struct ToldAnswers {
	std::mutex mutex;
	std::condition_variable changed;
	std::vector<ValueName> written;
	std::vector<RequestMark> marks;
	int reads = 0;
	std::optional<std::vector<char>> last_read;  // nothing: it could not be read

	DiskStorage::Hooks hooks()
	{
		return { .answer = [this](StorageAnswer &&answer) {
			const std::lock_guard<std::mutex> lock(mutex);
			if (const LogWritten *log_written = std::get_if<LogWritten>(&answer)) {
				written.push_back(log_written->value);
			} else if (const MarkWritten *mark_written = std::get_if<MarkWritten>(&answer)) {
				marks.push_back(mark_written->mark);
			} else if (LogRead *log_read = std::get_if<LogRead>(&answer)) {
				last_read = log_read->ok ? std::optional(std::move(log_read->data)) : std::nullopt;
				reads++;
			}
			changed.notify_all();
		} };
	}
	void wait_for_written(size_t count)
	{
		std::unique_lock<std::mutex> lock(mutex);
		CHECK(changed.wait_for(lock, give_up, [&] { return written.size() >= count; }));
	}
	size_t written_count()
	{
		const std::lock_guard<std::mutex> lock(mutex);
		return written.size();
	}
	// The value that the read of this number gave (the first is 1), waited for.
	std::optional<std::vector<char>> wait_for_read(int number)
	{
		std::unique_lock<std::mutex> lock(mutex);
		CHECK(changed.wait_for(lock, give_up, [&] { return reads >= number; }));
		return last_read;
	}
	// Reads a value, and waits for it.
	std::optional<std::vector<char>> read(DiskStorage &storage, const LogId &log, const ValueName &name)
	{
		const int number = read_count() + 1;
		storage.read_log(log, name, false);
		return wait_for_read(number);
	}
	int read_count()
	{
		const std::lock_guard<std::mutex> lock(mutex);
		return reads;
	}
};

std::shared_ptr<const std::vector<char>> shared(std::vector<char> &&bytes)
{
	return std::make_shared<const std::vector<char>>(std::move(bytes));
}

}  // namespace

// A value of a log is read from memory until it is written, and then from the log's file. A name that is appended again
// is not written again.
TEST(disk_storage_reads_a_value_from_memory_until_it_is_written)
{
	const Run run;
	ToldAnswers told;
	DiskStorage storage = open_storage(run);
	storage.start(told.hooks());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 0), b = slice_name(sum_name(request, 1, 3, 0), 2),
			c = partial_sum_name(request, 4, handoff_allreduce, 1);
	const std::vector<char> va = bytes(5000, 'a'), vb = bytes(10, 'b'), vc = bytes(70000, 'c');
	HeldStorage held(run.host_speed);
	storage.append_log(log, a, shared(std::vector<char>(va)));
	storage.append_log(log, b, shared(std::vector<char>(vb)));
	CHECK(told.read(storage, log, b) == vb && told.written_count() == 0);  // from memory
	storage.append_log(log, a, shared(bytes(5000, 'x')));                  // put again: not written again
	storage.append_log(log, c, shared(std::vector<char>(vc)));
	held.release();
	told.wait_for_written(3);
	CHECK(told.written == (std::vector<ValueName>{ a, b, c }));
	for (const auto &[n, v] : { std::pair{ a, va }, std::pair{ b, vb }, std::pair{ c, vc } })
		CHECK(told.read(storage, log, n) == v);  // from the file
	CHECK(!told.read(storage, log, partial_sum_name(request, 4, handoff_allreduce, 2)) &&
		!told.read(storage, LogId{ request, 0 }, a));
	struct stat about;
	CHECK(stat((run.path + "/n0/logs/9_2_1").c_str(), &about) == 0 &&
		(size_t)about.st_size == 3 * 24 + va.size() + vb.size() + vc.size());
}

// Writing a value takes the storage's latency and then the value's bytes at its rate, and reading it back takes the
// same. A value that is not written yet is read from memory, without the storage.
TEST(disk_storage_writes_and_reads_a_log_in_the_devices_time)
{
	const Run run;
	StorageThread slow(StorageSpec{ 10, 100 });  // 10 MB/s and 100 ms: 2 MB in 0.3 s
	ToldAnswers told;
	DiskStorage storage = open_storage(run, slow);
	storage.start(told.hooks());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 3);
	const std::vector<char> want = bytes(2000000, 'r');
	HeldStorage held(slow);
	const uint64_t put = device_ns();
	storage.append_log(log, a, shared(std::vector<char>(want)));
	CHECK(told.read(storage, log, a) == want && told.written_count() == 0);
	held.release();
	told.wait_for_written(1);
	CHECK(device_ns() - put >= 300000000);
	const uint64_t t = device_ns();
	CHECK(told.read(storage, log, a) == want);
	CHECK(device_ns() - t >= 300000000);
}

// A storage that ends does not wait for a read, nor for the turn of it that is under way, and tells of nothing. The log
// stays as it was. The device takes more than 100 s for the turn here.
TEST(disk_storage_that_ends_waits_for_no_read)
{
	const Run run;
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 3);
	const std::vector<char> want = bytes(2000000, 'e');
	{
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		storage.start(told.hooks());
		storage.append_log(log, a, shared(std::vector<char>(want)));
		told.wait_for_written(1);
	}
	StorageThread slow(StorageSpec{ 0.005, 0 });
	{
		ToldAnswers told;
		auto storage = std::make_unique<DiskStorage>(run.path, 0, std::set<int>{ 1 }, std::set<int>{ 0 }, slow);
		CHECK(storage->stored_logs().size() == 1);
		storage->start(told.hooks());
		const uint64_t asked = device_ns();
		storage->read_log(log, a, false);
		CHECK(tests::wait_until([&] { return slow.counts().turns > 0; }));  // the read is under way
		storage.reset();
		CHECK(told.reads == 0 && device_ns() - asked < 100000000000);
	}
	ToldAnswers told;
	DiskStorage storage = open_storage(run);
	storage.start(told.hooks());
	CHECK(told.read(storage, log, a) == want);
}

// What waits to be written of a log that is dropped is not written, and nobody is told of it. The file, with what was
// written before, is deleted in its turn.
TEST(disk_storage_drops_what_waits_to_be_written_with_its_log)
{
	const Run run;
	ToldAnswers told;
	DiskStorage storage = open_storage(run);
	storage.start(told.hooks());
	const RequestId request{ 9, 2 };
	const LogId log{ request, 0 }, other{ RequestId{ 9, 3 }, 0 };
	storage.append_log(log, stage_output_name(request, 0, 0), shared(bytes(100, 'a')));
	told.wait_for_written(1);
	CHECK(!is_gone(run.path + "/n0/logs/9_2_0"));
	HeldStorage held(run.host_speed);
	storage.append_log(other, stage_output_name(other.request, 0, 0), shared(bytes(100, 'o')));
	storage.append_log(log, stage_output_name(request, 0, 1), shared(bytes(100, 'b')));
	storage.drop_log(log);
	storage.read_log(log, stage_output_name(request, 0, 1), false);
	storage.append_log(other, stage_output_name(other.request, 0, 1),
		shared(bytes(100, 'p')));  // written once the delete is done
	held.release();
	CHECK(!told.wait_for_read(1));
	told.wait_for_written(3);
	CHECK(told.written ==
		(std::vector<ValueName>{ stage_output_name(request, 0, 0), stage_output_name(other.request, 0, 0),
			stage_output_name(other.request, 0, 1) }));
	CHECK(is_gone(run.path + "/n0/logs/9_2_0") && !is_gone(run.path + "/n0/logs/9_3_0"));
	CHECK(!told.read(storage, log, stage_output_name(request, 0, 0)));
}

// A node that cannot trust its storage marks it and restarts. The next process then finds a wiped storage: no log,
// no shard, no tables, the first incarnation. The start after that one finds it as it was left. The process
// restarts once, however often it is asked to.
TEST(disk_storage_is_wiped_as_the_process_restarts)
{
	const Run run;
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	int restarts = 0;
	{
		DiskStorage first = open_storage(run);
	}
	{
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		DiskStorage::Hooks hooks = told.hooks();
		hooks.restart = [&] { restarts++; };
		storage.start(std::move(hooks));
		CHECK(storage.incarnation() == 2 && storage.shards() == std::set<int>{ 1 } &&
			storage.tables() == std::set<int>{ 0 });
		storage.append_log(log, stage_output_name(request, 0, 0), shared(bytes(100, 'a')));
		told.wait_for_written(1);
		storage.wipe_and_restart();
		storage.wipe_and_restart();  // (as when a write fails too, before the process has gone)
		CHECK(restarts == 1 && !is_gone(run.path + "/n0/emptied"));
		storage.append_log(log, stage_output_name(request, 0, 1),
			shared(bytes(100, 'b')));  // (what it still writes goes with the rest)
	}
	CHECK(!is_gone(run.path + "/n0/emptied") && !is_gone(run.path + "/n0/logs/9_2_1"));
	{
		DiskStorage storage = open_storage(run);
		CHECK(storage.incarnation() == 1 && storage.shards().empty() && storage.tables().empty() &&
			storage.stored_logs().empty());
		CHECK(is_gone(run.path + "/n0/emptied") && is_gone(run.path + "/n0/logs/9_2_1") && restarts == 1);
	}
	DiskStorage after = open_storage(run);
	CHECK(after.incarnation() == 2 && after.shards().empty());
}

// A write that fails wipes the storage and starts the process again, once, from the storage's thread. It may be of a
// log's value, a mark, the shards or the tables held, or the incarnation: here each fails since something else is in
// its file's place. From then on nothing is written and the node is told of nothing.
TEST(disk_storage_is_wiped_when_a_write_fails)
{
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 0), b = stage_output_name(request, 0, 1);
	const std::vector<std::pair<const char *, std::function<void(DiskStorage &)>>> writes = {
		{ "logs", [&](DiskStorage &storage) { storage.append_log(log, b, shared(bytes(100, 'b'))); } },
		{ "requests", [&](DiskStorage &storage) { storage.write_mark({ request, 0, 1 }); } },
		{ "stores", [&](DiskStorage &storage) { storage.record_object_stored(weights_name(2, 0)); } },
		{ "tables", [&](DiskStorage &storage) { storage.record_object_stored(tables_name(1, 0)); } },
		{ "incarnation", [&](DiskStorage &storage) { storage.raise_incarnation(7); } },
	};
	for (const auto &[file, write] : writes) {
		const Run run;
		const std::string path = run.path + "/n0/" + file, aside = path + ".aside";
		ToldAnswers told;
		std::atomic<int> restarts{ 0 };
		std::atomic<std::thread::id> by;
		{
			DiskStorage storage = open_storage(run);
			DiskStorage::Hooks hooks = told.hooks();
			hooks.restart = [&] {
				by = std::this_thread::get_id();
				restarts++;
			};
			storage.start(std::move(hooks));
			storage.append_log(log, a, shared(bytes(100, 'a')));
			told.wait_for_written(1);
			const bool there = rename(path.c_str(), aside.c_str()) == 0;
			CHECK(there == (std::string(file) != "requests"));
			if (std::string(file) == "logs")  // (a file in the directory's place)
				close(open(path.c_str(), O_WRONLY | O_CREAT, 0644));
			else  // (a directory in the file's)
				CHECK(mkdir(path.c_str(), 0755) == 0 && mkdir((path + "/x").c_str(), 0755) == 0);
			write(storage);
			CHECK(tests::wait_until([&] { return restarts > 0; }), file);
			CHECK(restarts == 1 && by.load() != std::this_thread::get_id() &&
					!is_gone(run.path + "/n0/emptied"),
				file);
			if (std::string(file) == "logs")
				unlink(path.c_str());
			else
				CHECK(rmdir((path + "/x").c_str()) == 0 && rmdir(path.c_str()) == 0);
			if (there)
				CHECK(rename(aside.c_str(), path.c_str()) == 0);
			storage.append_log(log, b, shared(bytes(100, 'c')));  // (it could be written now)
			storage.write_mark({ request, 0, 2 });
		}
		CHECK(told.written == std::vector<ValueName>{ a } && told.marks.empty() && restarts == 1, file);
		DiskStorage storage = open_storage(run);
		CHECK(storage.incarnation() == 1 && storage.shards().empty() && storage.tables().empty() &&
				storage.stored_logs().empty() && storage.stored_marks().empty(),
			file);
	}
}

// A storage that ends writes first what was put in it. The next start finds each log with the names of its values, and
// can read them. If a kill cut a value short, that value goes.
TEST(disk_storage_finds_the_whole_values_of_its_logs_as_it_starts)
{
	const Run run;
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 }, other{ request, 0 };
	const ValueName a = stage_output_name(request, 0, 3), b = sum_name(request, 1, 0, 3),
			c = stage_output_name(request, 1, 3);
	{
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		storage.start(told.hooks());
		const HeldStorage held(run.host_speed);
		storage.append_log(log, a, shared(bytes(3000, 'a')));
		storage.append_log(log, b, shared(bytes(4000, 'b')));
		storage.append_log(other, c, shared(bytes(10, 'c')));
		CHECK(told.written_count() == 0);
	}  // the storage ends: what was put is written first
	{
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		storage.start(told.hooks());
		std::vector<StoredLog> stored_logs = storage.stored_logs();
		std::sort(stored_logs.begin(), stored_logs.end(),
			[](const StoredLog &x, const StoredLog &y) { return x.id < y.id; });
		CHECK(stored_logs.size() == 2 && stored_logs[0].id == other &&
			stored_logs[0].names == std::vector<ValueName>{ c } && stored_logs[1].id == log &&
			stored_logs[1].names == (std::vector<ValueName>{ a, b }));
		CHECK(told.read(storage, log, b) == bytes(4000, 'b'));
		storage.append_log(log, a, shared(bytes(3000, 'x')));  // written already: not again
		storage.append_log(log, c, shared(bytes(500, 'c')));
		told.wait_for_written(1);
		CHECK(told.written == std::vector<ValueName>{ c });
	}
	// a kill cuts the last value short: 100 bytes of its 500 written
	struct stat about;
	CHECK(stat((run.path + "/n0/logs/9_2_1").c_str(), &about) == 0 &&
		truncate((run.path + "/n0/logs/9_2_1").c_str(), about.st_size - 400) == 0);
	ToldAnswers told;
	DiskStorage storage = open_storage(run);
	storage.start(told.hooks());
	bool found = false;
	for (const StoredLog &h : storage.stored_logs())
		found = found || (h.id == log && h.names == std::vector<ValueName>{ a, b });
	CHECK(found);
	CHECK(stat((run.path + "/n0/logs/9_2_1").c_str(), &about) == 0 &&
		(size_t)about.st_size == 2 * 24 + 3000 + 4000);
	CHECK(!told.read(storage, log, c) && told.read(storage, log, a) == bytes(3000, 'a'));
}

// A log that is dropped and appended to before its file is deleted begins anew: what comes after the drop is written
// after the delete.
TEST(disk_storage_begins_a_dropped_log_anew)
{
	const Run run;
	const RequestId request{ 9, 2 };
	const LogId log{ request, 1 };
	const ValueName a = stage_output_name(request, 0, 3), b = sum_name(request, 1, 0, 3);
	{
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		storage.start(told.hooks());
		storage.append_log(log, a, shared(bytes(30, 'a')));
		storage.append_log(log, b, shared(bytes(40, 'b')));
		told.wait_for_written(2);
		HeldStorage held(run.host_speed);
		storage.drop_log(log);
		storage.append_log(log, a, shared(bytes(50, 'x')));
		CHECK(told.read(storage, log, a) == bytes(50, 'x'));  // from memory: the file is still there
		held.release();
		told.wait_for_written(3);
		CHECK(told.read(storage, log, a) == bytes(50, 'x') && !told.read(storage, log, b));
	}
	const DiskStorage storage = open_storage(run);
	CHECK(storage.stored_logs().size() == 1 && storage.stored_logs()[0].names == std::vector<ValueName>{ a });
}

// A mark is written after what was put before it, and the marks are told of in their order. As the storage starts it
// finds the last mark of each requester. If a kill cut the last mark of the file short, that mark goes, and the next
// ones come in its place. Once the file has at least 64 marks, and twice as many as there are requesters, it is written
// again with their last marks alone. A wiped storage has no mark.
TEST(disk_storage_finds_the_last_mark_of_each_requester_as_it_starts)
{
	const Run run;
	const RequestId request{ 9, 2 }, q{ 10, 1 };
	const RequestMark m1{ request, 2, 7 }, m2{ q, 0, 0 }, m3{ { 9, 3 }, 0, 0 }, last{ { 9, 65 }, 0, 0 },
		m4{ { 11, 1 }, 0, 0 };
	const std::string file = run.path + "/n0/requests";
	const auto size = [&] {
		struct stat about;
		return stat(file.c_str(), &about) == 0 ? (size_t)about.st_size : 0;
	};
	{
		std::vector<std::pair<size_t, size_t>> as_written;  // as each value is told written, on the storage's
								    // thread: the file's size, the marks told of
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		CHECK(storage.stored_marks().empty());
		DiskStorage::Hooks hooks = told.hooks();
		hooks.answer = [&, tell = hooks.answer](StorageAnswer &&answer) {
			if (std::holds_alternative<LogWritten>(answer))
				as_written.emplace_back(size(), told.marks.size());
			tell(std::move(answer));
		};
		storage.start(std::move(hooks));
		HeldStorage held(run.host_speed);
		storage.append_log(header_log_id(request), request_name(request), shared(bytes(30, 'r')));
		storage.write_mark(m1);
		storage.append_log(header_log_id(request), token_name(request, 4), shared(bytes(4, 't')));
		storage.write_mark(m2);
		held.release();
		told.wait_for_written(2);
		CHECK(as_written == (std::vector<std::pair<size_t, size_t>>{ { 0, 0 }, { request_mark_bytes, 1 } }));
	}  // the storage ends: what was put is written first
	CHECK(size() == 2 * request_mark_bytes);
	{
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		CHECK(storage.stored_marks() == (std::vector<RequestMark>{ m1, m2 }));
		const std::vector<StoredLog> stored_logs = storage.stored_logs();
		CHECK(stored_logs.size() == 1 && stored_logs[0].id == header_log_id(request) &&
			stored_logs[0].names ==
				(std::vector<ValueName>{ request_name(request), token_name(request, 4) }));
		storage.start(told.hooks());
		storage.write_mark(m3);
	}
	CHECK(size() == 3 * request_mark_bytes && truncate(file.c_str(), 3 * request_mark_bytes - 5) == 0);
	{  // m3 cut short
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		CHECK(storage.stored_marks() == (std::vector<RequestMark>{ m1, m2 }) &&
			size() == 2 * request_mark_bytes);
		storage.start(told.hooks());
		for (uint32_t i = 0; i < 62; i++)
			storage.write_mark({ { 9, 4 + i }, 0, 0 });
	}
	CHECK(size() == 64 * request_mark_bytes);
	{
		ToldAnswers told;
		DiskStorage storage = open_storage(run);
		storage.start(told.hooks());
		storage.write_mark(m4);
	}
	CHECK(size() == 3 * request_mark_bytes);
	DiskStorage storage = open_storage(run);
	CHECK(storage.stored_marks() == (std::vector<RequestMark>{ last, m2, m4 }));
	storage.wipe_and_restart();
	CHECK(open_storage(run).stored_marks().empty() && size() == 0);
}

// The rows of a stage's tables are read for a step in the time that the device takes for a read of each. The answer
// says their name. If they could not be read, it says so and has no bytes.
TEST(disk_storage_reads_the_rows_of_a_table_for_a_step)
{
	const Run run;
	const StorageSpec spec{ 1, 200 };
	StorageThread slow(spec);
	std::mutex mutex;
	std::condition_variable changed;
	std::vector<std::tuple<ValueName, bool, std::vector<char>>> read;
	std::vector<std::pair<int, std::vector<int32_t>>> asked;
	const auto wait_until = [&](const std::function<bool()> &is_so) {
		std::unique_lock<std::mutex> lock(mutex);
		return changed.wait_for(lock, give_up, is_so);
	};
	{
		DiskStorage storage = open_storage(run, slow);
		DiskStorage::Hooks hooks;
		hooks.read_rows = [&](int stage, int token_count,
					  const std::vector<int32_t> &tokens) -> std::optional<model::StoredRows> {
			{
				const std::lock_guard<std::mutex> lock(mutex);
				asked.emplace_back(stage, tokens);
			}
			if (stage != 0)
				return std::nullopt;
			return model::StoredRows{ std::vector<char>((size_t)token_count * 1000, (char)tokens.back()),
				17 * (uint64_t)token_count };
		};
		hooks.answer = [&](StorageAnswer &&answer) {
			const std::lock_guard<std::mutex> lock(mutex);
			CHECK(std::holds_alternative<RowsRead>(answer));
			RowsRead &rows = std::get<RowsRead>(answer);
			read.emplace_back(rows.rows, rows.ok, std::move(rows.data));
			changed.notify_all();
		};
		storage.start(std::move(hooks));
		const uint64_t t0 = device_ns();
		const RequestId request{ 3, 1 };
		const ValueName of_stage_0 = table_rows_name(request, 0, 7),
				of_stage_1 = table_rows_name(request, 1, 8);
		storage.read_table_rows(of_stage_0, 2, { 5, 6, 9 });
		storage.read_table_rows(of_stage_1, 1, { 4 });
		CHECK(wait_until([&] { return read.size() == 2; }));
		const uint64_t took = device_ns() - t0;
		CHECK(asked == (std::vector<std::pair<int, std::vector<int32_t>>>{ { 0, { 5, 6, 9 } }, { 1, { 4 } } }));
		CHECK(read[0] == std::tuple(of_stage_0, true, std::vector<char>(2000, (char)9)));
		CHECK(read[1] == std::tuple(of_stage_1, false, std::vector<char>{}));
		// 34 rows, 2 KB: at least 34 ms
		CHECK(took >= spec.duration_ns(34, 2000), std::format("{:.3f} s", took / 1e9));
	}
}

// The ranges of a shard's weights, and of a stage's tables, are read and written at the device's rate and latency. A
// range that is read has as many bytes as were asked, the same each time. The storage holds a shard from when it is
// told that all its ranges are stored, across restarts too. It gives no range of what it does not hold.
TEST(disk_storage_takes_and_gives_a_shard_a_range_at_a_time)
{
	const Run run;
	const StorageSpec spec{ 1, 200 };
	StorageThread slow(spec);
	std::mutex mutex;
	std::condition_variable changed;
	std::vector<std::tuple<ValueName, bool, std::vector<char>>> read;
	std::vector<ValueName> written;
	const auto wait_until = [&](const std::function<bool()> &is_so) {
		std::unique_lock<std::mutex> lock(mutex);
		return changed.wait_for(lock, give_up, is_so);
	};
	{
		DiskStorage storage = open_storage(run, slow);
		DiskStorage::Hooks hooks;
		hooks.answer = [&](StorageAnswer &&answer) {
			const std::lock_guard<std::mutex> lock(mutex);
			if (RangeRead *range_read = std::get_if<RangeRead>(&answer))
				read.emplace_back(range_read->range, range_read->ok, std::move(range_read->data));
			else
				written.push_back(std::get<RangeWritten>(answer).range);
			changed.notify_all();
		};
		storage.start(std::move(hooks));
		const uint64_t t0 = device_ns();
		storage.write_range(weights_name(2, 0), 0, bytes(100000, 'w'));
		storage.write_range(weights_name(2, 1), 100000, bytes(50000, 'w'));
		storage.read_range(weights_name(1, 3), 300000, 100000);
		storage.read_range(weights_name(1, 3), 300000, 100000);
		CHECK(wait_until([&] { return written.size() == 2 && read.size() == 2; }));
		const uint64_t took = device_ns() - t0;
		CHECK(std::get<0>(read[0]) == weights_name(1, 3) && std::get<1>(read[0]) &&
			std::get<2>(read[0]).size() == 100000 && std::get<2>(read[1]) == std::get<2>(read[0]));
		CHECK(written == (std::vector<ValueName>{ weights_name(2, 0), weights_name(2, 1) }));
		// four accesses, 350 KB: at least 0.8 s and 0.35 s
		CHECK(took >= spec.duration_ns(4, 350000), std::format("{:.3f} s", took / 1e9));
		CHECK(!storage.holds(2));
		storage.record_object_stored(weights_name(2, 0));
		CHECK(storage.shards() == (std::set<int>{ 1, 2 }));
		// a range of what it does not hold is not read; a stage's tables are held alike, once stored
		CHECK(storage.tables() == (std::set<int>{ 0 }) && !storage.holds_tables(1));
		storage.read_range(tables_name(1, 0), 0, 1000);
		CHECK(wait_until([&] { return read.size() == 3; }) && !std::get<1>(read[2]) &&
			std::get<2>(read[2]).empty());
		storage.record_object_stored(tables_name(1, 0));
		CHECK(storage.holds_tables(1));
	}
	DiskStorage storage = open_storage(run);  // a restart: the shards and the tables it held
	CHECK(storage.shards() == (std::set<int>{ 1, 2 }));
	CHECK(storage.tables() == (std::set<int>{ 0, 1 }));
}
