// Tests of the thread that does the node's storage's jobs (runtime/node/storage_thread.h).
#include "runtime/node/storage_thread.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <semaphore>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "tests/check.h"
#include "tests/waiting.h"

using namespace device;
using namespace runtime;
using protocol::log_write_priority;
using protocol::Priority;

namespace {

constexpr uint64_t ms = 1000000;
// A turn takes 2 ms: 512 KiB at 262.144 MB/s. An access takes no time of its own.
constexpr StorageSpec two_ms_a_turn = { .rate_mbs = static_cast<double>(max_storage_turn_bytes) / 2e3 };

// The work that takes the storage so many microseconds.
StorageWork lasting_us(uint64_t us) { return { .accesses = 1, .bytes = us * max_storage_turn_bytes / 2000 }; }
constexpr uint64_t a_minute_us = 60000000;

// When a job ended, by the storage's own time. That does not depend on when a thread of the host got to run: a
// turn begins as the one before it ends. (It may be some ns short, since a turn's time is a fraction.)
bool is_at(uint64_t ended, uint64_t want) { return ended <= want && want - ended < 1000; }

// When a job ended, as its done is told. Made before the storage, whose thread tells it.
struct Ended {
	std::atomic<uint64_t> at{ 0 };
	std::function<void(uint64_t)> done()
	{
		return [this](uint64_t t) { at = t; };
	}
	uint64_t wait()
	{
		CHECK(tests::wait_until([&] { return at > 0; }));
		return at;
	}
};

}  // namespace

// The storage does one job after another, whoever asks: what several threads wait for together takes as long as all
// of it. None of them goes on before its own has ended.
TEST(storage_thread_does_one_job_at_a_time)
{
	StorageThread storage(two_ms_a_turn);
	const uint64_t start = device_ns();
	std::vector<uint64_t> ended(4), went_on(4);
	{
		std::vector<std::jthread> threads;
		for (size_t i = 0; i < 4; i++)
			threads.emplace_back([&, i] {
				ended[i] = storage.wait(Priority::extra_copy, start, lasting_us(20000)).value_or(0);
				went_on[i] = device_ns();
			});
	}
	for (size_t i = 0; i < 4; i++)
		CHECK(ended[i] > 0 && went_on[i] >= ended[i]);
	std::ranges::sort(ended);
	for (size_t i = 0; i < 4; i++)
		CHECK(is_at(ended[i], start + (i + 1) * 20 * ms));
	CHECK(storage.counts().turns >= 40 && storage.counts().turns <= 44);
	CHECK(is_at(storage.counts().waited_ns, (20 + 40 + 60) * ms));
}

// A step's read that is asked while a write has the storage waits for one turn of the write, and goes before the rest.
TEST(storage_thread_reads_for_a_step_between_two_turns_of_a_write)
{
	Ended write, read;
	StorageThread storage(two_ms_a_turn);
	const uint64_t start = device_ns();
	storage.add_job(
		StorageAccess::write, Priority::extra_copy, start, [&] {  // the write has the storage from here on
		storage.add_job(
			StorageAccess::read, Priority::step, start, [] { return lasting_us(400); }, read.done());
		return lasting_us(40000);
	}, write.done());
	CHECK(is_at(read.wait(), start + 2 * ms + ms * 4 / 10));
	CHECK(is_at(write.wait(), start + 40 * ms + ms * 4 / 10));
}

// A job may start later than now, as one of a compute whose time runs ahead of the clock. One that may start now
// does not wait for it. One that is alone starts at its time.
TEST(storage_thread_does_what_may_start_now_first)
{
	Ended later;
	StorageThread storage(two_ms_a_turn);
	const uint64_t now = device_ns(), in_an_hour = now + 3600 * 1000 * ms;
	const uint64_t job = storage.add_job(
		StorageAccess::read, Priority::step, in_an_hour, [] { return lasting_us(10000); }, later.done());
	CHECK(is_at(storage.wait(Priority::step, now, lasting_us(5000)).value(), now + 5 * ms));
	storage.cancel(job);
	CHECK(later.at == 0);
	const uint64_t soon = device_ns() + 20 * ms;
	CHECK(is_at(storage.wait(Priority::step, soon, lasting_us(10000)).value(), soon + 10 * ms));
	CHECK(device_ns() + 1000 >= soon + 10 * ms);
}

// The part of a job's time that the host spent on it already is not waited for again.
TEST(storage_thread_takes_off_what_the_host_spent)
{
	StorageThread storage(two_ms_a_turn);
	const uint64_t now = device_ns();
	StorageWork work = lasting_us(200000);
	work.spent_ns = 190 * ms;
	CHECK(is_at(storage.wait(Priority::background, now, work).value(), now + 10 * ms));
}

// A job that is not wanted any more goes at once, long before it would end. The next one waits for at most the
// turn that was under way.
TEST(storage_thread_gives_up_a_wait_that_is_not_wanted_any_more)
{
	StorageThread storage(two_ms_a_turn);
	int asked = 0;
	CHECK(!storage.wait(Priority::extra_copy, device_ns(), lasting_us(a_minute_us), [&] { return ++asked < 2; }));
	const uint64_t next = device_ns();
	CHECK(storage.wait(Priority::step, next, lasting_us(1000)).value() <= next + (2 + 1) * ms);
}

// The process ends: every write is done first, and told of. The reads go, the one under way too, and nobody is told.
TEST(storage_thread_finishes_the_writes_and_drops_the_reads)
{
	std::atomic<int> written{ 0 }, read{ 0 };
	std::binary_semaphore has_storage(0);
	StorageThread storage(two_ms_a_turn);
	const uint64_t start = device_ns();
	const auto ask = [&](StorageAccess access, Priority priority, uint64_t us, std::atomic<int> &told) {
		storage.add_job(
			access, priority, start, [us] { return lasting_us(us); }, [&told](uint64_t) { told++; });
	};
	storage.add_job(StorageAccess::read, Priority::background, start, [&] {
		has_storage.release();
		return lasting_us(a_minute_us);
	}, [&](uint64_t) { read++; });
	CHECK(has_storage.try_acquire_for(std::chrono::minutes(1)));
	ask(StorageAccess::write, Priority::extra_copy, 10000, written);
	ask(StorageAccess::read, Priority::background, a_minute_us, read);
	ask(StorageAccess::write, log_write_priority, 10000, written);
	storage.finish_writes();
	CHECK(written == 2 && read == 0 && device_ns() - start >= 20 * ms - 1000);
}

// With no storage said, a wait returns at once. A job is done all the same, on the storage's thread, and takes only
// what the host takes.
TEST(storage_thread_of_no_spec_takes_no_time)
{
	std::thread::id ran_on;
	Ended done;
	StorageThread storage;
	const uint64_t start = device_ns();
	CHECK(!storage.has_duration() && storage.wait(Priority::step, start, { 1000, 1 << 30 }) == start);
	storage.add_job(StorageAccess::write, Priority::extra_copy, start, [&] {
		ran_on = std::this_thread::get_id();
		return StorageWork{ 1000, 1 << 30 };
	}, done.done());
	CHECK(is_at(done.wait(), start) && ran_on != std::this_thread::get_id() && storage.counts().turns == 0);
}
