// Tests of the thread that does the node's storage's requests (runtime/node/storage_thread.h).
#include "runtime/node/storage_thread.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "tests/check.h"

using namespace device;
using namespace runtime;
using protocol::StorageTier;

namespace {

constexpr uint64_t ms = 1000000;
// A piece takes 2 ms: 512 KiB at 262.144 MB/s. An access takes no time of its own.
constexpr StorageSpec two_ms_a_piece = { .mbs = (double)storage_request / 2e3 };

// The work that takes the storage so many microseconds.
StorageWork lasting_us(uint64_t us) { return { .accesses = 1, .bytes = us * storage_request / 2000 }; }

}  // namespace

// What several threads wait for together takes as long as all of it.
TEST(storage_thread_does_one_request_at_a_time)
{
	StorageThread storage(two_ms_a_piece);
	std::atomic<uint64_t> last{ 0 };
	const uint64_t start = device_ns();
	std::vector<std::thread> threads;
	for (int i = 0; i < 4; i++)
		threads.emplace_back([&] {
			storage.wait(StorageTier::write, device_ns(), lasting_us(20000));
			const uint64_t now = device_ns();
			uint64_t was = last.load();
			while (now > was && !last.compare_exchange_weak(was, now)) {
			}
		});
	for (std::thread &thread : threads)
		thread.join();
	CHECK(last - start >= 79 * ms && last - start < 160 * ms);
	CHECK(storage.counts().pieces >= 40 && storage.counts().pieces <= 44);
	CHECK(storage.counts().waited_ns >= 100 * ms);
}

// A step's read that is asked while a write is under way waits for at most a piece of the write.
TEST(storage_thread_reads_for_a_step_between_two_pieces_of_a_write)
{
	StorageThread storage(two_ms_a_piece);
	uint64_t write_ended = 0;
	std::thread writer([&] {
		storage.wait(StorageTier::write, device_ns(), lasting_us(40000));
		write_ended = device_ns();
	});
	sleep_ns(5 * ms);
	const uint64_t asked = device_ns();
	storage.wait(StorageTier::step, asked, lasting_us(400));
	const uint64_t read_ended = device_ns();
	writer.join();
	CHECK(read_ended - asked < 2 * ms + ms * 4 / 10 + 10 * ms && read_ended < write_ended);
}

// A request may start later than now, as one of a compute whose time runs ahead of the clock. One that may start now is
// not behind it.
TEST(storage_thread_does_what_may_start_now_first)
{
	StorageThread storage(two_ms_a_piece);
	const uint64_t now = device_ns();
	std::atomic<uint64_t> later_ended{ 0 };
	storage.ask(StorageTier::step, now + 50 * ms, [] { return lasting_us(10000); },
		[&](uint64_t t) { later_ended = t; });
	CHECK(storage.wait(StorageTier::step, now, lasting_us(5000)) >= now + 5 * ms);
	CHECK(device_ns() - now < 30 * ms && later_ended == 0);
	while (!later_ended && device_ns() - now < 1000 * ms)
		sleep_ns(ms);
	CHECK(later_ended >= now + 60 * ms);
}

// The part of a request's time that the host spent on it already is not waited for again.
TEST(storage_thread_takes_off_what_the_host_spent)
{
	StorageThread storage(two_ms_a_piece);
	const uint64_t now = device_ns();
	StorageWork work = lasting_us(200000);
	work.spent_ns = 190 * ms;
	const std::optional<uint64_t> ended = storage.wait(StorageTier::others, now, work);
	CHECK(ended && *ended >= now + 9 * ms && *ended < now + 11 * ms);
}

// A request that is not wanted any more goes at once. The next one waits for at most the piece that was under way.
TEST(storage_thread_gives_up_a_wait_that_is_not_wanted_any_more)
{
	StorageThread storage(two_ms_a_piece);
	int asked = 0;
	const uint64_t start = device_ns();
	CHECK(!storage.wait(StorageTier::write, start, lasting_us(200000), [&] { return ++asked < 2; }));
	storage.wait(StorageTier::step, device_ns(), lasting_us(1000));
	CHECK(device_ns() - start < 60 * ms);
}

// The process ends: every write is done first, and told of. The reads go, the one under way too, and nobody is told.
TEST(storage_thread_finishes_the_writes_and_drops_the_reads)
{
	StorageThread storage(two_ms_a_piece);
	std::atomic<int> written{ 0 }, read{ 0 };
	const uint64_t start = device_ns();
	const auto ask = [&](StorageTier tier, uint64_t us, std::atomic<int> &told) {
		storage.ask(tier, start, [us] { return lasting_us(us); }, [&told](uint64_t) { told++; });
	};
	ask(StorageTier::others, 1000000, read);
	sleep_ns(5 * ms);  // it has the storage
	ask(StorageTier::write, 10000, written);
	ask(StorageTier::others, 1000000, read);
	ask(StorageTier::log, 10000, written);
	storage.finish_writes();
	const uint64_t took = device_ns() - start;
	CHECK(written == 2 && read == 0 && took >= 20 * ms && took < 500 * ms);
}

// With no storage said, a wait returns at once. A request is done all the same, on the storage's thread, and takes only
// what the host takes.
TEST(storage_thread_of_no_spec_takes_no_time)
{
	StorageThread storage;
	const uint64_t start = device_ns();
	CHECK(!storage.takes_time() && storage.wait(StorageTier::step, start, { 1000, 1 << 30 }) == start);
	std::atomic<bool> done{ false };
	std::thread::id ran_on;
	storage.ask(StorageTier::write, start, [&] {
		ran_on = std::this_thread::get_id();
		return StorageWork{ 1000, 1 << 30 };
	}, [&](uint64_t) { done = true; });
	while (!done && device_ns() - start < 1000 * ms)
		sleep_ns(ms);
	CHECK(done && ran_on != std::this_thread::get_id() && storage.counts().pieces == 0);
}
