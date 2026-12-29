// Tests of the CPU's turns (runtime/node/cpu_turns.h).
#include "runtime/node/cpu_turns.h"

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "protocol/io/compute.h"
#include "tests/check.h"
#include "tests/waiting.h"

using device::device_ns;
using protocol::cpu_turn_order;
using runtime::CpuHold;
using runtime::CpuTurns;
using tests::WaitingThread;

// The order in which those who ask one after another, while the CPU is held, have it.
static std::vector<int> order_of(const std::vector<uint64_t> &claims)
{
	CpuTurns cpu;
	std::vector<int> order;
	std::deque<WaitingThread> threads;
	cpu.lock(cpu_turn_order(1));
	for (int k = 0; const uint64_t claim : claims) {
		threads.emplace_back([&, claim, number = k++] {
			cpu.lock(claim);
			order.push_back(number);
			cpu.unlock();
		});
		CHECK(threads.back().comes_to_wait());  // before the next one asks
	}
	cpu.unlock();
	for (WaitingThread &thread : threads)
		thread.join();
	return order;
}

TEST(cpu_turns_go_to_the_lowest_claim_then_to_who_asked_first)
{
	const uint64_t one = cpu_turn_order(1), four = cpu_turn_order(4), eight = cpu_turn_order(8);
	CHECK((order_of({ one, one, one, one }) == std::vector<int>{ 0, 1, 2, 3 }));
	CHECK((order_of({ eight, one, eight, one, four }) == std::vector<int>{ 1, 3, 4, 0, 2 }));
	CHECK(cpu_turn_order(0) < one && one < cpu_turn_order(2));
}

// The holder is outranked once a claim before its own waits. It yields to that one, and has the CPU again before a
// claim after its own.
TEST(cpu_turns_holder_yields_to_a_claim_before_its_own)
{
	CpuTurns cpu;
	std::vector<int> order;
	const auto take_once = [&](uint64_t claim, int name) {
		cpu.lock(claim);
		order.push_back(name);
		cpu.unlock();
	};
	cpu.lock(cpu_turn_order(8));
	CHECK(!cpu.is_outranked());
	WaitingThread later([&] { take_once(cpu_turn_order(9), 2); });
	CHECK(later.comes_to_wait() && !cpu.is_outranked());
	WaitingThread sooner([&] { take_once(cpu_turn_order(1), 1); });
	CHECK(sooner.comes_to_wait() && cpu.is_outranked());
	order.push_back(0);
	cpu.yield();
	order.push_back(3);
	CHECK(!cpu.is_outranked());
	cpu.unlock();
	later.join();
	sooner.join();
	CHECK((order == std::vector<int>{ 0, 1, 3, 2 }));
}

// Also if nobody waits with a claim before its own: one with a later claim does not get in between.
TEST(cpu_turns_holder_that_yields_keeps_its_place)
{
	CpuTurns cpu;
	std::atomic<bool> has_later_had_it{ false };
	cpu.lock(cpu_turn_order(1));
	WaitingThread later([&] {
		cpu.lock(cpu_turn_order(2));
		has_later_had_it = true;
		cpu.unlock();
	});
	CHECK(later.comes_to_wait());
	for (int i = 0; i < 20000 && !has_later_had_it; i++)
		cpu.yield();
	const bool is_overtaken = has_later_had_it;
	cpu.unlock();
	later.join();
	CHECK(!is_overtaken);
}

// A hold yields the CPU for another to have it, waits to take it again, and gives it back at its end, or not, if it
// does not have it then.
TEST(cpu_hold_gives_back_only_what_it_holds)
{
	CpuTurns cpu;
	uint64_t waited_ns = 0, waited_at_least_ns = 0;
	{
		CpuHold hold(cpu, cpu_turn_order(1));
		hold.release();
		cpu.lock(cpu_turn_order(1));
		std::thread other([&, waiting = gettid()] {
			tests::wait_until([&] { return tests::is_asleep(waiting); });
			const uint64_t since = device_ns();
			device::sleep_ns(1'000'000);
			waited_at_least_ns = device_ns() - since;
			cpu.unlock();
		});
		waited_ns = hold.take();
		other.join();
	}
	CHECK(waited_at_least_ns > 0 && waited_ns >= waited_at_least_ns);
	{
		CpuHold hold(cpu, cpu_turn_order(1));
		hold.release();
		cpu.lock(cpu_turn_order(1));
	}
	// The holder is still the one of 1: the hold's end took nothing from it.
	WaitingThread waits([&] { cpu.lock(cpu_turn_order(2)); });
	CHECK(waits.comes_to_wait() && !cpu.is_outranked());
	cpu.unlock();
	waits.join();
	cpu.unlock();
}
