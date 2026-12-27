// Tests of the CPU's turns (runtime/node/cpu_turns.h).
#include "runtime/node/cpu_turns.h"

#include <cstdint>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "protocol/io/compute.h"
#include "tests/check.h"

using device::sleep_ns;
using protocol::cpu_turn_order;
using runtime::CpuHold;
using runtime::CpuTurns;

// The order in which those who ask one after another, while the CPU is held, have it.
static std::vector<int> order_of(const std::vector<uint64_t> &claims)
{
	CpuTurns cpu;
	std::vector<int> order;
	std::vector<std::thread> threads;
	cpu.lock(cpu_turn_order(1));
	for (int k = 0; k < (int)claims.size(); k++) {
		threads.emplace_back([&, k] {
			cpu.lock(claims[(size_t)k]);
			order.push_back(k);
			cpu.unlock();
		});
		sleep_ns(20'000'000);  // each asks before the next
	}
	cpu.unlock();
	for (std::thread &thread : threads)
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
	std::thread later(take_once, cpu_turn_order(9), 2);
	sleep_ns(20'000'000);
	CHECK(!cpu.is_outranked());
	std::thread sooner(take_once, cpu_turn_order(1), 1);
	for (int i = 0; i < 1000 && !cpu.is_outranked(); i++)
		sleep_ns(1'000'000);
	CHECK(cpu.is_outranked());
	order.push_back(0);
	cpu.yield();
	order.push_back(3);
	CHECK(!cpu.is_outranked());
	cpu.unlock();
	later.join();
	sooner.join();
	CHECK((order == std::vector<int>{ 0, 1, 3, 2 }));
}

// A hold lets the CPU go for another to have it, waits to take it again, and gives it back at its end, or not, if it
// does not have it then.
TEST(cpu_hold_gives_back_only_what_it_holds)
{
	CpuTurns cpu;
	uint64_t waited_ns = 0;
	{
		CpuHold hold(cpu, cpu_turn_order(1));
		hold.let_go();
		cpu.lock(cpu_turn_order(1));
		std::thread other([&] {
			sleep_ns(20'000'000);
			cpu.unlock();
		});
		waited_ns = hold.take();
		other.join();
	}
	CHECK(waited_ns >= 15'000'000);
	{
		CpuHold hold(cpu, cpu_turn_order(1));
		hold.let_go();
		cpu.lock(cpu_turn_order(1));
	}
	std::thread waits([&] { cpu.lock(cpu_turn_order(2)); });
	sleep_ns(20'000'000);
	CHECK(!cpu.is_outranked());  // the holder is the one of 1 still: the hold's end took nothing from it
	cpu.unlock();
	waits.join();
	cpu.unlock();
}
