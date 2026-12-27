// Tests of the CPU's turns (runtime/node/cpu_turns.h).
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

uint64_t claim(int token_count) { return cpu_turn_order(token_count); }  // a step of T tokens

}  // namespace

// the CPU's turns: by claim (fewer tokens first), equal claims in the order they were
// asked for; the holder is outranked by a claim before its own waiting, and yields to it
TEST(turns)
{
	auto order_of = [](const std::vector<uint64_t> &claims) {
		CpuTurns cpu;
		std::vector<int> order;
		cpu.lock(claim(1));
		std::vector<std::thread> th;
		for (int k = 0; k < (int)claims.size(); k++) {
			th.emplace_back([&, k] {
				cpu.lock(claims[k]);
				order.push_back(k);
				cpu.unlock();
			});
			sleep_ns(20000000);  // each asks before the next
		}
		cpu.unlock();
		for (auto &t : th)
			t.join();
		return order;
	};
	const uint64_t a = claim(1);
	CHECK((order_of({ a, a, a, a }) == std::vector<int>{ 0, 1, 2, 3 }));
	CHECK((order_of({ claim(8), claim(1), claim(8), claim(1), claim(4) }) == std::vector<int>{ 1, 3, 4, 0, 2 }));
	CHECK(claim(1) < claim(2) && claim(0) < claim(1));

	CpuTurns cpu;
	std::vector<int> order;
	cpu.lock(claim(8));
	const bool alone = !cpu.outranked();
	std::thread later([&] {  // after the holder: no matter
		cpu.lock(claim(9));
		order.push_back(2);
		cpu.unlock();
	});
	sleep_ns(20000000);
	const bool behind = !cpu.outranked();
	std::thread first([&] {  // before it
		cpu.lock(claim(1));
		order.push_back(1);
		cpu.unlock();
	});
	for (int i = 0; i < 1000 && !cpu.outranked(); i++)
		sleep_ns(1000000);
	const bool outranked = cpu.outranked();
	order.push_back(0);
	cpu.yield();  // to the one before it, then back before the one after it
	order.push_back(3);
	const bool again = !cpu.outranked();
	cpu.unlock();
	later.join();
	first.join();
	CHECK(alone);
	CHECK(behind);
	CHECK(outranked);
	CHECK(again);
	CHECK((order == std::vector<int>{ 0, 1, 3, 2 }));
}
