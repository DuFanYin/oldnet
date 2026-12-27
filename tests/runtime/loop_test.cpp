// Tests of the event loop (runtime/loop.h): what a pass runs and in which order, the calls at a time, what other
// threads post, the ticks.
#include "runtime/loop.h"

#include <csignal>
#include <pthread.h>

#include <string>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "runtime/endpoint.h"
#include "runtime/event_gate.h"
#include "tests/runtime/harness.h"

using namespace device;

constexpr uint64_t ms = 1000000;

// Blocks a signal on this thread, as a process does before it runs its loop (process_setup), until the test is over.
struct BlockedSignal {
	sigset_t before;
	explicit BlockedSignal(int signal)
	{
		sigset_t blocked;
		sigemptyset(&blocked);
		sigaddset(&blocked, signal);
		pthread_sigmask(SIG_BLOCK, &blocked, &before);
	}
	~BlockedSignal() { pthread_sigmask(SIG_SETMASK, &before, nullptr); }
};

// A pass runs the calls that are due, then what was posted, then the signals, then reads the sockets. All four are
// there before the loop runs, so one pass runs them all.
TEST(loop_runs_calls_then_posts_then_signals_then_sockets)
{
	const BlockedSignal blocked(SIGUSR1);
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	EventGate gate(loop);
	Endpoint sender(plan, at_of(plan, 0), loop, gate, test_bufs(plan));
	Endpoint receiver(plan, at_of(plan, 1), loop, gate, test_bufs(plan));
	std::vector<std::string> ran;
	receiver.start([&](int, std::vector<char> &&) { ran.push_back("socket"); });
	loop.on_signal([&](int signal) { ran.push_back(signal == SIGUSR1 ? "signal" : "another signal"); });
	raise(SIGUSR1);
	sender.send(1, numbered(1, 10));
	loop.post([&] { ran.push_back("post"); });
	loop.at(device_ns(), [&] { ran.push_back("call"); });
	CHECK(run_until(loop, 2, [&] { return ran.size() == 4; }));
	CHECK(ran == std::vector<std::string>({ "call", "post", "signal", "socket" }));
}

// Calls run in the order of their times, and two of one time in the order they were asked. None runs before its time,
// and none waits for the next tick.
TEST(loop_runs_each_call_at_its_time)
{
	Loop loop;
	const uint64_t start = device_ns();
	std::vector<int> ran;
	std::vector<uint64_t> ran_at;
	const auto call = [&](int number) {
		return [&, number] {
			ran.push_back(number);
			ran_at.push_back(device_ns());
			if (ran.size() == 3)
				loop.stop();
		};
	};
	loop.at(start + 20 * ms, call(2));
	loop.at(start + 10 * ms, call(1));
	loop.at(start + 20 * ms, call(3));
	loop.run(5000 * ms, [] {});
	CHECK(ran == std::vector<int>({ 1, 2, 3 }));
	CHECK(ran_at[0] >= start + 10 * ms && ran_at[1] >= start + 20 * ms && ran_at[2] < start + 1000 * ms);
}

// What another thread posts wakes the loop, and runs on the loop's thread.
TEST(loop_wakes_for_what_another_thread_posts)
{
	Loop loop;
	const uint64_t start = device_ns();
	std::thread::id ran_on;
	std::thread other([&] {
		sleep_ns(20 * ms);
		loop.post([&] {
			ran_on = std::this_thread::get_id();
			loop.stop();
		});
	});
	loop.run(5000 * ms, [] {});
	other.join();
	CHECK(ran_on == std::this_thread::get_id());
	CHECK(device_ns() - start >= 20 * ms && device_ns() - start < 1000 * ms);
}

// The loop ticks once a period until it is stopped, and stops in the tick that stops it.
TEST(loop_ticks_once_a_period_until_it_is_stopped)
{
	Loop loop;
	const uint64_t start = device_ns();
	int ticks = 0;
	loop.run(5 * ms, [&] {
		if (++ticks == 5)
			loop.stop();
	});
	CHECK(ticks == 5 && device_ns() - start >= 25 * ms);
}

// An endpoint reads at most datagram_budget datagrams a pass. The rest of a longer burst is read in the next passes:
// none stays in the socket, and they come in the order they were sent.
TEST(loop_reads_the_rest_of_a_burst_in_the_next_passes)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	EventGate gate(loop);
	Endpoint sender(plan, at_of(plan, 0), loop, gate, test_bufs(plan));
	Endpoint receiver(plan, at_of(plan, 1), loop, gate, test_bufs(plan));
	int came = 0;
	bool in_order = true, posted_between = false;
	receiver.start([&](int, std::vector<char> &&bytes) {
		in_order = in_order && intact(bytes, came, 10);
		if (++came == Endpoint::datagram_budget)
			loop.post([&] { posted_between = came == Endpoint::datagram_budget; });
	});
	const int sent = Endpoint::datagram_budget + 44;
	for (int k = 0; k < sent; k++)
		sender.send(1, numbered(k, 10));
	CHECK(sender.counts().lost == 0);
	CHECK(run_until(loop, 2, [&] { return came == sent; }), std::format("{} of {} came", came, sent));
	CHECK(in_order && posted_between);  // what was posted did not wait for the whole burst
}
