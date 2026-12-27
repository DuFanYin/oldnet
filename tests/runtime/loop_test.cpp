// Tests of the event loop (runtime/loop.h): what a pass runs and in which order, the calls at a time, what other
// threads post, the ticks.
#include "runtime/loop.h"

#include <csignal>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

#include <format>
#include <string>
#include <thread>
#include <vector>

#include "device/clock.h"
#include "runtime/endpoint.h"
#include "runtime/event_gate.h"
#include "tests/runtime/harness.h"

using namespace device;

constexpr uint64_t ms = 1000000;

// Blocks a signal on this thread, as a process does before it runs its loop (set_up_signals), until the test is over.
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
	Endpoint sender(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	Endpoint receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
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

// An endpoint reads at most max_reads_per_pass datagrams a pass. The rest of a longer burst is read in the next passes:
// none stays in the socket, and they come in the order they were sent.
TEST(loop_reads_the_rest_of_a_burst_in_the_next_passes)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	EventGate gate(loop);
	Endpoint sender(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	Endpoint receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	int came = 0;
	bool in_order = true, posted_between = false;
	receiver.start([&](int, std::vector<char> &&bytes) {
		in_order = in_order && intact(bytes, came, 10);
		if (++came == Endpoint::max_reads_per_pass)
			loop.post([&] { posted_between = came == Endpoint::max_reads_per_pass; });
	});
	const int sent = Endpoint::max_reads_per_pass + 44;
	for (int k = 0; k < sent; k++)
		sender.send(1, numbered(k, 10));
	CHECK(sender.counts().lost == 0);
	CHECK(run_until(loop, 2, [&] { return came == sent; }), std::format("{} of {} came", came, sent));
	CHECK(in_order && posted_between);  // what was posted did not wait for the whole burst
}

// A gate that the test closes until a time. It counts how often it is looked at.
struct TimedGate final : EventGate {
	using EventGate::EventGate;
	uint64_t closed_until = 0;
	mutable int looks = 0;
	bool is_open() const override
	{
		looks++;
		return device_ns() >= closed_until;
	}
	uint64_t opens_at() const override { return closed_until; }
};

// The kernel says once that something came to a socket. What was left unread when the gate closed, and what came while
// it was closed, is read once the gate opens, though nothing more comes then. The loop waits for that time, and does
// not look at the gate over and over.
TEST(loop_reads_what_came_while_the_gate_was_closed_once_it_opens)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	EventGate at_once(loop);
	TimedGate gate(loop);
	Endpoint sender(plan, 0, plan.node_addresses[0], loop, at_once, test_buffers(plan));
	Endpoint receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	std::vector<uint64_t> came_at;
	bool in_order = true;
	receiver.start([&](int, std::vector<char> &&bytes) {
		in_order = in_order && intact(bytes, (int)came_at.size(), 10);
		came_at.push_back(device_ns());
		if (came_at.size() == 1)
			gate.closed_until = device_ns() + 40 * ms;
	});
	sender.send(1, numbered(0, 10));
	sender.send(1, numbered(1, 10));
	const uint64_t start = device_ns();
	bool was_closed = false;
	for (int k = 2; k < 5; k++)
		loop.at(start + (uint64_t)k * 5 * ms, [&, k] {
			was_closed = !gate.is_open();
			sender.send(1, numbered(k, 10));
		});
	CHECK(run_until(loop, 2, [&] { return came_at.size() == 5; }), std::format("{} of 5 came", came_at.size()));
	CHECK(gate.looks < 50, std::format("{} looks", gate.looks));
	CHECK(in_order && was_closed && came_at[1] >= gate.closed_until && came_at[4] < gate.closed_until + 1000 * ms);
}

// A socket that was read empty is read again as soon as something comes.
TEST(loop_reads_a_socket_again_when_something_comes_after_it_was_empty)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	EventGate gate(loop);
	Endpoint sender(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	Endpoint receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	std::vector<uint64_t> came_at;
	receiver.start([&](int, std::vector<char> &&) {
		came_at.push_back(device_ns());
		if (came_at.size() == 1)  // the socket is empty long before the next one is sent
			loop.at(came_at[0] + 20 * ms, [&] { sender.send(1, numbered(1, 10)); });
	});
	sender.send(1, numbered(0, 10));
	CHECK(run_until(loop, 2, [&] { return came_at.size() == 2; }));
	CHECK(came_at[1] >= came_at[0] + 20 * ms);
}

// Two connected sockets: what is written to one comes to the other, a message at a time.
struct SocketPair {
	int near = -1, far = -1;
	SocketPair()
	{
		int sockets[2];
		CHECK(socketpair(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0, sockets) == 0);
		near = sockets[0];
		far = sockets[1];
	}
	~SocketPair()
	{
		close(near);
		close(far);
	}
	void write_one() const { CHECK(write(far, "x", 1) == 1); }
	bool read_one() const
	{
		char byte;
		return read(near, &byte, 1) == 1;
	}
};

// One read of a socket that holds three leaves two there. Nothing tells of them again, so they stay until something
// more comes or the time comes at which the loop was asked to read again. What comes before that time does not make it
// earlier, and the loop wakes for it without a tick.
TEST(loop_reads_a_half_read_socket_again_only_if_asked_and_when)
{
	Loop loop;
	const SocketPair sockets;
	for (int k = 0; k < 3; k++)
		sockets.write_one();  // before it is watched: it counts as new
	std::vector<uint64_t> read_at;
	uint64_t again_at = 0;
	loop.watch(sockets.near, [&] {
		CHECK(sockets.read_one());
		read_at.push_back(device_ns());
		if (read_at.size() == 2) {
			loop.read_again(sockets.near, again_at = device_ns() + 20 * ms);
			loop.at(device_ns() + 5 * ms, [&] { sockets.write_one(); });
		}
		if (read_at.size() == 3)
			loop.stop();
	});
	CHECK(!run_until(loop, 0.02, [&] { return read_at.size() > 1; }));
	sockets.write_one();
	loop.run(5000 * ms, [&] { loop.stop(); });
	CHECK(read_at.size() == 3 && read_at[2] >= again_at && read_at[2] < again_at + 1000 * ms);
	CHECK(!run_until(loop, 0.02, [&] { return read_at.size() > 3; }));
}

// A socket that is not watched any more is not read, though something came to it or it was to be read again.
TEST(loop_leaves_a_socket_that_is_not_watched_any_more)
{
	Loop loop;
	const SocketPair sockets;
	sockets.write_one();
	int reads = 0;
	loop.watch(sockets.near, [&] {
		reads++;
		loop.read_again(sockets.near, 0);
	});
	CHECK(run_until(loop, 2, [&] { return reads > 2; }));  // again in each pass
	loop.unwatch(sockets.near);
	const int before = reads;
	sockets.write_one();
	CHECK(!run_until(loop, 0.02, [&] { return reads > before; }));
	loop.watch(sockets.near, [&] { reads = -1; });  // as another socket of the same number
	CHECK(run_until(loop, 2, [&] { return reads == -1; }));
}
