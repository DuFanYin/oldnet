// Tests of the event loop (runtime/loop.h): what a pass runs and in which order, the calls at a time, what other
// threads post, the ticks.
#include "runtime/loop.h"

#include <csignal>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>

#include "common/numbers.h"
#include "device/clock.h"
#include "runtime/input_gate.h"
#include "runtime/udp_network.h"
#include "tests/runtime/harness.h"
#include "tests/waiting.h"

using namespace device;
using tests::wait_until;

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
	InputGate gate(loop);
	UdpNetwork sender(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	UdpNetwork receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	std::vector<std::string> ran;
	receiver.start([&](protocol::DatagramInput &&) { ran.push_back("socket"); });
	loop.on_signal([&](int signal) { ran.push_back(signal == SIGUSR1 ? "signal" : "another signal"); });
	raise(SIGUSR1);
	sender.send(1, numbered(1, 10));
	loop.post([&] { ran.push_back("post"); });
	loop.at(device_ns(), [&] { ran.push_back("call"); });
	CHECK(run_until(loop, [&] { return ran.size() == 4; }));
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
	CHECK(run_to_stop(loop));
	CHECK(ran == std::vector<int>({ 1, 2, 3 }));
	CHECK(ran_at[0] >= start + 10 * ms && ran_at[1] >= start + 20 * ms);
}

// What another thread posts wakes the loop, and runs on the loop's thread. It is so each time, whether the loop sleeps
// already or is about to: here the other thread posts again as soon as what it posted has run.
TEST(loop_wakes_for_what_another_thread_posts)
{
	constexpr int posts = 200;
	Loop loop;
	int ran = 0;
	bool on_loops_thread = true;
	std::binary_semaphore has_run(0);
	std::jthread other([&, loops_thread = std::this_thread::get_id()] {
		for (int i = 0; i < posts; i++) {
			loop.post([&, loops_thread] {
				on_loops_thread = on_loops_thread && std::this_thread::get_id() == loops_thread;
				if (++ran == posts)
					loop.stop();
				has_run.release();
			});
			if (!has_run.try_acquire_for(std::chrono::minutes(2)))
				return;
		}
	});
	CHECK(run_to_stop(loop), std::format("{} of {} ran", ran, posts));
	CHECK(ran == posts && on_loops_thread);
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

// An endpoint reads at most max_reads_per_pass datagrams a pass, so what was posted does not wait for a whole burst.
// The rest of a longer burst is read in the next passes: none stays in the socket, and they come in the order they were
// sent.
TEST(loop_reads_the_rest_of_a_burst_in_the_next_passes)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	InputGate gate(loop);
	UdpNetwork sender(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	UdpNetwork receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	int came = 0, in_this_pass = 0, most_in_a_pass = 0;
	bool in_order = true;
	receiver.start([&](protocol::DatagramInput &&datagram) {
		in_order = in_order && intact(datagram.bytes, came++, 10);
		if (in_this_pass++ == 0)
			loop.post([&] {  // it runs in the next pass, before the sockets are read
				most_in_a_pass = std::max(most_in_a_pass, in_this_pass);
				in_this_pass = 0;
			});
	});
	const int sent = UdpNetwork::max_reads_per_pass + 44;
	for (int k = 0; k < sent; k++)
		sender.send(1, numbered(k, 10));
	CHECK(sender.counts().lost == 0);
	CHECK(run_until(loop, [&] { return came == sent; }), std::format("{} of {} came", came, sent));
	run_passes(loop, 1);
	CHECK(in_order && most_in_a_pass <= UdpNetwork::max_reads_per_pass,
		std::format("{} in a pass", most_in_a_pass));
}

// A gate that the test closes. While it is kept closed, each look at it finds that it opens 20 ms later. It counts the
// looks.
struct TimedGate final : InputGate {
	using InputGate::InputGate;
	bool is_kept_closed = false;
	mutable uint64_t closed_until = 0;
	mutable int looks = 0;
	bool is_open() const override
	{
		looks++;
		if (is_kept_closed)
			closed_until = device_ns() + 20 * ms;
		return !is_kept_closed && device_ns() >= closed_until;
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
	InputGate at_once(loop);
	TimedGate gate(loop);
	UdpNetwork sender(plan, 0, plan.node_addresses[0], loop, at_once, test_buffers(plan));
	UdpNetwork receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	std::vector<uint64_t> came_at;
	bool in_order = true;
	receiver.start([&](protocol::DatagramInput &&datagram) {
		in_order = in_order && intact(datagram.bytes, common::narrow<int>(came_at.size()), 10);
		came_at.push_back(device_ns());
		if (came_at.size() == 1)
			gate.is_kept_closed = true;
		if (came_at.size() == 5)
			loop.stop();
	});
	sender.send(1, numbered(0, 10));
	sender.send(1, numbered(1, 10));
	CHECK(wait_until([&] {
		run_passes(loop, 1);
		return !came_at.empty();
	}));
	for (int k = 2; k < 5; k++) {  // each comes, and is told of, while the gate is closed
		const int looks_before = gate.looks;
		sender.send(1, numbered(k, 10));
		CHECK(wait_until([&] {
			run_passes(loop, 1);
			return gate.looks > looks_before;
		}));
	}
	CHECK(came_at.size() == 1);
	gate.is_kept_closed = false;
	gate.looks = 0;
	CHECK(run_to_stop(loop), std::format("{} of 5 came", came_at.size()));
	CHECK(in_order && came_at[1] >= gate.closed_until);
	CHECK(gate.looks < 10, std::format("{} looks", gate.looks));  // one for each datagram, and one or two too early
}

// A socket that was read empty is read again as soon as something comes.
TEST(loop_reads_a_socket_again_when_something_comes_after_it_was_empty)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	InputGate gate(loop);
	UdpNetwork sender(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	UdpNetwork receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	int came = 0;
	receiver.start([&](protocol::DatagramInput &&) {
		if (++came == 3)
			loop.stop();
		else  // it runs in the next pass: in this one the socket is read until it is empty
			loop.post([&] { sender.send(1, numbered(1, 10)); });
	});
	sender.send(1, numbered(0, 10));
	CHECK(run_to_stop(loop), std::format("{} of 3 came", came));
}

// Two connected sockets: what is written to one comes to the other, a message at a time.
struct SocketPair {
	common::FileDescriptor near_end, far_end;
	int near = -1;  // near_end's number
	SocketPair()
	{
		int sockets[2] = { -1, -1 };
		CHECK(socketpair(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0, sockets) == 0);
		near_end = common::FileDescriptor(sockets[0]);
		far_end = common::FileDescriptor(sockets[1]);
		near = near_end.number();
	}
	void write_one() const { CHECK(write(far_end.number(), "x", 1) == 1); }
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
			loop.post([&] { sockets.write_one(); });
		}
		if (read_at.size() == 3)
			loop.stop();
	});
	run_passes(loop, 5);
	CHECK(read_at.size() == 1);
	sockets.write_one();
	CHECK(run_to_stop(loop));
	CHECK(read_at.size() == 3 && read_at[2] >= again_at);
	run_passes(loop, 5);
	CHECK(read_at.size() == 3);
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
	CHECK(run_until(loop, [&] { return reads > 2; }));  // again in each pass
	loop.unwatch(sockets.near);
	const int before = reads;
	sockets.write_one();
	run_passes(loop, 5);
	CHECK(reads == before);
	loop.watch(sockets.near, [&] { reads = -1; });  // as another socket of the same number
	CHECK(run_until(loop, [&] { return reads == -1; }));
}
