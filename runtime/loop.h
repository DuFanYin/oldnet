// The event loop of a process: the one thread that runs its protocol (a node's or a requester's) and its network. It
// waits in one epoll for its sockets, for the times of its calls, for what other threads post, and for the process's
// signals (process.h). Nothing that it runs may block.
//
// A pass runs, in this order: the calls whose time has come, the functions that were posted, the signals, and the
// sockets that something came to. The tick follows a pass once its time has come.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <vector>

#include "common/file_descriptor.h"

namespace runtime {

class Loop {
public:
	// An event or a tick that holds the loop's thread for this long is logged: meanwhile the other nodes may take
	// this one for failed. Chosen by hand, well below the failure timeout (4 s by default).
	static constexpr uint64_t slow_event_ns = 300'000'000;

	Loop();
	Loop(const Loop &) = delete;
	Loop &operator=(const Loop &) = delete;

	// From any thread: `function` runs on the loop's thread, in the next pass. All else here is called on the
	// loop's own thread.
	void post(std::move_only_function<void()> function);

	// Runs until stop(). It ticks once every tick_interval ns, counted from the end of the tick before.
	void run(uint64_t tick_interval, const std::function<void()> &tick);
	void stop() { is_stopped_ = true; }

	// `callback` runs in the first pass at time t (device_ns) or later. Two of one time run in the order they were
	// asked.
	void at(uint64_t t, std::function<void()> callback) { calls_.emplace(t, std::move(callback)); }
	// `callback` is told of each signal that set_up_signals blocked.
	void on_signal(std::function<void(int)> callback);

	// on_readable runs in each pass that finds something new in the socket. What is there already counts as new.
	// The kernel tells of it once: so on_readable reads until the socket says it is empty, or asks to read again.
	void watch(int socket, std::function<void()> on_readable);
	// on_readable runs once more, whether anything new comes or not, in the first pass at time t or later. It does
	// not run before then. Only from the socket's own on_readable.
	void read_again(int socket, uint64_t t);
	// Before the socket is closed. Not from an on_readable.
	void unwatch(int socket);

private:
	static constexpr uint64_t never = UINT64_MAX;
	struct Watched {
		std::function<void()> on_readable;
		uint64_t read_at = never;  // when on_readable is to run
	};
	void add_to_epoll(int file);
	uint64_t next_due_at() const;
	std::vector<int> wait_for_events(uint64_t until);
	void run_pass(uint64_t until);

	common::FileDescriptor epoll_, wakeup_fd_, signal_fd_;
	std::map<int, Watched> sockets_;
	std::multimap<uint64_t, std::function<void()>> calls_;  // by when
	std::function<void(int)> on_signal_;
	bool is_stopped_ = false;

	std::mutex posted_mutex_;
	std::vector<std::move_only_function<void()>> posted_;
	std::atomic<bool> has_posted_{ false };                 // posted_ is not empty (read without the lock)
	std::vector<std::move_only_function<void()>> running_;  // what a pass took of posted_
};

}  // namespace runtime
