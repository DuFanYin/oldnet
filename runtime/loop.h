// A process's event loop: the one thread that runs its protocol (or client) and its network. It waits, in one
// epoll (edge-triggered), for its sockets, for its timers' times, for the functions other threads post (an
// eventfd) and for the process's signals (a signalfd: process.h). What reads and writes the sockets are
// coroutines (Task) that wait for one of these at a time (Loop::wait) and are resumed from a list of the ready,
// one after another: nothing the loop runs blocks.
//
// A pass: the events that came, the timers due, the functions posted, then the coroutines these made ready;
// then the tick, if its time has come. So what came before the tick's time is handled before the tick (R2), as
// much of it as a pass reads: a connection's reader takes at most a budget of bytes a pass, then gives the
// others their turn (endpoint.h).
//
// Edge-triggered: a coroutine waits for a socket only after the call that needs it said EAGAIN, and reads until
// it does (or gives up its turn, to read on without waiting).
#pragma once
#include <coroutine>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "runtime/net.h"

struct Tasks;

// one wait of a coroutine: woken by the first of what it waits for
struct Wait {
	std::coroutine_handle<> h;	// the coroutine waiting; null before it waits and once it is gone
	bool woken = false, timed_out = false;
};

// what one coroutine may be told (Loop::notify): it wakes the coroutine waiting on it, if one is
struct Event {
	std::shared_ptr<Wait> w;
};

// what a wait is for: any of them wakes it
struct Watch {
	int readable = -1;	// a socket (Loop::add) readable, hung up or in error
	int writable = -1;	// a socket writable (a connect over), or in error
	Event *event = nullptr;
	uint64_t until = 0;	// a time (now_ns): woken timed out
	bool yield = false;	// at once, after the others ready: a turn given up
};

// co_await loop.wait(watch): false if it timed out
struct Await {
	std::shared_ptr<Wait> w;
	bool await_ready() const noexcept { return false; }
	void await_suspend(std::coroutine_handle<> h) noexcept { w->h = h; }
	bool await_resume() const noexcept { return !w->timed_out; }
	~Await()
	{
		if (w)
			w->h = nullptr;
	}
};

// a coroutine the loop runs: given to a Tasks, which owns it until it ends
struct Task {
	struct promise_type;
	std::coroutine_handle<promise_type> h;
};

struct Loop {
	Loop();
	~Loop();
	Loop(const Loop &) = delete;
	Loop &operator=(const Loop &) = delete;

	// from any thread: f runs on the loop's thread, in the next pass
	void post(std::function<void()> f);
	// the loop's thread only: f runs at time t (now_ns) or a little after, in a pass
	void at(uint64_t t, std::function<void()> f) { calls.emplace(t, std::move(f)); }

	// the loop's thread only
	void run(uint64_t every, const std::function<void()> &tick);	// until stop(): tick at least every `every` ns
	void stop() { stopped = true; }
	void on_signal(std::function<void(int)> f);	// the signals process_setup() blocked, as they come
	void add(int fd);		// a socket coroutines wait on
	void remove(int fd);		// before it is closed: whoever waits on it is woken
	Await wait(const Watch &w);
	void notify(Event &e);

	// told of an event or tick that held the thread slow_ns or more (how long, whether a tick):
	// while it runs, nothing else the process got is looked at
	uint64_t slow_ns = 0;
	std::function<void(uint64_t, bool)> on_slow;

	// a line in the log for each event or tick that holds the thread SLOW_NS or more, after who: a node
	// or a client held that long hears nobody, and the others may take it for gone
	static constexpr uint64_t SLOW_NS = 300000000;
	void log_slow(const std::string &who, std::function<void(const std::string &)> log);

private:
	friend struct Tasks;
	struct Fd {
		uint32_t gen = 0;	// in the epoll's data: an event of a socket closed since wakes nothing
		std::shared_ptr<Wait> rd, wr;
	};
	struct Timer {
		uint64_t t, seq;
		std::shared_ptr<Wait> w;
		bool operator>(const Timer &o) const { return t != o.t ? t > o.t : seq > o.seq; }
	};
	int ep = -1, efd = -1, sfd = -1;
	std::unordered_map<int, Fd> fds;
	uint32_t gens = 0;
	uint64_t seq = 0;
	std::priority_queue<Timer, std::vector<Timer>, std::greater<Timer>> timers;
	std::multimap<uint64_t, std::function<void()>> calls;	// at(): by when
	std::vector<std::shared_ptr<Wait>> ready;
	std::mutex mu;
	std::vector<std::function<void()>> posted;	// under mu
	std::function<void(int)> signal_f;
	bool stopped = false;

	void wake(const std::shared_ptr<Wait> &w, bool timed_out);
	void ready_now(const std::shared_ptr<Wait> &w);
	void pass(uint64_t until);
	void held(uint64_t ns, bool tick)
	{
		if (on_slow && slow_ns && ns >= slow_ns)
			on_slow(ns, tick);
	}
};

// The coroutines one owner started (Endpoint): those not ended are destroyed with it, before what they use is.
struct Tasks {
	explicit Tasks(Loop &l) : loop(l) {}
	~Tasks() { clear(); }
	Tasks(const Tasks &) = delete;
	Tasks &operator=(const Tasks &) = delete;
	void spawn(Task t);		// it starts in the loop's next pass
	void clear();			// those not ended, destroyed
	size_t size() const { return live.size(); }

	Loop &loop;
	std::unordered_set<void *> live;
};

struct Task::promise_type {
	Tasks *owner = nullptr;
	std::shared_ptr<Wait> start;
	Task get_return_object() { return Task{ std::coroutine_handle<promise_type>::from_promise(*this) }; }
	std::suspend_always initial_suspend() noexcept { return {}; }
	struct Final {
		bool await_ready() noexcept { return false; }
		void await_suspend(std::coroutine_handle<promise_type> h) noexcept
		{
			h.promise().owner->live.erase(h.address());
			h.destroy();
		}
		void await_resume() noexcept {}
	};
	Final final_suspend() noexcept { return {}; }
	void return_void() {}
	void unhandled_exception() { std::terminate(); }
	~promise_type()
	{
		if (start)
			start->h = nullptr;
	}
};
