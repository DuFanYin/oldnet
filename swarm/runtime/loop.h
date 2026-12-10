// A process's event loop: the one thread that touches its protocol core (or client). Other threads
// (receivers, the compute side's) post what happened; the loop runs each in turn, and calls `tick`
// at least every `every` ns.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>

#include "swarm/net/net.h"

struct Loop {
	void post(std::function<void()> f)
	{
		{
			std::lock_guard<std::mutex> g(mu);
			q.push_back(std::move(f));
		}
		cv.notify_one();
	}

	// until stop() is called from an event or tick
	void run(uint64_t every, const std::function<void()> &tick)
	{
		uint64_t next = now_ns() + every;
		while (!stopped) {
			std::function<void()> f;
			{
				std::unique_lock<std::mutex> g(mu);
				while (q.empty() && now_ns() < next)
					cv.wait_for(g, std::chrono::nanoseconds(next - now_ns()));
				if (!q.empty()) {
					f = std::move(q.front());
					q.pop_front();
				}
			}
			if (f) {
				const uint64_t t = now_ns();
				f();
				held(now_ns() - t, false);
			}
			if (now_ns() >= next) {
				const uint64_t t = now_ns();
				tick();
				held(now_ns() - t, true);
				next = now_ns() + every;
			}
		}
	}

	void stop() { stopped = true; }

	// told of an event or tick that held the thread slow_ns or more (how long, whether a tick):
	// while it runs, nothing else the process got is looked at
	uint64_t slow_ns = 0;
	std::function<void(uint64_t, bool)> on_slow;

	// a line in the log for each event or tick that holds the thread SLOW_NS or more, after who: a node
	// or a client held that long hears nobody, and the others may take it for gone
	static constexpr uint64_t SLOW_NS = 300000000;
	void log_slow(const std::string &who, std::function<void(const std::string &)> log)
	{
		slow_ns = SLOW_NS;
		on_slow = [who, log = std::move(log)](uint64_t ns, bool tick) {
			char buf[96];
			snprintf(buf, sizeof(buf), "the loop's thread held %.3f s by one %s", ns / 1e9, tick ? "tick" : "event");
			log(who + buf);
		};
	}

private:
	void held(uint64_t ns, bool tick)
	{
		if (on_slow && slow_ns && ns >= slow_ns)
			on_slow(ns, tick);
	}

	std::mutex mu;
	std::condition_variable cv;
	std::deque<std::function<void()>> q;
	bool stopped = false;
};
