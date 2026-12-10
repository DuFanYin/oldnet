// A process's event loop: the one thread that touches its protocol core (or client). Other threads
// (receivers, the compute side's) post what happened; the loop runs each in turn, and calls `tick`
// at least every `every` ns.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>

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
			if (f)
				f();
			if (now_ns() >= next) {
				tick();
				next = now_ns() + every;
			}
		}
	}

	void stop() { stopped = true; }

private:
	std::mutex mu;
	std::condition_variable cv;
	std::deque<std::function<void()>> q;
	bool stopped = false;
};
