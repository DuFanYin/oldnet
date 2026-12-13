// The simulation's scheduler: virtual time, and one queue of events ordered by (time, number), handled one at a
// time in that order.
#pragma once
#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

struct Scheduler {
	uint64_t now = 0;	// the time of the event being handled
	void at(uint64_t t, std::function<void()> fn) { queue.push(Event{ t, no++, std::move(fn) }); }
	// the next event at t or before, handled; false: none
	bool step(uint64_t t)
	{
		if (queue.empty() || queue.top().t > t)
			return false;
		Event e = queue.top();
		queue.pop();
		now = e.t;
		e.fn();
		return true;
	}
	uint64_t events() const { return no; }	// put on the queue so far

private:
	struct Event {
		uint64_t t, no;
		std::function<void()> fn;
		bool operator>(const Event &o) const { return t != o.t ? t > o.t : no > o.no; }
	};
	uint64_t no = 0;
	std::priority_queue<Event, std::vector<Event>, std::greater<Event>> queue;
};
