// The simulation's event queue (EventQueue): virtual time, and one queue of events ordered by (time, number), handled one at a
// time in that order.
#pragma once
#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

namespace simulator {

struct EventQueue {
	uint64_t now = 0;	// the time of the event being handled
	uint64_t handling = 0;	// ... its number (the order it was put on the queue in)
	void at(uint64_t t, std::function<void()> fn) { queue.push(ScheduledEvent{ t, no++, std::move(fn) }); }
	// the next event at t or before, handled; false: none
	bool step(uint64_t t)
	{
		if (queue.empty() || queue.top().t > t)
			return false;
		ScheduledEvent e = queue.top();
		queue.pop();
		now = e.t;
		handling = e.no;
		e.fn();
		return true;
	}
	// the number of the next event at t or before (-1: none)
	int64_t next(uint64_t t) const { return queue.empty() || queue.top().t > t ? -1 : (int64_t)queue.top().no; }
	uint64_t events() const { return no; }	// put on the queue so far

private:
	struct ScheduledEvent {
		uint64_t t, no;
		std::function<void()> fn;
		bool operator>(const ScheduledEvent &o) const { return t != o.t ? t > o.t : no > o.no; }
	};
	uint64_t no = 0;
	std::priority_queue<ScheduledEvent, std::vector<ScheduledEvent>, std::greater<ScheduledEvent>> queue;
};

}	// namespace simulator
