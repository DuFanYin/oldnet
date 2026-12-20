// Virtual time and the events due: one queue, by time, then by the order they were put on it. An event is a small
// record of fixed size; what is rare (a fault, the run's start) is a call kept aside.
#pragma once
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace simulator {

enum class EventKind : uint8_t {
	call,		// slot: a call
	device_call,	// a: device, b: its life, slot: a call (dropped once the life is over, held while stopped)
	tick,		// a: device, b: life
	requester_tick,	// a: requester
	core_turn,	// a: device, b: life
	wake,		// a: device, b: life
	piece_down,	// a: run: its next piece at the receiver's link down
	piece_in,	// a: run, slot: piece: handed to the receiver
	conn_down,	// a: sender, slot: receiver, b: generation << 32 | message
	conn_pump,	// a: sender, slot: receiver, b: generation
	flows,		// b: the fetches' generation
};

struct Event {
	uint64_t t = 0, no = 0;
	uint64_t b = 0;
	int32_t a = 0;
	uint32_t slot = 0;
	EventKind kind = EventKind::call;
};

class EventQueue {
public:
	uint64_t now = 0;	// the time of the event being handled
	uint64_t handling = 0;	// ... its number

	void push(uint64_t t, EventKind k, int32_t a = 0, uint64_t b = 0, uint32_t slot = 0)
	{
		heap_.push_back(Event{ t, no_++, b, a, slot, k });
		up(heap_.size() - 1);
	}
	uint32_t keep(std::function<void()> fn)
	{
		if (free_.empty()) {
			calls_.push_back(std::move(fn));
			return (uint32_t)calls_.size() - 1;
		}
		const uint32_t s = free_.back();
		free_.pop_back();
		calls_[s] = std::move(fn);
		return s;
	}
	std::function<void()> take(uint32_t slot)
	{
		std::function<void()> fn = std::move(calls_[slot]);
		calls_[slot] = nullptr;
		free_.push_back(slot);
		return fn;
	}
	void at(uint64_t t, std::function<void()> fn) { push(t, EventKind::call, 0, 0, keep(std::move(fn))); }
	// the next event due by `until`, moved out (now and handling set); false: none
	bool next(uint64_t until, Event &e)
	{
		if (heap_.empty() || heap_[0].t > until)
			return false;
		e = heap_[0];
		heap_[0] = heap_.back();
		heap_.pop_back();
		if (!heap_.empty())
			down(0);
		now = e.t;
		handling = e.no;
		return true;
	}
	int64_t next_no(uint64_t until) const { return heap_.empty() || heap_[0].t > until ? -1 : (int64_t)heap_[0].no; }
	uint64_t events() const { return no_; }

private:
	std::vector<Event> heap_;	// 4-ary, least first
	std::vector<std::function<void()>> calls_;
	std::vector<uint32_t> free_;
	uint64_t no_ = 0;
	static bool before(const Event &x, const Event &y) { return x.t != y.t ? x.t < y.t : x.no < y.no; }
	void up(size_t i)
	{
		const Event e = heap_[i];
		while (i > 0) {
			const size_t p = (i - 1) / 4;
			if (!before(e, heap_[p]))
				break;
			heap_[i] = heap_[p];
			i = p;
		}
		heap_[i] = e;
	}
	void down(size_t i)
	{
		const Event e = heap_[i];
		const size_t n = heap_.size();
		for (;;) {
			size_t best = i, c = 4 * i + 1;
			const Event *m = &e;
			for (size_t k = c; k < c + 4 && k < n; k++)
				if (before(heap_[k], *m)) {
					best = k;
					m = &heap_[k];
				}
			if (best == i)
				break;
			heap_[i] = heap_[best];
			i = best;
		}
		heap_[i] = e;
	}
};

}	// namespace simulator
