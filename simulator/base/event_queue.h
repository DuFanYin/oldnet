// The event queue and its virtual clock. Events are handled in order of time; events of the same time, in the order
// they were pushed. An event is a small record of fixed size. Rare ones (a fault, the start of a run) carry a callback,
// which is stored apart (store_call).
#pragma once
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace simulator {

enum class EventKind : uint8_t {
	call,                   // call_slot: the callback
	device_call,            // subject: device; life: its life; call_slot: the callback, dropped after that life
	tick,                   // subject: device; life: its life
	requester_tick,         // subject: the request's index, from 0
	core_turn,              // subject: device; life: its life
	datagram_at_link_down,  // subject: a datagram in flight, which reaches the receiver's downlink
	datagram_delivered,     // subject: a datagram in flight, delivered to the receiver
};

struct Event {
	uint64_t at = 0, number = 0;
	uint64_t life = 0;
	int32_t subject = 0;
	uint32_t call_slot = 0;
	EventKind kind = EventKind::call;
};

class EventQueue {
public:
	uint64_t now = 0;  // the time of the event being handled

	void push(uint64_t at, EventKind kind, int32_t subject = 0, uint64_t life = 0, uint32_t slot = 0)
	{
		heap_.push_back(Event{ .at = at,
			.number = next_number_++,
			.life = life,
			.subject = subject,
			.call_slot = slot,
			.kind = kind });
		sift_up(heap_.size() - 1);
	}
	uint32_t store_call(std::function<void()> callback)
	{
		if (free_.empty()) {
			calls_.push_back(std::move(callback));
			return (uint32_t)calls_.size() - 1;
		}
		const uint32_t slot = free_.back();
		free_.pop_back();
		calls_[slot] = std::move(callback);
		return slot;
	}
	std::function<void()> take_call(uint32_t slot)
	{
		std::function<void()> callback = std::move(calls_[slot]);
		calls_[slot] = nullptr;
		free_.push_back(slot);
		return callback;
	}
	void call_at(uint64_t at, std::function<void()> callback)
	{
		push(at, EventKind::call, 0, 0, store_call(std::move(callback)));
	}
	// Removes and returns the next event due by `until`, and sets `now` to its time. nullopt: none is due.
	std::optional<Event> take_next(uint64_t until)
	{
		if (heap_.empty() || heap_[0].at > until)
			return std::nullopt;
		const Event first = heap_[0];
		heap_[0] = heap_.back();
		heap_.pop_back();
		if (!heap_.empty())
			sift_down(0);
		now = first.at;
		return first;
	}
	uint64_t event_count() const { return next_number_; }

private:
	static constexpr size_t children = 4;  // of a node of the heap
	std::vector<Event> heap_;              // the earliest event first
	std::vector<std::function<void()>> calls_;
	std::vector<uint32_t> free_;
	uint64_t next_number_ = 0;
	static bool is_before(const Event &one, const Event &other)
	{
		return one.at != other.at ? one.at < other.at : one.number < other.number;
	}
	void sift_up(size_t index)
	{
		const Event event = heap_[index];
		while (index > 0) {
			const size_t parent = (index - 1) / children;
			if (!is_before(event, heap_[parent]))
				break;
			heap_[index] = heap_[parent];
			index = parent;
		}
		heap_[index] = event;
	}
	void sift_down(size_t index)
	{
		const Event event = heap_[index];
		const size_t size = heap_.size();
		for (;;) {
			size_t best = index, first_child = children * index + 1;
			const Event *first = &event;
			for (size_t child = first_child; child < first_child + children && child < size; child++)
				if (is_before(heap_[child], *first)) {
					best = child;
					first = &heap_[child];
				}
			if (best == index)
				break;
			heap_[index] = heap_[best];
			index = best;
		}
		heap_[index] = event;
	}
};

}  // namespace simulator
