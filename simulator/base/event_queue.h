// The event queue and its virtual clock. Events are handled in order of time; events of the same time, in the order
// they were pushed. An event is a small record of fixed size. Rare ones (a fault, the start of a run) carry a callback,
// which is stored apart (put_callback).
#pragma once
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace simulator {

enum class EventKind : uint8_t {
	callback,         // callback_slot: the callback
	device_callback,  // subject: device; power_epoch: its power epoch; callback_slot: the callback, dropped after
			  // that epoch
	tick,             // subject: device; power_epoch: its power epoch
	requester_tick,   // subject: the request's index, from 0
	core_turn,  // the core is free, and an input that waits for it has its turn; subject: device; power_epoch: its
		    // power epoch
	datagram_at_downlink,  // subject: a datagram in flight, which reaches the receiver's downlink
	datagram_delivered,    // subject: a datagram in flight, delivered to the receiver
};

struct Event {
	uint64_t at = 0, number = 0;
	uint64_t power_epoch = 0;
	int32_t subject = 0;
	uint32_t callback_slot = 0;
	EventKind kind = EventKind::callback;
};

class EventQueue {
public:
	uint64_t now = 0;  // the time of the event being handled

	void push(uint64_t at, EventKind kind, int32_t subject = 0, uint64_t power_epoch = 0, uint32_t slot = 0)
	{
		heap_.push_back(Event{ .at = at,
			.number = next_number_++,
			.power_epoch = power_epoch,
			.subject = subject,
			.callback_slot = slot,
			.kind = kind });
		sift_up(heap_.size() - 1);
	}
	uint32_t put_callback(std::function<void()> callback)
	{
		if (free_.empty()) {
			callbacks_.push_back(std::move(callback));
			return (uint32_t)callbacks_.size() - 1;
		}
		const uint32_t slot = free_.back();
		free_.pop_back();
		callbacks_[slot] = std::move(callback);
		return slot;
	}
	std::function<void()> take_callback(uint32_t slot)
	{
		std::function<void()> callback = std::move(callbacks_[slot]);
		callbacks_[slot] = nullptr;
		free_.push_back(slot);
		return callback;
	}
	void call_at(uint64_t at, std::function<void()> callback)
	{
		push(at, EventKind::callback, 0, 0, put_callback(std::move(callback)));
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
	uint64_t pushed_count() const { return next_number_; }

private:
	static constexpr size_t children = 4;  // of a node of the heap
	std::vector<Event> heap_;              // the earliest event first
	std::vector<std::function<void()>> callbacks_;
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
