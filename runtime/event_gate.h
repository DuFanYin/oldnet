// When an event of the protocol runs, on the loop's thread. Whatever happens to a protocol in this process comes
// through one of these: a datagram, an answer of its compute or its storage, a tick.
#pragma once
#include <cstdint>
#include <functional>
#include <utility>

#include "runtime/loop.h"

namespace runtime {

// This one runs each event at once. One that stands for a device whose core is busy makes it wait for its turn
// (runtime/emulated/core.h). It lives longer than the loop runs.
class EventGate {
public:
	explicit EventGate(Loop &loop)
		: loop_(loop)
	{
	}
	virtual ~EventGate() = default;
	EventGate(const EventGate &) = delete;
	EventGate &operator=(const EventGate &) = delete;

	virtual void run(std::move_only_function<void()> event)
	{
		event();
		if (after_event)
			after_event();
	}
	// The event of a datagram. arrived_at: when it reached the host, by the kernel's stamp (0: not known).
	virtual void take_datagram(uint64_t /*arrived_at*/, std::move_only_function<void()> event)
	{
		run(std::move(event));
	}
	// Whether the endpoint may read its next datagram now, and from when it may.
	virtual bool is_open() const { return true; }
	virtual uint64_t opens_at() const { return 0; }

	// An event from another thread, or for the loop's next pass.
	void post(std::move_only_function<void()> event)
	{
		loop_.post([this, event = std::move(event)]() mutable { run(std::move(event)); });
	}

	// Called after each event, outside of it: what the process does on what the protocol then says.
	std::function<void()> after_event;

protected:
	Loop &loop_;
};

}  // namespace runtime
