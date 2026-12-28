// When an input of the protocol runs, on the loop's thread. Whatever happens to a protocol in this process comes
// through one of these: a datagram, an answer of its compute or its storage, a tick.
#pragma once
#include <cstdint>
#include <functional>
#include <utility>

#include "runtime/loop.h"

namespace runtime {

// This one runs each input at once. One that stands for a device whose core is busy makes it wait for its turn
// (runtime/emulated/core.h). It lives longer than the loop runs.
class InputGate {
public:
	explicit InputGate(Loop &loop)
		: loop_(loop)
	{
	}
	virtual ~InputGate() = default;
	InputGate(const InputGate &) = delete;
	InputGate &operator=(const InputGate &) = delete;

	virtual void run(std::move_only_function<void()> input)
	{
		input();
		if (after_input)
			after_input();
	}
	// The input of a datagram. arrived_at: when it reached the host, by the kernel's stamp (0: not known).
	virtual void take_datagram(uint64_t /*arrived_at*/, std::move_only_function<void()> input)
	{
		run(std::move(input));
	}
	// Whether the endpoint may read its next datagram now, and from when it may.
	virtual bool is_open() const { return true; }
	virtual uint64_t opens_at() const { return 0; }

	// An input from another thread, or for the loop's next pass.
	void post(std::move_only_function<void()> input)
	{
		loop_.post([this, input = std::move(input)]() mutable { run(std::move(input)); });
	}

	// Called after each input, outside of it: what the process does on what the protocol then says.
	std::function<void()> after_input;

protected:
	Loop &loop_;
};

}  // namespace runtime
