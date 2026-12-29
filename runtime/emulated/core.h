// The one core of the small device that this process stands for (device/core.h), as the loop's thread charges it.
//
// Three things are charged to the core as high work: a datagram taken in, a datagram sent, and the protocol's own work,
// by the instructions that the loop's thread retires in an input. An input begins once all that was charged before it
// is done. It runs at the time when it began on the core, which is earlier than the host's clock if the loop is late.
// So the loop's lateness does not add up. The compute's work is low: it waits behind all of this (SharedCore).
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>

#include "device/clock.h"
#include "device/core.h"
#include "runtime/emulated/shared_core.h"
#include "runtime/input_gate.h"

namespace runtime {

class EmulatedCore final : public InputGate {
public:
	EmulatedCore(Loop &loop, const device::CoreCosts &costs);

	// the input at once if the core is free, else in its turn
	void run(std::move_only_function<void()> input) override;
	// The datagram is charged from when it arrived, or from when the core is free if that is later. Its input
	// begins then.
	void take_datagram(uint64_t arrived_at, std::move_only_function<void()> input) override;
	bool is_open() const override { return waiting_.empty() && shared.free_at() <= device::device_ns(); }
	uint64_t opens_at() const override { return shared.free_at(); }

	// The core's time of the input that runs now. If none does, the clock's.
	uint64_t time() const { return is_input_running_ ? input_began_at_ : device::device_ns(); }
	// Charges a datagram that the input sends, after the input's work so far. Returns when the core has sent it.
	uint64_t charge_datagram_out();
	// A datagram that the core had sent at sent_at left only now: the loop was behind the core between the two. The
	// time behind is the union of these spans, so a burst that left late together counts its span once. (The spans
	// end in order: the clock never goes back.)
	void record_late_datagram(uint64_t sent_at, uint64_t now);

	SharedCore shared;

	// The ns charged and what for: datagrams in, datagrams out, the protocol's work and its instructions. The
	// inputs that waited for the core, and the longest wait. The datagrams that waited until the core had sent them
	// (network.h), and the most bytes that waited at once. The datagrams that left late, by how much in all, and
	// the time behind (record_late_datagram).
	// clang-format off
#define NODE_CORE_COUNTS(X) \
	X(core_in) X(core_in_ns) X(core_out) X(core_out_ns) X(core_work_ns) X(core_instructions) X(core_waited) X(core_wait_ns) X(core_wait_most_ns) X(core_held) \
	X(core_late) X(core_late_ns) X(core_behind_ns) X(core_held_most_bytes)
	// clang-format on
	struct Counts {
#define X(n) uint64_t n = 0;
		NODE_CORE_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n);
			NODE_CORE_COUNTS(X)
#undef X
		}
	} counts;

private:
	struct Waiting {
		uint64_t since;
		std::move_only_function<void()> input;
	};
	void run_input_at(uint64_t t, std::move_only_function<void()> &input);
	void run_waiting_later();  // each once the core is free for it
	bool charges_work() const { return shared.costs.instruction_ps > 0; }
	void charge_work();  // the input's work that is not charged yet

	std::deque<Waiting> waiting_;
	bool is_call_set_ = false;  // run_waiting_later has a call set
	bool is_input_running_ = false;
	uint64_t input_began_at_ = 0;  // when the input that runs now began on the core
	uint64_t charged_to_ = 0;      // the thread's instructions up to which its work is charged
	uint64_t behind_until_ = 0;    // the time behind is counted up to here
};

}  // namespace runtime
