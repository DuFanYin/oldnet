#include "runtime/emulated/core.h"

#include <sys/prctl.h>

#include <algorithm>
#include <stdexcept>

using namespace device;

namespace runtime {

EmulatedCore::EmulatedCore(Loop &loop, const CoreCosts &costs)
	: InputGate(loop),
	  shared(costs)
{
	// (this also opens the thread's counters, so that the first input does not)
	if (charges_work() && !thread_counters().can_count_instructions())
		throw std::runtime_error(
			"the device's core is charged the protocol's work by its instructions, and the host counts "
			"none of this thread's (kernel.perf_event_paranoid above 2)");
	// The turns are timed by the loop's timers. They wake when asked, not later by the kernel's slack.
	prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
}

void EmulatedCore::run(std::move_only_function<void()> input)
{
	if (is_open()) {
		run_input_at(device_ns(), input);
		return;
	}
	waiting_.push_back({ device_ns(), std::move(input) });
	run_waiting_later();
}

void EmulatedCore::take_datagram(uint64_t arrived_at, std::move_only_function<void()> input)
{
	const uint64_t now = device_ns(), from = arrived_at ? std::min(arrived_at, now) : now;
	const uint64_t taken = shared.add_high_work(from, shared.costs.datagram_in_ns);
	counts.core_in++;
	counts.core_in_ns += shared.costs.datagram_in_ns;
	run_input_at(taken - shared.costs.datagram_in_ns, input);
}

uint64_t EmulatedCore::charge_datagram_out()
{
	if (is_input_running_ && charges_work())
		charge_work();
	counts.core_out++;
	counts.core_out_ns += shared.costs.datagram_out_ns;
	return shared.add_high_work(time(), shared.costs.datagram_out_ns);
}

void EmulatedCore::record_late_datagram(uint64_t sent_at, uint64_t now)
{
	counts.core_late++;
	counts.core_late_ns += now - sent_at;
	if (now > behind_until_) {
		counts.core_behind_ns += now - std::max(sent_at, behind_until_);
		behind_until_ = now;
	}
}

void EmulatedCore::run_input_at(uint64_t t, std::move_only_function<void()> &input)
{
	if (is_input_running_)
		throw std::logic_error("EmulatedCore: an event of the protocol inside another");
	if (charges_work())
		charged_to_ = thread_instructions();
	is_input_running_ = true;
	input_began_at_ = t;
	input();
	if (charges_work())
		charge_work();
	is_input_running_ = false;
	if (after_input)
		after_input();
}

void EmulatedCore::run_waiting_later()
{
	if (is_call_set_ || waiting_.empty())
		return;
	is_call_set_ = true;
	loop_.at(shared.free_at(), [this] {
		is_call_set_ = false;
		while (!waiting_.empty() && shared.free_at() <= device_ns()) {
			Waiting next = std::move(waiting_.front());
			waiting_.pop_front();
			counts.core_waited++;
			counts.core_wait_ns += device_ns() - next.since;
			counts.core_wait_most_ns = std::max(counts.core_wait_most_ns, device_ns() - next.since);
			run_input_at(std::max(next.since, shared.free_at()), next.input);
		}
		run_waiting_later();
	});
}

void EmulatedCore::charge_work()
{
	const uint64_t retired = thread_instructions();
	const uint64_t instructions = retired > charged_to_ ? retired - charged_to_ : 0;
	const uint64_t work_ns = shared.costs.ns_of(instructions);
	charged_to_ = retired;
	counts.core_instructions += instructions;
	counts.core_work_ns += work_ns;
	if (work_ns > 0)
		shared.add_high_work(time(), work_ns);
}

}  // namespace runtime
