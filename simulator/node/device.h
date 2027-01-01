// A node's device and the process on it: its power, its clock, its one core with the inputs that wait for it, and the
// time its storage takes. What a process schedules is dropped when its power epoch is over, and held while it is
// stopped.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/time.h"
#include "device/core.h"
#include "device/storage.h"
#include "protocol/node/node.h"
#include "simulator/base/rng.h"
#include "simulator/node/environment.h"
#include "simulator/node/work_meter.h"

namespace simulator {

// stopped: the process does not run, but its kernel still takes in what arrives (WaitingDatagram). off: there is no
// process, and what arrives is lost.
enum class Power { running, stopped, off };

// A datagram that arrived while the process was stopped. The process takes it when it runs again.
struct WaitingDatagram {
	int from = protocol::no_node;
	std::vector<char> bytes = {};
};

struct SimulatedDevice {
	SimulationEnvironment &env;
	const int id;
	const device::DeviceSpec &spec;

	SimulatedDevice(SimulationEnvironment &environment, int device_id);
	std::string name() const { return "node " + std::to_string(id); }  // as in the events

	// ---- its process

	std::unique_ptr<protocol::NodeNetwork> io;
	std::unique_ptr<protocol::Node> node;  // made anew at each start; kept after power off, to be read
	Power power = Power::running;
	bool is_frozen = false;     // stopped, and its kernel too: what arrives is lost
	bool will_restart = false;  // off, and will be restarted
	uint32_t incarnation = 0;   // as the storage has it (0: never started, or wiped since)
	uint64_t power_epoch = 0;   // one more at each start and each power off
	std::deque<WaitingDatagram> waiting_datagrams;
	std::vector<std::function<void()>> calls_on_resume;  // came due while it was stopped
	std::set<int> known_requesters;                      // whose address the process knows
	bool knows_requester(int requester) const { return known_requesters.contains(requester); }
	protocol::Node::Counts past_counts;  // of the processes before this one
	// Called when the process asks for it (NodeStorage::wipe_and_restart).
	std::function<void()> on_wipe_and_restart;

	// ---- its clock, like its kernel's CLOCK_MONOTONIC: it goes back when the device restarts. The protocol gets
	// this clock; the queue's time is the world's.

	Time booted_at, clock_at_boot;  // when it last booted, in the world's time; its clock then
	Time local_time() const { return clock_at_boot + (env.queue.now - booted_at); }
	Time world_time(Time local) const { return booted_at + (local - clock_at_boot); }

	// ---- its one core (device/core.h). The work of the protocol and the kernel goes before the compute. The
	// protocol takes its inputs in the order they came, each once the work before it is done.

	struct ProtocolInput {
		WorkMeter::Input kind;
		int from = protocol::no_node;  // of a datagram
		std::vector<char> datagram = {};
		std::function<void()> callback = {};
		Time arrived_at = {};  // set by give_input
	};
	device::CoreTimeline core;
	Time core_free_at() const { return Time::from_ns(core.free_at()); }
	std::function<void()> on_input_handled;  // if set, called after each input
	void give_input(ProtocolInput &&input);
	void give_answer(std::function<void()> callback)
	{
		give_input({ .kind = WorkMeter::Input::answer, .callback = std::move(callback) });
	}
	void give_noted_answer(std::function<void()> callback)
	{
		give_input({ .kind = WorkMeter::Input::noted_answer, .callback = std::move(callback) });
	}
	// By up to FakeModel::max_callback_delay_ms, at random.
	void give_compute_answer_later(std::function<void(protocol::Node &)> callback);
	void call_after(Duration delay, std::function<void()> callback);
	bool is_core_free() const
	{
		return waiting_for_core_.empty() && core_free_at() <= env.queue.now && power == Power::running;
	}
	// Returns when the core is done with this work.
	Time charge_core(uint64_t ns)
	{
		core_charged_ns += ns;
		return Time::from_ns(core.add_high_work(env.queue.now.ns(), ns));
	}
	// The same for the protocol's own work.
	Time charge_instructions(uint64_t instructions)
	{
		const uint64_t ns = spec.core.ns_of(instructions);
		meter.charged_ns += ns;
		return charge_core(ns);
	}
	// The same for sending a datagram.
	Time charge_send(ModelOnLayout::DatagramContent content);
	void reset_core();
	void schedule_core_turn();
	Rng callback_random;  // for its compute side

	// ---- its storage (device/storage.h). One queue holds everyone's jobs and runs them a turn at a time.
	// start: called when the job first gets the storage; returns the ns it takes. done: called once its last turn
	// has ended. Neither is called inside add_storage_job(), except start by a job that has the storage at once.
	// step: protocol::storage_step.

	uint64_t add_storage_job(protocol::Priority priority, std::function<uint64_t()> start,
		std::function<void()> done, int32_t step = 0);
	void cancel_storage_job(uint64_t id);
	void drop_storage_jobs();
	bool has_storage_job(protocol::Priority priority) const;  // waiting, or in the midst of its turns

	// ---- counted for the report, over all power epochs

	WorkMeter meter;  // the protocol's own work
	// core_charged_ns: the work of the protocol and the kernel. The others: of the inputs that waited for the core.
	uint64_t core_charged_ns = 0, core_wait_count = 0, core_wait_ns = 0, max_core_wait_ns = 0;
	// How long its storage's jobs waited for one another.
	uint64_t storage_wait_ns() const { return storage_.counts().waited_ns; }

	// ---- counted of its process alone (SimulatedNode::start begins them)

	struct OfProcess {
		protocol::Node::MostHeld most_held;  // at the end of each tick, while the run's events are read
		uint64_t max_core_wait_ns = 0;
	};
	OfProcess of_process;

	// ---- its events from the queue

	void on_callback(uint64_t at_power_epoch, int32_t slot);
	void on_core_turn(uint64_t at_power_epoch);
	void on_tick(uint64_t at_power_epoch);

private:
	std::deque<ProtocolInput> waiting_for_core_;
	bool is_core_turn_due_ = false;
	void handle_input(ProtocolInput &&input);
	// The call that the node asks for its uplink (Node::next_link_wakeup_at): when it is due in the world's time,
	// in the power epoch link_wakeup_power_epoch_ (nullopt: none is due).
	std::optional<Time> link_wakeup_at_;
	uint64_t link_wakeup_power_epoch_ = 0;
	void schedule_link_wakeup();

	device::StorageQueue storage_;
	Time storage_free_at_;  // a turn under way ends then, even if its process goes
	struct StorageCalls {
		protocol::Priority priority = protocol::Priority::step;
		std::function<uint64_t()> start;
		std::function<void()> done;
	};
	std::map<uint64_t, StorageCalls> storage_calls_;
	bool is_storage_running_ = false;        // a turn that this process asked for is under way
	std::optional<Time> storage_wakeup_at_;  // when it will look for the next turn (nullopt: not scheduled)
	void start_storage_turn();
	void wake_storage_at(Time at);
};

}  // namespace simulator
