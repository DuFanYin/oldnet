// A node's device and the process on it: its power, its clock, its one core with the inputs that wait for it, and the
// time its storage takes. What is scheduled belongs to one power epoch of the process: it is dropped when that epoch is
// over, and held while the node is stopped.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "device/core.h"
#include "device/storage.h"
#include "protocol/node/node.h"
#include "simulator/base/rng.h"
#include "simulator/node/environment.h"
#include "simulator/node/work_meter.h"

namespace simulator {

// stopped: the process does not run, but its kernel still takes in what arrives (WaitingDatagram), unless the device is
// frozen (SimulatedDevice::is_frozen). off: there is no process, and what arrives is lost.
enum class Power { running, stopped, off };

// A datagram that arrived while a process was stopped. The process takes it when it runs again.
struct WaitingDatagram {
	int from = protocol::no_node;
	std::vector<char> bytes = {};
};

struct SimulatedDevice {
	SimulationEnvironment &env;
	const int id;
	const device::DeviceSpec &spec;

	SimulatedDevice(SimulationEnvironment &env, int id);
	std::string name() const { return "node " + std::to_string(id); }  // as in the events

	// ---- its process

	std::unique_ptr<protocol::NodeNetwork> io;  // its node's way out to the network
	std::unique_ptr<protocol::Node> node;       // made anew at each start; kept after power off, to be read
	Power power = Power::running;
	bool is_frozen = false;                              // stopped, and its kernel too: what arrives is lost
	bool will_restart = false;                           // off, and will be restarted
	uint32_t incarnation = 0;                            // as the storage has it (0: never started, or wiped since)
	uint64_t power_epoch = 0;                            // one more at each start and each power off
	std::deque<WaitingDatagram> waiting_datagrams;       // arrived while it was stopped
	std::vector<std::function<void()>> calls_on_resume;  // came due while it was stopped
	std::set<int> known_requesters;                      // the requesters whose address the process knows
	bool knows_requester(int requester) const { return known_requesters.contains(requester); }
	protocol::Node::Counts past_counts;  // of the processes before this one
	// Called when the process asks for its storage to be wiped and for a restart (NodeStorage::wipe_and_restart).
	// The cluster sets it and carries it out like a `wipe` fault that ends at once.
	std::function<void()> on_wipe_and_restart;

	// ---- its clock, like its kernel's CLOCK_MONOTONIC. It starts at a few seconds when the device boots, so it
	// goes back when the device restarts. The protocol gets this clock; the queue's time is the world's.

	uint64_t booted_at = 0, clock_at_boot = 0;  // when it last booted, in the world's time; its clock then
	uint64_t local_time() const { return env.queue.now - booted_at + clock_at_boot; }
	// A time of its clock, in the world's time.
	uint64_t world_time(uint64_t local) const { return local + booted_at - clock_at_boot; }

	// ---- its one core (device/core.h). The work of the protocol and the kernel goes first, the compute after it.
	// The inputs of the protocol are taken in the order they came, each once the work before it is done.

	struct ProtocolInput {
		WorkMeter::Input kind;
		int from = protocol::no_node;  // of a datagram
		std::vector<char> datagram = {};
		std::function<void()> callback = {};
		uint64_t arrived_at = 0;  // when it came, if it had to wait for the core
	};
	device::CoreTimeline core;
	std::function<void()> on_input_handled;  // called after each input of its process, if set
	void give_input(ProtocolInput &&input);
	void give_answer(std::function<void()> callback)
	{
		give_input({ .kind = WorkMeter::Input::answer, .callback = std::move(callback) });
	}
	void give_noted_answer(std::function<void()> callback)
	{
		give_input({ .kind = WorkMeter::Input::noted_answer, .callback = std::move(callback) });
	}
	// Gives the protocol an answer of the compute side, a little later.
	void give_compute_answer_later(std::function<void(protocol::Node &)> callback);
	void call_after(uint64_t delay, std::function<void()> callback);
	bool is_core_free() const
	{
		return waiting_for_core_.empty() && core.free_at() <= env.queue.now && power == Power::running;
	}
	// Gives the core this much work and returns when it is done.
	uint64_t charge_core(uint64_t ns)
	{
		core_charged_ns += ns;
		return core.add_high_work(env.queue.now, ns);
	}
	// Charges the protocol's own work. Returns when it is done.
	uint64_t charge_instructions(uint64_t instructions)
	{
		const uint64_t ns = spec.core.ns_of(instructions);
		meter.charged_ns += ns;
		return charge_core(ns);
	}
	// Charges the work of sending; returns when the datagram has left.
	uint64_t charge_send(ModelOnLayout::DatagramContent content);
	void reset_core();
	void schedule_core_turn();
	Rng callback_random;  // for its compute side

	// ---- its storage (device/storage.h). One queue holds everyone's jobs and runs them a turn at a time.
	// start: called when the job first gets the storage; returns the ns it takes. done: called once its last
	// turn has ended. If storage time is not modelled, both are called at once, but never inside
	// add_storage_job(). When the process goes, the turn under way still ends (storage_free_at_), and all that the
	// process asked for is dropped (drop_storage_jobs).

	uint64_t add_storage_job(
		protocol::StorageTier tier, std::function<uint64_t()> start, std::function<void()> done);
	void cancel_storage_job(uint64_t id);
	void drop_storage_jobs();

	// ---- counted for the report

	WorkMeter meter;  // the protocol's own work
	// The work of the protocol and the kernel on the core, over all power epochs; then the inputs that waited for
	// the core: how many, how long together, and the longest.
	uint64_t core_charged_ns = 0, core_wait_count = 0, core_wait_ns = 0, max_core_wait_ns = 0;
	uint64_t storage_wait_ns = 0;  // how long its storage's jobs waited for one another, over all power epochs

	// ---- its events from the queue

	void on_callback(uint64_t at_power_epoch, uint32_t slot);
	void on_core_turn(uint64_t at_power_epoch);
	void on_tick(uint64_t at_power_epoch);

private:
	std::deque<ProtocolInput> waiting_for_core_;
	bool is_core_turn_due_ = false;
	void handle_input(ProtocolInput &&input);
	// The node asks to be called for its uplink at a time of its own clock (Node::next_link_wakeup_at). The call is
	// an input of its own, in turn on the core. It is scheduled once, and again only if the node asks for an
	// earlier time. link_wakeup_at_: when it is due in the world's time, in the power epoch
	// link_wakeup_power_epoch_ (0: none is due).
	uint64_t link_wakeup_at_ = 0, link_wakeup_power_epoch_ = 0;
	void schedule_link_wakeup();

	device::StorageQueue storage_;
	uint64_t storage_free_at_ = 0;
	struct StorageCalls {
		std::function<uint64_t()> start;
		std::function<void()> done;
	};
	std::map<uint64_t, StorageCalls> storage_calls_;
	bool is_storage_running_ = false;  // a turn that this process asked for is under way
	uint64_t storage_wakeup_at_ = 0;   // when it will look for the next turn (0: not scheduled)
	void start_storage_turn();
	void wake_storage_at(uint64_t at);
};

}  // namespace simulator
