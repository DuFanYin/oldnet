// A node's device and the lives of its process: its power, its one core and the protocol's inputs waiting for it, its
// storage's time; the process's node. What is scheduled for a life does nothing once it is over, and waits while the
// node is stopped.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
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

enum class Power { up, stopped, off };

struct Machine {
	SimulationEnvironment &env;
	const int id;
	const device::DeviceSpec &dev;	// its device
	std::string name() const { return "node " + std::to_string(id); }	// whose its events are (Record::event)
	std::unique_ptr<protocol::NodeNetwork> io;		// its node's way out
	std::unique_ptr<protocol::Node> node;		// its protocol: made anew at each start, kept once stopped (read)
	Power power = Power::up;
	bool frozen = false;		// stopped, and its kernel with it: what comes is lost
	bool back = false;		// off, and to start again
	uint32_t incarnation = 0;	// 0: not started
	uint64_t life = 0;		// bumped at power off and at start
	// its clock, as its kernel's (CLOCK_MONOTONIC): from its device's boot, a few seconds at its process's start, so it
	// goes back as the device restarts (power off, then on). The protocol is given it; the queue's time is the world's
	uint64_t booted = 0, boot_clock = 0;	// the world's time it last powered on, and its clock then
	uint64_t clock() const { return env.queue.now - booted + boot_clock; }
	uint64_t world_time(uint64_t c) const { return c + booted - boot_clock; }	// a time of its clock, the world's
	std::deque<std::pair<int, std::vector<char>>> held;	// came while stopped: from, the datagram
	std::vector<std::function<void()>> on_resume;	// due while stopped
	protocol::Node::Counts past;			// of its protocols before this one
	std::vector<int> requesters_known;		// whose address its process has (forgotten at a restart)
	Rng cb;						// its compute side's draws

	// its one core (device/core.h): the protocol's and the kernel's work charged first, the compute after; each input of
	// its protocol begins once the work before it is done, in the order they came
	// (the kinds of input: WorkMeter::Input)
	struct Pending {
		WorkMeter::Input kind;
		int from = 0;			// a datagram's sender
		std::vector<char> d;
		std::function<void()> fn;
		uint64_t at = 0;		// when it came, where it waits for the core
	};
	device::CoreTimeline core;
	std::deque<Pending> for_core;
	bool core_turn = false;
	std::function<void()> after_input;	// after each input of its process: the cluster checks it (none: nothing)
	// its storage is to be emptied and its process started again (NodeStorage::restart_emptied): whoever holds its lives
	// does it, as a wipe's fault with no time between (none: nothing)
	std::function<void()> restarts_emptied;
	// Its storage (device/storage.h): one queue, whoever asks, run here a piece at a time. start, when the request first
	// has the storage: the ns it takes (what it reads as the storage has it then); done, once its last piece has ended.
	// Not modelled (no storage time), at once off the protocol's turn. A piece under way when the process goes still
	// ends (storage_free): the storage outlives the process, what the process asked of it does not (storage_lost)
	device::StorageQueue storage;
	uint64_t storage_free = 0;
	uint64_t storage_ask(device::StorageTier tier, std::function<uint64_t()> start, std::function<void()> done);
	void storage_cancel(uint64_t id);
	void storage_lost();

	Machine(SimulationEnvironment &env, int id);
	bool knows(int requester) const;
	void later_for(uint64_t dt, std::function<void()> fn);
	void answer(std::function<void(protocol::Node &)> fn);	// a compute side's answer, a little later
	void protocol_call(std::function<void()> fn) { to_protocol(Pending{ WorkMeter::Input::call, -1, {}, std::move(fn) }); }
	void protocol_note(std::function<void()> fn) { to_protocol(Pending{ WorkMeter::Input::noted, -1, {}, std::move(fn) }); }	// (WorkMeter::Input::noted)
	void to_protocol(Pending &&p);
	bool core_free() const { return for_core.empty() && core.free_at() <= env.queue.now && power == Power::up; }
	uint64_t charge(uint64_t ns)
	{
		core_charged += ns;
		return core.high(env.queue.now, ns);
	}
	// its core's high work over its lives, ns; and the inputs that waited for the core: how many, how long in all and at the most
	uint64_t core_charged = 0, waited_n = 0, waited_ns = 0, waited_most = 0;
	uint64_t storage_waited_ns = 0;	// what its storage's requests waited for one another, over its lives
	uint64_t sends(bool bulk);	// a datagram's work (bulk: a piece alone, ModelOnLayout::carries): when it has left
	void core_anew();
	void drain_core();

	WorkMeter meter;	// the protocol's own work on it
	uint64_t charge_work(uint64_t instructions)	// ... charged now: when it is done
	{
		const uint64_t ns = dev.core.of(instructions);
		meter.charged_work += ns;
		return charge(ns);
	}

	// its events (the environment's queue)
	void on_call(uint64_t at_life, uint32_t slot);
	void on_core_turn(uint64_t at_life);
	void on_tick(uint64_t at_life);

private:
	struct StorageCalls {
		std::function<uint64_t()> start;
		std::function<void()> done;
	};
	std::map<uint64_t, StorageCalls> storage_calls;
	bool storage_running = false;	// a piece under way, of this process
	uint64_t storage_wake = 0;	// woken then to start one (0: not asked)
	void storage_next();
	void run(Pending &&p);
	// Its node asks to be called for its link up at a time of its clock (Node::link_free_at): an input of its own, in
	// the core's turn, then; asked once for a time, and again when the node says an earlier one. link_call: the world's
	// time asked for, in the life link_call_life, until that input is run (0: none)
	uint64_t link_call = 0, link_call_life = 0;
	void link_wanted();
};

}	// namespace simulator
