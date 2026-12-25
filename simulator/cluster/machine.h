// A node's device and the lives of its process: its power, its one core and the protocol's inputs waiting for it, its
// storage's time; the process's node. What is scheduled for a life does nothing once it is over, and waits while the
// node is stopped.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "device/core.h"
#include "device/storage.h"
#include "protocol/node.h"
#include "simulator/cluster/rng.h"
#include "simulator/cluster/world.h"

namespace simulator {

struct Machine {
	World &w;
	const int id;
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
	uint64_t clock() const { return w.queue.now - booted + boot_clock; }
	uint64_t world_time(uint64_t c) const { return c + booted - boot_clock; }	// a time of its clock, the world's
	uint64_t t_ready = 0;		// when it last became ready
	std::deque<std::pair<int, std::vector<char>>> held;	// came while stopped: from, the datagram
	std::vector<std::function<void()>> on_resume;	// due while stopped
	protocol::Node::Counts past;			// of its protocols before this one
	std::vector<int> requesters_known;		// whose address its process has (forgotten at a restart)
	Rng cb;						// its compute side's draws

	// its one core (device/core.h): the protocol's and the kernel's work charged first, the compute after; each input of
	// its protocol begins once the work before it is done, in the order they came
	// (bulk: a message that is a piece alone, World::bulk; link: the call its node asks for its link up, link_wanted)
	enum class Input : uint8_t { message, bulk, tick, call, link };
	static constexpr int inputs = 5;
	struct Pending {
		Input kind;
		int from = 0;			// a datagram's sender
		std::vector<char> d;
		std::function<void()> fn;
		uint64_t at = 0;		// when it came, where it waits for the core
	};
	device::CoreTimeline core;
	std::deque<Pending> for_core;
	bool core_turn = false;
	std::function<void(int, std::vector<char> &&)> take_message;	// the cluster's: from, the datagram
	// Its storage (device/storage.h): one queue, whoever asks, run here a piece at a time. start, when the request first
	// has the storage: the ns it takes (what it reads as the storage has it then); done, once its last piece has ended.
	// Not modelled (no storage time), at once off the protocol's turn. A piece under way when the process goes still
	// ends (storage_free): the storage outlives the process, what the process asked of it does not (storage_lost)
	device::StorageQueue storage;
	uint64_t storage_free = 0;
	uint64_t storage_ask(device::StorageTier tier, std::function<uint64_t()> start, std::function<void()> done);
	void storage_raise(uint64_t id, device::StorageTier tier) { storage.raise(id, tier); }
	void storage_cancel(uint64_t id);
	void storage_lost();

	Machine(World &w, int id);
	bool knows(int requester) const;
	void later_for(uint64_t dt, std::function<void()> fn);
	void answer(std::function<void(protocol::Node &)> fn);	// a compute side's answer, a little later
	void protocol_call(std::function<void()> fn) { to_protocol(Pending{ Input::call, -1, {}, std::move(fn) }); }
	void to_protocol(Pending &&p);
	bool core_free() const { return for_core.empty() && core.free_at() <= w.queue.now && power == Power::up; }
	uint64_t charge(uint64_t ns)
	{
		core_charged += ns;
		return core.high(w.queue.now, ns);
	}
	// its core's high work over its lives, ns; and the inputs that waited for the core: how many, how long in all and at the most
	uint64_t core_charged = 0, waited_n = 0, waited_ns = 0, waited_most = 0;
	uint64_t sends(bool bulk);	// a datagram's work (bulk: World::bulk): when it has left
	void core_anew();
	void drain_core();

	// The protocol's own work on this device when World::counters counts it: from each input to the protocol until it
	// returns, by its kind (Input; a call: the compute's and the storage's answers), but what the protocol asks
	// of the simulation meanwhile (sending, the compute side, the storage, the log), which is charged its own way.
	// InProtocol around the protocol's code, Outside around the simulation's it calls.
	struct Work {
		uint64_t instructions = 0, cycles = 0, inputs = 0;
		uint64_t given = 0;	// the bulk datagrams sent in them
		uint64_t most = 0;	// one input's instructions at the most
	};
	Work work[inputs];	// by Input
	// ... and how an input's instructions spread: by Input, then by the octave (the inputs of 2^b instructions up to
	// twice that; none under bucket 0's), how many inputs and their instructions. An average says nothing of a kind
	// whose inputs are of two sorts, one tens of times the other
	static constexpr int octaves = 40;
	uint64_t spread[inputs][octaves][2] = {};
	uint64_t charged_work = 0;	// what its core was charged for that work, ns: each input its kind's average (ProtocolWork)
	uint64_t input_from = 0;	// the input being counted: its kind's instructions when it began
	uint64_t charge_work(uint64_t instructions)	// ... charged now: when it is done
	{
		const uint64_t ns = w.host.work_ns(instructions);
		charged_work += ns;
		return charge(ns);
	}
	class InProtocol {
	public:
		InProtocol(Machine &m, Input kind);
		~InProtocol();

	private:
		Machine &m;
		Input kind;
	};
	class Outside {
	public:
		explicit Outside(Machine &m);
		~Outside();

	private:
		Machine &m;
	};

	// its events (World's queue)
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
	device::ThreadCounters::Reading mark;	// the counters when the protocol's work was last counted to
	Input counting = Input::call;		// the input whose work is being counted
	int inside = 0, outside = 0;		// InProtocol and Outside open
	void count_to();			// its work since mark, to the input's
};

}	// namespace simulator
