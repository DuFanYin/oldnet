// A node's device and the lives of its process: its power, its one core and the protocol's inputs waiting for it, its
// storage's time; the process's node and the coordinators its device holds (they share its core, link and power).
// What is scheduled for a life does nothing once it is over, and waits while the node is stopped.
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
#include "protocol/device/device.h"
#include "simulator/cluster/rng.h"
#include "simulator/cluster/world.h"

namespace simulator {

struct Machine {
	World &w;
	const int id;
	std::unique_ptr<protocol::NodeNetwork> io;		// its node's way out
	std::unique_ptr<protocol::NodeNetwork> coordinator_io;	// its coordinators'
	std::unique_ptr<protocol::Device> device;		// its protocol: made anew at each start, kept once stopped (read)
	bool coordinators_counted = false;		// its coordinators' work told (ending) as it stopped
	Power power = Power::up;
	uint32_t incarnation = 0;	// 0: not started
	uint64_t life = 0;		// bumped at power off and at start
	uint64_t t_ready = 0;		// when it last became ready
	std::deque<std::pair<int, protocol::Msg>> held;	// came while stopped, by endpoint
	std::vector<std::function<void()>> on_resume;	// due while stopped
	uint64_t moves = 0, refused = 0;		// of its protocols before this one
	std::vector<int> requesters_known;		// whose address its process has (forgotten at a restart)
	Rng cb;						// its compute side's draws

	// its one core (device/core.h): the protocol's and the kernel's work charged first, the compute after; each input of
	// its protocol begins once the work before it is done, in the order they came
	enum class Input : uint8_t { message, tick, wake, call };
	struct Pending {
		Input kind;
		int to = 0;			// a message's endpoint (its node's or a coordinator's)
		protocol::Msg m;
		std::function<void()> fn;
	};
	device::CoreTimeline core;
	std::deque<Pending> for_core;
	bool core_turn = false;
	std::function<void(int, protocol::Msg &&)> take_message;	// the cluster's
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
	void protocol_call(std::function<void()> fn) { to_protocol(Pending{ Input::call, 0, {}, std::move(fn) }); }
	void to_protocol(Pending &&p);
	bool core_free() const { return for_core.empty() && core.free_at() <= w.queue.now && power == Power::up; }
	uint64_t charge(uint64_t ns) { return core.high(w.queue.now, ns); }
	uint64_t sends(size_t n);	// n datagrams' work: when the first has left
	void core_anew();
	void drain_core();

	// The protocol's own work on this device, its node's and its coordinators', when World::counters counts it: from each
	// input to the protocol until it returns, by its kind (a message, a tick, a wake, a call: the compute's and the
	// storage's answers), but what the protocol asks of the simulation meanwhile (sending, the compute side, the storage,
	// the log), which is charged its own way. InProtocol around the protocol's code, Outside around the simulation's it
	// calls.
	struct Work {
		uint64_t instructions = 0, cycles = 0, inputs = 0;
		uint64_t most = 0;	// one input's instructions at the most
	};
	Work work[4];		// by Input
	std::map<uint16_t, Work> by_message;	// a message's, by its kind (protocol/msg.h)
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
		InProtocol(Machine &m, Input kind, uint16_t message = 0);	// message: a message's kind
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
	void on_wake(uint64_t at_life);
	void wake_at(uint64_t t) { w.queue.push(std::max(t, w.queue.now), EventKind::wake, id, life); }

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
	device::ThreadCounters::Reading mark;	// the counters when the protocol's work was last counted to
	Input counting = Input::call;		// the input whose work is being counted
	uint16_t counting_message = 0;		// ... a message's kind
	int inside = 0, outside = 0;		// InProtocol and Outside open
	void count_to();			// its work since mark, to the input's
};

}	// namespace simulator
