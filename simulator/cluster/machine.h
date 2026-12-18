// A node's machine (the device it is) and the lives of its process.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "device/core.h"
#include "device/storage.h"
#include "protocol/device/coordinator_roles.h"
#include "protocol/node/node.h"
#include "simulator/cluster/rng.h"
#include "simulator/cluster/simulation_environment.h"

namespace simulator {

enum class Power { up, stopped, off };

// A node's machine and the lives of its process: what the cluster's faults change (power), what its process holds that
// a restart loses, and the one way its devices hand it work later: for the life it is in, waiting while it is stopped.
// Its process holds its node and the coordinators its device holds (CoordinatorRoles), at endpoint Layout::coordinator_of(id): they
// share its core, its link and its power.
struct Machine {
	SimulationEnvironment &w;
	const int id;
	std::unique_ptr<protocol::NodeNetwork> io;	// its node's way out (the network's: SimulatedCluster::FakeNodeIo)
	std::unique_ptr<protocol::Node> protocol;
	std::unique_ptr<protocol::NodeNetwork> coordinator_io;	// its coordinators' way out
	std::unique_ptr<protocol::CoordinatorRoles> roles;
	Power power = Power::up;
	uint32_t incarnation = 0;	// 0: not started yet
	uint64_t life = 0;		// bumped at power off and at start: what was scheduled for the old life does nothing
	uint64_t t_ready = 0;		// when it last became ready
	std::deque<std::pair<int, protocol::Msg>> held;	// came while stopped, with the endpoint it came to (its node's, or
							// its coordinators')
	std::vector<std::function<void()>> on_resume;	// compute that waited while stopped
	uint64_t moves = 0, refused = 0;	// of its protocols before this one
	// the requesters whose address its process knows: a datagram from one came to it directly, or a message
	// from one that a node which knew it passed on (the address goes with it: relayed_from), the runtime's
	// Endpoint learns a requester's address so, and only so (runtime/endpoint.h); forgotten when it restarts
	std::set<int> requesters_known;
	Rng cb;				// its compute side's draws (FakeModel::cb_ms, PlantedBugs::forgotten_answer)
	// Its device's one core (device/core.h): the high work its protocol and its kernel's network work are charged
	// (SimulationConfig::device), which its compute waits behind (FakeCompute); each event of its protocol (a message, a
	// tick, a wake, an answer of its compute side or its storage) begins once the high work before it is done, in the order
	// they came (to_protocol)
	device::CoreTimeline core;
	std::deque<std::function<void()>> for_core;	// the events waiting for the core, in order
	bool core_drain = false;			// ... their turn scheduled
	uint64_t ticked = 0;				// when its protocol was last ticked (host.device.core.per_s)
	// Its device's storage (device/storage.h): its checkpoints, its shard's loads, the rows and shards it gives or
	// fetches, each in its turn; gone when the machine goes off
	device::StorageTimeline storage;

	Machine(SimulationEnvironment &w, int id);
	void later_for(uint64_t dt, std::function<void()> fn);	// waits while the node is stopped
	// a read or write of ns on its storage that its node waits for: a piece at a time, each asked when the one before
	// has ended (later_for: waits while the node is stopped); fn when the last has
	void storage_use(uint64_t ns, std::function<void()> fn);
	// ... one that may start at t, nobody waiting for its pieces between: they go back to back from t; when it ends
	uint64_t storage_reserve(uint64_t t, uint64_t ns);
	void answer(std::function<void(protocol::Node &)> fn);	// a compute side's answer, a little later
	// an event of its protocol: now, if the core is free and none waits before it; else in its turn
	bool core_free() const { return for_core.empty() && core.free_at() <= w.now && power == Power::up; }
	void to_protocol(std::function<void()> fn);
	void drain_core();				// the events waiting, in turn (again when it runs once more: SimulatedCluster::resume)
	uint64_t charge(uint64_t ns) { return core.high(w.now, ns); }	// high work from now: when it is done
	// n datagrams sent, each host.device.core.out: when the first has left (they go to the network then: SimulatedCluster::FakeNodeIo)
	uint64_t sends(size_t n);
	void core_anew();				// a new life, or none: the core idle, nothing waiting
};

}	// namespace simulator
