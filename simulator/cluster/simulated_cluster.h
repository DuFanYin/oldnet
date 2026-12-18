// The simulation of a run (docs/simulation.md): the hosts (every node's process, its protocol and the coordinators its device
// holds, its compute side, its storage, its power; the requests' requesters) on a fake network (fake_network.h), in
// virtual time (scheduler.h); the faults. One thread, the events in the scheduler's order, every random draw from the seed (a stream of
// its own for each use, rng.h): the same seed gives the same run, event for event. What watches it as it runs (the
// oracle, simulator/oracle/) is told through a Watcher, and changes nothing of it.
//
// Faults: a node's power off (its packets vanish, and its storage's work), its restart (memory empty, storage as it
// was), a node stopped (its kernel still takes its messages; it and its compute go on when it runs again), and the
// network's (fake_network.h): a switch down, cuts. Its parts: simulation_environment.h, machine.h (a node's device,
// its core and its storage), fake_storage.h, fake_compute.h, fake_model.h.
#pragma once
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/device/coordinator_roles.h"
#include "protocol/node/node.h"
#include "protocol/node/node_checks.h"
#include "protocol/requester/requester.h"
#include "simulator/cluster/fake_compute.h"
#include "simulator/cluster/fake_network.h"
#include "simulator/cluster/fake_storage.h"
#include "simulator/cluster/simulation_environment.h"

namespace simulator {

// What watches the cluster as it runs (the oracle, simulator/oracle/oracle.h): told of a recomputation, of an assignment a
// node takes in, and every second. The cluster reads nothing of it: with one or without, the run is the same.
struct Watcher {
	// coordinator c began recomputation r in the event being handled (Scheduler::handling; the run's hash at its start:
	// SimulatedCluster::event_hash), the run's k-th by a coordinator; nothing it did has reached a node yet
	virtual void recomputing(const protocol::Coordinator &c, const protocol::Coordinator::Counts::Recomputation &r, int k) = 0;
	// a node is about to take in an assignment (nullptr: a message passed on that is none), then (assigned) it took
	// one, from node `by`, that moved it off shard was_on
	virtual void assigning(int node, const protocol::Msg *assign) = 0;
	virtual void assigned(int node, int was_on, int by) = 0;
	virtual void second() = 0;

protected:
	~Watcher() = default;
};

struct SimulatedCluster final : SimulationEnvironment, EndpointProcesses {
	// A node's network (its compute side and its storage are its own: FakeCompute, FakeStorage). What it sends goes to the
	// network once its core has sent the first datagram of it (Machine::sends; a message over a connection as one
	// datagram, a multicast as one): the link then paces the rest
	struct FakeNodeIo : protocol::NodeNetwork {
		SimulatedCluster &sim;
		int id;
		FakeNodeIo(SimulatedCluster &s, int i) : sim(s), id(i) {}
		void send(int to, protocol::Msg &&m) override;
		void datagram(int to, protocol::Msg &&m) override;
		void multicast(protocol::Msg &&m, int g) override;
		void datagrams_to(int to, std::vector<protocol::Msg> &&ms) override;
		void pieces_multicast(const protocol::PieceRun &r, int g) override;	// a value's pieces together
		void wake_at(uint64_t t) override;
		void log(const std::string &line) override { sim.log(line); }
		bool tracing() const override { return sim.trace_file != nullptr; }
		void trace(const std::string &line) override { sim.trace(id, line); }
	};
	// The way out of the coordinators a node's device holds (Machine::roles): through its machine as its node's (its core, its
	// link), from its coordinator endpoint (Layout::coordinator_of)
	struct FakeCoordinatorIo : protocol::NodeNetwork {
		SimulatedCluster &sim;
		int id;
		FakeCoordinatorIo(SimulatedCluster &s, int i) : sim(s), id(i) {}
		void send(int to, protocol::Msg &&m) override;
		void datagram(int to, protocol::Msg &&m) override;
		void multicast(protocol::Msg &&, int) override {}
		void log(const std::string &line) override { sim.log(line); }
		bool tracing() const override { return sim.trace_file != nullptr; }
		void trace(const std::string &line) override { sim.trace(sim.layout.coordinator_of(id), line); }
	};
	// A requester's way out: off the core switch
	struct FakeRequesterIo : protocol::NodeNetwork {
		SimulatedCluster &sim;
		int endpoint;
		FakeRequesterIo(SimulatedCluster &s, int e) : sim(s), endpoint(e) {}
		void send(int to, protocol::Msg &&m) override { sim.net.send(endpoint, to, std::move(m), true); }
		void datagram(int to, protocol::Msg &&m) override { sim.net.send(endpoint, to, std::move(m), false); }
		void multicast(protocol::Msg &&, int) override {}
		void log(const std::string &line) override { sim.log(line); }
	};
	// a node: its machine (simulation_environment.h), its storage and its compute side
	struct SimulatedNode : Machine {
		FakeStorage store;
		FakeCompute compute;
		protocol::NodeChecks invariants;	// its protocol's, in this life
		SimulatedNode(SimulatedCluster &c, int i)
			: Machine(c, i), store(c, *this),
			  compute(c, *this, store, c.net, c, [&c](int n) -> const FakeCompute & { return c.nodes[n].compute; })
		{
		}
	};
	struct SimulatedRequester {
		std::unique_ptr<FakeRequesterIo> io;
		std::unique_ptr<protocol::Requester> r;
		uint64_t t_start = 0;
	};
	// What the coordinators of a request did, all it had, by request (coordinator_tally): those that ended, added as each ended
	// (ended_coordinators), and those the devices hold now
	struct CoordinatorTally {
		uint64_t coordinators = 0;			// how many it had
		std::set<uint64_t> begun;		// the attempts they began, a recomputation each (two coordinators that
						// begin the same attempt make one)
		uint64_t assigns = 0;
		uint64_t attempt = 0;			// the greatest of theirs
	};

	FakeNetwork net;
	// a stream of draws for each use, each from the seed: one more draw of one kind does not move the others. The
	// run's start, its faults (each node's compute side: its machine's; the network has its own)
	Rng rng_start, rng_fault;
	// made at once and never added to: the devices and the work scheduled hold their addresses
	std::vector<SimulatedNode> nodes;
	std::vector<SimulatedRequester> requesters;		// requester i is endpoint 2N + i
	std::map<uint32_t, CoordinatorTally> ended_coordinators;
	uint64_t delivered = 0, bytes = 0;	// messages the processes took in, and their bytes
	uint64_t checkpoints_lost = 0;		// checkpoints lost with their process before they were written
	uint64_t storages_wiped = 0;		// restarts with the storage wiped
	std::map<int, uint64_t> by_kind;	// messages taken in, by kind
	// records (MsgKind::record) taken in, by why they were told (flags): how many, bytes with the header
	std::map<uint16_t, std::pair<uint64_t, uint64_t>> records;
	// how stale the directories are, looked at every second: of the entries the nodes that are on have of
	// the other nodes that are on, the share older than that node's record
	double stale_sum = 0, stale_most = 0;
	uint64_t stale_looks = 0, stale_next = 0;
	void look_at_directories();
	void tally(const protocol::Msg &m);	// a message taken in, counted
	uint64_t last_fault = 0;	// when the last fault began or ended

	SimulatedCluster(const protocol::Layout &l, const protocol::Link &k, const protocol::Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed);
	// a request's requester, started at t_start
	int add_requester(uint32_t request_id, std::vector<int32_t> prompt, int n_gen, double t_start_s);
	// The coordinators the devices hold now, of request request_id (any: all of them), in the order of their nodes; one of a
	// request at coordinator endpoint e (nullptr: none); what a request's coordinators did, all it had
	std::vector<const protocol::Coordinator *> coordinators_of(uint32_t request_id) const;
	std::vector<const protocol::Coordinator *> all_coordinators() const;
	CoordinatorTally coordinator_tally(uint32_t request_id) const;
	const protocol::Requester *requester_of(uint32_t request_id) const;
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	uint64_t moves() const;			// nodes assigned to another shard, in all
	uint64_t refused() const;		// assignments not taken

	// the hosts, as the network asks of them (EndpointProcesses): a coordinator endpoint's process is its device's
	bool alive(int x) const override
	{
		const int n = layout.device_of(x);
		return n < 0 || (nodes[n].incarnation && nodes[n].power != Power::off);
	}
	bool running(int x) const override
	{
		const int n = layout.device_of(x);
		return n < 0 || (nodes[n].incarnation && nodes[n].power == Power::up);
	}
	// at the end of a run, a node that takes part: on, and not cut off from everything (a rack down for good, a
	// cut of it alone for good: as gone as a node off)
	bool takes_part(int x) const { return alive(x) && !net.cut_off(x); }
	uint64_t life_of(int x) const override { return layout.device_of(x) >= 0 ? nodes[layout.device_of(x)].life : 1; }
	bool started(int x) const override
	{
		return layout.device_of(x) >= 0 ? nodes[layout.device_of(x)].incarnation > 0 : requesters[x - 2 * layout.N].r != nullptr;
	}
	// a node's process has a coordinator's address from the plan, a requester's once learnt
	bool knows(int node, int x) const override { return layout.is_coordinator(x) || nodes[node].requesters_known.count(x) > 0; }
	void learn(int node, int requester) override { nodes[node].requesters_known.insert(requester); }
	// a message the receiver's process takes in (the one way in, whatever held it): a stopped node's kernel holds
	// it until the node runs again; a node's protocol, or a coordinator its device holds, takes it in its turn of the
	// core (Machine::to_protocol), and takes_now does: the core charged its in, an assignment told to the watcher
	// (Watcher::assigning, assigned)
	void take(int to, protocol::Msg &&m) override;
	void takes_now(int to, protocol::Msg &&m);
	void log(const std::string &line) override { SimulationEnvironment::log(line); }
	// The nodes' invariants (protocol/node/node_checks.h), checked after each event of a node's process: its node's, and
	// that its device holds the coordinators its node holds the role of; what broke them (the first few, and how many). The
	// trace (--trace): each protocol's and coordinator's transitions, with the time and the endpoint
	bool checks = true;
	std::vector<std::string> broken;
	uint64_t n_broken = 0;
	FILE *trace_file = nullptr;
	// after each event of a node's process: the recomputations its device's coordinators began in it (each told the
	// watcher), and its invariants
	void after_event(Machine &m) override;
	void recomputations_begun(int n, const protocol::Coordinator &c);
	std::map<std::pair<int, uint32_t>, size_t> recomputations_told;	// by device and request: of its coordinator
	int recomputations = 0;	// the run's, by its coordinators, as they began them
	void trace(int endpoint, const std::string &line);
	// the nodes a multicast of node n to stage g reaches: those on a shard of g now (they joined the stage's group)
	// in its rack, the access switches not routing multicast (docs/emulator.md), and that are on
	std::vector<int> group(int n, int g) const;
	// after any fault or heal: the network follows (FakeNetwork::paths_changed); a heal is when a fault ends
	void net_changed(bool heal = true);

	// the device's memory, every 100 ms: a node over goes off
	void mem_tick();
	std::vector<std::string> mem_over;
	double mem_most = 0;

	// faults
	void start_node(int n);			// its protocol starts with an empty memory, its device holding no coordinator
	void coordinators_ended(int n);		// the coordinators its device held go with its process (their counts kept)
	void power_off(int n);
	void restart(int n, bool wiped = false);	// wiped: its storage lost its incarnation and checkpoints
	void stop(int n);
	void resume(int n);
	void set_rack_down(int d, bool down);	// rack d's access switch
	void set_core(bool down);
	int add_cut(std::set<int> a, std::set<int> b, bool oneway = false);	// b empty: a from everything else
	void remove_cut(int id);
	void fault() { last_fault = now; }
	std::vector<uint64_t> deaths_at;	// by node: when it was last powered off
	std::vector<int> shard_at_death;		// by node: the shard it was on then
	std::vector<uint64_t> stopped_at;	// by node: when it was last stopped

	// What watches the run (none: nothing is told), and every second, told it
	Watcher *watcher = nullptr;
	void second();
	// What every coordinator of the run is given (Coordinator::simulation): the recomputations they may make (any; none:
	// broken coordinators, to check the oracle), and their polls not saying they have every token until the checks at
	// the end have looked at the nodes' KV caches (--done-at-once: said at once)
	protocol::Coordinator::Simulation coordinator_simulation{ -1, true };
	// A counterfactual is this run again from its start (the same seed) with only the recomputations before the one it
	// judges (coordinator_simulation), frozen before the event that one began in, stop_before (freeze: no more faults,
	// no shard load ends; no coordinator says it has every token); replayed says whether it had there the hash the run
	// had at the start of that event (expect_hash; event_hash: the hash at the start of the event being handled)
	void freeze();
	int64_t stop_before = -1;
	uint64_t expect_hash = 0, event_hash = 0;
	bool replayed = false;
};

}	// namespace simulator
