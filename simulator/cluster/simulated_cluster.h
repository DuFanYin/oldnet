// A run's simulation (docs/simulation/README.md): every node's device, process, compute side and storage, the requesters, on
// the network, in virtual time; the faults. One thread, events in the queue's order, every draw from the seed: the
// same seed gives the same run. What watches it (the oracle) is told through a Watcher and changes nothing.
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/coordinator/coordinator_checks.h"
#include "protocol/node/node_checks.h"
#include "protocol/requester/requester.h"
#include "simulator/cluster/compute.h"

namespace simulator {

struct Watcher {
	// a coordinator began recomputation r in the event being handled, the run's k-th
	virtual void recomputing(const protocol::Coordinator &c, const protocol::Coordinator::Counts::Recomputation &r, int k) = 0;
	// a node is about to take in an assignment (nullptr: a relay that carries none), then took one from `by`
	virtual void assigning(int node, const protocol::Msg *assign) = 0;
	virtual void assigned(int node, int was_on, int by) = 0;
	virtual void second() = 0;

protected:
	~Watcher() = default;
};

struct SimulatedCluster final : EndpointProcesses {
	struct NodeIo : protocol::NodeNetwork {
		SimulatedCluster &sim;
		int id;
		NodeIo(SimulatedCluster &s, int i) : sim(s), id(i) {}
		void datagram(int to, protocol::Msg &&m) override;
		void datagrams_to(int to, std::vector<protocol::Msg> &&ms) override;
		void wake_at(uint64_t t) override
		{
			Machine::Outside o(sim.nodes[(size_t)id].machine);
			sim.nodes[(size_t)id].machine.wake_at(t);
		}
		void log(const std::string &line) override
		{
			Machine::Outside o(sim.nodes[(size_t)id].machine);
			sim.log(line);
		}
		bool tracing() const override { return sim.trace_file != nullptr; }
		void trace(const std::string &line) override
		{
			Machine::Outside o(sim.nodes[(size_t)id].machine);
			sim.trace(id, line);
		}
	};
	struct CoordinatorIo : protocol::NodeNetwork {	// out of its device as its node's, from its own endpoint
		SimulatedCluster &sim;
		int id;
		CoordinatorIo(SimulatedCluster &s, int i) : sim(s), id(i) {}
		void datagram(int to, protocol::Msg &&m) override;
		void wake_at(uint64_t t) override	// its device's link up: the device woken (protocol::Device::woken)
		{
			Machine::Outside o(sim.nodes[(size_t)id].machine);
			sim.nodes[(size_t)id].machine.wake_at(t);
		}
		void log(const std::string &line) override
		{
			Machine::Outside o(sim.nodes[(size_t)id].machine);
			sim.log(line);
		}
		bool tracing() const override { return sim.trace_file != nullptr; }
		void trace(const std::string &line) override
		{
			Machine::Outside o(sim.nodes[(size_t)id].machine);
			sim.trace(sim.world.layout.coordinator_of(id), line);
		}
	};
	struct RequesterIo : protocol::NodeNetwork {	// a device of its own
		SimulatedCluster &sim;
		int endpoint;
		RequesterIo(SimulatedCluster &s, int e) : sim(s), endpoint(e) {}
		void datagram(int to, protocol::Msg &&m) override { sim.net.send(endpoint, to, std::move(m)); }
		void wake_at(uint64_t t) override;	// its link up: the requester woken (Requester::woken)
		void log(const std::string &line) override { sim.log(line); }
	};
	struct SimulatedNode {
		Machine machine;
		FakeStorage store;
		FakeCompute compute;
		protocol::NodeChecks invariants;
		std::map<uint32_t, protocol::CoordinatorChecks> coordinator_invariants;
		SimulatedNode(SimulatedCluster &c, int i);
	};
	struct SimulatedRequester {
		std::unique_ptr<RequesterIo> io;
		std::unique_ptr<protocol::Uplink> up;	// its process's link up
		std::unique_ptr<protocol::Requester> r;
		uint64_t t_start = 0;
	};
	struct CoordinatorTally {	// what a request's coordinators did, all it had
		uint64_t coordinators = 0;
		std::set<uint64_t> begun;	// the attempts begun: a recomputation each
		uint64_t assigns = 0, attempt = 0;
	};

	World world;
	Network net;
	Rng rng_start, rng_fault;
	std::vector<SimulatedNode> nodes;		// made at once, never added to
	std::vector<SimulatedRequester> requesters;	// requester i is endpoint 2N + i
	std::map<uint32_t, CoordinatorTally> ended_coordinators;
	uint64_t delivered = 0, bytes = 0, checkpoints_lost = 0, storages_wiped = 0;
	std::map<int, uint64_t> by_kind;				// messages taken in, by kind
	std::map<uint16_t, std::pair<uint64_t, uint64_t>> records;	// records, by why: how many, bytes
	double stale_sum = 0, stale_most = 0;		// the directories' staleness, looked at every second
	struct WorkAt {	// the protocol's work so far, every device's, by its kind, and the tokens the requesters had then (every second)
		size_t tokens = 0;
		Machine::Work by_input[4];			// by Machine::Input
		std::map<uint16_t, Machine::Work> by_message;	// a message's, by its kind
	};
	std::vector<WorkAt> work_by_second;	// when World::counters counts it
	uint64_t stale_looks = 0, stale_next = 0;
	uint64_t last_fault = 0;			// when the last fault began or ended

	SimulatedCluster(const protocol::Layout &l, const protocol::Link &k, const protocol::Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed);
	int add_requester(uint32_t request_id, std::vector<int32_t> prompt, int n_gen, double t_start_s);
	std::vector<const protocol::Coordinator *> coordinators_of(uint32_t request_id) const;
	std::vector<const protocol::Coordinator *> all_coordinators() const;
	CoordinatorTally coordinator_tally(uint32_t request_id) const;
	const protocol::Requester *requester_of(uint32_t request_id) const;
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	uint64_t moves() const;
	uint64_t refused() const;

	// the hosts, as the network asks: a coordinator endpoint's process is its device's
	bool alive(int x) const override
	{
		const int n = world.layout.device_of(x);
		return n < 0 || (nodes[n].machine.incarnation && nodes[n].machine.power != Power::off);
	}
	bool running(int x) const override
	{
		const int n = world.layout.device_of(x);
		return n < 0 || (nodes[n].machine.incarnation && nodes[n].machine.power == Power::up);
	}
	bool takes_part(int x) const { return alive(x) && !net.cut_off(x); }	// at the end: on, not cut off for good
	uint64_t life_of(int x) const override { return world.layout.device_of(x) >= 0 ? nodes[world.layout.device_of(x)].machine.life : 1; }
	bool started(int x) const override
	{
		return world.layout.device_of(x) >= 0 ? nodes[world.layout.device_of(x)].machine.incarnation > 0 : requesters[x - 2 * world.layout.N].r != nullptr;
	}
	bool knows(int node, int x) const override { return world.layout.is_coordinator(x) || nodes[node].machine.knows(x); }
	void learn(int node, int requester) override;
	void take(int to, protocol::Msg &&m) override;
	void log(const std::string &line) override { world.log(line); }
	void takes_now(int to, protocol::Msg &&m);

	// the nodes' invariants after each input of a node's process; the trace (--trace)
	bool checks = true;
	std::vector<std::string> broken;
	uint64_t n_broken = 0;
	FILE *trace_file = nullptr;
	void after_event(Machine &m);
	void recomputations_begun(int n, const protocol::Coordinator &c);
	std::map<std::pair<int, uint32_t>, size_t> recomputations_told;
	int recomputations = 0;
	void trace(int endpoint, const std::string &line);
	void net_changed(bool heal = true);	// after faults: the network follows

	void mem_tick();			// every 100 ms: a node over its device's memory goes off
	std::vector<std::string> mem_over;
	double mem_most = 0;

	// faults; power_off leaves net_changed to its caller, once for a batch
	void start_node(int n);
	void coordinators_ended(int n);
	void power_off(int n);
	void restart(int n, bool wiped = false);
	void stop(int n);
	void resume(int n);
	int add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway = false);
	void remove_cut(int id);
	std::vector<uint64_t> deaths_at;
	std::vector<int> shard_at_death;
	std::vector<uint64_t> stopped_at;

	Watcher *watcher = nullptr;
	protocol::Coordinator::Simulation coordinator_simulation{ -1, true };
	// a counterfactual: this run again, frozen before the event stop_before (no more faults, no shard load ends, no
	// coordinator says it has every token); replayed: it had there the hash the run had (expect_hash)
	void freeze();
	int64_t stop_before = -1;
	uint64_t expect_hash = 0, event_hash = 0;
	bool replayed = false;

private:
	void dispatch(Event &e);
	void second();
	void memory_held();	// every node's values against its budget's, every second
	void look_at_directories();
	void tally(const protocol::Msg &m);
	void sent(int id, int from, int to, protocol::Msg &&m);	// once its core has sent the first datagram
};

}	// namespace simulator
