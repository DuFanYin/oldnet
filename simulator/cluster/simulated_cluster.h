// A run's simulation (docs/simulation/README.md): every node's device, process, compute side and storage, the requesters, on
// the network, in virtual time; the faults. One thread, events in the queue's order, every draw from the seed: the
// same seed gives the same run. What watches it (the oracle) is told through a Watcher and changes nothing.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/requester/requester.h"
#include "simulator/cluster/compute.h"
#include "simulator/cluster/moments.h"

namespace simulator {

struct Watcher {
	// after each input of node n's process: what it said before it
	virtual void after(int n, const NodeSays &before) = 0;
	virtual void second() = 0;	// once a second of the run

protected:
	~Watcher() = default;
};

struct SimulatedCluster final : EndpointProcesses {
	struct NodeIo : protocol::NodeNetwork {
		SimulatedCluster &sim;
		int id;
		NodeIo(SimulatedCluster &s, int i) : sim(s), id(i) {}
		void send(int to, std::vector<char> &&d) override;
		void log(const std::string &line) override;
	};
	struct RequesterIo : protocol::NodeNetwork {	// a device of its own
		SimulatedCluster &sim;
		int endpoint;
		RequesterIo(SimulatedCluster &s, int e) : sim(s), endpoint(e) {}
		void send(int to, std::vector<char> &&d) override { sim.net.send(endpoint, to, std::move(d)); }
		void log(const std::string &line) override { sim.log(line); }
	};
	struct SimulatedNode {
		Machine machine;
		FakeStorage store;
		FakeCompute compute;
		SimulatedNode(SimulatedCluster &c, int i);
	};
	struct SimulatedRequester {
		std::unique_ptr<RequesterIo> io;
		std::unique_ptr<protocol::Requester> r;
		uint64_t t_start = 0;	// it starts then; or, a gap given, that long after the requester before it is done
		std::optional<uint64_t> gap;
		bool started = false;
		Power power = Power::up;	// (off: it went away, for good)
		std::deque<std::pair<int, std::vector<char>>> held;	// came while stopped: from, the datagram
	};

	World world;
	Network net;
	Rng rng_start, rng_fault;
	std::vector<SimulatedNode> nodes;		// made at once, never added to
	std::vector<SimulatedRequester> requesters;	// requester i is endpoint N + i, and asks request i + 1
	uint64_t delivered = 0, bytes = 0, checkpoints_lost = 0, storages_wiped = 0;
	struct WorkAt {	// the protocol's work so far, every device's, by its kind, and the tokens the requesters had then (every second)
		size_t tokens = 0;
		Machine::Work by_input[Machine::inputs];	// by Machine::Input
	};
	std::vector<WorkAt> work_by_second;	// when World::counters counts it
	Moments moments;				// what a fault can be aimed at, as it comes
	uint64_t faults_until = 0;			// when the last of the faults given is due, of those that wait for no moment still
	uint64_t last_fault = 0;			// when the last fault began or ended
	uint64_t last_wipe = 0;				// ... when a storage was last wiped (0: none)

	SimulatedCluster(const protocol::Layout &l, const protocol::Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed);
	// a requester of the next request, which starts at t_start_s, or, gap_s of 0 or more, that long after the one before it
	// is done (the first at t_start_s)
	int add_requester(std::vector<int32_t> prompt, int n_gen, double t_start_s, double gap_s = -1);
	const protocol::Requester *requester_of(uint32_t request) const;
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	protocol::Node::Counts counts() const;			// every node's, over its lives
	std::vector<int> coordinators() const;		// the nodes that hold the role, of those not off

	// the hosts, as the network asks
	SimulatedRequester &requester(int x) { return requesters[(size_t)(x - world.layout.N)]; }
	const SimulatedRequester &requester(int x) const { return requesters[(size_t)(x - world.layout.N)]; }
	bool alive(int x) const override { return !net.is_node(x) ? requester(x).power != Power::off : nodes[x].machine.incarnation && nodes[x].machine.power != Power::off; }
	bool running(int x) const override { return !net.is_node(x) ? requester(x).power == Power::up : nodes[x].machine.incarnation && nodes[x].machine.power == Power::up; }
	bool takes_part(int x) const { return alive(x) && !net.cut_off(x); }	// at the end: on, not cut off for good
	bool started(int x) const override { return net.is_node(x) ? nodes[x].machine.incarnation > 0 : requesters[x - world.layout.N].started; }
	bool knows(int node, int x) const override { return nodes[node].machine.knows(x); }
	void learn(int node, int requester) override;
	void take(int to, int from, std::vector<char> &&d) override;
	void log(const std::string &line) override { world.log(line); }
	void takes_now(int to, int from, std::vector<char> &&d);

	void after_event(Machine &m);
	void net_changed(bool heal = true);	// after faults: the network follows

	void mem_tick();			// every 100 ms: a node over its device's memory goes off
	std::vector<std::string> mem_over;
	double mem_most = 0;

	// faults, of an endpoint: a node or a requester (wipe, restart, a frozen stop: a node); power_off leaves net_changed to
	// its caller, once for a batch
	void start_node(int n);
	void power_off(int x);
	void wipe(int n);			// one that is off: its storage emptied
	void restart(int n, bool wiped = false);	// (wiped: said on its line)
	void stop(int x, bool frozen = false);
	void resume(int x);
	int add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway = false, bool for_good = false);
	void remove_cut(int id);
	// Once every fault that ends has ended, is node x there? And with these nodes lost besides (gone for good; back with an
	// empty storage; back with what is written in it), could a request still be computed? As `feasible` says of a set of
	// nodes, by what their storages hold now (GroundTruth::feasible, given by who builds the run)
	bool comes_back(int x) const { return !net.cut_off(x, true) && (nodes[(size_t)x].machine.power != Power::off || nodes[(size_t)x].machine.back); }
	enum class Loss { node, storage, memory };
	bool can_lose(const std::set<int> &xs, Loss loss);
	std::function<bool(const std::set<int> &)> feasible;
	std::vector<uint64_t> deaths_at;
	std::vector<int> shard_at_death;
	std::vector<uint64_t> stopped_at;

	Watcher *watcher = nullptr;

private:
	std::vector<NodeSays> before;	// by node: what it said before the input being handled
	void dispatch(Event &e);
	void second();
	void start_requester(int i);
	void requester_ends(int i);	// done, or gone: the next request, in its turn
};

}	// namespace simulator
