// A run's simulation (docs/simulation/README.md): every node's device, process, compute side and storage, the requesters, on
// the network, in virtual time; the faults. One thread, events in the queue's order, every draw from the seed: the
// same seed gives the same run. What watches it (the oracle) is told through a Watcher and changes nothing.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/requester/requester.h"
#include "simulator/cluster/compute.h"

namespace simulator {

// what a node says: of itself, and by lane what it is told and its record
struct NodeSays {
	protocol::Self self;
	std::vector<protocol::Told> told;
	std::vector<protocol::LaneRecord> rec;
	NodeSays() = default;
	explicit NodeSays(const protocol::Node &k) : self(k.self())
	{
		for (int l = 0; l < k.lanes(); l++) {
			told.push_back(k.told(l));
			rec.push_back(k.record(l));
		}
	}
};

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
	uint64_t last_fault = 0;			// when the last fault began or ended

	SimulatedCluster(const protocol::Layout &l, const protocol::Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed);
	// a requester of the next request, which starts at t_start_s, or, gap_s of 0 or more, that long after the one before it
	// is done (the first at t_start_s)
	int add_requester(std::vector<int32_t> prompt, int n_gen, double t_start_s, double gap_s = -1);
	const protocol::Requester *requester_of(uint32_t request) const;
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	protocol::Node::Counts counts() const;			// every node's, over its lives
	std::vector<int> coordinators() const;		// the nodes that hold the role, of those not off

	// the hosts, as the network asks
	bool alive(int x) const override { return !net.is_node(x) || (nodes[x].machine.incarnation && nodes[x].machine.power != Power::off); }
	bool running(int x) const override { return !net.is_node(x) || (nodes[x].machine.incarnation && nodes[x].machine.power == Power::up); }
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

	// faults; power_off leaves net_changed to its caller, once for a batch
	void start_node(int n);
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

private:
	std::vector<NodeSays> before;	// by node: what it said before the input being handled
	void dispatch(Event &e);
	void second();
	void start_requester(int i);
};

}	// namespace simulator
