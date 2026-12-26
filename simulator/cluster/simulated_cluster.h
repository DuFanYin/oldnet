// A run's simulation (docs/simulation/README.md): every node's device, process, compute side and storage, the requesters, on
// the network, in virtual time; the faults. One thread, events in the queue's order, every draw from the seed: the
// same seed gives the same run. What watches it (the oracle) is told through a Watcher and changes nothing.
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

#include "protocol/requester/requester.h"
#include "simulator/node/node.h"
#include "simulator/cluster/moments.h"
#include "simulator/network/network.h"

namespace simulator {

struct Watcher {
	// after each input of node n's process: what it said before it
	virtual void after(int n, const NodeSays &before) = 0;
	virtual void second() = 0;	// once a second of the run

protected:
	~Watcher() = default;
};

struct SimulatedCluster final : EndpointProcesses {
	struct RequesterIo : protocol::NodeNetwork {	// a device of its own
		SimulatedCluster &sim;
		int endpoint;
		RequesterIo(SimulatedCluster &s, int e) : sim(s), endpoint(e) {}
		void send(int to, std::vector<char> &&d) override { sim.net.send(endpoint, to, std::move(d)); }
		void log(const std::string &line) override { sim.log(line); }
	};
	// What is asked: the process that asks it. A requester asks its next request as a process started anew, the one before
	// gone, whether it had every token or not
	struct SimulatedRequest {
		std::unique_ptr<protocol::Requester> r;
		int by = 0;		// its requester
		uint64_t t_start = 0;	// it starts then; or, a gap given, that long after the request before it is done
		std::optional<uint64_t> gap;
		bool started = false;
	};
	struct SimulatedRequester {
		std::unique_ptr<RequesterIo> io;
		int asks = -1;		// the request it asks, the last it started (-1: none yet)
		Power power = Power::up;	// (off: it went away, for good)
		std::deque<std::pair<int, std::vector<char>>> held;	// came while stopped: from, the datagram
		int endpoint = -1;
		void power_off()
		{
			power = Power::off;
			held.clear();
		}
		void stop() { power = Power::stopped; }
		void resume(EndpointProcesses &hosts)	// ... runs again: what came meanwhile taken again, through hosts
		{
			power = Power::up;
			for (auto &[from, d] : std::exchange(held, {}))
				hosts.take(endpoint, from, std::move(d));
		}
	};

	SimulationEnvironment env;
	Network net;
	Rng rng_start, rng_fault;
	std::vector<SimulatedNode> nodes;		// made at once, never added to
	std::vector<SimulatedRequester> requesters;	// requester i is endpoint N + i
	std::vector<SimulatedRequest> requests;		// request k is requests[k - 1]
	uint64_t delivered = 0, bytes = 0, storages_wiped = 0;
	uint64_t storages_emptied = 0;	// ... of them, those emptied as their own process asked (NodeStorage::restart_emptied), no fault's
	bool counterfactual = false;	// no more faults, no requester starts
	struct WorkAt {	// the protocol's work so far, every device's, by its kind, and the tokens the requesters had then (every second)
		size_t tokens = 0;
		WorkMeter::Work by_input[WorkMeter::inputs];	// by WorkMeter::Input
	};
	std::vector<WorkAt> work_by_second;	// when SimulationEnvironment::counters counts it
	Moments moments;				// what a fault can be aimed at, as it comes
	uint64_t faults_until = 0;			// when the last of the faults given is due, of those that wait for no moment still
	uint64_t last_fault = 0;			// when the last fault began or ended
	void fault_now() { last_fault = env.queue.now; }	// a fault begins or ends
	uint64_t last_wipe = 0;				// ... when a storage was last wiped (0: none)

	SimulatedCluster(const protocol::Layout &l, const protocol::Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed);
	// the next request, which starts at t_start_s, or, gap_s of 0 or more, that long after the one before it is done (the
	// first at t_start_s); by: the requester that asks it, of those there are (-1: one of its own)
	void add_request(std::vector<int32_t> prompt, int n_gen, double t_start_s, double gap_s = -1, int by = -1);
	const protocol::Requester *requester_of(uint32_t request) const;	// the process that asks it, or did
	// not done, and its requester asks another since: nobody waits for it any more
	bool given_up(uint32_t request) const;
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	protocol::Node::Counts counts() const;			// every node's, over its lives
	std::vector<int> coordinators() const;		// the nodes that hold the role, of those not off

	// the hosts, as the network asks
	SimulatedRequester &requester(int x) { return requesters[(size_t)(x - env.layout.N)]; }
	const SimulatedRequester &requester(int x) const { return requesters[(size_t)(x - env.layout.N)]; }
	bool alive(int x) const override { return !net.is_node(x) ? requester(x).power != Power::off : nodes[x].machine.incarnation && nodes[x].machine.power != Power::off; }
	bool running(int x) const override { return !net.is_node(x) ? requester(x).power == Power::up : nodes[x].machine.incarnation && nodes[x].machine.power == Power::up; }
	bool takes_part(int x) const { return alive(x) && !net.cut_off(x); }	// at the end: on, not cut off for good
	bool started(int x) const override { return net.is_node(x) ? nodes[x].machine.incarnation > 0 : requester(x).asks >= 0; }
	bool knows(int node, int x) const override { return nodes[node].machine.knows(x); }
	void learn(int node, int requester) override;
	void take(int to, int from, std::vector<char> &&d) override;
	void log(const std::string &line) override { env.record.log(line); }

	void after_event(Machine &m);
	void net_changed(bool heal = true);	// after faults: the network follows

	void mem_tick();			// every 100 ms: a node over its device's memory goes off
	std::vector<std::string> mem_over;
	double mem_most = 0;
	int steps_unwritten_most = 0;		// the most steps of values a node ever held for its storage to write

	// faults, of an endpoint: a node or a requester (wipe, restart, a frozen stop: a node); power_off leaves net_changed to
	// its caller, once for a batch
	void start_node(int n);
	void power_off(int x, bool back = false);	// (back: a node, to start again)
	void wipe(int n);			// one that is off: its storage emptied
	void restart(int n, bool wiped = false);	// (wiped: said on its line)
	void stop(int x, bool frozen = false);
	void resume(int x);
	void corrupt(int n);			// its KV caches changed (the checks must say so)
	void mute(int n);			// its compute side gives no snapshot from now on (the same)
	int add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway = false, bool for_good = false);
	void remove_cut(int id);
	// the nodes there are: on, though it be stopped for a while, and not cut off from every other endpoint
	std::set<int> there() const;
	// the shards whose weights no storage of these nodes holds: as the storages are now, not as the layout filled them at
	// the start (one wiped holds what its node has pulled since; a node keeps what it pulled for a shard it has left)
	// (instead: of some of them, what their storages are taken to hold in place of what they do)
	struct Held {
		std::set<int> shards, tables;
	};
	int unstored(const std::set<int> &nodes, const std::map<int, Held> &instead = {}) const;
	// Can a request be computed by these nodes alone, with no fault more? There is one for each shard and one for the
	// coordinator's role, and the weights of every shard and the tables of every stage that reads some are in a storage
	// of theirs, as unstored has it. The one definition of it here; the coordinator's own (Coordinator::feasible) is of
	// what it has heard, and stays apart (the oracle and the faults both go by this one)
	bool feasible(const std::set<int> &nodes, const std::map<int, Held> &instead = {}) const;

	// Once every fault that ends has ended, is node x there? And with these nodes lost besides (gone for good; back with an
	// empty storage; back with what is written in it), could a request still be computed? As `feasible` says of a set of
	// nodes, by what their storages hold now
	bool comes_back(int x) const { return !net.cut_off(x, true) && (nodes[(size_t)x].machine.power != Power::off || nodes[(size_t)x].machine.back); }
	enum class Loss { node, storage, memory };
	bool can_lose(const std::set<int> &xs, Loss loss) const;
	std::vector<uint64_t> deaths_at;
	std::vector<int> shard_at_death;
	std::vector<uint64_t> stopped_at;

	Watcher *watcher = nullptr;

private:
	std::vector<NodeSays> before;	// by node: what it said before the input being handled
	void dispatch(Event &e);
	void second();
	void start_request(int i);
	void request_ends(int i);	// done, or its requester gone: the next request, in its turn
};

}	// namespace simulator
