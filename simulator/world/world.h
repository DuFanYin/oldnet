// The simulation of a run (docs/simulation.md): the hosts (every node's process, its protocol and the clients its device
// holds, its compute side, its storage, its power; the requests' requesters) on a fake network (fake_network.h), in
// virtual time (scheduler.h); the faults. One thread, the events in the scheduler's order, every random draw from the seed (a stream of
// its own for each use, rng.h): the same seed gives the same run, event for event. What watches it as it runs (the
// judge, simulator/judge/) is told through a Watcher, and changes nothing of it.
//
// A node's storage writes its checkpoints and reads them back one at a time, each its latency and its bytes at its
// rate (WorldConfig::storage, device/device.h's StorageSpec, as the runtime charges a device's), off the node's loop.
// Faults: a node's power off (its packets vanish), its restart (memory empty, storage as it was), a
// node stopped (its kernel still takes its messages; it and its compute go on when it runs again), and the
// network's (fake_network.h): a switch down, cuts.
//
// What the world's parts stand on: world_environment.h; a node's devices: fake_storage.h, fake_compute.h; the fake model:
// fake_model.h.
#pragma once
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "protocol/device/client_roles.h"
#include "protocol/node/node.h"
#include "protocol/node/node_checks.h"
#include "protocol/requester/requester.h"
#include "simulator/world/fake_compute.h"
#include "simulator/world/fake_network.h"
#include "simulator/world/fake_storage.h"
#include "simulator/world/world_environment.h"

namespace simulator {

// What watches the world as it runs (the judge, simulator/judge/judge.h): told of a recomputation, of an assignment a
// node takes in, and every second. The world reads nothing of it: with one or without, the run is the same.
struct Watcher {
	// a client is about to recompute a request because of those shards, beginning `attempt`: the run's k-th
	// recomputation by a client
	virtual void recomputing(const protocol::Client &c, const std::vector<int> &shards, int k, uint64_t attempt) = 0;
	// a node is about to take in an assignment (nullptr: a message passed on that is none), then (assigned) it took
	// one, from node `by`, that moved it off shard was_on
	virtual void assigning(int node, const protocol::Msg *assign) = 0;
	virtual void assigned(int node, int was_on, int by) = 0;
	virtual void second() = 0;

protected:
	~Watcher() = default;
};

// n T's made in place at once, the i-th from the arguments and i, and never added to, taken away or moved: what holds
// a T's address keeps it. A std::vector reserved for all of them before the first, so indexed as one is.
template <class T>
class FixedArray {
public:
	template <class... A>
	FixedArray(int n, A &...a)
	{
		v.reserve(n);
		for (int i = 0; i < n; i++)
			v.emplace_back(a..., i);
	}
	FixedArray(const FixedArray &) = delete;
	FixedArray &operator=(const FixedArray &) = delete;
	T &operator[](size_t i) { return v[i]; }
	const T &operator[](size_t i) const { return v[i]; }
	size_t size() const { return v.size(); }
	typename std::vector<T>::iterator begin() { return v.begin(); }
	typename std::vector<T>::iterator end() { return v.end(); }
	typename std::vector<T>::const_iterator begin() const { return v.begin(); }
	typename std::vector<T>::const_iterator end() const { return v.end(); }

private:
	std::vector<T> v;
};

struct World final : WorldEnvironment, EndpointProcesses {
	// A node's process's way out (the protocol's NodeIo): the network's half here, the compute side's and the storage's
	// handed to the node's devices. What it sends goes to the network once its core has sent the first datagram of it
	// (Machine::sends; a message over a connection as one datagram, a multicast as one): the link then paces the rest
	struct FakeNodeIo : protocol::NodeIo {
		World &sim;
		int id;
		FakeNodeIo(World &s, int i) : sim(s), id(i) {}
		void send(int to, protocol::Msg &&m) override;
		void datagram(int to, protocol::Msg &&m) override;
		void multicast(protocol::Msg &&m, int g) override;
		void datagrams_to(int to, std::vector<protocol::Msg> &&ms) override;
		void multicasts(std::vector<protocol::Msg> &&ms, int g) override;
		void wake_at(uint64_t t) override;
		void log(const std::string &line) override { sim.log(line); }
		bool tracing() const override { return sim.trace_file != nullptr; }
		void trace(const std::string &line) override { sim.trace(id, line); }
		void compute(protocol::StepJob &&j) override { sim.nodes[id].compute.compute(std::move(j)); }
		void head(uint32_t req_id, int32_t step, std::vector<char> &&input) override
		{
			sim.nodes[id].compute.head(req_id, step, std::move(input));
		}
		void allreduce_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, protocol::AllreduceInput &&in) override
		{
			sim.nodes[id].compute.allreduce_in(req_id, state_version, step, allreduce, std::move(in));
		}
		void forget(uint32_t req_id) override { sim.nodes[id].compute.forget(req_id); }
		void snapshot(uint32_t req_id, uint32_t state_version) override { sim.nodes[id].compute.snapshot(req_id, state_version); }
		void restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob) override
		{
			sim.nodes[id].compute.restore(req_id, state_version, n_past, std::move(blob));
		}
		void load(int shard, int from, uint32_t load_epoch) override;	// with the source's machine and storage
		bool checkpoint_put(uint32_t req_id, int shard, int32_t step, std::vector<char> &&d) override
		{
			return sim.nodes[id].store.checkpoint_put(req_id, shard, step, std::move(d));
		}
		bool checkpoint_room(size_t coming, size_t bytes) const override { return sim.nodes[id].store.checkpoint_room(coming, bytes); }
		void checkpoint_read(uint32_t req_id, int shard, int32_t step) override { sim.nodes[id].store.checkpoint_read(req_id, shard, step); }
		void checkpoint_drop(uint32_t req_id, int shard, int32_t step) override { sim.nodes[id].store.checkpoint_drop(req_id, shard, step); }
		void incarnation_kept(uint32_t v) override { sim.nodes[id].store.incarnation_kept(v); }
	};
	// The way out of the clients a node's device holds (Machine::roles): through its machine as its node's (its core, its
	// link), from its client endpoint (Layout::client_of)
	struct FakeClientIo : protocol::NodeNetwork {
		World &sim;
		int id;
		FakeClientIo(World &s, int i) : sim(s), id(i) {}
		void send(int to, protocol::Msg &&m) override;
		void datagram(int to, protocol::Msg &&m) override;
		void multicast(protocol::Msg &&, int) override {}
		void log(const std::string &line) override { sim.log(line); }
		bool tracing() const override { return sim.trace_file != nullptr; }
		void trace(const std::string &line) override { sim.trace(sim.lay.client_of(id), line); }
	};
	// A requester's way out: off the core switch
	struct FakeRequesterIo : protocol::NodeNetwork {
		World &sim;
		int endpoint;
		FakeRequesterIo(World &s, int e) : sim(s), endpoint(e) {}
		void send(int to, protocol::Msg &&m) override { sim.net.send(endpoint, to, std::move(m), true); }
		void datagram(int to, protocol::Msg &&m) override { sim.net.send(endpoint, to, std::move(m), false); }
		void multicast(protocol::Msg &&, int) override {}
		void log(const std::string &line) override { sim.log(line); }
	};
	// a node: its machine (world_environment.h), its storage and its compute side
	struct WorldNode : Machine {
		FakeStorage store;
		FakeCompute compute;
		protocol::NodeChecks invariants;	// its protocol's, in this life
		WorldNode(WorldEnvironment &w, FakeNetwork &net, const EndpointProcesses &hosts, int i) : Machine(w, i), store(w, *this), compute(w, *this, store, net, hosts) {}
	};
	struct WorldRequester {
		std::unique_ptr<FakeRequesterIo> io;
		std::unique_ptr<protocol::Requester> r;
		uint64_t t_start = 0;
	};
	// What the clients of a request did, all it had, by request (client_tally): those that ended, added as each ended
	// (ended_clients), and those the devices hold now
	struct ClientTally {
		uint64_t clients = 0;			// how many it had
		std::set<uint64_t> begun;		// the attempts they began, a recomputation each (two clients that
						// begin the same attempt make one)
		uint64_t assigns = 0;
		uint64_t attempt = 0;			// the greatest of theirs
	};

	FakeNetwork net;
	// a stream of draws for each use, each from the seed: one more draw of one kind does not move the others. The
	// run's start, its faults (each node's compute side: its machine's; the network has its own)
	Rng rng_start, rng_fault;
	using WorldNodes = FixedArray<WorldNode>;
	WorldNodes nodes;				// made at once: the devices and the work scheduled hold their addresses
	std::vector<WorldRequester> requesters;		// requester i is endpoint 2N + i
	std::map<uint32_t, ClientTally> ended_clients;
	uint64_t delivered = 0, bytes = 0;	// messages the processes took in, and their bytes
	uint64_t checkpoints_lost = 0;		// checkpoints lost with their process before they were written
	uint64_t storages_wiped = 0;		// restarts with the storage wiped
	std::map<int, uint64_t> by_kind;	// messages taken in, by kind
	// records (K_RECORD) taken in, by why they were told (flags): how many, bytes with the header
	std::map<uint16_t, std::pair<uint64_t, uint64_t>> records;
	// how stale the directories are, looked at every second: of the entries the nodes that are on have of
	// the other nodes that are on, the share older than that node's record
	double stale_sum = 0, stale_most = 0;
	uint64_t stale_looks = 0, stale_next = 0;
	void look_at_directories();
	void tally(const protocol::Msg &m);	// a message taken in, counted
	uint64_t last_fault = 0;	// when the last fault began or ended

	World(const protocol::Layout &l, const protocol::Link &k, const protocol::Settings &s, const NetConfig &n, const WorldConfig &h, uint64_t seed);
	// a request's requester, started at t_start
	int add_requester(uint32_t req_id, std::vector<int32_t> prompt, int n_gen, double t_start_s);
	// The clients the devices hold now, of request req_id (any: all of them), in the order of their nodes; one of a
	// request at client endpoint e (nullptr: none); what a request's clients did, all it had
	std::vector<const protocol::Client *> clients_of(uint32_t req_id) const;
	std::vector<const protocol::Client *> all_clients() const;
	const protocol::Client *client_at(int e, uint32_t req_id) const;
	ClientTally client_tally(uint32_t req_id) const;
	const protocol::Requester *requester_of(uint32_t req_id) const;
	void run_until(uint64_t t, const std::function<bool()> &stop = nullptr);
	uint64_t moves() const;			// nodes assigned to another shard, in all
	uint64_t refused() const;		// assignments not taken

	// the hosts, as the network asks of them (EndpointProcesses): a client endpoint's process is its device's
	bool alive(int x) const override
	{
		const int n = lay.device_of(x);
		return n < 0 || (nodes[n].incarnation && nodes[n].power != Power::off);
	}
	bool running(int x) const override
	{
		const int n = lay.device_of(x);
		return n < 0 || (nodes[n].incarnation && nodes[n].power == Power::up);
	}
	// at the end of a run, a node that takes part: on, and not cut off from everything (a domain down for good, a
	// cut of it alone for good: as gone as a node off)
	bool takes_part(int x) const { return alive(x) && !net.cut_off(x); }
	uint64_t life_of(int x) const override { return lay.device_of(x) >= 0 ? nodes[lay.device_of(x)].life : 1; }
	bool there(int x) const override
	{
		return lay.device_of(x) >= 0 ? nodes[lay.device_of(x)].incarnation > 0 : requesters[x - 2 * lay.N].r != nullptr;
	}
	// a node's process has a client's address from the plan, a requester's once learnt
	bool knows(int node, int x) const override { return lay.is_client(x) || nodes[node].requesters_known.count(x) > 0; }
	void learn(int node, int requester) override { nodes[node].requesters_known.insert(requester); }
	// a message the receiver's process takes in (the one way in, whatever held it): a stopped node's kernel holds
	// it until the node runs again; a node's protocol, or a client its device holds, takes it in its turn of the
	// core (Machine::to_protocol), and takes_now does: the core charged its in, an assignment told to the watcher
	// (Watcher::assigning, assigned)
	void take(int to, protocol::Msg &&m) override;
	void takes_now(int to, protocol::Msg &&m);
	void log(const std::string &line) override { WorldEnvironment::log(line); }
	// The nodes' invariants (protocol/node/node_checks.h), checked after each event of a node's process: its node's, and
	// that its device holds the clients its node holds the role of; what broke them (the first few, and how many). The
	// trace (--trace): each protocol's and client's transitions, with the time and the endpoint
	bool checks = true;
	std::vector<std::string> broken;
	uint64_t n_broken = 0;
	FILE *trace_file = nullptr;
	void after_event(Machine &m) override;
	void trace(int endpoint, const std::string &line);
	// the nodes a multicast of node n to stage g reaches: those on a shard of g now (they joined the stage's group)
	// in its domain, the access switches not routing multicast (docs/emulator.md), and that are on
	std::vector<int> group(int n, int g) const;
	// after any fault or heal: the network follows (FakeNetwork::paths_changed); a heal is when a fault ends
	void net_changed(bool heal = true);

	// WorldConfig::mem_mb, every 100 ms: a node over goes off
	void mem_tick();
	std::vector<std::string> mem_over;
	double mem_most = 0;

	// faults
	void start_node(int n);			// its protocol starts with an empty memory, its device holding no client
	void clients_gone(int n);		// the clients its device held go with its process (their counts kept)
	void power_off(int n);
	void restart(int n, bool wiped = false);	// wiped: its storage lost its incarnation and checkpoints
	void stop(int n);
	void resume(int n);
	void set_domain_down(int d, bool down);	// domain d's access switch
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
	// A client is about to recompute a request because of those shards (Client::simulation.on_recompute). A
	// counterfactual is this run again from its start (the same seed), stopped at its recomputation stop_at: there it
	// is frozen (freeze: no more faults, no more recomputations, no shard load ends; no client says it has every
	// token), and replayed says whether it had the hash the run had there (expect_hash: the counterfactual is this run
	// again). Else the watcher is told, and the client recomputes.
	bool recompute(const protocol::Client &c, const std::vector<int> &shards, uint64_t attempt);
	void freeze();
	int recompute_no = 0, stop_at = -1;
	uint64_t expect_hash = 0;
	bool replayed = false;
	bool never_recompute = false;		// broken clients, to check the judge: they never recompute
	bool hold_done = true;			// the clients do not say they have every token (until the checks at the
						// end have looked at the nodes' states; --done-at-once: false from the start)
};

}	// namespace simulator
