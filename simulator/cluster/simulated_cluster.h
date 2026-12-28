// A simulated run: every node with its device, compute side and storage, the requesters, the network between them, and
// the faults. It runs on one thread and in virtual time, in the order of the event queue. Every random draw comes from
// the seed, so the same seed gives the same run. An observer such as the oracle follows it through a ClusterWatcher and
// changes nothing.
//
// The events it writes (RunRecord::write_event, common/line.h). As "run", what is done to the endpoints:
//   off         node | requester [, shard]   the power goes off (shard: the one the node was on)
//   on          node, wiped                  a node is restarted (wiped: with an wiped storage)
//   stop        node | requester, frozen     its process stops running (frozen: its kernel too)
//   cont        node | requester             its process runs again
//   cut         id, a, b, oneway, for_good   a and b cannot reach each other (b empty: a and all others; oneway: only a
//                                            cannot reach b; for_good: the cut is not healed)
//   heal        id                           that cut is over
//   corrupt     node                         its KV caches are changed
//   hang        node                         its compute side computes nothing from now on
//   forget      node                         its storage loses its logs and the node is not told
//   unreadable  node, requester, request, stage, step   its storage can no longer read this step of this log (written
//                                            by the storage, when the read fails)
// As "node N", besides the changes of its state after each input (protocol/node/state.h):
//   start       incarnation, logs, values    the process starts; its storage holds so many logs with so many values. A
//                                            reader takes the node's state as NodeState{} from here
//   core        step                         the step its core now computes for: its own, or another node's whose head
//                                            rows it computes (-1: none; it waits or has nothing to do)
//   restarts    emptied                      it asked for its storage to be wiped and its process to be restarted
// As "requester N":
//   request     requester, tokens, prompt    it starts to ask for so many tokens, after a prompt of so many
//   token       requester, request, n        it has its n-th token
//   done        requester, request, tokens   it has all of them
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
#include "simulator/cluster/moments.h"
#include "simulator/network/network.h"
#include "simulator/node/node.h"

namespace simulator {

struct ClusterWatcher {
	// Called after each input of node n's process, with the state before that input.
	virtual void on_input_handled(int node, const protocol::NodeState &before) = 0;
	virtual void on_second() = 0;  // called once per second of the run

protected:
	~ClusterWatcher() = default;
};

// A fault as it falls (faults.h): whom its first side names then, and whom of these it strikes. NODES/feasible spares
// some.
struct FallenFault {
	std::string spec;
	std::set<int> named;
	std::set<int> struck;
	std::string str() const;
};

struct SimulatedCluster final : EndpointHost {
	struct SimulatedRequesterNetwork : protocol::NodeNetwork {  // a requester's way out to the network
		SimulatedCluster &cluster;
		int endpoint;
		SimulatedRequesterNetwork(SimulatedCluster &cluster, int endpoint)
			: cluster(cluster),
			  endpoint(endpoint)
		{
		}
		void send(int to, std::vector<char> &&bytes) override
		{
			cluster.network.send(endpoint, to, std::move(bytes));
		}
	};
	// A request and the process that asks it. A requester asks each request from a new process. The process before
	// it is gone, whether or not it had every token.
	struct SimulatedRequest {
		std::unique_ptr<protocol::Requester> process;
		int requester_index = 0;  // index of its requester
		uint64_t starts_at = 0;   // when it starts; with a gap, the earliest time it may
		std::optional<uint64_t> gap_after_previous;
		bool has_started = false;
	};
	struct SimulatedRequester {
		std::unique_ptr<SimulatedRequesterNetwork> io;
		int current_request_index = -1;                 // the request it asks (-1: none yet)
		Power power = Power::running;                   // off: it is gone for good
		std::deque<WaitingDatagram> waiting_datagrams;  // arrived while it was stopped
		std::set<int> requests_on_resume;               // were to start while it was stopped (their indexes)
		int endpoint = protocol::no_node;
		void power_off()
		{
			power = Power::off;
			waiting_datagrams.clear();
		}
		void stop() { power = Power::stopped; }
		// Runs again, and takes through `hosts` what arrived while it was stopped.
		void resume(EndpointHost &hosts)
		{
			power = Power::running;
			for (WaitingDatagram &datagram : std::exchange(waiting_datagrams, {}))
				hosts.deliver(endpoint, datagram.from, std::move(datagram.bytes));
		}
	};
	// A request to add (add_request).
	struct RequestPlan {
		std::vector<int32_t> prompt;
		int n_gen = 0;                      // how many tokens it asks for
		double start_s = 0;                 // when it starts; with a gap, the earliest time it may
		std::optional<double> gap_s = {};   // counted from the end of the request before it
		std::optional<int> requester = {};  // index of an existing requester (nullopt: a new one)
	};
	// What a fault takes from a node: the node for good; or, if the node comes back, its whole storage or only what
	// was not written yet.
	enum class LossKind { node, storage, memory };
	// The work of all nodes' protocols so far, and the tokens the requesters had by then. Taken every second.
	struct WorkSample {
		size_t tokens = 0;
		WorkMeter::WorkTotals by_input[WorkMeter::input_kind_count];  // by WorkMeter::Input
	};

	SimulatedCluster(const protocol::Layout &layout, const protocol::Settings &settings,
		const device::Devices &devices, const NetworkConfig &network_config, const SimulationConfig &config,
		uint64_t seed);

	// ---- a run
	void add_request(RequestPlan plan);
	void run_until(uint64_t until, const std::function<bool()> &stop = nullptr);
	const protocol::Requester *process_of_request(uint32_t request) const;  // the process that asks it, or asked it
	// The requester went on to another request before this one was done, so nobody waits for it any more.
	bool is_given_up(uint32_t request) const;
	protocol::Node::Counts counts() const;  // of all nodes, over all their processes

	// ---- who is there
	SimulatedRequester &requester(int endpoint) { return requesters[(size_t)(endpoint - env.layout.N)]; }
	const SimulatedRequester &requester(int endpoint) const
	{
		return requesters[(size_t)(endpoint - env.layout.N)];
	}
	std::string endpoint_label(int endpoint) const;  // "node 3" or "requester 20", as in the events
	// Has power and is not cut off from everyone now.
	bool is_part_of_group(int endpoint) const { return has_process(endpoint) && !network.is_cut_off(endpoint); }
	// The nodes that have power, stopped ones included, and are not cut off from everyone.
	std::set<int> present_nodes() const;

	// ---- what the network asks (EndpointHost)
	bool has_process(int endpoint) const override;
	bool is_running(int endpoint) const override;
	bool can_take_datagrams(int endpoint) const override;
	bool knows_address(int node, int endpoint) const override
	{
		return nodes[(size_t)node].device.knows_requester(endpoint);
	}
	void record_address(int node, int requester) override;
	void deliver(int to, int from, std::vector<char> &&bytes) override;
	void record_failed_check(int endpoint, const std::string &what) override
	{
		env.record.record_failed_check(endpoint_label(endpoint), what);
	}

	// ---- faults. An `endpoint` is a node or a requester.
	void power_off(int endpoint);
	void power_off_to_restart(int node);  // off until restart(); also marks a node that is already off
	void wipe_storage(int node);          // only of a node that is off
	void restart(int node);
	void restart_wiped(int node);  // as restart(), but its event says `wiped`
	void stop(int endpoint);       // its process does not run
	void freeze(int node);         // nor does its kernel: what arrives is lost
	void resume(int endpoint);
	// These three break a node on purpose. The run's checks must report them.
	void corrupt_node(int node);  // changes its KV caches
	void hang_node(int node);     // its compute side computes nothing from now on
	void lose_logs(int node);     // its storage loses its logs, and the node is not told
	int add_cut(const std::set<int> &first_side, const std::set<int> &second_side, const CutOptions &options = {});
	void remove_cut(int id);

	// ---- whether a request can still be computed
	// How many shards have their weights in none of these nodes' storages. What counts is what the storages hold
	// now, not what the layout gave them: a wiped storage holds only what its node has pulled since, and a node
	// keeps the weights of a shard it has left. stored_instead: what to assume of some nodes' storages in place of
	// what they hold.
	int count_unstored_shards(
		const std::set<int> &among, const std::map<int, StoredObjects> &stored_instead = {}) const;
	// Whether these nodes alone can compute a request if nothing more fails. They must be at least as many as the
	// shards, and their storages must hold every shard's weights and the tables of every stage that reads tables.
	// This is the only definition of it here: the oracle and the faults both use it.
	bool is_feasible(const std::set<int> &among, const std::map<int, StoredObjects> &stored_instead = {}) const;
	bool will_be_there(int node) const;  // it is there once every fault with an end has ended
	// Whether a request could still be computed with `lost` gone too, once every fault with an end has ended. It is
	// is_feasible() on what the storages hold now.
	bool can_lose(const std::set<int> &lost, LossKind loss) const;

	// ---- its parts
	SimulationEnvironment env;
	Network network;
	Rng rng_start, rng_fault;
	std::vector<SimulatedNode> nodes;                   // all made in the constructor and never moved
	std::vector<SimulatedRequester> requesters;         // requester i is endpoint N + i
	std::vector<SimulatedRequest> requests;             // request k is requests[k - 1]
	Moments moments;                                    // the faults that wait for a moment are kept here
	std::function<void(const FallenFault &)> on_fault;  // called as each fault falls, if set
	ClusterWatcher *watcher = nullptr;

	// ---- counters
	uint64_t delivered_count = 0, delivered_bytes = 0;  // of the datagrams that reached an endpoint
	uint64_t wiped_storage_count = 0;
	uint64_t self_emptied_storage_count = 0;        // of these, wiped because the node's own process asked
	std::vector<WorkSample> work_so_far_by_second;  // filled if SimulationEnvironment::counters is set
	uint64_t last_fault_at = 0;                     // when the last fault is due (not counting those still waiting)
	std::vector<uint64_t> died_at, stopped_at;      // by node: when it last went off; when it was last stopped
	std::vector<std::string> over_memory_events;    // one line per node that used more memory than its device has
	double max_memory_mib = 0;                      // the most memory a node ever used, MiB
	int max_unwritten_steps = 0;                    // the most unwritten steps a node ever held
	size_t max_asked_names = 0;                     // the most names a node ever asked for at once

private:
	void dispatch(const Event &event);
	void on_second();     // calls the watcher and samples the work
	void check_memory();  // every 100 ms: powers off a node over its device's memory

	int add_requester();  // returns its index
	// request_index: an index into `requests`, from 0. It is not the request number, which counts from 1.
	void start_request(int request_index);
	void start_requests_on_resume(SimulatedRequester &requester);  // it is no longer stopped
	void schedule_request_after(int request_index);  // it is done, or its requester is gone: schedules the next one
	void on_requester_tick(int request_index);
	void deliver_to_requester(int endpoint, int from, std::vector<char> &&datagram);

	void start_at_drawn_time(int node);  // at its random start time
	void start_node(int node);
	void restart_node(int node, bool is_wiped);
	void stop_node(int node, bool is_frozen);
	void wipe_and_restart(int node);  // its process asked for it (NodeStorage::wipe_and_restart)
	void on_input_handled(SimulatedDevice &device);
	// The events between the two states.
	void write_node_events(int node_id, const protocol::NodeState &before, const protocol::NodeState &now);
	std::vector<protocol::NodeState> before_;  // by node: its state before the current input

	// What a node's storage holds, or what stored_instead says it does.
	const std::set<int> &shards_of(int node, const std::map<int, StoredObjects> &stored_instead) const;
	const std::set<int> &tables_of(int node, const std::map<int, StoredObjects> &stored_instead) const;
};

}  // namespace simulator
