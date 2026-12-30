// A simulated run: the nodes, the requesters, the network between them, and the faults. It runs on one thread and in
// virtual time. Every random draw comes from the seed, so the same seed gives the same run. An observer such as the
// oracle follows it through a ClusterWatcher and changes nothing.
//
// The events it writes (RunRecord::write_event, common/line.h). As "run", what is done to the endpoints:
//   off         node | requester [, shard]   the power goes off (shard: the one the node was on)
//   on          node, wiped                  a node is restarted (wiped: with a wiped storage)
//   stop        node | requester, frozen     its process stops running (frozen: its kernel too)
//   cont        node | requester             its process runs again
//   cut         id, a, b, oneway, for_good   a and b cannot reach each other (b empty: a and all others; oneway: only a
//                                            cannot reach b; for_good: the cut is not healed)
//   heal        id                           that cut is over
//   corrupt     node                         its KV caches are changed
//   hang        node                         its compute side computes nothing from then on
//   forget      node                         its storage loses its logs and the node is not told
//   unreadable  node, requester, request, stage, step   its storage can no longer read this step of this log (written
//                                            by the storage, when the read fails)
// As "node N", besides the changes of its state after each input (protocol/node/state.h):
//   start       incarnation, logs, values    the process starts, with so many logs and values in its storage. Its
//                                            state is NodeState{} then
//   core        step                         the step its core now computes for: its own, or another node's whose head
//                                            rows it computes (-1: none)
//   restarts    emptied                      it asked for its storage to be wiped and its process to be restarted
// As "requester N":
//   request     requester, tokens, prompt    it starts to ask for so many tokens, after a prompt of so many
//   token       requester, request, n, value it has its n-th token, which is `value`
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

#include "common/enum_array.h"
#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"
#include "protocol/requester/requester.h"
#include "simulator/cluster/moments.h"
#include "simulator/network/network.h"
#include "simulator/node/node.h"

namespace simulator {

struct ClusterWatcher {
	virtual void on_input_handled(int node, const protocol::NodeState &before) = 0;  // before: before the input
	virtual void on_second() = 0;                                                    // of the run

protected:
	~ClusterWatcher() = default;
};

// A fault as it falls (faults.h): whom its first side names then, and whom of these it strikes.
struct FallenFault {
	std::string spec;
	std::set<int> named;
	std::set<int> struck;
	std::string str() const;
};

struct SimulatedCluster final : EndpointHost {
	struct SimulatedRequesterNetwork : protocol::NodeNetwork {
		SimulatedCluster &cluster;
		int endpoint;
		SimulatedRequesterNetwork(SimulatedCluster &run, int requester)
			: cluster(run),
			  endpoint(requester)
		{
		}
		void send(int to, std::vector<char> &&bytes) override
		{
			cluster.network.send(endpoint, to, std::move(bytes));
		}
	};
	// A requester asks each request from a new process. The process before it is gone, whether or not it had every
	// token.
	struct SimulatedRequest {
		std::unique_ptr<protocol::Requester> process;
		int requester_index = 0;
		Time starts_at;  // when it starts; with a gap, the earliest time it may
		std::optional<Duration> gap_after_previous;
		bool has_started = false;
	};
	struct SimulatedRequester {
		std::unique_ptr<SimulatedRequesterNetwork> io;
		int current_request_index = -1;                 // -1: none yet
		Power power = Power::running;                   // off: it is gone for good
		std::deque<WaitingDatagram> waiting_datagrams;  // arrived while it was stopped
		std::set<int> requests_on_resume;               // the indexes of those that were to start meanwhile
		int endpoint = protocol::no_node;
		void power_off()
		{
			power = Power::off;
			waiting_datagrams.clear();
		}
		void stop() { power = Power::stopped; }
	};
	struct RequestPlan {
		std::vector<int32_t> prompt;
		int n_gen = 0;
		double start_s = 0;                 // when it starts; with a gap, the earliest time it may
		std::optional<double> gap_s = {};   // counted from the end of the request before it
		std::optional<int> requester = {};  // index of an existing requester (nullopt: a new one)
	};
	// What a fault takes from a node: the node for good; or, if the node comes back, its whole storage or only what
	// was not written yet.
	enum class LossKind { node, storage, memory };
	// Of all nodes and all requesters so far.
	struct WorkSample {
		int tokens = 0;
		common::EnumArray<WorkMeter::Input, WorkMeter::WorkTotals, WorkMeter::input_kind_count> by_input;
	};

	SimulatedCluster(const protocol::Layout &layout, const protocol::Settings &settings,
		const device::Devices &devices, const NetworkConfig &network_config, const SimulationConfig &config,
		uint64_t seed);

	// ---- a run
	void add_request(RequestPlan plan);
	void run_until(Time until, const std::function<bool()> &stop = nullptr);
	// A request's number and its index into `requests`, which counts from 0.
	static uint32_t number_of_request_at(int request_index) { return common::narrow<uint32_t>(request_index) + 1; }
	static int index_of_request(uint32_t number) { return common::narrow<int>(number) - 1; }
	const protocol::Requester *process_of_request(uint32_t request) const;
	// The requester went on to another request before this one was done, so nobody waits for it any more.
	bool is_given_up(uint32_t request) const;
	protocol::Node::Counts counts() const;  // of all nodes, over all their processes
	// Writes a node's counts lines, as a real node's process does every ten seconds and when it ends
	// (runtime/node/node.cpp), each of the process it runs now: the protocol's, what it holds of requests, the most
	// that it held in memory, its core's, its storage's and its steps'.
	void write_counts(int node);
	// Writes only what the node holds of requests, and its storage's counts: what is asked of it once the requests
	// are over.
	void write_what_is_held(int node);

	// ---- who is there
	SimulatedRequester &requester(int endpoint) { return requesters[endpoint - env.layout.N]; }
	const SimulatedRequester &requester(int endpoint) const { return requesters[endpoint - env.layout.N]; }
	std::string endpoint_label(int endpoint) const;  // "node 3" or "requester 20", as in the events
	// It has power, stopped or not, and is not cut off from everyone.
	bool is_part_of_group(int endpoint) const { return has_process(endpoint) && !network.is_cut_off(endpoint); }
	std::set<int> present_nodes() const;  // those that are part of the group

	// ---- what the network asks (EndpointHost)
	bool has_process(int endpoint) const override;
	bool is_running(int endpoint) const override;
	bool can_take_datagrams(int endpoint) const override;
	bool knows_address(int node, int endpoint) const override
	{
		return nodes[node].device.knows_requester(endpoint);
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
	// The same after wipe_storage, which it does not do itself: its event says `wiped`.
	void restart_wiped(int node);
	void stop(int endpoint);  // its process does not run
	void freeze(int node);    // nor does its kernel: what arrives is lost
	void resume(int endpoint);
	// These three break a node on purpose. The run's checks must report them.
	void corrupt_node(int node);  // changes its KV caches
	void hang_node(int node);     // its compute side computes nothing from then on
	void lose_logs(int node);     // the node is not told
	int add_cut(const std::set<int> &first_side, const std::set<int> &second_side, const CutOptions &options = {});
	void remove_cut(int id);

	// ---- whether a request can still be computed
	// How many shards have their weights in none of these nodes' storages, as they are now. stored_instead: what to
	// assume of some nodes' storages in place of what they hold.
	int count_unstored_shards(
		const std::set<int> &among, const std::map<int, StorageContents> &stored_instead = {}) const;
	// Whether these nodes alone can compute a request if nothing more fails: they are at least as many as the
	// shards, and their storages hold every shard's weights and the tables of every stage that reads tables.
	bool is_feasible(const std::set<int> &among, const std::map<int, StorageContents> &stored_instead = {}) const;
	bool will_be_there(int node) const;  // it is there once every fault with an end has ended
	// Whether a request could still be computed with `lost` gone too, once every fault with an end has ended.
	bool can_lose(const std::set<int> &lost, LossKind loss) const;

	// ---- its parts
	SimulationEnvironment env;
	Network network;
	Rng rng_start, rng_fault;
	common::IndexedVector<SimulatedNode> nodes;            // never moved
	common::IndexedVector<SimulatedRequester> requesters;  // requester i is endpoint N + i
	common::IndexedVector<SimulatedRequest> requests;      // request k is requests[k - 1]
	Moments moments;
	std::function<void(const FallenFault &)> on_fault;  // if set
	ClusterWatcher *watcher = nullptr;

	// ---- counters
	uint64_t delivered_count = 0, delivered_bytes = 0;  // of the datagrams that reached an endpoint
	uint64_t wiped_storage_count = 0;
	uint64_t self_emptied_storage_count = 0;        // of these, wiped because the node's own process asked
	std::vector<WorkSample> work_so_far_by_second;  // filled if SimulationEnvironment::counters is set
	Time last_fault_at;  // when the last fault begins or ends (not counting those that wait for a moment)
	// By node: when it last went off; when it was last stopped.
	common::IndexedVector<Time> died_at, stopped_at;
	std::vector<std::string> over_memory_events;  // one line per node that used more memory than its device has
	double max_memory_mib = 0;                    // of any node at any time, as the next two
	int max_unwritten_steps = 0;
	size_t max_asked_names = 0;

private:
	void dispatch(const Event &event);
	void on_second();
	void check_memory();  // powers off a node over its device's memory

	int add_requester();  // returns its index
	// request_index: an index into `requests`, from 0. It is not the request number, which counts from 1.
	void start_request(int request_index);
	void start_requests_on_resume(SimulatedRequester &requester);
	void schedule_request_after(int request_index);  // it is done, or its requester is gone
	void on_requester_tick(int request_index);
	void deliver_to_requester(int endpoint, int from, std::vector<char> &&datagram);

	void start_at_drawn_time(int node);
	void start_node(int node);
	enum class RestartStorage { kept, wiped };
	void restart_node(int node, RestartStorage storage);
	enum class StoppedPart { process, process_and_kernel };
	void stop_node(int node, StoppedPart what);
	void wipe_and_restart(int node);  // its process asked for it (NodeStorage::wipe_and_restart)
	void on_input_handled(SimulatedDevice &device);
	void write_node_events(int node_id, const protocol::NodeState &before, const protocol::NodeState &now);
	common::IndexedVector<protocol::NodeState> before_;  // by node: its state before the current input

	// What stored_instead says of the node, or else what its storage holds.
	const std::set<int> &shards_of(int node, const std::map<int, StorageContents> &stored_instead) const;
	const std::set<int> &tables_of(int node, const std::map<int, StorageContents> &stored_instead) const;
};

}  // namespace simulator
