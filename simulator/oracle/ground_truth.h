// The oracle's facts of a cluster (simulated_cluster.h): read off it, never written, sharing no code with the protocol and
// taking none of its judgments (ground_truth.cpp says which facts). Of any cluster: the run's own, a counterfactual of it
// (oracle.cpp), one its unit tests build.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

struct GroundTruth {
	const SimulatedCluster &sim;
	// what of the cluster they read
	const protocol::Layout &layout;
	const protocol::Link &link;
	const protocol::Settings &set;
	const SimulationConfig &host;
	const Network &net;
	const std::vector<SimulatedCluster::SimulatedNode> &nodes;
	const std::map<uint32_t, Reference> &refs;
	const std::vector<double> &slow;

	explicit GroundTruth(const SimulatedCluster &s)
		: sim(s), layout(s.world.layout), link(s.world.link), set(s.world.set), host(s.world.host), net(s.net), nodes(s.nodes), refs(s.world.refs), slow(s.world.slow)
	{
	}

	// the shard a node is on, as the oracle counts it: it runs, its compute side has read the shard (-1: none)
	int on_shard(int x) const;
	// node x's KV cache of the request in that attempt, if it holds one it can progress from
	const protocol::NodeRequest *kv_cache_that_can_progress(int x, uint32_t request_id, uint64_t attempt) const;
	uint64_t greatest_attempt(uint32_t request_id) const;	// the greatest attempt of its coordinators, those ended too

	// Who holds a KV cache that can progress of a request in an attempt (the oracle's fixed point and a recomputation's verdict
	// alike): by the protocol's rules as they stand, from facts only, a node on a shard (on_shard) holds a KV cache in its
	// compute side's memory; with none of the attempt, the empty KV cache when the attempt starts from the beginning (it
	// holds it, or takes it: Follow the attempt, The start), else its shard's checkpoint of the attempt's start, written
	// or not (The attempt's start): its own, or any other node's that runs. Who reaches whom is asked apart.
	struct KvCacheSource {
		enum class Kind { memory, empty, own, given } kind;
		int node;			// the node on the shard that holds it, or would take it
		int from;			// whose storage the checkpoint is in (OWN: the node's own), -1: none
		int shard;
		int32_t step;			// the KV cache after this step (-1: the empty KV cache)
	};
	std::vector<KvCacheSource> held(uint32_t request_id, uint64_t attempt) const;
	int32_t step_of(uint32_t request_id, int32_t n_past) const;
	// The simulation's own oracle of whether a shard's chain is broken, sharing no code with the protocol.
	// By shard, the farthest step a node on it gets to (-2: none) in the frozen run, with the steps of
	// nodes on it to begin with (their KV caches, the empty KV cache), and the farthest KV cache held (held)
	struct ChainReach {
		std::vector<int32_t> from, to, farthest;
	};
	ChainReach fixed_point(uint32_t request_id, uint64_t attempt) const;
	// who holds what of a request's step i that stage g's nodes use (its own all-reduces' values and what the stage
	// before hands on): "; part q all-reduce a slice s: nodes" an item, to say what the oracle saw
	std::string holders(uint32_t request_id, int g, int32_t i) const;
	// The oracle's times, from the run's facts (ground_truth.cpp): within `can_progress` a chain that can progress goes a step
	// further (a counterfactual runs this long; a node ready this long is where its shard's best is; a run
	// with nothing done this long has settled), within `broken` a broken one is recomputed. Their parts:
	// `find`, the protocol's periods to find a failed node, ask around it and ask again; `get`, a KV cache had by
	// a node without one, from a checkpoint (`read`: its storage's work before it is read, and its read) or
	// from a node of its shard, and its bytes over the links; `pulls`, a step's values pulled; `step`, a step
	// of a whole chunk of the prompt at its slowest, `decode` of a token. And the times of the other
	// checks: `trip`, a datagram from an endpoint to another; `heal`, a coordinator's picture of the nodes
	// following a fault's end; `picture`, how out of date a coordinator's picture of a node may be when its
	// assignment comes; `pass`, the longest request computed once from its start; `tick`, the protocol's
	struct OracleTimes {
		uint64_t find = 0, read = 0, get = 0, pulls = 0, step = 0, decode = 0, can_progress = 0, broken = 0;
		uint64_t tick = 0, trip = 0, heal = 0, picture = 0, pass = 0;
		int tries = 1;		// how often a question is asked before it is answered, but for a chance in a million
		int ops = 0;		// the storage operations a read waits for, its own included
		size_t checkpoint = 0;	// the largest checkpoint of the run's requests, bytes
		uint64_t snapshot = 0;	// a snapshot of the largest KV cache taken
		uint64_t get_read = 0, get_node = 0;	// get's two ways (ground_truth.cpp): a checkpoint read, a node's KV cache
	};
	OracleTimes times() const;
};

}	// namespace simulator
