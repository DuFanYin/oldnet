// What is true of a run, read from the simulated cluster: which nodes are connected, which shard each is on, how far
// its KV cache is, what its storage holds, and how far each request is. It only reads, and it shares no code with the
// protocol's own judgments.
#pragma once
#include <cstdint>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

struct GroundTruth {
	explicit GroundTruth(const SimulatedCluster &cluster)
		: cluster(cluster)
	{
	}
	const SimulatedCluster &cluster;

	// ---- the nodes together
	// The largest set of running nodes that all reach each other both ways and have no path, in either direction,
	// to any other running node. What the protocol must do if all other nodes were gone, it must do with these now.
	// Empty if there is no such set, for example when two running nodes cannot reach each other but both reach a
	// third.
	std::vector<int> connected_nodes() const;
	// The endpoint is running, and it and each of these nodes reach each other.
	bool is_connected_to(int endpoint, const std::vector<int> &nodes) const;

	// ---- a node
	int current_shard(int node) const;  // the shard it is on, its weights loaded or not (no_shard: none)
	int loaded_shard(int node) const;   // the same, once its weights are loaded (no_shard: otherwise)
	// The last step in its KV cache of the request (before_first_step: it has none, or an empty one; no_step: it
	// computes on no shard).
	int32_t kv_cache_step(int node, uint32_t request) const;
	// What the marks in its storage say: that the request ended; that it is its requester's latest and has not
	// ended.
	bool is_ended_on(int node, uint32_t request) const;
	bool is_open_on(int node, uint32_t request) const;
	// Its storage has a log of the request, written or being written: the header's or a stage's.
	bool has_log(int node, uint32_t request) const;

	// ---- the requests, by what these nodes have
	// The request these nodes should compute now (0: none). It is the first in request order that is its
	// requester's latest known here, that a storage here has itself, and of which no storage here has every token.
	uint32_t request_to_compute(const std::vector<int> &nodes) const;
	// A storage of theirs has a written log of the request, so they can compute it without its requester.
	bool is_known_to(uint32_t request, const std::vector<int> &nodes) const;
	// The last step made of the request, by the KV caches on the last stage and the tokens in the storages, written
	// or being written (before_first_step: the request is known, but no step is made; no_step: it is not known).
	int32_t last_produced_step(uint32_t request, const std::vector<int> &nodes) const;
	// The same, but the last stage's logs count too: what is left of the steps made once those KV caches are gone.
	int32_t last_step_replayable(uint32_t request, const std::vector<int> &nodes) const;
};

}  // namespace simulator
