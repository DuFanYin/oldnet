// What is true of a run, read off the cluster (simulated_cluster.h) and never written: the nodes there are and where each
// serves, how far their KV caches are, what their storages hold, who reaches whom, how far a request is made. It takes
// none of the protocol's judgments and shares no code with them.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

struct GroundTruth {
	explicit GroundTruth(const SimulatedCluster &sim) : sim(sim) {}
	const SimulatedCluster &sim;

	// The nodes to be counted on now: the most that run, each reaching every other both ways, with no path either way
	// to a node that runs beside them. To them the rest are as good as destroyed, so what the protocol is to do with
	// the rest destroyed it is to do now. Nodes some of which reach others that some do not are none such (none: empty)
	std::vector<int> world() const;
	// endpoint x runs, and it and each of these nodes reach each other
	bool joined(int x, const std::vector<int> &nodes) const;

	// the shard a node serves or is on its way to serve (-1: none; the coordinator's role is served off the shards)
	int serves(int x) const;
	// ... and computes on: its compute side has loaded that shard's weights (-1: none)
	int on_shard(int x) const;
	// the step the node's KV cache of the request is after, on a shard it computes on (EMPTY: it has none, or an empty
	// one; NONE: it computes on no shard)
	int32_t step(int x, uint32_t request) const;

	// what a lane holds: of the admissions these nodes are told of it, the greatest, done if one of them is told so (a
	// node told of an earlier one, or not that it is done, has yet to hear)
	struct Held {
		uint32_t request = 0;	// (0: none)
		bool done = false;
	};
	Held held(int lane, const std::vector<int> &nodes) const;
	// one of these nodes has the request itself, in memory, or was told of it and has a log of it in its storage since:
	// the nodes need no requester for it
	bool known(uint32_t request, const std::vector<int> &nodes) const;
	// The last step of the request made, of what these nodes have of it: the farthest a KV cache of the last stage is
	// after, or a token is of that a node has; with logs, the farthest step of a log of the last stage too, which is
	// what is left of the steps made once those KV caches are gone (EMPTY: none, the request known; NONE: not known)
	int32_t made(uint32_t request, const std::vector<int> &nodes, bool logs) const;
};

}	// namespace simulator
