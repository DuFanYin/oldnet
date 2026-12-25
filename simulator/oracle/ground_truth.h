// What is true of a request in a run, read off the cluster (simulated_cluster.h) and never written: which nodes run and
// on which shard, how far their KV caches are, which values and checkpoints are held, who reaches whom; and what follows
// from it: how far its nodes can get (reach). It takes none of the protocol's judgments and shares no code with them.
// Of any cluster: the run's own, or one built again (oracle.cpp, the counterfactual).
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

struct GroundTruth {
	explicit GroundTruth(const SimulatedCluster &sim) : sim(sim) {}
	const SimulatedCluster &sim;

	// the nodes there are: on, though it be stopped for a while, and not cut off from every other endpoint
	std::set<int> there() const;
	// the shards whose weights no storage of these nodes holds: as the storages are now, not as the layout filled them at
	// the start (one wiped holds what its node has pulled since; a node keeps what it pulled for a shard it has left)
	int unstored(const std::set<int> &nodes) const;
	// Can a request be computed by these nodes alone, with no fault more? There is one for each shard and one for the
	// coordinator's role, and the weights of every shard and the tables of every stage that reads some are in a storage
	// of theirs, as unstored has it. The one definition of it here; the coordinator's own (Coordinator::feasible) is of
	// what it has heard, and stays apart
	bool feasible(const std::set<int> &nodes) const;

	// the shard a node computes on: it runs, its compute side has the shard and it is not on its way to another (its
	// weights still pulled), and it does not hold the coordinator's role (-1: none)
	int on_shard(int x) const;

	// where a request is: of its admissions the nodes that run are told of, the greatest, and its greatest attempt
	struct Where {
		int lane = -1;		// (-1: in none)
		protocol::Admission admission;
		protocol::Attempt attempt;
		bool done = false;	// a node is told so
		bool operator==(const Where &) const = default;
	};
	Where where(uint32_t request) const;
	// what a lane holds: of the admissions the nodes that run are told of it, the greatest, with its greatest attempt, done
	// if one of them is told so (lane -1: none). A node told of an earlier one, or not that it is done, has yet to hear
	Where held(int lane) const;
	// the tokens in node x's KV cache of the request in its attempt (-1: it has none)
	int32_t cached(int x, const Where &w) const;
	// What changes while a request goes on, read at little cost: where it is, and by node the shard it computes on and what
	// it has cached of it. While two looks are alike no step was done and no node came to a shard, so that what the
	// request can get to (reach) has only dwindled
	struct Look {
		Where where;
		std::vector<std::pair<int, int32_t>> nodes;
		bool operator==(const Look &) const = default;
	};
	Look look(uint32_t request) const;

	// How far the nodes get with what there is, nothing failing and no node changing its shard (filled: but that a shard no
	// node is on is given one, on the coordinator's side of the network, with no KV cache): from the KV caches they
	// have (or the attempt's start) and the values and checkpoints held, a step is made by a node that has the KV cache
	// before it and can have its input and, for each all-reduce, the sum or every shard's part, held by a node it reaches
	// or made with it; what a step gives is there for the others from then on. Repeated until nothing is new
	struct Reach {
		std::vector<int32_t> from, to;	// by shard: the farthest its nodes are (NONE: no node on it), and get
		int32_t last = 0;		// the request's last step
		int next = -1;			// the first node that makes a step, and the step
		int32_t next_step = 0;
		std::string lacks;		// of the shard that stops first: at which step, and the value none of its nodes can have
		bool whole = false;		// the last stage gets to the last step
	};
	Reach reach(uint32_t request, const Where &w, bool filled = false) const;

	// by when what can go on has gone on a step (going), and a shard no node can go on from has been given one or computed
	// again (repaired), from when the last fault began or ended, each at the longest: from the run's facts
	uint64_t going_by() const;
	uint64_t repaired_by() const;
};

}	// namespace simulator
