// The simulation's oracle of a run (simulated_cluster.h): it watches the cluster as it runs (Watcher: after each input of
// a node's process) and checks what the run left at its end, reading the cluster and never writing it. What it judges is
// the run's outcome: every request done, with the tokens of the request computed in one place (the reference); and
// three of the integrated model's properties: NoMove (moved), AtMostOneRecomputeAfterLastFault (again), NothingLeft
// (let_go); and what the lanes add: a node told of a lane never goes back to an earlier admission, and its compute side
// holds one KV cache a lane at most (wrong).
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

struct Oracle final : Watcher {
	explicit Oracle(const SimulatedCluster &sim) : sim(sim) {}
	const SimulatedCluster &sim;

	void after(int n, const NodeSays &before) override;

	// NoMove: a node left its shard (for another, or for the coordinator's role) with the farthest KV cache of it, in
	// memory or in storage, though every node on it was up: what it left behind is behind what it took away
	struct Move {
		uint64_t t;
		int node, from;
		uint32_t request;
		int32_t cache, left;	// its KV cache, and the farthest left (NONE: none)
	};
	std::vector<Move> moved;
	// AtMostOneRecomputeAfterLastFault: after the last fault a request is recomputed once at most. The faults: the run's
	// (SimulatedCluster::last_fault: one began or ended) and the judgements the model counts as faults, as the
	// coordinator that begins an attempt makes them: a node it takes as absent (DeclareFailed; Misjudge, when the node is
	// up), and a node taking the role over while another holds it (EarlyTakeOver). An attempt begun is one recomputation,
	// whichever coordinator begins it first
	struct Again {
		uint64_t t, fault;	// when, and the last fault before it
		uint32_t request;
		uint32_t attempt;
	};
	std::vector<Again> again;
	std::map<uint32_t, uint32_t> begun;	// by request: the greatest attempt begun (0: computed once; each more, a recomputation)

	std::vector<std::string> wrong;		// what the lanes add, broken

	std::vector<std::string> verify() const;	// after the run, the problems found
	std::vector<std::string> let_go() const;	// NothingLeft: once a request is done, no node keeps anything of it
	std::vector<std::string> waiting(size_t most = 16) const;	// of a run that did not finish: where each request waits

private:
	std::map<uint32_t, std::pair<uint64_t, std::set<uint32_t>>> since_fault;	// by request: the last fault, the attempts since
	std::map<int, uint64_t> role_since;	// the nodes that hold a coordinator's role: since when
	uint64_t fault_of(int c) const;	// the last fault, as coordinator c begins an attempt
	void attempt_begun(int c, uint32_t request, uint32_t attempt);
	void left(int n, const NodeSays &before, int lane);	// a node left its shard, or dropped a lane's KV cache of it: NoMove
};

}	// namespace simulator
