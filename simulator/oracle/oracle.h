// The simulation's oracle of a run (simulated_cluster.h): it watches the cluster as it runs (Watcher: after each input of
// a node's process) and checks what the run left at its end, reading the cluster and never writing it. What it judges is
// - the run's outcome: every request done, with the tokens of the request computed in one place (the reference);
// - three of the integrated model's properties: NoMove (moved), AtMostOneRecomputeAfterLastFault (again), NothingLeft
//   (let_go); and what the lanes add: a node told of a lane never goes back to an earlier admission, and its compute
//   side holds one KV cache a lane at most (wrong);
// - against what is true of the cluster (ground_truth.h): each recomputation, whether it was needed (needless); every
//   second, whether a request that cannot go on is repaired, and one that can goes on (stuck), and whether a node with
//   all it takes for its next step computes it (idle); and after each input, whether a node has what its record says it
//   has (untrue): every decision is made of the records.
// It judges itself too: a recomputation is judged again by the run made anew without it (disagree).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "protocol/base/graph.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/oracle/ground_truth.h"

namespace simulator {

struct Oracle final : Watcher {
	// again: this run's cluster built anew, to be run again from its start with its requests computed again `attempts` times
	// at most (none: no recomputation is judged a second time)
	using RunAgain = std::function<std::unique_ptr<SimulatedCluster>(int attempts)>;
	explicit Oracle(const SimulatedCluster &sim, RunAgain run_again = nullptr) : sim(sim), truth(sim), graph(sim.world.layout, protocol::terms_of(sim.world.set, sim.world.shape)), run_again(std::move(run_again)) {}
	const SimulatedCluster &sim;
	const GroundTruth truth;
	const protocol::Graph graph;	// the layout's: every node on its home
	const RunAgain run_again;

	void after(int n, const NodeSays &before) override;
	void second() override;

	// A recomputation of a request that could have gone on: the attempt it ended gets to the last step with what there
	// was (GroundTruth::reach). just: a fault is in effect still (a cut not healed, a node stopped: what there is
	// counts nodes the coordinator cannot reach), or one began or ended so lately (a timeout and three poll periods)
	// that what the coordinator had heard may be of before it; else a problem
	struct Needless {
		uint64_t t;
		uint32_t request, attempt;	// the one begun
		bool just;
	};
	std::vector<Needless> needless;
	std::vector<std::string> disagree;	// where the run made again without a recomputation says otherwise
	std::vector<std::string> stuck;		// a request that cannot go on and is not repaired, or can and does not, for too long
	std::vector<std::string> untrue;	// what a node said it had, and had not
	uint64_t idle = 0;			// the seconds a node was found with its next step's inputs, and no step begun
	std::string idle_first;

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
	// whichever coordinator begins it first. A storage emptied after it was asked what it holds, and before the attempt
	// that starts by its answer begins, counts as emptied after that attempt (StartGone: start_gone)
	struct Again {
		uint64_t t, fault;	// when, and the last fault before it
		uint32_t request;
		uint32_t attempt;
	};
	std::vector<Again> again;
	std::map<uint32_t, uint32_t> begun;	// by request: the greatest attempt begun (0: computed once; each more, a recomputation)

	std::map<uint32_t, uint64_t> made;	// by request: when its last token was, whether or not its requester was there to take it

	std::vector<std::string> wrong;		// what the lanes add, broken

	std::vector<std::string> verify() const;	// after the run, the problems found
	std::vector<std::string> let_go() const;	// NothingLeft: once a request is done, no node keeps anything of it
	std::vector<std::string> waiting(size_t most = 16) const;	// of a run that did not finish: where each request waits

private:
	struct Progress {		// of a request not done
		uint64_t since = 0;		// since when it is as it is: cannot go on, or can and has not
		bool whole = false, told = false;
		int64_t progress = -1;
		uint32_t attempt = 0;
	};
	std::map<uint32_t, Progress> watched;
	void judge(uint32_t request, const protocol::Attempt &ended);
	void idling(int n);
	void says_true(int n, int lane);
	std::map<uint32_t, std::pair<uint64_t, std::set<uint32_t>>> since_fault;	// by request: the last fault, the attempts since
	std::map<int, uint64_t> role_since;	// the nodes that hold a coordinator's role: since when
	uint64_t fault_of(int c) const;	// the last fault, as coordinator c begins an attempt
	void attempt_begun(int c, uint32_t request, uint32_t attempt, bool gone);
	bool start_gone(int c, const protocol::Told &told, uint64_t asking_since) const;
	void left(int n, const NodeSays &before, int lane);	// a node left its shard, or dropped a lane's KV cache of it: NoMove
};

}	// namespace simulator
