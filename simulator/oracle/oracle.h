// The simulation's oracle of a run (simulated_cluster.h): it watches the cluster as it runs (Watcher: each recomputation, each
// assignment a node takes in, every second, oracle.cpp) and checks what the run left at its end (invariants.cpp), from
// the cluster's facts (ground_truth.h). Three of the integrated model's properties are judged so: NoMove (moved),
// AtMostOneRecomputeAfterLastFault (again), NothingLeft (let_go). It reads the cluster and never writes it; a
// counterfactual is the cluster built again (rebuild) and run to the recomputation it judges.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "simulator/oracle/ground_truth.h"
#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

struct Oracle final : Watcher {
	GroundTruth truth;
	// rebuild: this run again from its start (the same seed), without an oracle
	Oracle(const SimulatedCluster &sim, bool oracle, std::function<std::unique_ptr<SimulatedCluster>()> rebuild);
	bool oracle = true;			// judge every recomputation with the fixed point too, and every second
	std::function<std::unique_ptr<SimulatedCluster>()> rebuild;

	// A coordinator began recomputing a request because of shards no node could progress on (r), in the event being
	// handled. Each shard is judged by who holds a KV cache that can progress of it in the attempt it ended
	// (GroundTruth::held): "no location" (nobody), "locations on the other side" (the farthest is on
	// none that the coordinator reaches, or a checkpoint that the node to take it does not reach), "locations cannot progress" (in
	// this run again from its start with only the recomputations before this one, the faults frozen from this event on
	// and no shard load ending, none of the nodes on it the coordinator reaches got beyond the farthest of those KV caches in the
	// oracle's time for a chain that can progress, GroundTruth::OracleTimes::can_progress), "just reconnected" (they could, but a fault
	// ended within the time the coordinator's picture takes to follow), or "should not" (none of these: the
	// recomputation was not needed). And of the recomputation as a whole (shard -1), "information there": the
	// oracle's fixed point has the request finish in the attempt it ends, so what it needed was there. A
	// recomputation is an attempt begun: two coordinators that begin the same attempt (the same count, the same start)
	// make one recomputation, judged when the first began it.
	void recomputing(const protocol::Coordinator &c, const protocol::Coordinator::Counts::Recomputation &r, int k) override;
	struct Verdict {		// of a recomputation, for each shard its coordinator found without a KV cache that can progress
		uint64_t t;
		int coordinator;
		uint32_t request_id;
		uint64_t attempt;
		int shard;
		std::string why;
	};
	std::vector<Verdict> verdicts;
	// a node is about to get an assignment: does it take away its shard's last KV cache that can progress
	void assigning(int node, const protocol::Msg *assign) override;
	void assigned(int node, int was_on, int by) override;
	struct HarmfulAssignment {			// an assignment that took away a shard's farthest KV cache that can progress of a request
		uint64_t t;
		int node, from, to, by;
		uint32_t request_id;
		bool just;		// the assigner's picture of the shard's other nodes was only just out of date
		int gap;		// steps it was ahead of the best KV cache that can progress left on the shard (-1: none left)
	};
	std::vector<HarmfulAssignment> moved;		// the model's NoMove says there is none
	// AtMostOneRecomputeAfterLastFault: after the last fault a request is recomputed once at most. The faults: the run's
	// (SimulatedCluster::last_fault: one began or ended) and the judgements the model counts as faults, as a coordinator of the request
	// makes them: a node it takes as failed (DeclareFailed; Misjudge, when the node is alive) and a node taking the role over while
	// another holds it (EarlyTakeOver). A recomputation is the request's attempt count going up (the model's current): two
	// coordinators that cannot hear each other beginning the same count, each from a start of its own, are one, as the nodes
	// take the later start. A count beyond the first since the last fault is one again
	struct Again {
		uint64_t t, fault;	// when, and the last fault before it
		uint32_t request_id;
		uint64_t attempt;	// the attempt it began
	};
	std::vector<Again> again;
	std::vector<std::string> disagree;	// where the oracle and the counterfactual differ
	std::vector<std::string> problems;	// found while running (a counterfactual that was not this run)
	// every second: a chain broken and no recomputation for long; a chain whole and no progress
	// for long, with no fault in that time
	void second() override;
	struct RequestWatch {
		uint64_t attempt = 0, broken_since = 0, moved_at = 0, assigning = 0, whole_since = 0;
		int64_t progress = -1;
		bool told = false;
	};
	std::map<uint32_t, RequestWatch> watch;
	std::vector<std::string> stalls;

	// invariants.cpp: after the run, the problems found. Every coordinator has its request's tokens, the reference's;
	// nothing was logged WRONG; every shard has a ready node; every ready node has every
	// request's KV cache at its end in its last attempt, bit for bit the reference's
	std::vector<std::string> verify() const;
	bool settled() const;		// nothing left that would change verify's verdict (run.cpp ends the run then)
	std::vector<std::string> let_go() const;	// the model's NothingLeft
	std::vector<int> ended_broken() const;	// shards left without a KV cache that can progress of a request at the end
	// of a run that did not finish: where each request waits
	std::vector<std::string> waiting(size_t most = 16) const;

private:
	size_t ends(std::vector<std::string> &bad, uint64_t ready_for) const;	// every node where its request ends
	std::map<uint32_t, uint64_t> judged;				// by request: the latest judgement that counts as a fault
	std::map<uint32_t, std::set<uint64_t>> begun;			// by request: the attempts its coordinators began
	std::map<uint32_t, std::pair<uint64_t, std::set<uint64_t>>> since_fault;	// by request: the last fault, the counts begun since
	// the last fault of a request, with the judgements its coordinators have made now (judged)
	uint64_t fault_of(uint32_t request_id);
	// the requests whose shard's farthest KV cache that can progress the node being assigned alone has (assigning, then assigned)
	std::vector<std::pair<uint32_t, int>> last_of;
	void before_assign(int node, const protocol::Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const;
	void after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of);
};

}	// namespace simulator
