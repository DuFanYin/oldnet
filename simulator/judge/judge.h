// The simulation's judge of a run (world.h): it watches the world as it runs (Watcher: each recomputation, each
// assignment a node takes in, every second, judge.cpp) and checks what the run left at its end (invariants.cpp), from
// the world's facts (facts.h). Three of the integrated model's properties are judged so: NoMove (moved),
// AtMostOneRecomputeAfterLastFault (again), NothingLeft (let_go). It reads the world and never writes it; a
// counterfactual is the world built again (rebuild) and run to the recomputation it judges.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "simulator/judge/facts.h"
#include "simulator/world/world.h"

namespace simulator {

struct Judge final : Facts, Watcher {
	// rebuild: this run again from its start (the same seed), without a judge
	Judge(const World &sim, bool judge, std::function<std::unique_ptr<World>()> rebuild);
	bool judge = true;			// judge every recomputation with the fixed point too, and every second
	std::function<std::unique_ptr<World>()> rebuild;

	// A client is about to recompute a request because of those shards. Each shard is judged by who holds
	// a usable state of it (Facts::held): "no holder" (nobody), "holders on the other side" (the farthest is on
	// none that the client reaches, or a checkpoint that the node to take it does not reach), "holders cannot go on" (in
	// this run again from its start, with the faults frozen at this moment, nobody recomputing and no shard
	// load ending, none of the nodes on it the client reaches got beyond the farthest of those states in the
	// judge's time for a chain that can go on, JudgeTimes::go_on), "just reconnected" (they could, but a fault
	// ended within the time the client's picture takes to follow), or "should not" (none of these: the
	// recomputation was not needed). And of the recomputation as a whole (shard -1), "information there": the
	// judge's fixed point has the request finish in the attempt it ends, so what it needed was there. A
	// recomputation is an attempt begun: two clients that begin the same attempt (the same count, the same start)
	// make one recomputation, judged when the first began it.
	void recomputing(const protocol::Client &c, const std::vector<int> &shards, int k, uint64_t attempt) override;
	struct Verdict {		// of a recomputation, for each shard its client found without a usable state
		uint64_t t;
		int client;
		uint32_t req_id;
		uint64_t attempt;
		int shard;
		std::string why;
	};
	std::vector<Verdict> verdicts;
	// a node is about to get an assignment: does it take away its shard's last usable state
	void assigning(int node, const protocol::Msg *assign) override;
	void assigned(int node, int was_on, int by) override;
	struct HarmfulAssignment {			// an assignment that took away a shard's farthest usable state of a request
		uint64_t t;
		int node, from, to, by;
		uint32_t req_id;
		bool just;		// the assigner's picture of the shard's other nodes was only just out of date
		int gap;		// steps it was ahead of the best usable state left on the shard (-1: none left)
	};
	std::vector<HarmfulAssignment> moved;		// the model's NoMove says there is none
	// AtMostOneRecomputeAfterLastFault: after the last fault a request is recomputed once at most. The faults: the run's
	// (World::last_fault: one began or ended) and the judgements the model counts as faults, as a client of the request
	// makes them: a node it takes for gone (Gone; Hide, when the node is there) and a node taking the role over while
	// another holds it (EarlyTakeOver). A recomputation beyond the first since the last of them is one again
	struct Again {
		uint64_t t, fault;	// when, and the last fault before it
		uint32_t req_id;
		uint64_t attempt;	// the attempt it began
	};
	std::vector<Again> again;
	std::vector<std::string> disagree;	// where the judge and the counterfactual differ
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

	// invariants.cpp: after the run, the problems found. Every client has its request's tokens, the reference's;
	// nothing was logged WRONG; every shard has a ready node; every ready node has every
	// request's state at its end in its last attempt, bit for bit the reference's
	std::vector<std::string> verify() const;
	std::vector<std::string> let_go() const;	// the model's NothingLeft
	std::vector<int> ended_broken() const;	// shards left without a usable state of a request at the end
	// of a run that did not finish: where each request waits
	std::vector<std::string> waiting(size_t most = 16) const;

private:
	std::map<uint32_t, uint64_t> judged;				// by request: the latest judgement that counts as a fault
	std::map<uint32_t, std::set<uint64_t>> begun;			// by request: the attempts its clients began
	std::map<uint32_t, std::pair<uint64_t, int>> since_fault;	// by request: the last fault, the recomputations since
	// the last fault of a request, with the judgements its clients have made now (judged)
	uint64_t fault_of(uint32_t req_id);
	// the requests whose shard's farthest usable state the node being assigned alone has (assigning, then assigned)
	std::vector<std::pair<uint32_t, int>> last_of;
	void before_assign(int node, const protocol::Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const;
	void after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of);
};

}	// namespace simulator
