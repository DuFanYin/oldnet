// The simulation's oracle of a run (simulated_cluster.h): it watches the cluster as it runs (Watcher: after each input of
// a node's process) and checks what the run left at its end, reading the cluster and never writing it. It judges three
// things:
// - right, in any world: each token a requester or a node has is that of the request computed in one place (the
//   reference), and so is each step's KV cache (Record::wrong); and what the nodes go by is so: a node has what its
//   record says it has (untrue: as its record changes, and of its log a few steps each second besides), told of a lane
//   it never goes back to an earlier admission, and its compute side holds one KV cache a lane at most (wrong);
// - complete: every request done at the run's end; and every second, while a request can be computed by the nodes there
//   are (SimulatedCluster::feasible; else nothing is asked), one that cannot go on is repaired in time, one that can goes on
//   (stuck), and a node with all it takes for its next step computes it (idle);
// - sparing, by two of the integrated model's properties, AtMostOneRecomputeAfterLastFault (again) and NothingLeft
//   (let_go), and by the keep model's NoneEmptied (emptied).
// It counts, and judges nothing by it, the recomputations of a request that could have gone on (needless): how many
// there may be is again's to say; the steps a node began with all they take of others in its log already (replayed);
// and the KV caches a process let go of or took back while its lane's request went on (taken_back).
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
	// The oracle's check of itself, asked for by giving it: this run's cluster built anew, to be run again from its start
	// with its requests computed again `attempts` times at most. Each recomputation counted needless or not is judged a
	// second time by such a run, at the cost of that run
	using RunAgain = std::function<std::unique_ptr<SimulatedCluster>(int attempts)>;
	explicit Oracle(const SimulatedCluster &sim, RunAgain run_again = nullptr) : sim(sim), truth(sim), graph(sim.env.graph), run_again(std::move(run_again)) {}
	const SimulatedCluster &sim;
	const GroundTruth truth;
	const protocol::Graph &graph;	// the layout's: every node on its home
	const RunAgain run_again;

	void after(int n, const NodeSays &before) override;
	void second() override;

	// A recomputation of a request that could have gone on: the attempt it ended gets to the last step with what there
	// was (GroundTruth::reach). It is what the recomputation cost that need not have been, not a fault of the protocol's:
	// what there was counts nodes the coordinator does not reach, and what it has not heard yet
	struct Needless {
		uint64_t t;
		uint32_t request, attempt;	// the one begun
	};
	std::vector<Needless> needless;
	std::vector<std::string> disagree;	// where the run made again without a recomputation says otherwise (RunAgain)
	std::vector<std::string> stuck;		// a request that cannot go on and is not repaired, or can and does not, for too long
	std::vector<std::string> untrue;	// what a node said it had, and had not
	uint64_t idle = 0;			// the seconds a node was found with its next step's inputs, and no step begun
	std::string idle_first;
	// The steps begun whose values of others (the step's input, its rows, each all-reduce's sum: those its stage's log
	// is to hold) were in the node's log of the stage already, every one: a step it has no one to ask for. And the
	// times a process's KV cache of a request its lane goes on with came to be after an earlier step, or none: by its
	// own move, a recomputation it follows, its compute side's loss; a process started again is another, and not counted
	uint64_t replayed = 0, taken_back = 0;

	// NoneEmptied: a node left its shard (for another, or for the coordinator's role) and no node up is on it, though
	// no node failed of those whose words it went by: the node whose word it went on (Node::spared_by), the node that
	// one had gone on as it left the shard itself, and so on (left). A fault of any other node excuses nothing
	struct Emptied {
		uint64_t t;
		int node, from, on;	// ... the node whose word it went on (-1: none)
	};
	std::vector<Emptied> emptied;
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

	struct Verdict {
		std::vector<std::string> problems;
		size_t wrong = 0;	// what was wrong, done or not: the steps logged so, the requesters' tokens not the reference's
	};
	Verdict verify() const;				// after the run
	std::vector<std::string> let_go() const;	// NothingLeft: once a request is done, no node keeps anything of it
	std::vector<std::string> waiting(size_t most = 16) const;	// of a run that did not finish: where each request waits

private:
	struct Still {			// a request not done
		uint64_t since = 0;		// since when it looks as it does
		GroundTruth::Look look;
		bool told = false;		// ... said to be stuck
	};
	std::map<uint32_t, Still> watched;
	uint64_t loaded = 0;		// when a node was last seen loading or pulling a shard
	uint64_t pieces = 0, came = 0;	// the pieces the nodes took of values they lacked, all told, and when that last grew
	void judge(uint32_t request, const protocol::Attempt &ended);
	bool begun_of_log(int n, int lane) const;
	void idling(int n);
	void says_true(int n, int lane, const protocol::LaneRecord &seen);
	void said_held(int n, int lane, const protocol::Name &v);
	void log_true(int n, int lane, bool parts, int32_t from, int32_t to);
	static constexpr int32_t log_steps_a_second = 32;
	std::map<std::pair<int, int>, int32_t> log_looked;	// by node and lane: the next step of its log to look at (second)
	std::map<uint32_t, std::pair<uint64_t, std::set<uint32_t>>> since_fault;	// by request: the last fault, the attempts since
	std::map<int, uint64_t> role_since;	// the nodes that hold a coordinator's role: since when
	uint64_t fault_of(int c) const;	// the last fault, as coordinator c begins an attempt
	void attempt_begun(int c, uint32_t request, uint32_t attempt, bool gone);
	bool start_gone(int c, const protocol::Told &told, uint64_t asking_since) const;
	// The keep model's ghost: each node's last move off a shard in its process (by node and shard): the node whose word
	// it went on (-1: none), the life that word was said in, and the process that moved (Machine::incarnation)
	struct Leave {
		int32_t on = -1;
		protocol::Life word;
		uint32_t incarnation = 0;
	};
	std::map<std::pair<int, int>, Leave> leaves;
	std::map<int, uint32_t> process;	// by node: its process as last looked at (after)
	void left(int n, int from);				// node n left shard `from`: NoneEmptied
};

}	// namespace simulator
