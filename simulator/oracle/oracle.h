// The simulation's oracle of a run (simulated_cluster.h): it watches the cluster as it runs (Watcher: after each input of
// a node's process) and checks what the run left at its end, reading the cluster and never writing it. It judges four
// things:
// - right, in any world: each token a requester or a node has is that of the request computed in one place (the
//   reference), and so is each step's KV cache (Record::wrong); and what the nodes go by is so: a node has what its
//   record says it has (untrue), it begins no step of a request that its storage says ended, and its compute side holds
//   one KV cache a lane at most (wrong);
// - complete, in one sentence: while the nodes that run and all reach each other (GroundTruth::world) can compute a
//   request (SimulatedCluster::feasible), each request they are to go on with goes a step on within the longest a
//   recovery takes (Recovery), until its last step is made and its requester has every token (stuck). What was
//   lost, who holds what, whether a node leads, whether the requester is there: none of it is asked, only how long it
//   may take is of what was lost;
// - sparing: a node's KV cache goes back by its own node's failing or moving alone (taken_back_for_others), a shard is
//   left with no node by a failure alone (emptied), nothing is kept of a request that is over (let_go), and a node
//   with all it takes for its next step computes it (idle);
// - in time: no part of a recovery takes more than so many times what it is to of the resources there are (Pace).
// It counts, and judges nothing by it, the steps a node began with all they take of others in its log already
// (replayed), and the KV caches a process let go of while its lane's request went on (taken_back).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/request_steps.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/pace.h"

namespace simulator {

// The longest a recovery takes, of the run's facts (recovery_of, simulator/run/build.h), by what was lost: what is lost
// is found and nodes are where it was; the nodes on a shard whose weights their storage lacks pull them, all of the one
// node left that holds them, its link up shared (what a node pulls only to have one more goes after: Uplink); a shard is
// read; then the shards behind make again every step they lack up to the next one, each stage at another step at a time,
// as in a pipeline
struct Recovery {
	double found_s = 0;
	double pull_s = 0;	// a shard's weights pulled of one node and written, for each of those that pull of it at once
	int pulls_most = 0;	// ... that many at the most
	double load_s = 0;	// ... read
	double chunk_s = 0, token_s = 0;	// a step on the slowest stage: of a prompt's chunk, of a token
	int stages = 1;
	// step `next` made, the shard furthest behind `behind` steps before the one before it, `pulls` nodes pulling their shard's weights
	double s(const protocol::RequestSteps &steps, int32_t next, int32_t behind, int pulls) const;
};

struct Oracle final : Watcher {
	Oracle(const SimulatedCluster &sim, const Recovery &recovery, const Rates &rates)
		: sim(sim), truth(sim), graph(sim.env.graph), recovery(recovery), pace(truth, rates) {}
	const SimulatedCluster &sim;
	const GroundTruth truth;
	const protocol::Graph &graph;	// the layout's: every node on its home
	const Recovery recovery;
	Pace pace;

	void after(int n, const protocol::NodeState &before) override;
	void second() override;

	// Nothing more is asked of the run for the request: its requester has every token, or went away, or asks another
	// since, or is cut off for good and the last token is made
	bool over(uint32_t request) const;

	std::vector<std::string> stuck;		// a request that went no step on for longer than a recovery takes
	double nearest = 0;			// the most of that time a request took to a step, of all of it
	std::vector<std::string> untrue;	// what a node said it had, and had not
	uint64_t idle = 0;			// the seconds a node was found with its next step's inputs, and no step begun
	std::string idle_first;
	// The steps begun whose values of others (the step's input, its rows, each all-reduce's sum: those its stage's log
	// is to hold) were in the node's log of the stage already, every one: a step it has no one to ask for. And the
	// times a process's KV cache of a request its lane goes on with came to be after an earlier step, or none; a process
	// started again is another, and not counted. Of those, the ones by nothing of the node's own (it is on the shard it
	// was on): it gave its KV cache up for another's sake, which nothing in the protocol is to ask (NoneTakenBack)
	uint64_t replayed = 0, taken_back = 0;
	std::vector<std::string> taken_back_for_others;

	// NoneEmptied: a node left its shard for another and no node up is on it, though
	// no node failed of those whose words it went by: the node whose word it went on (Node::spared_by), the node that
	// one had gone on as it left the shard itself, and so on (left). A fault of any other node excuses nothing
	struct Emptied {
		uint64_t t;
		int node, from, on;	// ... the node whose word it went on (-1: none)
	};
	std::vector<Emptied> emptied;

	std::map<uint32_t, uint64_t> made;	// by request: when its last token was, whether or not its requester was there to take it

	std::vector<std::string> wrong;		// what the lane adds, broken

	struct Verdict {
		std::vector<std::string> problems;
		size_t wrong = 0;	// what was wrong, done or not: the steps logged so, the requesters' tokens not the reference's
	};
	Verdict verify() const;				// after the run
	std::vector<std::string> let_go() const;	// LetGo: once a request ended, no node keeps anything of it
	std::vector<std::string> waiting(size_t most = 16) const;	// of a run that did not finish: where each request waits

private:
	// What a request stands on, by node, as of a second: each node of the world, its process (life; 0: not of the world),
	// the shard it serves and the step its KV cache of the request is after (GroundTruth)
	struct Stand {
		uint64_t life = 0;
		int shard = -1;
		int32_t step = protocol::NONE;
	};
	std::vector<Stand> stand(uint32_t request, const std::vector<int> &world) const;
	bool lost(const std::vector<Stand> &before, const std::vector<Stand> &now) const;
	// A request on its way. How far it is: the steps made, the tokens its requester has; both only grow, until something
	// it stands on is lost. waited_s: the seconds since then, or since it last went on, in which it was to go on;
	// behind, pulls: the most of each in them (Recovery::s)
	struct Going {
		bool looked = false;
		int32_t made = protocol::NONE;
		size_t had = 0;
		double waited_s = 0;
		int32_t behind = 0;
		int pulls = 0;
		bool told = false;	// said to be stuck
	};
	struct Watched {
		std::vector<Stand> on;
		Going going;
	};
	std::map<uint32_t, Watched> watched;
	std::string where(uint32_t request, const std::vector<Stand> &on, int32_t made) const;

	bool begun_of_log(int n) const;
	void idling(int n);
	void says_true(int n, const protocol::LaneRecord &seen);
	void said_held(int n, const protocol::Name &v);
	void log_true(int n, bool parts, int32_t from, int32_t to);
	std::map<int, uint64_t> logs_lost;	// by node: the times its storage lost values of its logs, as last looked at (after)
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
