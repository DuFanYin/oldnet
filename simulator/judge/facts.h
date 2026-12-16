// The judge's facts of a world (world.h): read off it, never written, sharing no code with the protocol and
// taking none of its judgments (facts.cpp says which facts). Of any world: the run's own, a counterfactual of it
// (judge.cpp), one a check builds (runs/judge_check.cpp).
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "simulator/world.h"

namespace simulator {

struct Facts {
	const World &sim;
	// what of the world they read
	const protocol::Layout &lay;
	const protocol::Link &link;
	const protocol::Settings &set;
	const WorldConfig &host;
	const FakeNetwork &net;
	const World::WorldNodes &nodes;
	const std::vector<World::WorldClient> &clients;
	const std::map<uint32_t, Reference> &refs;
	const std::vector<double> &slow;

	explicit Facts(const World &s)
		: sim(s), lay(s.lay), link(s.link), set(s.set), host(s.host), net(s.net), nodes(s.nodes), clients(s.clients),
		  refs(s.refs), slow(s.slow)
	{
	}

	// the shard a node is on, as the judge counts it: it runs, its compute side has read the shard (-1: none)
	int on_shard(int x) const;
	// node x's state of the request in that attempt, if it holds one it can go on from
	const protocol::NodeRequest *usable_state(int x, uint32_t req_id, uint64_t attempt) const;
	uint64_t top_attempt(uint32_t req_id) const;	// the greatest attempt of its clients

	// Who holds a usable state of a request in an attempt (the judge's fixed point and a recomputation's verdict
	// alike): by the protocol's rules as they stand, from facts only, a node on a shard (on_shard) holds a state in its
	// compute side's memory, or the empty state when the attempt starts from the beginning (it holds it, or would take
	// it on hearing of the attempt: Follow the attempt); it can take its own checkpoint of the shard from the attempt's
	// start on, written or not (Get), and another holder's (The holders: any, any_holder; else a giver of the shard),
	// holding no state or any (stuck_recovers), up to Get's bound (bound) and not behind the kept line (kept_from, by
	// last_stage_step), with the tokens it carries. Who reaches whom is asked apart.
	struct UsableHolders {
		enum Kind { MEMORY, EMPTY, OWN, GIVEN } kind;
		int node;			// the node on the shard that holds it, or would take it
		int from;			// whose storage the checkpoint is in (OWN: the node's own), -1: none
		int shard;
		int32_t step;			// the state after this step (-1: the empty state)
		const std::vector<char> *data;	// the checkpoint's bytes
	};
	std::vector<UsableHolders> held(uint32_t req_id, uint64_t attempt, bool bounded = true) const;
	int32_t bound(uint32_t req_id, uint64_t attempt) const;		// Get's bound, from facts
	int32_t last_stage_step(uint32_t req_id, uint64_t attempt) const;	// the last stage's step, from facts
	int32_t step_of(uint32_t req_id, int32_t n_past) const;
	// The simulation's own judge of whether a shard's chain is broken, sharing no code with the protocol.
	// By shard, the farthest step a node on it gets to (-2: none) in the frozen run, with the steps of
	// nodes on it to begin with (their states, the empty state), and the farthest state held (held)
	struct ChainReach {
		std::vector<int32_t> from, to, best;
	};
	ChainReach fixed_point(uint32_t req_id, uint64_t attempt) const;
	// The judge's times, from the run's facts (facts.cpp): within `go_on` a chain that can go on goes a step
	// further (a counterfactual runs this long; a node ready this long is where its shard's best is; a run
	// with nothing done this long has settled), within `broken` a broken one is recomputed. Their parts:
	// `find`, the protocol's periods to find a node gone, ask around it and ask again; `get`, a state had by
	// a node without one, from a checkpoint (`read`: its storage's work before it is read, and its read) or
	// from a node of its shard, and its bytes over the links; `pulls`, a step's values pulled; `step`, a step
	// of a whole chunk of the prompt at its slowest, `decode` of a token. And the times of the other
	// checks: `trip`, a datagram from an endpoint to another; `heal`, a client's picture of the nodes
	// following a fault's end; `picture`, how out of date a client's picture of a node may be when its
	// assignment comes; `pass`, the longest request computed once from its start; `tick`, the protocol's
	struct JudgeTimes {
		uint64_t find = 0, read = 0, get = 0, pulls = 0, step = 0, decode = 0, go_on = 0, broken = 0;
		uint64_t tick = 0, trip = 0, heal = 0, picture = 0, pass = 0;
		int tries = 1;		// how often a question is asked before it is answered, but for a chance in a million
		int ops = 0;		// the storage operations a read waits for, its own included
		size_t checkpoint = 0;	// the largest checkpoint of the run's requests, bytes
		uint64_t snapshot = 0;	// a snapshot of the largest state taken
		uint64_t get_read = 0, get_node = 0;	// get's two ways (facts.cpp): a checkpoint read, a node's state
	};
	JudgeTimes times() const;
};

}	// namespace simulator
