// What the tests of the moments and of the faults aimed at them share: the scenarios' cluster run with what comes seen,
// and the worlds in which each decision is made.
#pragma once
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

namespace simulator {

struct Seen {
	uint64_t t;
	Moment m;
};

// the scenarios' cluster (simulator/scenarios/suite.cpp): 3 stages of 3 shards, 22 nodes, node 21 the coordinator, shard 4's
// nodes 4 and 13; a request of 20 tokens; what comes seen
struct Run {
	std::unique_ptr<SimulatedCluster> sim;
	std::vector<Seen> seen;
	explicit Run(const std::vector<std::string> &args)
	{
		SimulateOptions o;
		o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 20;
		bool bad = false;
		CHECK(parse(o, args));
		sim = build(o, 1, &bad);
		CHECK(!bad);
		sim->moments.each = [this](const Moment &m) { seen.push_back({ sim->env.queue.now, m }); };
	}
	void until(double s) { sim->run_until(protocol::s_ns(s)); }
	std::vector<Seen> of(const std::string &name) const
	{
		std::vector<Seen> out;
		for (const Seen &s : seen)
			if (std::pair{ s.m.of, s.m.made } == *Moment::named(name))
				out.push_back(s);
		return out;
	}
	bool off(int n) const { return sim->nodes[(size_t)n].machine.power == Power::off; }
};

// worlds in which each decision is made: a shard lost with few values kept in memory; the coordinator stopped, then going on; a
// requester cut off while another waits for its lane
inline const std::vector<std::string> shard_lost = { "--set", "retention_steps=2", "--fault", "kill:4,13@10" };
inline const std::vector<std::string> coordinator_stopped = { "--fault", "stop:c@10-20" };
inline const std::vector<std::string> lane_wanted = { "--requests", "2", "--every", "5", "--fault", "cut:r0@10-60" };
// ... and a request that comes once the nodes have a coordinator
inline const std::vector<std::string> asked_late = { "--start", "8" };

}	// namespace simulator
