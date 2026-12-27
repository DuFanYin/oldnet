// What the tests of the moments and of the faults aimed at them share: the suite's cluster with every moment recorded,
// and arguments that make each decision happen.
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
	uint64_t at;
	Moment moment;
};

// The suite's cluster (simulator/scenarios/suite.cpp) with one request of 20 tokens, and the moments that came. It has
// 3 stages of 3 shards and 22 nodes. Node 21 is the third node of shard 3. Shard 4 has nodes 4 and 13.
struct Run {
	std::unique_ptr<SimulatedCluster> sim;
	std::vector<Seen> seen;
	explicit Run(const std::vector<std::string> &args)
	{
		SimulateOptions options = small_layout(20);
		bool is_bad = false;
		CHECK(parse(options, args));
		sim = build(options, 1, &is_bad);
		CHECK(!is_bad);
		sim->moments.on_every_moment = [this](const Moment &moment) {
			seen.push_back({ sim->env.queue.now, moment });
		};
	}
	void until(double until_s) { sim->run_until(protocol::s_to_ns(until_s)); }
	std::vector<Seen> of(const std::string &name) const
	{
		std::vector<Seen> found;
		const DecisionPoint point = *Moment::parse_moment_name(name);
		for (const Seen &one : seen)
			if (DecisionPoint{ .decision = one.moment.decision, .is_made = one.moment.is_made } == point)
				found.push_back(one);
		return found;
	}
	bool is_off_node(int node) const { return sim->nodes[(size_t)node].device.power == Power::off; }
};

// shard_lost: both nodes of a shard are killed. two_halves: there are two requests, and while the nodes are cut into
// two halves each request reaches one half.
inline const std::vector<std::string> shard_lost = { "--fault", "kill:4,13@10" };
inline const std::vector<std::string> two_halves = { "--requests", "2", "--every", "0", "--fault",
	"cut:1,3,5,7,9,11,13,15,17,19,21,r1@0.5-10" };

}  // namespace simulator
