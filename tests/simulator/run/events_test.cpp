// Tests of a run's events (simulator/base/record.h, --events): the file a run writes says what the run is, each thing
// that happened once, and its result; and of each node as many steps gone through as its compute side computed, and as
// many begun, unless a fault cut some short.
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

namespace simulator {

namespace {

// a run of the scenarios' cluster with these arguments more, its events as the file has them
struct Ran {
	RunResult r;
	std::vector<std::string> lines;
	explicit Ran(const std::vector<std::string> &args)
	{
		SimulateOptions o;
		o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 20;
		o.events = (std::filesystem::temp_directory_path() / std::format("events-{}", getpid())).string();
		CHECK(parse(o, args));
		r = run(o, 1, true);
		std::ifstream in(o.events);
		for (std::string line; std::getline(in, line);)
			lines.push_back(line);
		std::filesystem::remove(o.events);
	}
	// the lines of that kind, of whoever says it (any, none given) and with that in it
	size_t count(const std::string &kind, const std::string &who = "", const std::string &with = "") const
	{
		size_t n = 0;
		for (const std::string &l : lines)
			n += l.find(who + ": " + kind + " ") != std::string::npos && l.find(with) != std::string::npos && (who.empty() || l.find(" " + who + ": ") == 10);
		return n;
	}
	// the number after `name=` on node n's one counts line
	uint64_t counted(int n, const std::string &name) const
	{
		for (const std::string &l : lines)
			if (l.find(std::format(" node {}: counts steps ", n)) == 10)
				return std::stoull(l.substr(l.find(" " + name + "=") + name.size() + 2));
		CHECK(false, std::format("node {} said no counts", n));
		return 0;
	}
};

}	// namespace

// a shard lost (shard 4's two nodes killed): a node moved, the tokens; every one an event, as many as were counted
TEST(events_of_a_run)
{
	const Ran ran({ "--fault", "kill:4,13@10" });
	CHECK(ran.r.done && ran.r.moves == 1);
	CHECK(ran.lines.front().find(" run: run version=2 source=\"simulator\" stages=3 shards_per_stage=3 nodes=22 store=3 requests=1 tokens=20 prompt=20 chunk=8 seed=1 "
				     "command=\"--fault kill:4,13@10\"") == 10,
	      ran.lines.front());
	CHECK(ran.count("start") == 22 && ran.count("off", "run") == 2 && ran.count("request", "requester 22") == 1 && ran.count("token") == 20 && ran.count("done") == 1 &&
	      ran.count("end", "run") == 1 && ran.count("wrong") == 0 && ran.lines.back().find(" run: end ") == 10);
	CHECK(ran.count("end", "run", " ok=\"1\"") == 1);
	// each process says where it starts; the one that moved says where it goes
	CHECK(ran.count("assigned", "", " was=-1") == 22 && ran.count("assigned") == 22 + ran.r.moves);
	// every node of a shard loads it at the start, and the one moved loads another
	CHECK(ran.count("ready") >= 18 + ran.r.moves);
	// A node gone through a step computed it, and one that computed a step began it. A step begun and not gone through
	// was cut short: the one a killed node was at; else by an event of its node that says so (protocol/node/state.h)
	for (int n = 0; n < 22; n++) {
		const std::string node = std::format("node {}", n);
		const uint64_t through = ran.count("through", node), computed = ran.counted(n, "steps"), begun = ran.count("step", node);
		CHECK(through <= computed && computed <= begun, std::format("node {}: through {}, computed {}, begun {}", n, through, computed, begun));
		const uint64_t cuts = n == 4 || n == 13 ? 1 : ran.count("dropped", node) + ran.count("assigned", node) - 1 + ran.count("computes", node);
		CHECK(begun - through <= cuts, std::format("node {}: {} steps cut short, {} events that cut one", n, begun - through, cuts));
	}
}

// Nothing happens to the run: of every node the three numbers are one, but for the last step of a node that was still
// at it when the request ended, its shard's other node having made the last token first
TEST(events_of_a_run_undisturbed)
{
	const Ran ran({});
	CHECK(ran.r.done && ran.count("off") == 0 && ran.count("dropped") == 0);
	size_t steps = 0, at_the_end = 0;
	for (int n = 0; n < 22; n++) {
		const std::string node = std::format("node {}", n);
		const uint64_t through = ran.count("through", node), computed = ran.counted(n, "steps"), begun = ran.count("step", node);
		CHECK(through == computed && begun - through <= 1, std::format("node {}: through {}, computed {}, begun {}", n, through, computed, begun));
		steps += through;
		at_the_end += begun - through;
	}
	// 22 steps (the prompt's 3, then 19 more for its 20 tokens) on each of the 22 nodes, every one on a shard
	CHECK(steps + at_the_end == 22 * 22 && at_the_end < 9, std::format("{} steps gone through, {} cut short at the end", steps, at_the_end));
}

}	// namespace simulator
