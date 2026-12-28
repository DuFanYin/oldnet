// Tests of a run's events (simulator/base/record.h, --events). The file says what the run is, everything that happened,
// once each, and the result with the verdict of every check. A node did as many steps as its compute side computed and
// as it began, except those that a fault cut short.
#include <algorithm>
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

// A run of the small layout with these arguments added, and its events as the file has them.
struct Ran {
	RunResult result;
	std::vector<std::string> lines;
	explicit Ran(const std::vector<std::string> &args)
	{
		SimulateOptions options = small_layout(20);
		options.events = (std::filesystem::temp_directory_path() / std::format("events-{}", getpid())).string();
		CHECK(parse(options, args));
		result = run_and_print(options, 1);
		std::ifstream in(options.events);
		for (std::string line; std::getline(in, line);)
			lines.push_back(line);
		std::filesystem::remove(options.events);
	}
	// How many lines are of this kind, said by `who` (empty: by anyone) and with `with` in them.
	size_t count(const std::string &kind, const std::string &who = "", const std::string &text = "") const
	{
		size_t matches = 0;
		for (const std::string &line : lines)
			matches += line.find(who + ": " + kind + " ") != std::string::npos &&
				line.find(text) != std::string::npos &&
				(who.empty() || line.find(" " + who + ": ") == 10);
		return matches;
	}
	// The number after `name=` on node n's `counts steps` line.
	uint64_t counted(int node, const std::string &name) const
	{
		for (const std::string &line : lines)
			if (line.find(std::format(" node {}: counts steps ", node)) == 10)
				return std::stoull(line.substr(line.find(" " + name + "=") + name.size() + 2));
		CHECK(false, std::format("node {} said no counts", node));
		return 0;
	}
};

}  // namespace

// Shard 4's two nodes are killed: a node moves, and all tokens are produced. Each of these is an event, as often as
// counted.
TEST(events_match_the_counts_when_a_shard_is_lost)
{
	const Ran ran({ "--fault", "kill:4,13@10" });
	CHECK(ran.result.is_done && ran.result.move_count == 1);
	CHECK(ran.lines.front().find(
		      " run: run version=2 source=\"simulator\" stages=3 shards_per_stage=3 nodes=22 shards_per_node=3 requests=1 tokens=20 prompt=20 chunk=8 seed=1 "
		      "command=\"--fault kill:4,13@10\"") == 10,
		ran.lines.front());
	CHECK(ran.count("start") == 22 && ran.count("off", "run") == 2 && ran.count("request", "requester 22") == 1 &&
		ran.count("token") == 20 && ran.count("done") == 1 && ran.count("end", "run") == 1 &&
		ran.count("wrong") == 0 && ran.lines.back().find(" run: end ") == 10);
	CHECK(ran.count("end", "run", " ok=\"1\"") == 1);
	// Each process says where it starts, and the node that moved says where it goes.
	CHECK(ran.count("assigned", "", " was=-1") == 22 && ran.count("assigned") == 22 + ran.result.move_count);
	// Every node on a shard loads it at the start, and the one that moved loads another.
	CHECK(ran.count("ready") >= 18 + ran.result.move_count);
	// A step that was done was computed, and one that was computed was begun. A step that was begun and not done
	// was cut short: on a killed node, the one it was at; on any other, an event of the node says so
	// (protocol/node/state.h).
	for (int node = 0; node < 22; node++) {
		const std::string name = std::format("node {}", node);
		const uint64_t done = ran.count("step_done", name), computed = ran.counted(node, "steps"),
			       begun = ran.count("step_started", name);
		CHECK(done <= computed && computed <= begun,
			std::format("node {}: through {}, computed {}, begun {}", node, done, computed, begun));
		const uint64_t cutting_events = node == 4 || node == 13 ? 1
									: ran.count("dropped", name) +
				ran.count("assigned", name) - 1 + ran.count("request_started", name);
		CHECK(begun - done <= cutting_events,
			std::format("node {}: {} steps cut short, {} events that cut one", node, begun - done,
				cutting_events));
	}
}

namespace {

// What a node's core did in a step that was done, from its events: from when to when the node was at the step, how long
// its core computed for it, and the longest time in one go in which it did not. In seconds.
struct StepActivity {
	int step = -1;
	double from = 0, to = 0, computed = 0, idle = 0;
};
std::vector<StepActivity> step_activities(const Ran &ran, int node)
{
	std::vector<StepActivity> activities;
	StepActivity current;
	int core_step = -1;
	double core_since = 0;  // since when it is at that
	const std::string prefix = std::format(" node {}: ", node);
	// Counts the time since the core last changed for the step the node is at.
	const auto count_until = [&](double time_s) {
		if (current.step < 0)
			return;
		const double elapsed_s = time_s - std::max(core_since, current.from);
		if (core_step == current.step)
			current.computed += elapsed_s;
		else
			current.idle = std::max(current.idle, elapsed_s);
	};
	for (const std::string &line : ran.lines) {
		if (line.find(prefix) != 10)
			continue;
		const double time_s = std::stod(line);
		const std::string kind =
			line.substr(10 + prefix.size(), line.find(' ', 10 + prefix.size()) - 10 - prefix.size());
		if (kind != "step_started" && kind != "step_done" && kind != "core")
			continue;
		const int step = std::stoi(line.substr(line.find(" step=") + 6));
		if (kind == "core") {
			count_until(time_s);
			core_step = step, core_since = time_s;
		} else if (kind == "step_done") {
			count_until(time_s);
			current.to = time_s;
			activities.push_back(current);
			current = StepActivity{};
		} else {
			current = StepActivity{ step, time_s };
			core_since = std::max(core_since, time_s);
		}
	}
	return activities;
}

}  // namespace

// Whether a node computes or waits within a step. If nothing happens, its core computes in every step at least as long
// as the model says, but not all the time, as it waits for its stage at each all-reduce. If a shard of the stage is
// lost, the nodes on the others stay in a step with an idle core until another node has come.
TEST(events_show_when_a_core_computes_and_when_it_waits)
{
	const Ran without_faults({});
	const SimulateOptions options;
	for (int node = 0; node < 18; node++) {
		const std::vector<StepActivity> steps = step_activities(without_faults, node);
		CHECK(steps.size() >= 21, std::format("node {}: {} steps", node, steps.size()));
		for (const StepActivity &activity : steps) {
			const double min_computed_s =
				options.config.model.step_ms / 1e3 - 0.002;  // the times are in whole ms
			CHECK(activity.computed >= min_computed_s && activity.computed < activity.to - activity.from,
				std::format(
					"node {} step {}: its core computed {:.3f} s of {:.3f}, no less than {:.3f}",
					node, activity.step, activity.computed, activity.to - activity.from,
					min_computed_s));
		}
	}
	const Ran lost({ "--fault", "kill:4,13@10" });
	for (int node : { 3, 5 }) {
		double idle = 0;
		for (const StepActivity &activity : step_activities(lost, node))
			idle = std::max(idle, activity.idle);
		CHECK(idle > 0.9 * lost.result.max_pause_s - 1 && idle < lost.result.max_pause_s,
			std::format("node {}: idle {:.2f} s at once in a step, the request's pause {:.2f} s", node,
				idle, lost.result.max_pause_s));
	}
}

// If nothing happens, the three numbers are equal for every node. The one exception is a node still at the last step
// when the request ends, because another node on its shard produced the last token first.
TEST(events_match_the_counts_when_nothing_happens)
{
	const Ran ran({});
	CHECK(ran.result.is_done && ran.count("off") == 0 && ran.count("dropped") == 0);
	size_t steps = 0, unfinished_steps = 0;
	for (int node = 0; node < 22; node++) {
		const std::string name = std::format("node {}", node);
		const uint64_t done = ran.count("step_done", name), computed = ran.counted(node, "steps"),
			       begun = ran.count("step_started", name);
		CHECK(done == computed && begun - done <= 1,
			std::format("node {}: through {}, computed {}, begun {}", node, done, computed, begun));
		steps += done;
		unfinished_steps += begun - done;
	}
	// Each of the 22 nodes does 22 steps: 3 for the prompt, then 19 for the other tokens of the 20.
	CHECK(steps + unfinished_steps == 22 * 22 && unfinished_steps < 9,
		std::format("{} steps gone through, {} cut short at the end", steps, unfinished_steps));
}

// Nodes 5 and 6 are cut from all others for good, but not from each other. The others finish the request, and these two
// never learn that it ended. That is found only after the run, while it runs on. The result says so all the same, at
// the time when the request was done.
TEST(events_end_with_the_verdict_of_the_checks_made_after_the_run)
{
	const Ran ran({ "--fault", "cut:5,6|0-4,7-21,r0@after-token#2" });
	CHECK(ran.result.is_done);
	CHECK(!ran.result.is_ok);
	CHECK(!ran.result.problems.empty());
	CHECK(ran.result.problems[0] == "node 5 does not know that request 1 ended", ran.result.problems[0]);
	CHECK(ran.lines.back().starts_with(std::format("{:10.3f} run: end ok=\"0\" ", ran.result.end_s)),
		ran.lines.back());
	CHECK(ran.count("end", "run") == 1);
}

}  // namespace simulator
