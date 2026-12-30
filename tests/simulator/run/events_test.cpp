// Tests of a run's events (simulator/base/record.h, --events).
#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <ranges>
#include <string>
#include <unistd.h>
#include <vector>

#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

namespace simulator {

namespace {

// A run of the small layout, and its events as the file has them.
struct RecordedRun {
	RunResult result;
	std::vector<std::string> lines;
	explicit RecordedRun(const std::vector<std::string> &args)
	{
		SimulateOptions options = with_arguments(small_layout(20), args);
		options.events = (std::filesystem::temp_directory_path() / std::format("events-{}", getpid())).string();
		result = run_and_print(options, 1);
		std::ifstream in(options.events);
		for (std::string line; std::getline(in, line);)
			lines.push_back(line);
		std::filesystem::remove(options.events);
	}
	// Lines of this kind, said by `who` (empty: by anyone) and with `text` in them.
	size_t count(const std::string &kind, const std::string &who = "", const std::string &text = "") const
	{
		const std::string said = std::format("{}: {} ", who, kind), by_whom = std::format(" {}: ", who);
		size_t matches = 0;
		for (const std::string &line : lines)
			matches += line.find(said) != std::string::npos && line.find(text) != std::string::npos &&
				(who.empty() || line.find(by_whom) == 10);
		return matches;
	}
	// The node's last counts line of this kind: it writes its counts now and then, when its process is killed, and
	// at the end.
	std::string last_line(int node, const std::string &kind) const
	{
		for (const std::string &line : lines | std::views::reverse)
			if (line.find(std::format(" node {}: {} ", node, kind)) == 10)
				return line;
		CHECK(false, std::format("node {} said no {}", node, kind));
		return "";
	}
	// By its last `counts steps` line: the steps that its process computed to the end.
	uint64_t computed_step_count(int node) const
	{
		const std::string line = last_line(node, "counts steps");
		const auto count = [&](const std::string &name) {
			return std::stoull(line.substr(line.find(name) + name.size()));
		};
		return count(" decode_steps=") + count(" prompt_steps=");
	}
};

}  // namespace

// Shard 4's two nodes are killed, and a node moves there.
TEST(events_match_the_counts_when_a_shard_is_lost)
{
	const RecordedRun ran({ "--fault", "kill:4,13@10" });
	CHECK(ran.result.is_done);
	CHECK_EQ(ran.result.move_count, 1);
	CHECK_EQ(
		ran.lines.front().find(
			" run: run version=2 source=\"simulator\" stages=3 shards_per_stage=3 nodes=22 shards_per_node=3 requests=1 tokens=20 prompt=20 chunk=8 seed=1 stops=0 "
			"command=\"--fault kill:4,13@10\""),
		10, ran.lines.front());
	CHECK_EQ(ran.count("start"), 22);
	CHECK_EQ(ran.count("off", "run"), 2);
	CHECK_EQ(ran.count("request", "requester 22"), 1);
	CHECK_EQ(ran.count("token"), 20);
	CHECK_EQ(ran.count("done"), 1);
	CHECK_EQ(ran.count("end", "run"), 1);
	CHECK_EQ(ran.count("wrong"), 0);
	// What the run says of itself: the tokens to come, how long a recovery may take, and the recovery's parts.
	CHECK_EQ(ran.count("expected", "run", " requester=22 ask=1 tokens=["), 1);
	CHECK_EQ(ran.count("bound", "run"), 1);
	CHECK_EQ(ran.count("part", "run", " name=\"replaced\" "), 1);
	CHECK_EQ(ran.count("problem", "run"), 0);
	CHECK_EQ(ran.count("token", "requester 22", std::format(" n=1 value={}", ran.result.tokens.at(1)[0])), 1);
	// After the run each node that is left says what it still holds: nothing.
	CHECK(ran.last_line(0, "counts held").ends_with(" held_requests=0 held_kv_caches=0"),
		ran.last_line(0, "counts held"));
	CHECK(ran.last_line(0, "counts storage").ends_with(" stored_snapshots_bytes=0 stored_log_bytes=0"),
		ran.last_line(0, "counts storage"));
	// ... and no other count, which would be of a time that the record does not have.
	CHECK_EQ(ran.count("counts held", "node 0"), ran.count("counts steps", "node 0") + 1);
	CHECK_EQ(ran.count("counts storage", "node 0"), ran.count("counts steps", "node 0") + 1);
	CHECK_EQ(ran.lines.back().find(" run: end "), 10);
	CHECK_EQ(ran.count("end", "run", " ok=\"1\""), 1);
	CHECK(ran.lines.back().ends_with(" taken_back=1 taken_back_for_others=0 duplicated=0"), ran.lines.back());
	// Each process says where it starts, and the node that moved says where it goes.
	CHECK_EQ(ran.count("assigned", "", " was=-1"), 22);
	CHECK_EQ(ran.count("assigned"), 22 + ran.result.move_count);
	// Every node on a shard loads it at the start, and the one that moved loads another.
	CHECK(ran.count("ready") >= 18 + ran.result.move_count);
	// A step that was done was computed, and one that was computed was begun. A step that was begun and not done
	// was cut short: on a killed node, the one it was at; on any other, an event of the node says so
	// (protocol/node/state.h).
	for (int node = 0; node < 22; node++) {
		const std::string name = std::format("node {}", node);
		const uint64_t done = ran.count("step_done", name), computed = ran.computed_step_count(node),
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

// From when to when the node was at the step, how long its core computed for it, and the longest time in one go in
// which it did not.
struct StepActivity {
	int step = protocol::no_step;
	double from_s = 0;
	double to_s = 0;
	double computed_s = 0;
	double max_idle_s = 0;
};
std::vector<StepActivity> step_activities(const RecordedRun &ran, int node)
{
	std::vector<StepActivity> activities;
	StepActivity current;
	int core_step = protocol::no_step;
	double core_since_s = 0;  // since when it is at that
	const std::string prefix = std::format(" node {}: ", node);
	// Counts the time since the core last changed for the step the node is at.
	const auto count_until = [&](double time_s) {
		if (current.step == protocol::no_step)
			return;
		const double elapsed_s = time_s - std::max(core_since_s, current.from_s);
		if (core_step == current.step)
			current.computed_s += elapsed_s;
		else
			current.max_idle_s = std::max(current.max_idle_s, elapsed_s);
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
			core_step = step;
			core_since_s = time_s;
		} else if (kind == "step_done") {
			count_until(time_s);
			current.to_s = time_s;
			activities.push_back(current);
			current = StepActivity{};
		} else {
			current = { .step = step, .from_s = time_s };
			core_since_s = std::max(core_since_s, time_s);
		}
	}
	return activities;
}

}  // namespace

// If nothing happens, a core computes in every step at least as long as the model says, but not all the time, as it
// waits for its stage at each all-reduce. If a shard of the stage is lost, the nodes on the others stay in a step with
// an idle core until another node has come.
TEST(events_show_when_a_core_computes_and_when_it_waits)
{
	const RecordedRun without_faults({});
	const SimulateOptions options;
	for (int node = 0; node < 18; node++) {
		const std::vector<StepActivity> steps = step_activities(without_faults, node);
		CHECK(steps.size() >= 21, std::format("node {}: {} steps", node, steps.size()));
		for (const StepActivity &activity : steps) {
			const double min_computed_s =
				options.config.model.step_ms / 1e3 - 0.002;  // the times are in whole ms
			CHECK(activity.computed_s >= min_computed_s &&
					activity.computed_s < activity.to_s - activity.from_s,
				std::format(
					"node {} step {}: its core computed {:.3f} s of {:.3f}, no less than {:.3f}",
					node, activity.step, activity.computed_s, activity.to_s - activity.from_s,
					min_computed_s));
		}
	}
	const RecordedRun lost({ "--fault", "kill:4,13@10" });
	for (int node : { 3, 5 }) {
		double max_idle_s = 0;
		for (const StepActivity &activity : step_activities(lost, node))
			max_idle_s = std::max(max_idle_s, activity.max_idle_s);
		CHECK(max_idle_s > 0.9 * lost.result.max_pause_s - 1 && max_idle_s < lost.result.max_pause_s,
			std::format("node {}: idle {:.2f} s at once in a step, the request's pause {:.2f} s", node,
				max_idle_s, lost.result.max_pause_s));
	}
}

// The steps done, computed and begun are equally many for every node. The one exception is a node still at the last
// step when the request ends, because another node on its shard produced the last token first.
TEST(events_match_the_counts_when_nothing_happens)
{
	const RecordedRun ran({});
	CHECK(ran.result.is_done);
	CHECK_EQ(ran.count("off"), 0);
	CHECK_EQ(ran.count("dropped"), 0);
	size_t steps = 0, unfinished_steps = 0;
	for (int node = 0; node < 22; node++) {
		const std::string name = std::format("node {}", node);
		const uint64_t done = ran.count("step_done", name), computed = ran.computed_step_count(node),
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

// A node's counts are of its process: one that is killed and started again counts from nothing.
TEST(events_count_a_restarted_node_from_its_start)
{
	const RecordedRun ran({ "--fault", "wipe:4@10-11" });
	CHECK(ran.result.is_done);
	CHECK_EQ(ran.count("start", "node 4"), 2);
	size_t done_since_restart = 0, starts = 0;
	for (const std::string &line : ran.lines) {
		starts += line.find(" node 4: start ") == 10;
		done_since_restart += starts == 2 && line.find(" node 4: step_done ") == 10;
	}
	CHECK(done_since_restart > 0);
	CHECK_EQ(ran.computed_step_count(4), done_since_restart);
	CHECK_EQ(ran.count("problem", "run"), 0);
}

// Nodes 5 and 6 are cut from all others for good. The others finish the request, and these two never learn that it
// ended. That is found only after the run, while it runs on.
TEST(events_end_with_the_verdict_of_the_checks_made_after_the_run)
{
	const RecordedRun ran({ "--fault", "cut:5,6|0-4,7-21,r0@after-token#2" });
	CHECK(ran.result.is_done);
	CHECK(!ran.result.is_ok);
	CHECK(!ran.result.problems.empty());
	CHECK_EQ(ran.result.problems[0].text, "node 5 does not know that request 1 ended");
	CHECK_EQ(std::string(ran.result.problems[0].kind), "unreleased");
	CHECK_EQ(ran.count("problem", "run", " kind=\"unreleased\" text=\"node 5 does not know that request 1 ended\""),
		1);
	CHECK(ran.lines.back().starts_with(std::format("{:10.3f} run: end ok=\"0\" ", ran.result.end_s)),
		ran.lines.back());
	CHECK_EQ(ran.count("end", "run"), 1);
}

}  // namespace simulator
