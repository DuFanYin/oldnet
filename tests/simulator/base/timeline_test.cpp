// Tests of a run's timeline (simulator/base/timeline.h): a line as playback writes one, and a run's events as many as the
// nodes count of what they did; so a line of the protocol's said otherwise than the timeline reads it is found here.
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "simulator/base/timeline.h"
#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

namespace simulator {

namespace {

std::string scratch(const char *name)
{
	return (std::filesystem::temp_directory_path() / std::format("{}-{}", name, getpid())).string();
}

std::vector<std::string> lines_of(const std::string &path)
{
	std::vector<std::string> out;
	std::ifstream in(path);
	for (std::string line; std::getline(in, line);)
		out.push_back(line);
	std::filesystem::remove(path);
	return out;
}

size_t count(const std::vector<std::string> &lines, const std::string &kind)
{
	size_t n = 0;
	for (const std::string &l : lines)
		n += l.find("\"e\":\"" + kind + "\"") != std::string::npos;
	return n;
}

}	// namespace

TEST(timeline_lines)
{
	const std::string path = scratch("timeline-lines");
	{
		EventQueue q;
		Timeline t(path, q);
		t.begin({ .stages = 3, .shards_per_stage = 3, .nodes = 22, .tokens = 40, .scene = "destroyed", .destroyed = 9, .blows = 1,
			  .command = "--fault kill:4,13@10", .prompt = 20 });
		q.now = 1500000000;
		t.said("node 3: ready on shard 4");
		t.said("simulation: cut 1 healed");	// no event
		q.now = 2000000000;
		t.off(5);
		t.on(5, true);
		q.now = 12345678901;
		t.said("node 21: request 22/1 into lane 0 (epoch 2)");
		t.wrong("node 1: WRONG: \"x\"\tat é");
		t.end({ { "ok", "1" }, { "t_end", "12.346" } });
		CHECK(t.events() == 6);
	}
	const std::vector<std::string> want = {
		R"({"timeline":1,"source":"simulator","stages":3,"shards_per_stage":3,"nodes":22,"tokens":40,"scene":{"name":"destroyed","destroyed":9,"blows":1},"command":"--fault kill:4,13@10","prompt":{"tokens":20}})",
		R"({"t":1.5,"e":"ready","node":3,"shard":4})",
		R"({"t":2.0,"e":"off","node":5})",
		R"({"t":2.0,"e":"on","node":5,"wiped":true})",
		R"({"t":12.346,"e":"admitted","by":21,"request":"22/1","lane":0})",
		"{\"t\":12.346,\"e\":\"wrong\",\"text\":\"node 1: WRONG: \\\"x\\\"\\tat \\u00e9\"}",	// (a raw string's \u is a character)
		R"({"t":12.346,"e":"end","result":{"ok":"1","t_end":"12.346"}})",
	};
	const std::vector<std::string> got = lines_of(path);
	CHECK(got.size() == want.size(), std::format("{} lines", got.size()));
	for (size_t i = 0; i < want.size(); i++)
		CHECK(got[i] == want[i], std::format("{}, not {}", got[i], want[i]));
}

// a shard lost (the scenarios' cluster: shard 4's two nodes killed): a node moved, the
// tokens; every one an event, as many as were counted
TEST(timeline_of_a_run)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 20;
	o.timeline = scratch("timeline-run");
	CHECK(parse(o, { "--fault", "kill:4,13@10" }));
	const RunResult r = run(o, 1, true);
	const std::vector<std::string> lines = lines_of(o.timeline);
	CHECK(r.done && r.moves == 1);
	CHECK(count(lines, "off") == 2 && count(lines, "request") == 1 && count(lines, "token") == 20 && count(lines, "done") == 1 &&
	      count(lines, "end") == 1);
	CHECK(count(lines, "assigned") == r.moves && count(lines, "coordinator") == r.take_overs && count(lines, "admitted") == r.admissions);
	// the request goes by one name, the requester's and the coordinator's
	CHECK(count(lines, "request\",\"requester\":22,\"request\":\"22/1") == 1 && count(lines, "admitted\",\"by\":21,\"request\":\"22/1") == 1);
	CHECK(count(lines, "assigned") == r.moves);
	// every node of a shard loads it at the start, and the one moved loads another
	CHECK(count(lines, "ready") >= 18 + r.moves && count(lines, "wrong") == 0);
}

}	// namespace simulator
