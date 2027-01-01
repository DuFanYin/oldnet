#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <expected>
#include <format>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "protocol/base/names.h"
#include "simulator/run/run.h"
#include "simulator/run/run_rates.h"
#include "simulator/scenarios/suite.h"

using namespace protocol;

namespace simulator {

// Each scenario says what must come of it. The broken scenarios damage something on purpose and name the problem that
// must be reported, so that a check that no longer sees anything is found out.
//
// The layout, unless a scenario changes it: 3 stages of 3 shards and 22 nodes. Node n starts on shard n % 9, so shards
// 0 to 3 have three nodes each (n, n + 9, n + 18), and shards 4 to 8 have two (n, n + 9). A storage has the three
// shards of its node's stage. The nodes that store stage 0 also have the tables. The prompt has 20 tokens in three
// chunks (steps 0 to 2), and 40 tokens are produced (up to step 41). Faults fall at 10 s, some ten tokens in. Every
// node computes the requests one at a time, in the order of their numbers.
//
// What follows from the protocol:
// - If a killed node's shard has another node, nobody moves. Others only have to ask elsewhere for its values.
// - If every node of a shard fails, one node that can leave its own shard moves there (decide_move), first of all one
//   whose storage has that shard.
// - The node that moved starts from the empty KV cache. What its steps take is in the logs of the nodes that produced
//   or took it. If the node comes from the same stage, that includes its own log, which it replays. So no other node's
//   KV cache goes back.
// - A node that lost its KV cache replays its own log. No other node has to go back for it.
//
// Some faults must fall after a request is made, or before. A fixed time would only suit the default settings, so their
// times follow from the run's own pace (Deadlines).
namespace {

// What follows from the run's pace. In seconds of the run.
struct Deadlines {
	double last_token_by_s = 0;          // as Prediction::last_token_by_s
	double last_token_from_s = 0;        // not before then (0: not predicted)
	std::vector<std::string> args = {};  // added to the scenario's arguments
};

// What must come of a scenario. The defaults are predictions too.
struct Prediction {
	int move_count = 0;            // nodes that moved to a vacant shard
	bool has_remote_rows = false;  // some step takes its table rows from another node (false: none does)
	// The last token of all is produced by then, whether or not a requester is there to take it (0: not predicted).
	double last_token_by_s = 0;
	// The first request's last token is produced by then (0: not predicted). For a scenario whose fault has a fixed
	// time and must fall after that request is made.
	double first_request_by_s = 0;
	double min_pause_s = 0;  // RunResult::max_pause_s is at least this
	double max_pause_s = 0;  // ... and at most this (0: not predicted)
	// The first token takes at most this many times as long as in the same run without its faults (0: not
	// predicted).
	double max_first_token_ratio = 0;
	std::optional<int> min_replayed_steps = std::nullopt;
	std::optional<int> max_replayed_steps = std::nullopt;
	// Some node's KV cache is made from a snapshot (false: none is; nullopt: not predicted).
	std::optional<bool> is_snapshot_installed = std::nullopt;
	std::optional<int> kv_cache_rollback_count = std::nullopt;     // while their process stays on its request
	std::optional<int> self_emptied_storage_count = std::nullopt;  // wiped because their own process asked for it
	// Some step waits for a storage (false: none does; nullopt: not predicted).
	std::optional<bool> is_blocked_by_storage = false;
	// Times that nodes go from a request to an earlier one (nullopt: not predicted).
	std::optional<int> put_off_count = 0;
	// nullptr: nothing follows from the run's pace. first_request_due_s: by when the first request's last token is
	// due (longest_unharmed_request_s, run/run_rates.h). first_request_takes_s: the same, from the request's start.
	Deadlines (*deadlines_from_pace)(double first_request_due_s, double first_request_takes_s) = nullptr;
	// From the given seed on. The prediction is for each of them.
	int seed_count = 1;
};

struct Scenario {
	const char *name;
	std::vector<std::string> args;
	const char *description;
	Prediction prediction;
};

// Broken on purpose: a problem that contains `expected_problem` must be reported.
struct BrokenScenario {
	const char *name;
	std::vector<std::string> args;
	const char *description;
	const char *expected_problem;
};

}  // namespace

// ---- the scenarios

// Every process restarts once the first request is surely made. Its requester is stopped until 20 s after that, and
// then has 3 s to take the tokens.
static Deadlines deadlines_after_full_restart(double first_request_due_s, double)
{
	const double due_s = first_request_due_s;
	return { .last_token_by_s = due_s,
		.args = { "--fault", std::format("stop:r0@6-{:.0f}", due_s + 20), "--fault",
			std::format("restart:0-21@{:.0f}-{:.0f}", due_s, due_s + 1), "--seconds",
			std::format("{:.0f}", due_s + 23) } };
}

static Deadlines deadlines_by_step_time(double first_request_due_s, double first_request_takes_s)
{
	return { .last_token_by_s = first_request_due_s,
		.last_token_from_s =
			first_request_due_s - first_request_takes_s + first_request_takes_s / unharmed_request_margin };
}

// As many shards as in the target layout.
static Scenario with_target_shard_count()
{
	Scenario scenario{ "q  320 shards, 5% loss, 100 shards down to one node, a shard lost",
		{ "--stages", "20", "--shards-per-stage", "16", "--replication", "2", "--extra-nodes", "0",
			"--shards-per-node", "5", "--loss", "0.05", "--n-gen", "6", "--seconds", "300", "--fault",
			"kill:5@36", "--fault", "kill:325@36" },
		"one move onto shard 5", { .move_count = 1 } };
	for (int node = 420; node < 520; node++) {
		scenario.args.push_back("--fault");
		scenario.args.push_back(std::format("kill:{}@36", node));
	}
	return scenario;
}

static std::vector<Scenario> scenarios()
{
	std::vector<Scenario> all = {
		{ "a  no fault", {}, "done, no move", { .move_count = 0 } },
		{ "b1 a node of shard 4 killed", { "--fault", "kill:4@10" }, "nothing moved: node 13 goes on",
			{ .move_count = 0 } },
		{ "b3 a node of shard 0 killed", { "--fault", "kill:0@10" }, "the same: shard 0 is not special",
			{ .move_count = 0 } },
		// Of 19 nodes, two are on each shard and one more on shard 0. Node 4 is level with node 13 again when
		// one node of every other shard is killed. Ten nodes are left: one on each shard, and both on shard 4.
		// No shard is vacant, so node 4 stays where it is.
		{ "b6 ten nodes left, the node that started again stays",
			{ "--extra-nodes", "1", "--n-gen", "60", "--fault", "restart:4@10-11", "--fault", "kill:9@30",
				"--fault", "kill:10@30", "--fault", "kill:11@30", "--fault", "kill:12@30", "--fault",
				"kill:14@30", "--fault", "kill:15@30", "--fault", "kill:16@30", "--fault", "kill:17@30",
				"--fault", "kill:18@45" },
			"no move; node 4 stays on shard 4", { .move_count = 0 } },
		// b7, b8, b9 and b11 predict what a node computes again from the first step, so they take no snapshots.
		//
		// Nodes 0 and 2 are on shard 0, nodes 1 and 3 on shard 1. A step of stage 0 takes only tokens, which
		// are kept for as long as the request. Node 2 restarts without a KV cache and computes from the first
		// step. It is far behind when node 0 is killed. Nobody else is on shard 0, so stage 1 waits until node
		// 2 has computed the steps between.
		{ "b7 one shard a stage: a node of stage 0, left behind, is all its shard keeps",
			{ "--stages", "2", "--shards-per-stage", "1", "--replication", "2", "--extra-nodes", "0",
				"--shards-per-node", "1", "--n-gen", "200", "--set", "snapshot_every=0", "--fault",
				"restart:2@24-25", "--fault", "kill:0@28" },
			"no move: node 2 comes up by computing, and stage 1 waits for it, 4 s at least",
			{ .move_count = 0, .min_pause_s = 4 } },
		// Node 13's storage has what each of its steps took from other nodes. After the end of its log it takes
		// the steps that the others produced since, from the logs that have them.
		{ "b8 a node of shard 4 started again: it replays its log",
			{ "--set", "snapshot_every=0", "--fault", "restart:13@10-11" },
			"no move: node 13 replays the steps its log holds; no other node's KV cache goes back",
			{ .move_count = 0, .min_replayed_steps = 5, .kv_cache_rollback_count = 0 } },
		{ "b9 the only node of shard 4 started again: it replays its log",
			{ "--set", "snapshot_every=0", "--fault", "kill:13@5", "--fault", "restart:4@10-11" },
			"no move: node 4 replays the steps its log holds while the others wait for it",
			{ .move_count = 0, .min_replayed_steps = 5, .kv_cache_rollback_count = 0 } },
		// Node 4 comes from stage 0, so it has no log of stage 1. While it pulls and loads the weights, it asks
		// node 2, on the other shard of stage 1, for what the steps in node 2's log took. (The output of stage
		// 0 is in its own log already.) Then it replays those steps from its own storage.
		{ "b10 a shard's only node killed, a node of another stage goes to it: it fills its log of its stage's other shard",
			{ "--stages", "2", "--shards-per-stage", "2", "--replication", "1", "--extra-nodes", "2",
				"--shards-per-node", "2", "--n-gen", "40", "--set", "verify=1", "--set",
				"snapshot_every=0", "--fault", "kill:3@8" },
			"one move: node 4 replays the steps node 2's log holds; no KV cache goes back but its own of shard 0",
			{ .move_count = 1, .min_replayed_steps = 5, .kv_cache_rollback_count = 1 } },
		// Node 13's log ends ten seconds of steps before those of its stage's other nodes.
		{ "b11 a node of shard 4 started again late: it fills its log of its stage's nodes",
			{ "--set", "snapshot_every=0", "--fault", "restart:13@10-20" },
			"no move: node 13 replays its own log and what it filled of the others'; no other node's KV cache goes back",
			{ .move_count = 0, .min_replayed_steps = 12, .kv_cache_rollback_count = 0 } },
		// Stage 0 has the whole prompt from the start. A node begins no step while two earlier ones are not
		// written yet, so its memory never holds more of them than its budget counts, and the steps go as fast
		// as the storages write.
		{ "b12 a prompt of 64 chunks, storages slower than the steps: the steps wait for them",
			{ "--prompt", "512", "--n-gen", "8", "--storage-mbs", "0.5", "--set", "verify=1", "--seconds",
				"600" },
			"done, no move; no node holds more than two steps' values its storage has not written",
			{ .move_count = 0, .is_blocked_by_storage = true } },
		// The nodes left alone on their shards write their logs, and give the three nodes of each other shard
		// what these ask for, some of it read from the same storages. What a step waits for goes first.
		{ "b13 a prompt of 64 chunks, storages slower than the steps, one node left of a shard's three",
			{ "--stages", "2", "--shards-per-stage", "2", "--replication", "3", "--extra-nodes", "0",
				"--shards-per-node", "1", "--start", "10", "--prompt", "512", "--n-gen", "8",
				"--storage-mbs", "0.2", "--seconds", "600", "--fault", "kill:1,5@2" },
			"done at the pace of the logs' writes, no move",
			{ .move_count = 0, .is_blocked_by_storage = true } },
		// Each node saves its own snapshot every other step and pulls those of three more shards, more than a
		// storage of 1 MB/s takes in: some are given up unfinished. The node that moves then loads its shard
		// from the same storage.
		{ "b14 snapshots so often that their copies never end, both nodes of a shard killed",
			{ "--stages", "2", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
				"--shards-per-node", "4", "--n-gen", "60", "--storage-mbs", "1", "--set",
				"snapshot_every=2", "--seconds", "600", "--fault", "kill:1,5@after-token#40+0.2" },
			"one move, and the steps go on in time: the copies take what the steps leave",
			{ .move_count = 1 } },
		// Node 17 alone is on shard 1. The five nodes of each other shard take a long prompt's values from it,
		// more than its uplink sends in a step's time. What it is the one to give goes first.
		{ "b15 a long prompt, one node left of a shard's five: what it gives fills its uplink",
			{ "--stages", "2", "--shards-per-stage", "2", "--replication", "5", "--extra-nodes", "0",
				"--shards-per-node", "1", "--allreduces", "40", "--step-ms", "40", "--up-mbit", "20",
				"--down-mbit", "100", "--shard-mb", "30", "--start", "10", "--prompt", "300", "--n-gen",
				"12", "--seconds", "600", "--fault", "kill:1,5,9,13@2" },
			"done at the pace of what each step's own values take", { .move_count = 0 } },
		// The nodes of a shard seldom hear each other here. One that is behind the others, and has not heard so
		// since, must not take it that the request waits for its backfill: many such would fill the uplinks of
		// those alone on their shards.
		{ "b17 one to five nodes left a shard: those behind take no uplink from the steps",
			{ "--stages", "3", "--shards-per-stage", "5", "--replication", "5", "--extra-nodes", "0",
				"--shards-per-node", "1", "--allreduces", "3", "--step-ms", "60", "--up-mbit", "20",
				"--down-mbit", "100", "--shard-mb", "30", "--set", "snapshot_every=0", "--start", "10",
				"--prompt", "150", "--n-gen", "4", "--seconds", "600", "--fault",
				"kill:1,2,17,3,18,33,4,19,34,49,6,7,22,8,23,38,9,24,39,54,11,12,27,13,28,43,14,29,44,59@2" },
			"the prompt is read in time", { .move_count = 0 } },
		// As b15, but node 17 is wiped in the midst of the prompt, and nobody else is on shard 1. Its weights
		// come from nodes whose uplinks the prompt may fill, before the shard that it only stores. Its storage
		// writes what the others give it of its log in turn with what its own steps put there: whether a step
		// finds two unwritten for a moment is a matter of the run's timing.
		{ "b18 as b15, and the one node left is wiped as the prompt is read",
			{ "--stages", "2", "--shards-per-stage", "2", "--replication", "5", "--extra-nodes", "0",
				"--shards-per-node", "2", "--allreduces", "40", "--step-ms", "40", "--up-mbit", "20",
				"--down-mbit", "100", "--shard-mb", "30", "--start", "10", "--prompt", "300", "--n-gen",
				"12", "--seconds", "600", "--fault", "kill:1,5,9,13@2", "--fault", "wipe:17@40-41" },
			"no move: node 17 pulls the weights of shard 1, and then the request goes on",
			{ .move_count = 0, .has_remote_rows = true, .is_blocked_by_storage = std::nullopt } },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" },
			"one move onto shard 4 (a node that stores it: 3, 12, 5 or 14), of shard 4's stage: it replays that stage's log in its "
			"own storage",
			{ .move_count = 1 } },
		// Node 13 runs again with its KV cache of step 3. What its next steps take is in no memory any more,
		// but in the logs of the stage before and of its own stage.
		{ "c4 a node stopped in a step, its shard's other killed",
			{ "--fault", "stop:13@5-40", "--fault", "kill:4@39" },
			"no move: node 13 computes up from step 3, what its steps take given of the others' logs",
			{ .move_count = 0 } },
		// Shard 4's nodes are killed before stage 1's first step.
		{ "c5 a shard lost at the start of a long prompt",
			{ "--prompt", "320", "--fault", "kill:4@1", "--fault", "kill:13@1" },
			"the node moved takes the empty KV cache, every value after it kept", { .move_count = 1 } },
		{ "d  the three nodes of shard 0 killed",
			{ "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" },
			"as c: a node that stores shard 0 (and so holds the tables) moves onto it",
			{ .move_count = 1 } },
		// The cut is shorter than the failure timeout, so no node is taken as failed.
		{ "e1 cut in halves for 3 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" },
			"nothing changes but the pause: both halves have every shard", { .move_count = 0 } },
		// Each half has every shard, so none is vacant.
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, "no move",
			{ .move_count = 0 } },
		// Shard 4's nodes are both on the other side, with one node of every other shard. Node 21, one of two
		// on shard 3 on the requester's side, stores shard 4 and moves there.
		{ "e4 the requester's side lacks shard 4 for 26 s", { "--fault", "cut:0-8,13@10-36" }, "one move",
			{ .move_count = 1 } },
		// Shard 3's nodes ask other nodes for their input, such as those on the other shards of stage 1, which
		// took it too, or they wait until the cut heals.
		{ "f  shard 3's nodes severed from stage 0's for 18 s", { "--fault", "cut:3,12|0-2,9-11,18-20@10-28" },
			"no move", { .move_count = 0 } },
		{ "g  a node of shard 0 killed, then a shard lost",
			{ "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" }, "as c",
			{ .move_count = 1 } },
		// Shard 7 has no node left, and the others but 0 and 3 have one. One of the two nodes that can leave
		// moves to shard 7, and has to pull the weights from nodes 6 and 8: only the nodes of stage 2 store
		// them.
		{ "h  ten nodes left, two each on shards 0 and 3",
			{ "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault",
				"kill:12@10", "--fault", "kill:13@10", "--fault", "kill:14@10", "--fault", "kill:15@10",
				"--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10", "--fault",
				"kill:19@10", "--fault", "kill:20@10" },
			"one move onto shard 7, its weights pulled", { .move_count = 1 } },
		// With shard 0 every node of stage 0 is lost that could leave its shard. So a node of stage 1 or 2
		// moves there. It stores no shard of stage 0 and no tables.
		{ "j  shard 0 lost, the node moved without the tables",
			{ "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10", "--fault",
				"kill:10@10", "--fault", "kill:19@10", "--fault", "kill:11@10", "--fault",
				"kill:20@10" },
			"as h: its weights pulled; then every step of shard 0 with its rows from another node",
			{ .move_count = 1, .has_remote_rows = true } },
		// The other nodes hear shard 4's two nodes, and tell node 21 so.
		{ "i  node 21 cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|21@10-28" }, "no move",
			{ .move_count = 0 } },
		{ "k  two requests, no fault", { "--requests", "2" }, "both done, one after the other",
			{ .move_count = 0 } },
		{ "l  two requests, both nodes of a shard killed in the first",
			{ "--requests", "2", "--fault", "kill:4@10", "--fault", "kill:13@10" },
			"as c; the second request on the nodes left", { .move_count = 1 } },
		{ "l2 three requests, two shards lost at once in the first",
			{ "--requests", "3", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:8@10",
				"--fault", "kill:17@10" },
			"two moves", { .move_count = 2 } },
		{ "p  a prompt of 40 chunks, no fault", { "--prompt", "320" }, "done", { .move_count = 0 } },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" },
			"the other node of the shard computes the same chunks", { .move_count = 0 } },
		{ "p3 a shard lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" },
			"one move onto shard 4, which computes the prompt from its start", { .move_count = 1 } },
		// Node 7 is alone on shard 7. What it sends to nine nodes is lost: to those it needs values from, and
		// to node 21. What they send arrives. Other nodes, such as 6 and 15 of its stage, still hear it and say
		// so. The nine get its values from the nodes that hear it.
		{ "r  one way: shard 7's only node's messages lost",
			{ "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, "no move",
			{ .move_count = 0 } },
		// ---- several requests (--every S: each starts S seconds after the one before, done or not)
		{ "u1 three requests at once, no fault", { "--requests", "3", "--every", "0" },
			"all done, one after another, in the order of their numbers; a node may begin with one before it hears of the first",
			{ .move_count = 0, .put_off_count = std::nullopt } },
		{ "u3 two at once, a node of shard 4 killed",
			{ "--requests", "2", "--every", "0", "--fault", "kill:4@10" },
			"nothing moved: node 13 goes on with the first, and with the second",
			{ .move_count = 0, .put_off_count = std::nullopt } },
		{ "u4 two at once, both nodes of a shard killed",
			{ "--requests", "2", "--every", "0", "--fault", "kill:4@10", "--fault", "kill:13@10" },
			"one move onto shard 4, which serves the second request too",
			{ .move_count = 1, .put_off_count = std::nullopt } },
		{ "u8 a requester cut off for 50 s, another request queued behind its own",
			{ "--requests", "2", "--every", "5", "--fault", "cut:r0@10-60" },
			"both done, the first computed first: no node leaves it for the second", { .move_count = 0 } },
		// The cut comes before the requests. Each half has every shard and one of the two requesters. Each
		// requester takes number 1, and its half computes its request. When the cut heals, all nodes have the
		// same queue. The half that computed the second request goes to the first, whose logs the other half
		// has. When that is over, all go back to the second and use its logs.
		{ "u10 two requests, each come to one half of the nodes while they are cut in halves",
			{ "--requests", "2", "--every", "0", "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21,r1@0.5-20" },
			"both done; the odd half puts the second request off for the first",
			{ .move_count = 0, .put_off_count = 1 } },
		// As u10, but when the cut heals the first request already has every token, and its requester is
		// stopped. The other half is in the middle of the second request. It takes over the tokens and goes on
		// with what it computes. (If the first request were not made by then, it would be right to go to it:
		// first_request_by_s tells such a run apart.)
		{ "u11 one half done with a request nobody takes, the other in the midst of the next",
			{ "--requests", "2", "--every", "18", "--n-gen", "16", "--fault",
				"cut:1,3,5,7,9,11,13,15,17,19,21,r1@0.5-32", "--fault", "stop:r0@8-60" },
			"both done; no node leaves the second request",
			{ .move_count = 0, .last_token_by_s = 60, .first_request_by_s = 32, .seed_count = 20 } },
		// In the queue, requester 22's request comes first. The nodes that hear of requester 23's first begin
		// it, and go to the other when they hear of that. When it is done, they go back to the second and
		// replay their logs of it.
		{ "u12 two requesters take the same number at once",
			{ "--requests", "2", "--every", "0", "--n-gen", "20" },
			"both done; the nodes that began the second go to the first (one switch, of seven nodes), then back",
			{ .move_count = 0, .put_off_count = 1 } },
		// Node 4 is heard again during the third request, and drops what it kept of the first when it hears of
		// the third.
		{ "u9 a node cut off until the next request but one", { "--requests", "3", "--fault", "cut:4@40-125" },
			"all done, nothing left on node 4", { .move_count = 0 } },
		// Nobody can tell the nodes that the first request's requester is gone for good.
		{ "v1 a requester gone, another request queued behind its own",
			{ "--requests", "2", "--every", "5", "--fault", "kill:r0@10" },
			"the first request computed to its end, then the second", { .move_count = 0 } },
		// The requester is stopped for longer than a failure timeout.
		{ "v2 a requester stopped for 10 s, another request queued behind its own",
			{ "--requests", "2", "--every", "5", "--fault", "stop:r0@10-20" },
			"both done, the first computed first", { .move_count = 0 } },
		// Each storage has the request and every token. So none is produced again, and the requester has them
		// all as soon as it runs.
		{ "v3 the requester stopped while the rest is computed, then every process started again",
			{ "--n-gen", "16" },
			"done at once as the requester runs again; the last token made before every process is started again",
			{ .move_count = 0, .deadlines_from_pace = deadlines_after_full_restart } },
		{ "v4 the requester stopped while a shard is lost and the rest computed",
			{ "--n-gen", "16", "--fault", "stop:r0@6-50", "--fault", "kill:4,13@8" },
			"one move, and the last token made before the requester runs again at 50 s",
			{ .move_count = 1, .last_token_by_s = 50 } },
		// A wiped storage has no log, no weights and no tables. Its node says so (NodeRecord::storage_diff). It
		// pulls the weights of its own shard first, and then the rest of what the layout assigns to it.
		{ "w1 a node's storage wiped: it pulls its shard again", { "--fault", "wipe:4@10-12" },
			"nothing moved: node 13 goes on while node 4 pulls shard 4", { .move_count = 0 } },
		// Six nodes store shards 6 to 8. The five that are wiped include both nodes of shard 6 and both of
		// shard 7.
		{ "w3 five of a block's six storages wiped: all pull of the one left",
			{ "--fault", "wipe:6,7,8,15,16@5-8" }, "done: the weights of shards 6 to 8 come of node 17",
			{ .move_count = 0 } },
		{ "w4 both nodes of a shard wiped at once: they compute up of the others' logs",
			{ "--shards-per-node", "5", "--fault", "wipe:4,13@12-12.1" },
			"no move: shard 4's nodes pull its weights and compute from the first step, the others' logs read for them",
			{ .move_count = 0 } },
		// A storage keeps what it pulled, wherever its node goes, and the roster says what each storage has.
		// Shard 3 has no node left that runs, so node 16 moves there, and pulls the weights from node 19 once
		// that runs again. Then nodes 0, 8 and 19 are killed and node 16 restarts. It is alone on its home,
		// shard 0, and stays there. Node 18 moves to shard 3, whose last weights are with node 16.
		{ "w5 a shard's last weights with a node that pulled them and left, unheard of",
			{ "--stages", "8", "--shards-per-stage", "1", "--replication", "2", "--extra-nodes", "4",
				"--shards-per-node", "1", "--start", "160", "--fault", "kill:3,11@10", "--fault",
				"stop:19@10-30", "--fault", "kill:0,8,19@60", "--fault", "restart:16@60-60.5" },
			"node 18 pulls shard 3 of node 16", { .move_count = 2 } },
		// As w5, but node 16 stores three shards besides its own, and says all of them (StorageDiff). It moves
		// to shard 3, then to 2, then to 1. Each time the shard has no node left but one that is stopped for a
		// while (19, 18, 17), and node 16 pulls the weights from that one once it runs again. On shard 1 it is
		// the lowest node, so it stays. When node 3 is killed, node 17 moves to shard 3.
		{ "w6 a shard's last weights with a node that pulled two shards more since",
			{ "--stages", "8", "--shards-per-stage", "1", "--replication", "2", "--extra-nodes", "4",
				"--shards-per-node", "1", "--start", "290", "--fault", "kill:9,10,11,12,13,14,15@10",
				"--fault", "stop:19@10-30", "--fault", "stop:18@80-100", "--fault", "stop:17@175-195",
				"--fault", "restart:17@10-125", "--fault", "restart:8@10-205", "--fault",
				"restart:3@10-60", "--fault", "kill:19@65", "--fault", "restart:2@80-130", "--fault",
				"kill:18@160", "--fault", "kill:1@175", "--fault", "kill:3@230" },
			"node 17 pulls shard 3 of node 16", { .move_count = 4 } },
		// Node 0 pulls shard 0 from node 1. Node 1 is wiped halfway through and is back before it counts as
		// unresponsive. The other nodes of shard 0, 4 and 8, are killed, so the request waits for node 0. Nodes
		// 5 and 9 have the rest of the weights (Holders::choose_holder, protocol/exchange/holders.h).
		{ "w8 a node wiped as it gives a shard's weights, and back at once",
			{ "--stages", "4", "--shards-per-stage", "1", "--replication", "2", "--extra-nodes", "2",
				"--shards-per-node", "2", "--fault", "wipe:0@6-7", "--fault", "wipe:1@8.6-8.7",
				"--fault", "kill:4,8@9" },
			"node 0 pulls the rest of the others that hold it, and its first steps "
			"take their rows of another node",
			{ .move_count = 0, .has_remote_rows = true } },
		// Nodes 0, 2 and 4 are on stage 0, nodes 1 and 3 on stage 1. When node 3 is back, its log is shorter
		// than node 1's, and it fills it from node 1 before its weights are loaded. By then node 1 has those
		// steps only in its log, and its first read fails. A storage that fails is not used any further: it is
		// wiped whole, and the process restarts at once. Node 3 replays its log, and takes what later steps
		// need from stage 0's nodes.
		{ "w9 a read of a log fails: the storage emptied, the process started again",
			{ "--stages", "2", "--shards-per-stage", "1", "--replication", "2", "--extra-nodes", "1",
				"--shards-per-node", "1", "--fault", "restart:3@8-12", "--fault", "unread:1@8" },
			"node 1 comes back with an empty storage and pulls shard 1, node 3 goes on",
			{ .move_count = 0, .self_emptied_storage_count = 1 } },
		// Shard 4 has only slow nodes, so they set the pace of stage 1.
		{ "y1 a third of the nodes of a slower kind, a shard lost",
			{ "--kind", "old:0,4,5,10,13,17,20:mem-gbs=0.25,storage-mbs=10", "--fault", "kill:3,12,21@10" },
			"one move onto shard 3, by as much slower as its stage's nodes are: the last token no sooner than its steps take on them",
			{ .move_count = 1, .deadlines_from_pace = deadlines_by_step_time } },
		// ---- with a snapshot of the KV cache after every fourth step (steps 3, 7, 11, ...)
		//
		// At 10 s the tokens are past step 11. The node that moves stores shard 4 and is of its stage: it holds
		// a snapshot of it and the stage's log.
		{ "s1 both nodes of a shard killed, snapshots kept: the node that comes goes on from a snapshot",
			{ "--set", "snapshot_every=4", "--fault", "kill:4@10", "--fault", "kill:13@10" },
			"one move onto shard 4; its KV cache is made from a snapshot in its own storage, and fewer than 8 steps "
			"are replayed",
			{ .move_count = 1, .max_replayed_steps = 7, .is_snapshot_installed = true } },
		{ "s2 a node of shard 4 started again, snapshots kept: it goes on from its own snapshot",
			{ "--set", "snapshot_every=4", "--fault", "restart:13@10-11" },
			"no move: node 13 installs the latest snapshot it took and replays the steps after it; no other node's KV "
			"cache goes back",
			{ .move_count = 0,
				.max_replayed_steps = 7,
				.is_snapshot_installed = true,
				.kv_cache_rollback_count = 0 } },
		{ "s3 a node's storage wiped, snapshots kept: it pulls a snapshot with its shard and goes on from it",
			{ "--n-gen", "80", "--set", "snapshot_every=4", "--fault", "wipe:4@10-12" },
			"no move: node 4 installs a snapshot that it pulled, once its log is whole up to it",
			{ .move_count = 0, .is_snapshot_installed = true } },
		// Copies are kept only of steps that the tokens have passed: before the first token there is none.
		{ "s4 a shard lost in a long prompt, snapshots kept: no copy yet, the node that comes computes from the first step",
			{ "--prompt", "320", "--set", "snapshot_every=4", "--fault", "kill:4@1", "--fault",
				"kill:13@1" },
			"one move; no KV cache is made from a snapshot",
			{ .move_count = 1, .is_snapshot_installed = false } },
		// No one else has the sums of the stage's all-reduces: to make every step again takes 9.7 s.
		{ "s5 every node of a stage killed, snapshots kept: the nodes that come go on from what they kept",
			{ "--shards-per-node", "5", "--set", "snapshot_every=4", "--fault",
				"kill:3,4,5,12,13,14,21@10" },
			"three moves, onto shards 3, 4 and 5, each of which installs a snapshot; the steps after it are computed again",
			{ .move_count = 3, .max_pause_s = 8.7, .is_snapshot_installed = true } },
		// Node 4 comes from stage 0 to stage 1, the last, and stores shard 3 with its snapshots. Its log of
		// stage 0 has stage 0's outputs; it fills its log of stage 1 with the rest while it loads the weights.
		{ "s6 a shard's only node killed, snapshots kept, a node of the stage before goes to it: it goes on from a snapshot",
			{ "--stages", "2", "--shards-per-stage", "2", "--replication", "1", "--extra-nodes", "2",
				"--shards-per-node", "4", "--n-gen", "40", "--set", "snapshot_every=4", "--fault",
				"kill:3@14" },
			"one move; its KV cache is made from a snapshot in its own storage, and fewer than 8 steps are replayed",
			{ .move_count = 1, .max_replayed_steps = 7, .is_snapshot_installed = true } },
		// Only stage 3 has nodes to spare. Filled only now, the log of s8's 256 steps more would take 3.6 s.
		{ "s7 a shard lost early in a request, a node of a stage two on goes to it: it has the log its snapshot needs",
			{ "--stages", "4", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
				"--shards-per-node", "8", "--allreduces", "3", "--shard-mb", "5", "--step-ms", "20",
				"--set", "snapshot_every=32", "--prompt", "18", "--seconds", "900", "--n-gen", "50",
				"--fault", "kill:2,10,0,1,3,4,5@after-token#40+0.05" },
			"one move; its KV cache is made from a snapshot at once",
			{ .move_count = 1, .max_pause_s = 5.6, .is_snapshot_installed = true } },
		{ "s8 the same late in the request: it stops no longer",
			{ "--stages", "4", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
				"--shards-per-node", "8", "--allreduces", "3", "--shard-mb", "5", "--step-ms", "20",
				"--set", "snapshot_every=32", "--prompt", "18", "--seconds", "900", "--n-gen", "306",
				"--fault", "kill:2,10,0,1,3,4,5@after-token#296+0.05" },
			"one move; its KV cache is made from a snapshot at once",
			{ .move_count = 1, .max_pause_s = 5.6, .is_snapshot_installed = true } },
		// With twelve all-reduces a step the log is what node 14 has last: the snapshot is there 4 s before.
		{ "s9 a storage wiped, and its node soon sent to another stage: no snapshot is installed before the log is whole",
			{ "--stages", "4", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
				"--shards-per-node", "8", "--allreduces", "12", "--shard-mb", "5", "--step-ms", "20",
				"--set", "snapshot_every=32", "--prompt", "18", "--seconds", "900", "--n-gen", "250",
				"--fault", "wipe:14@after-token#200+0.1-0.2", "--fault",
				"kill:2,10,0,1,3,4,5,7@after-token#200+18" },
			"one move; a snapshot is installed once the log is whole up to it",
			{ .move_count = 1, .max_pause_s = 18.5, .is_snapshot_installed = true } },
		// Long before the request, shards 0 to 3 lose nodes unevenly: shard 1 is left with one, and three nodes
		// of each other shard ask it for its values. The first node of every shard, on whom the tokens wait,
		// asks only first nodes, and is given its values before all that the others ask for. So each of a
		// step's 40 all-reduces is later only by what the link was already given when the partial sums are
		// queued, and when the sums are: 2 ms each time (Uplink::send_ready_pieces). That makes 0.16 s of the
		// 1.42 s that a step takes a stage, 12%.
		{ "t1 shards left with one node to three, then a long prompt: the first token is hardly later",
			{ "--stages", "2", "--shards-per-stage", "2", "--shards-per-node", "1", "--replication", "3",
				"--extra-nodes", "0", "--allreduces", "40", "--step-ms", "40", "--up-mbit", "20",
				"--down-mbit", "100", "--delay-ms", "0", "--jitter-ms", "0", "--loss", "0", "--set",
				"snapshot_every=0", "--start", "10", "--prompt", "150", "--n-gen", "4", "--seconds",
				"600", "--fault", "kill:1,5@2" },
			"no move; the first token takes at most a fifth longer than with nobody killed",
			{ .move_count = 0, .max_first_token_ratio = 1.2 } },
	};
	all.push_back(with_target_shard_count());
	return all;
}

static std::vector<BrokenScenario> broken_scenarios()
{
	return {
		{ "x2 a node's KV caches changed", { "--fault", "corrupt:4@10" },
			"its KV caches are not the reference's", "WRONG" },
		// The failure timeout is longer than the run.
		{ "x4 a fault never found",
			{ "--seconds", "120", "--set", "failure_timeout_ms=1e9", "--fault", "kill:4@10", "--fault",
				"kill:13@10" },
			"shard 4 lost, never found: no progress", "no progress" },
		// Node 4 is not told, so its record says that its stage's log is written up to a step whose values are
		// neither in its memory nor in its storage.
		{ "x6 a log lost by the storage", { "--fault", "forget:4@10" },
			"node 4 says it has values of its log it has not", "says it has" },
		// Both nodes of shard 4 answer as ever but compute nothing. The protocol has no fault to find. Node 5's
		// wipes and the stopped requester are not why the request stands still, and may not hide that it does.
		{ "x7 a shard that computes nothing more",
			{ "--seconds", "400", "--fault", "hang:4,13@10", "--fault", "stop:r0@11-390", "--fault",
				"wipe:5@20-22", "--fault", "wipe:5@40-42", "--fault", "wipe:5@60-62", "--fault",
				"wipe:5@80-82", "--fault", "wipe:5@100-102", "--fault", "wipe:5@120-122" },
			"no step after shard 4's last: said in the time a recovery takes", "stands still" },
	};
}

// ---- a scenario run

static void add_options(SimulateOptions &options, const std::vector<std::string> &args)
{
	if (const std::expected<void, std::string> parsed = parse(options, args); !parsed)
		throw std::logic_error(std::format("a scenario's arguments are not options: {}", parsed.error()));
}

// The given options, on the small layout, with the scenario's own.
static SimulateOptions options_of(const SimulateOptions &base, const std::vector<std::string> &args)
{
	SimulateOptions options = base;
	use_small_layout(options);
	add_options(options, args);
	return options;
}

namespace {

struct SeedRun {
	uint64_t seed;
	RunResult result;
	std::vector<std::string> missed_predictions;

	std::string describe_missed() const
	{
		std::string all;
		for (const std::string &miss : missed_predictions)
			all += " " + miss;
		return all;
	}
};

}  // namespace

// Adds the arguments that follow from the deadlines to the options.
static Deadlines derive_deadlines(SimulateOptions &options, const Prediction &predicted)
{
	const double first_request_takes_s = longest_unharmed_request_s(RunFacts(options));
	const double first_request_due_s = std::ceil(options.first_start_s + first_request_takes_s);
	const Deadlines deadlines = predicted.deadlines_from_pace(first_request_due_s, first_request_takes_s);
	add_options(options, deadlines.args);
	return deadlines;
}

static std::string describe_deadlines(const Deadlines &deadlines)
{
	std::string text =
		std::format("the first request's last token is to be made by {:.0f} s", deadlines.last_token_by_s);
	if (deadlines.last_token_from_s > 0)
		text += std::format(" and not before {:.0f} s", deadlines.last_token_from_s);
	if (!deadlines.args.empty())
		text += ", and so:";
	for (const std::string &argument : deadlines.args)
		text += " " + argument;
	return text;
}

// ---- what came of it, against the prediction

// nullopt: not predicted
static bool differs(std::integral auto count, const std::optional<int> &expected)
{
	return expected && std::cmp_not_equal(count, *expected);
}

// When the last tokens were produced, and the longest pause.
static std::vector<std::string> time_misses(
	const Prediction &predicted, const Deadlines &deadlines, const RunResult &result)
{
	std::vector<std::string> misses;
	const auto miss = [&](std::string what) { misses.push_back(std::move(what)); };
	// came_at_s 0: it never came. due_s 0: not predicted.
	const auto is_late = [](double came_at_s, double due_s) {
		return due_s > 0 && (came_at_s <= 0 || came_at_s >= due_s);
	};
	if (is_late(result.last_request_completed_at_s, deadlines.last_token_by_s))
		miss(std::format("the last token made at {:.1f} s (predicted before {:.1f})",
			result.last_request_completed_at_s, deadlines.last_token_by_s));
	if (deadlines.last_token_from_s > 0 && result.last_request_completed_at_s < deadlines.last_token_from_s)
		miss(std::format("the last token made at {:.1f} s (predicted no sooner than {:.1f})",
			result.last_request_completed_at_s, deadlines.last_token_from_s));
	if (is_late(result.first_request_completed_at_s, predicted.first_request_by_s))
		miss(std::format("the first request's last token made at {:.1f} s (predicted before {:.1f})",
			result.first_request_completed_at_s, predicted.first_request_by_s));
	if (result.max_pause_s < predicted.min_pause_s)
		miss(std::format("the longest pause {:.2f} s (predicted {:.0f} s at least)", result.max_pause_s,
			predicted.min_pause_s));
	if (is_late(result.max_pause_s, predicted.max_pause_s))
		miss(std::format("the longest pause {:.2f} s (predicted {:.1f} s at the most)", result.max_pause_s,
			predicted.max_pause_s));
	return misses;
}

// What was replayed from logs, and what the storages did.
static std::vector<std::string> storage_misses(const Prediction &predicted, const RunResult &result)
{
	std::vector<std::string> misses;
	const auto miss = [&](std::string what) { misses.push_back(std::move(what)); };
	if (predicted.min_replayed_steps && std::cmp_less(result.replayed_step_count, *predicted.min_replayed_steps))
		miss(std::format("steps replayed {} (predicted {} at least)", result.replayed_step_count,
			*predicted.min_replayed_steps));
	if (predicted.max_replayed_steps && std::cmp_greater(result.replayed_step_count, *predicted.max_replayed_steps))
		miss(std::format("steps replayed {} (predicted {} at the most)", result.replayed_step_count,
			*predicted.max_replayed_steps));
	if (predicted.is_snapshot_installed &&
		(result.installed_snapshot_count > 0) != *predicted.is_snapshot_installed)
		miss(std::format("snapshots installed {} (predicted {})", result.installed_snapshot_count,
			*predicted.is_snapshot_installed ? "some" : "none"));
	if (differs(result.kv_cache_rollback_count, predicted.kv_cache_rollback_count))
		miss(std::format("KV caches taken back {} (predicted {})", result.kv_cache_rollback_count,
			*predicted.kv_cache_rollback_count));
	if (differs(result.self_emptied_storage_count, predicted.self_emptied_storage_count))
		miss(std::format("storages emptied {} (predicted {})", result.self_emptied_storage_count,
			*predicted.self_emptied_storage_count));
	if (predicted.is_blocked_by_storage && (result.storage_blocked_count > 0) != *predicted.is_blocked_by_storage)
		miss(std::format("steps held back by a storage {} (predicted {})", result.storage_blocked_count,
			*predicted.is_blocked_by_storage ? "some" : "none"));
	return misses;
}

static std::vector<std::string> misses_of(
	const Prediction &predicted, const Deadlines &deadlines, const RunResult &result)
{
	std::vector<std::string> misses;
	if (std::cmp_not_equal(result.move_count, predicted.move_count))
		misses.push_back(std::format("moves {} (predicted {})", result.move_count, predicted.move_count));
	if ((result.remote_row_step_count > 0) != predicted.has_remote_rows)
		misses.push_back(std::format("rows from another node in {} steps", result.remote_row_step_count));
	if (differs(result.put_off_count, predicted.put_off_count))
		misses.push_back(std::format("went from a request to one before it {} times (predicted {})",
			result.put_off_count, *predicted.put_off_count));
	misses.append_range(time_misses(predicted, deadlines, result));
	misses.append_range(storage_misses(predicted, result));
	if (!result.is_done)
		misses.push_back("not done");
	if (!result.is_ok)
		misses.push_back("problems");
	return misses;
}

static std::string describe_result(const Prediction &predicted, const Deadlines &deadlines, const RunResult &result)
{
	std::string text =
		std::format("done {:d}, pause {:.2f} s, first {:.2f} s, total {:.2f} s, moves {}", result.is_done,
			result.max_pause_s, result.max_first_token_s, result.max_last_token_s, result.move_count);
	if (result.remote_row_step_count)
		text += std::format(", rows from another node in {} steps", result.remote_row_step_count);
	if (deadlines.last_token_by_s > 0)
		text += std::format(", the last token made at {:.2f} s", result.last_request_completed_at_s);
	if (predicted.first_request_by_s > 0)
		text += std::format(", the first request's at {:.2f} s", result.first_request_completed_at_s);
	if (predicted.min_replayed_steps || predicted.max_replayed_steps)
		text += std::format(", steps replayed {}", result.replayed_step_count);
	if (predicted.is_snapshot_installed)
		text += std::format(", snapshots installed {}", result.installed_snapshot_count);
	if (predicted.kv_cache_rollback_count)
		text += std::format(", KV caches taken back {}", result.kv_cache_rollback_count);
	if (predicted.self_emptied_storage_count)
		text += std::format(", storages emptied {}", result.self_emptied_storage_count);
	if (predicted.is_blocked_by_storage.value_or(false))
		text += std::format(", steps held back {}, steps not written {}", result.storage_blocked_count,
			result.max_unwritten_steps);
	return text;
}

static void print_one_seed(const Scenario &scenario, const Deadlines &deadlines, const SeedRun &run)
{
	std::println("{:<62} {}", scenario.name,
		run.missed_predictions.empty() ? "as predicted" : "MISSED:" + run.describe_missed());
	std::println("      measured: {}", describe_result(scenario.prediction, deadlines, run.result));
}

static void print_seeds(const Scenario &scenario, const Deadlines &deadlines, const std::vector<SeedRun> &runs)
{
	size_t missed = 0;
	std::string which;
	for (const SeedRun &run : runs) {
		if (run.missed_predictions.empty())
			continue;
		missed++;
		which += (which.empty() ? "" : " ") + std::to_string(run.seed);
	}
	const std::string verdict = missed > 0
		? std::format("MISSED: in {} of {} seeds ({})", missed, runs.size(), which)
		: std::format("as predicted, in each of {} seeds", runs.size());
	std::println("{:<62} {}", scenario.name, verdict);
	for (const SeedRun &run : runs)
		std::println("      seed {}: {}{}", run.seed,
			describe_result(scenario.prediction, deadlines, run.result),
			run.missed_predictions.empty() ? "" : "; missed:" + run.describe_missed());
}

// ---- running them

// Returns whether it came out as predicted.
static bool run_scenario(const SimulateOptions &base, const Scenario &scenario, UnsuitableSettingPrinter &settings)
{
	const Prediction &predicted = scenario.prediction;
	SimulateOptions options = options_of(base, scenario.args);
	const Deadlines deadlines = predicted.deadlines_from_pace
		? derive_deadlines(options, predicted)
		: Deadlines{ .last_token_by_s = predicted.last_token_by_s };
	std::vector<SeedRun> runs;
	SimulateOptions without_faults = options;
	without_faults.faults.clear();
	for (int index = 0; index < predicted.seed_count; index++) {
		const uint64_t seed = options.seed + common::narrow<uint64_t>(index);
		RunResult result = run(options, seed);
		settings.print_new(result);
		std::vector<std::string> misses = misses_of(predicted, deadlines, result);
		if (predicted.max_first_token_ratio > 0) {
			const double unharmed_s = run(without_faults, seed).max_first_token_s;
			if (result.max_first_token_s > predicted.max_first_token_ratio * unharmed_s)
				misses.push_back(
					std::format("the first token took {:.2f} s, and {:.2f} s with no fault",
						result.max_first_token_s, unharmed_s));
		}
		runs.push_back({ .seed = seed, .result = std::move(result), .missed_predictions = std::move(misses) });
	}
	const bool is_one_seed = predicted.seed_count == 1;
	if (is_one_seed)
		print_one_seed(scenario, deadlines, runs.front());
	else
		print_seeds(scenario, deadlines, runs);
	if (predicted.deadlines_from_pace)
		std::println("      timed: {}", describe_deadlines(deadlines));
	std::println("      predicted: {}", scenario.description);
	for (const SeedRun &run : runs)
		for (const Problem &problem : run.result.problems)
			std::println("      PROBLEM{}: {}", is_one_seed ? "" : std::format(", seed {}", run.seed),
				problem.text);
	return std::all_of(runs.begin(), runs.end(), [](const SeedRun &run) { return run.missed_predictions.empty(); });
}

// Returns whether the expected problem was reported.
static bool run_broken_scenario(
	const SimulateOptions &base, const BrokenScenario &scenario, UnsuitableSettingPrinter &settings)
{
	const SimulateOptions options = options_of(base, scenario.args);
	const RunResult result = run(options, options.seed);
	settings.print_new(result);
	const std::vector<Problem> &problems = result.problems;
	const bool is_reported = std::any_of(problems.begin(), problems.end(),
		[&](const Problem &problem) { return problem.text.contains(scenario.expected_problem); });
	std::println("{:<62} {}", scenario.name, is_reported ? "reported" : "MISSED: not reported");
	std::println("      predicted: {} (a problem with \"{}\")", scenario.description, scenario.expected_problem);
	constexpr size_t max_printed_problems = 3;
	for (size_t i = 0; i < std::min(max_printed_problems, problems.size()); i++)
		std::println("      PROBLEM: {}", problems[i].text);
	return is_reported;
}

int run_suite(const SimulateOptions &base)
{
	for (const char *option : { "stages", "shards-per-stage", "replication", "extra-nodes", "shards-per-node",
		     "n-gen", "seconds", "fault", "requests", "start", "stagger", "every", "prompt", "random" })
		if (base.given.contains(option)) {
			std::println(stderr, "--suite sets --{} itself, scenario by scenario", option);
			return 2;
		}
	int run = 0;
	int missed = 0;
	UnsuitableSettingPrinter settings;
	const auto is_asked = [&](const char *name) { return std::string_view(name).starts_with(base.only); };
	for (const Scenario &scenario : scenarios())
		if (is_asked(scenario.name)) {
			run++;
			missed += !run_scenario(base, scenario, settings);
		}
	for (const BrokenScenario &scenario : broken_scenarios())
		if (is_asked(scenario.name)) {
			run++;
			missed += !run_broken_scenario(base, scenario, settings);
		}
	std::println("{} scenarios, {} not as predicted", run, missed);
	return missed ? 1 : 0;
}

}  // namespace simulator
