// simulate's scenarios (--suite).
#include <cstdio>
#include <format>
#include <print>

#include "protocol/base/names.h"
#include "simulator/run/run.h"
#include "simulator/scenarios/suite.h"

using namespace protocol;

namespace simulator {

// The scenarios, each with what must come of it, written down before the run; and the simulation's checks broken on
// purpose, each with the problem it must report (so that a check that stops seeing what it is for is found out).
//
// The layout: 3 stages of 3 shards, 22 nodes on their home shards (n % 9): shards 0 - 3 have three nodes each (n, n + 9,
// n + 18), shards 4 - 8 two (n, n + 9). Each node stores the shards of its home's block of three (homes 3 - 5 store
// shards 3 - 5); the nodes that store a shard of stage 0 hold the tables. The coordinator is the first node of the
// order, the greatest id, that can be spared (Node::spare: a node of its shard with a lower id answered it is on it): node 21
// (shard 3's third), which the first request's requester takes as it. It takes the role (one take-over, counted), leaves
// its shard to the others, and holds the role from then on, between the requests too. The requests go one after another,
// or at once (the last ones). A prompt of 20 tokens, three chunks (steps 0 - 2), and 40 tokens: steps 0 - 41; the faults fall at
// 10 s, some ten tokens in. The settings' defaults: a checkpoint at step 2 and every 16 steps after; the values of a step
// kept while it is above the low watermark less 16.
//
// What follows from them. A node killed whose shard has another goes unnoticed but for its values asked of others. A
// shard lost (every node of it failed) is found by each node a timeout after anyone heard one of its nodes last; one that
// can leave its shard (Node::spare) goes to it, before others one whose storage holds it: one move, at once. That node
// takes the attempt's start, the empty KV cache, and computes: what each of its steps takes is in the logs of the nodes
// that made or took it, its own among them when it is of the shard's stage (it replays that log), so nothing is
// recomputed: in memory a node has the values of the step it computes and of the one after alone. A node that lost its KV cache replays
// its own log, and no other node lets anything go for it. A coordinator heard of by nobody for a timeout is taken over
// by the first node of the order that can be spared, each one before it absent, or heard and unable to: node 20 if it
// is up; a coordinator that hears one before it in the order steps down. The pauses are measured, not predicted.
struct Scenario {
	const char *name;
	std::vector<std::string> args;
	int recomputations;		// attempts begun after the first, of every request
	int moves;			// nodes that went to another shard, one with no node on it (-1: not predicted)
	int take_overs;			// the coordinator's role taken, the first time included (-1: not predicted)
	int race;			// ... and up to this many more: nodes that can take the role over at the same time both
					// may, the later in the order stepping down as it hears the other
	const char *says;
	const char *must = nullptr;	// broken on purpose: a problem with this in it must be reported
	bool rows_remote = false;	// a node of stage 0 has a step's rows from another node (it does not hold the tables)
	int admissions = -1;		// requests admitted into a lane (-1: each once; -2: not predicted)
	int completed = -1;		// checkpoints completed, of every request (-1: not predicted)
	double made_by = 0;		// the last token made by then, whoever is there to take it; s of the run (0: not predicted)
	int replayed = -1;		// steps begun of a node's own log, at least (-1: not predicted)
	int taken_back = -1;		// KV caches a process let go of or took back while its request went on (-1: not predicted)
	int emptied = -1;		// storages emptied as their own process asked (-1: not predicted)
	bool held_back = false;		// steps the nodes' storages held back: some (else none)
};

int suite(const SimulateOptions &base)
{
	for (const char *k : { "stages", "P", "replication", "spares", "store", "n-gen", "seconds", "fault", "requests", "stagger", "prompt",
			       "random" })
		if (base.given.count(k)) {
			std::println(stderr, "--suite sets --{} itself, scenario by scenario", k);
			return 2;
		}
	std::vector<Scenario> all = {
		{ "a  no fault", {}, { 0 }, 0, 1, 0, "done, no recomputation, no move" },
		// each storage holds five shards, its node's own and four it keeps the checkpoints of too; 60 tokens, steps 0 -
		// 61: a checkpoint at steps 2, 18, 34 and 50, each completed once every shard's is stored on it and off it, which
		// the coordinator knows of the records: a node's tells of a step with every shard its storage holds of it
		{ "a2 no fault, each storage holding five shards", { "--store", "5", "--n-gen", "60" }, { 0 }, 0, 1, 0,
		  "done, no recomputation, no move; the checkpoints of steps 2, 18, 34 and 50 completed", nullptr, false, -1, 4 },
		{ "b1 a node of shard 4 killed", { "--fault", "kill:4@10" }, { 0 }, 0, 1, 0, "nothing recomputed, nothing moved: node 13 goes on" },
		{ "b3 a node of shard 0 killed", { "--fault", "kill:0@10" }, { 0 }, 0, 1, 0, "the same: shard 0 is not special" },
		// the fewest nodes a request can do with, one of them started again. 19 nodes: two a shard and one more, which
		// holds the role. No checkpoint: node 4, restarted at 10 s, replays its log and is
		// level with node 13 again. At 30 s one node of every other shard is killed, at 45 s the coordinator: ten nodes
		// left, one a shard and shard 4's second. Node 13 takes the role over: node 4, of a lower id, answered it is on
		// shard 4. Node 4, its shard's lowest, never leaves, and goes on as its shard's only node
		{ "b6 ten nodes left, the coordinator killed: the role taken over, the node that started again stays",
		  { "--spares", "1", "--n-gen", "60", "--set", "checkpoint_every=0",
		    "--fault", "restart:4@10-11", "--fault", "kill:9@30", "--fault", "kill:10@30", "--fault", "kill:11@30", "--fault", "kill:12@30",
		    "--fault", "kill:14@30", "--fault", "kill:15@30", "--fault", "kill:16@30", "--fault", "kill:17@30", "--fault", "kill:c@45" },
		  { 0 }, 0, 2, 1, "no recomputation, no move; node 13 takes the role over, node 4 stays on shard 4" },
		// Two stages of one shard: a step of stage 0 takes tokens alone, which are kept for good. Node 4, started again with
		// no KV cache of its shard to take, computes from the request's first step; node 0, its shard's other node, is
		// killed while node 4 is far behind the low watermark. It goes on all the same: what it
		// takes is there, and what stage 1 waits for it makes
		{ "b7 one shard a stage: a node of stage 0, left behind, is all its shard keeps",
		  { "--stages", "2", "--P", "1", "--replication", "2", "--spares", "1", "--store", "1", "--n-gen", "200",
		    "--fault", "restart:2@8-9", "--fault", "kill:0@26" },
		  { 0 }, 0, 1, 0, "no recomputation, no move: node 2 comes up by computing, and stage 1 waits for it" },
		// A node that lost its KV cache replays its own log. No checkpoint: node
		// 13, started again at 11 s, has in its storage what each of its steps took of others, reads it ahead of the step
		// it computes and asks no one; past its log's end it goes on by the steps the others have made since, what
		// they take asked of the logs that hold it. No other node lets a KV cache go for it
		{ "b8 a node of shard 4 started again: it replays its log",
		  { "--set", "checkpoint_every=0", "--fault", "restart:13@10-11" }, { 0 }, 0, 1, 0,
		  "no recomputation, no move: node 13 replays the steps its log holds; no other node's KV cache goes back", nullptr, false, -1, -1, 0,
		  5, 0 },
		// ... its shard's only node: every other node waits for it, none says it is stuck, and no attempt begins
		{ "b9 the only node of shard 4 started again: it replays its log",
		  { "--set", "checkpoint_every=0", "--fault", "kill:13@5", "--fault", "restart:4@10-11" }, { 0 }, 0, 1, 0,
		  "no recomputation, no move: node 4 replays the steps its log holds while the others wait for it", nullptr, false, -1, -1, 0, 5, 0 },
		// A node fills its log of its stage's nodes. Two stages of two shards, a node a shard and two more: node 3, shard
		// 3's only node, is killed at 8 s, and node 4 goes to shard 3 from stage 0: it has no log of stage 1. While
		// it pulls and loads shard 3's weights it asks node 2, on stage 1's other shard, for what each step node 2's
		// log holds took (the sums; what stage 0 handed on is in its own log of stage 0), and then replays those steps
		// from its own storage, asking no one
		{ "b10 a shard's only node killed, a node of another stage goes to it: it fills its log of its stage's other shard",
		  { "--stages", "2", "--P", "2", "--replication", "1", "--spares", "2", "--store", "2", "--n-gen", "40", "--load-ms", "200",
		    "--set", "verify=1", "--fault", "kill:3@8" },
		  { 0 }, 1, 1, 0, "no recomputation, one move: node 4 replays the steps node 2's log holds; no KV cache goes back but its own of shard 0", nullptr,
		  false, -1, -1, 0, 5, 1 },
		// ... and a node back late: node 13 is off from 10 s to 20 s, and its log ends ten seconds of steps before those of
		// its stage's nodes. It replays its own log and fills the rest of theirs meanwhile
		{ "b11 a node of shard 4 started again late: it fills its log of its stage's nodes",
		  { "--load-ms", "200", "--set", "checkpoint_every=0", "--fault", "restart:13@10-20" }, { 0 }, 0, 1, 0,
		  "no recomputation, no move: node 13 replays its own log and what it filled of the others'; no other node's KV cache goes back", nullptr,
		  false, -1, -1, 0, 12, 0 },
		// A storage slower than the steps' values come: 0.5 MB/s, and a prompt of 64 chunks, which stage 0 has whole from
		// the start. A node begins no step while two before it are not written, so its memory holds no more of them than
		// the budget counts (Node::held_most), and the steps go as fast as the storages write
		{ "b12 a prompt of 64 chunks, storages slower than the steps: the steps wait for them",
		  { "--prompt", "512", "--n-gen", "8", "--storage-mbs", "0.5", "--set", "checkpoint_every=0", "--set", "verify=1", "--seconds", "600" }, { 0 }, 0, 1, 0,
		  "done, no recomputation, no move; no node holds more than two steps' values its storage has not written", nullptr, false, -1, -1, 0, -1, -1,
		  -1, true },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, { 0 }, 1, 1, 0,
		  "one move onto shard 4 (a node that stores it: 3, 12, 5 or 14), of shard 4's stage: it replays that stage's log in its "
		  "own storage: no recomputation" },
		// node 13 stopped from 5 s, at step 3 or so; node 4 goes on, past the checkpoint at 18, and is killed at 39 s.
		// Node 13 runs again at 40 s with its KV cache of step 3: what its next steps take is in no memory by then, and
		// in the logs of the stage before's nodes and of its own stage's, which give it of their storage. It computes
		// up step by step, and the others wait for it
		{ "c4 a node stopped in a step, its shard's other killed",
		  { "--fault", "stop:13@5-40", "--fault", "kill:4@39" }, { 0 }, 0, 1, 0,
		  "no recomputation, no move: node 13 computes up from step 3, what its steps take given of the others' logs" },
		// the prompt of 320 tokens (40 chunks); shard 4's nodes killed at 1 s, before stage 1's first step: every
		// value is kept, and the node moved there goes on from the empty KV cache
		{ "c5 a shard lost at the start of a long prompt",
		  { "--prompt", "320", "--fault", "kill:4@1", "--fault", "kill:13@1" }, { 0 }, 1, 1, 0,
		  "no recomputation: the node moved takes the empty KV cache, every value after it kept" },
		{ "d  the three nodes of shard 0 killed", { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" }, { 0 },
		  1, 1, 0, "as c: a node that stores shard 0 (and so holds the tables) moves onto it" },
		// a cut shorter than a timeout: no node is taken as absent (a node first asked once it is no longer heard)
		{ "e1 cut in halves for 3 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" }, { 0 }, 0, 1, 0,
		  "nothing changes but the pause: both halves have every shard" },
		// the even half (with the requester) hears of no coordinator: the first of the order that can be spared takes the
		// role over (node 20, node 2 of its shard heard) and steps down as the cut heals. Each half has every shard: nothing stalls, no shard is without a node
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, { 0 }, 0, 2, 0,
		  "no recomputation, no move; the even half takes a coordinator of its own, which steps down as the cut heals" },
		// the coordinator's side (node 21's, with the requester) lacks shard 4: its nodes are on the other side, with
		// one node of every other shard. A node of shard 0, 1 or 2 goes to
		// shard 4 (none on its side that stores it can leave), whose weights it pulls of nodes 12 and 14; every value is
		// kept, so nothing stalls. The other side takes the role over (node 13: node 4 of its shard is with it), and steps
		// down as the cut heals
		{ "e4 the coordinator's side lacks shard 4 for 26 s", { "--fault", "cut:0-8,13@10-36" }, { 0 }, 1, 2, 0,
		  "one move, no recomputation; the other side takes a coordinator of its own, which steps down as the cut heals" },
		// stage 1's shard 3 cannot reach stage 0: its input is asked of the nodes that hold it (the other shards of
		// stage 1 took it) or waits for the heal. The coordinator hears everyone: nothing is lost, nothing stalls
		{ "f  shard 3's nodes severed from stage 0's for 18 s", { "--fault", "cut:3,12|0-2,9-11,18-20@10-28" }, { 0 }, 0, 1, 0,
		  "no recomputation, no move" },
		{ "g  a node of shard 0 killed, then a shard lost", { "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" },
		  { 0 }, 1, 1, 0, "as c" },
		// ten nodes left (the coordinator's among them): shard 7 lost, every shard but 0 down to one node. Shard 0's
		// node that can leave goes to shard 7, its weights pulled of the nodes left that store it (6 and 8)
		{ "h  ten nodes left, two of them on shard 0",
		  { "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault", "kill:12@10", "--fault", "kill:13@10",
		    "--fault", "kill:14@10", "--fault", "kill:15@10", "--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10",
		    "--fault", "kill:19@10", "--fault", "kill:20@10" },
		  { 0 }, 1, 1, 0, "one move onto shard 7, its weights pulled; no recomputation" },
		// shard 0 lost, and with it every node of stage 0 that could leave its shard: the node moved onto shard 0 is one
		// of stages 1 and 2, which stores no shard of stage 0 and so holds no tables. It pulls shard 0's weights of
		// nodes 1 and 2, and each step's rows of the tables come from them
		{ "j  shard 0 lost, the node moved without the tables",
		  { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10", "--fault", "kill:10@10", "--fault", "kill:19@10",
		    "--fault", "kill:11@10", "--fault", "kill:20@10" },
		  { 0 }, 1, 1, 0, "as h: its weights pulled; then every step of shard 0 with its rows from another node", nullptr, true },
		// the coordinator takes shard 4's nodes as absent, for it does not hear them; but the others do, and tell each
		// other so: no node goes to shard 4, which has two. They take the coordinator as absent too, but neither takes the
		// role over: they hear the others, who hear it; and node 4 is its shard's lowest, and nodes 14 - 17, before node 13
		// in the order, can be spared
		{ "i  the coordinator cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|c@10-28" }, { 0 }, 0, 1, 0,
		  "no move, no recomputation, no take-over" },
		{ "k  two requests, no fault", { "--requests", "2" }, { 0 }, 0, 1, 0, "both done, one after the other, one coordinator" },
		{ "l  two requests, both nodes of a shard killed in the first",
		  { "--requests", "2", "--fault", "kill:4@10", "--fault", "kill:13@10" }, { 0 }, 1, 1, 0, "as c; the second request on the nodes left" },
		{ "l2 three requests, two shards lost at once in the first",
		  { "--requests", "3", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:8@10", "--fault", "kill:17@10" }, { 0 }, 2,
		  1, 0, "two moves, no recomputation" },
		// the coordinator's node killed: the next node of the order that can be spared (node 20) takes the role over, a
		// timeout after it asks the coordinator and hears nothing
		{ "m  the coordinator's node killed: another takes the role over", { "--fault", "kill:c@10" }, { 0 }, 0, 2, 0,
		  "no recomputation, no move: a node takes the role over and goes on" },
		{ "n  a shard lost, then the coordinator's node killed",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:c@10.5" }, { 0 }, 1, 2, 0,
		  "one move onto shard 4, with no coordinator there or a new one; no recomputation" },
		// a wrong judgement: the coordinator's node stopped for longer than a timeout is taken as absent, and another
		// takes its role over; when it runs again, the other steps down
		{ "o  the coordinator's node stopped for 10 s: two coordinators, one steps down", { "--fault", "stop:c@10-20" }, { 0 }, 0, 2, 0,
		  "no recomputation, no move; the other coordinator steps down at 20 s" },
		{ "o2 the coordinator's node stopped for 15 s, a shard lost",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "stop:c@10-25" }, { 0 }, 1, 2, 0,
		  "one move onto shard 4, no recomputation; the other coordinator steps down at 25 s" },
		{ "p  a prompt of 40 chunks, no fault", { "--prompt", "320" }, { 0 }, 0, 1, 0, "done" },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" }, { 0 }, 0, 1, 0,
		  "no recomputation: the other node of the shard computes the same chunks" },
		{ "p3 a shard lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" }, { 0 }, 1, 1, 0,
		  "one move; the prompt's values are kept (the low watermark is low): no recomputation" },
		// node 16 killed, then what node 7 (shard 7's only node) sends to the nodes it needs values from, and to the
		// coordinator, lost; what they send it arrives. Others hear it still (nodes 6 and 15 of its stage among them) and
		// tell so: no node goes to shard 7. What it makes comes by those that hear it
		{ "r  one way: shard 7's only node's messages lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, { 0 }, 0, 1, 0,
		  "no move, no recomputation" },
		// ---- requests at once, two lanes (--every S: each starts S seconds after the one before, done or not)
		{ "u1 two requests at once, no fault", { "--requests", "2", "--every", "0", "--set", "requests_at_once=2" }, { 0 }, 0, 1, 0,
		  "both done" },
		{ "u2 three requests at once, two lanes", { "--requests", "3", "--every", "0", "--set", "requests_at_once=2" }, { 0 }, 0, 1, 0,
		  "all done: the third admitted once one before it is done" },
		{ "u3 two at once, a node of shard 4 killed",
		  { "--requests", "2", "--every", "0", "--set", "requests_at_once=2", "--fault", "kill:4@10" }, { 0 }, 0, 1, 0,
		  "nothing recomputed, nothing moved: node 13 goes on with both" },
		// the node moved goes at once, its KV caches of both lanes let go of; the values of both requests are kept
		{ "u4 two at once, both nodes of a shard killed",
		  { "--requests", "2", "--every", "0", "--set", "requests_at_once=2", "--fault", "kill:4@10", "--fault", "kill:13@10" }, { 0 }, 1, 1, 0,
		  "one move onto shard 4, for both; no recomputation" },
		// (the requests come once the nodes have a coordinator, node 21)
		{ "u6 two at once, the coordinator's node killed",
		  { "--requests", "2", "--start", "6", "--every", "0", "--set", "requests_at_once=2", "--fault", "kill:c@15" }, { 0 }, 0, 2, 1,
		  "no recomputation, no move: a node takes the role over, of both (or two do, and one steps down for the other)" },
		// node 21, stopped from 10 to 20 s, still takes itself as the coordinator as it runs again, and so does node 20: both
		// may admit the second request, which comes at 20 s. Of one lane and epoch it is one admission; of two lanes, two runs
		// of the same values
		{ "u7 the coordinator's node stopped for 10 s, a request as it runs again",
		  { "--requests", "2", "--every", "19", "--set", "requests_at_once=2", "--fault", "stop:c@10-20" }, { 0 }, 0, 2, 0,
		  "both done, no recomputation; the other coordinator steps down", nullptr, false, -2 },
		// one lane: the second request waits; the first one's requester is not heard from 10 s on, taken as absent a timeout
		// after it is asked, and its lane given to the second. Heard again at 60 s, it finds another in its lane, and waits
		{ "u8 a requester cut off for 50 s, another waiting for its lane",
		  { "--requests", "2", "--every", "5", "--fault", "cut:r0@10-60" }, { 0 }, 0, 1, 0,
		  "the second request into the first one's lane; then the first again, with the tokens it had: three admissions", nullptr, false, 3 },
		// ... with two lanes the second goes into the other, and the first goes on as if its requester were there
		{ "u8b the same, two lanes",
		  { "--requests", "2", "--every", "15", "--set", "requests_at_once=2", "--fault", "cut:r0@10-60" }, { 0 }, 0, 1, 0,
		  "each admitted once: the first requester takes the tokens made meanwhile as it is heard again" },
		// node 4 is cut off in the first request, and heard again in the third: what it kept of the first goes as it is told of
		// the third
		{ "u9 a node cut off while its lane goes to the next request but one",
		  { "--requests", "3", "--fault", "cut:4@40-125" }, { 0 }, 0, 1, 0, "all done, nothing recomputed, nothing left on node 4" },
		// the first request's requester goes away in its midst, for good: taken as absent, its lane goes to the second, and
		// what the nodes kept of the first goes as they are told of the second (Oracle::let_go)
		{ "v1 a requester gone, another waiting for its lane",
		  { "--requests", "2", "--every", "5", "--fault", "kill:r0@10" }, { 0 }, 0, 1, 0,
		  "the second request into the first one's lane, and done; nothing left of the first", nullptr, false, 2 },
		// ... stopped for longer than a timeout, it finds another in its lane as it runs again, and waits
		{ "v2 a requester stopped for 10 s, another waiting for its lane",
		  { "--requests", "2", "--every", "5", "--fault", "stop:r0@10-20" }, { 0 }, 0, 1, 0,
		  "both done: the first admitted again with the tokens it had, three admissions", nullptr, false, 3 },
		{ "v3 the same, two lanes",
		  { "--requests", "2", "--every", "5", "--set", "requests_at_once=2", "--fault", "stop:r0@10-20" }, { 0 }, 0, 1, 0,
		  "both done, each admitted once: the first takes the tokens made meanwhile as it runs again" },
		// ... the only one, stopped while a shard is lost: the nodes wait for it in nothing. They find the shard lost, send
		// a node there and make every token, to the last; it takes them as it runs again
		{ "v4 the requester stopped while a shard is lost and the rest computed",
		  { "--n-gen", "16", "--fault", "stop:r0@6-50", "--fault", "kill:4,13@8" }, { 0 }, 1, 1, 0,
		  "one move, no recomputation, and the last token made before the requester runs again at 50 s", nullptr, false, -1, -1, 50 },
		// ... done: it says so until the coordinator says that every node knows. This one is gone 0.1 s after it heard, before
		// it told a node: the requester tells the next, and nothing is left of the request (Oracle::let_go). (The role is
		// taken over as the run begins, by one node or by two of which one steps down for the other, and again after
		// its requests are done, which the run's count has not)
		{ "v5 the coordinator gone as it hears that the request is done",
		  { "--stages", "4", "--P", "1", "--replication", "2", "--spares", "4", "--requests", "2", "--every", "5", "--fault", "kill:self@after-done#2+0.1" },
		  { 0 }, 0, 1, 1, "both done, nothing recomputed, nothing left of either; the role is taken over again once they are done" },
		// A storage wiped holds nothing: no checkpoint, no shard's weights, no tables. Its node says so of it (Self::storage)
		// and pulls its shard's weights again of a node whose storage holds them, then the tables the layout has it
		// hold. Node 4, back at 12 s, pulls shard 4 while node 13 goes on
		{ "w1 a node's storage wiped: it pulls its shard again", { "--fault", "wipe:4@10-12" }, { 0 }, 0, 1, 0,
		  "nothing recomputed, nothing moved: node 13 goes on while node 4 pulls shard 4" },
		// five of the six nodes whose storage holds shards 6 to 8, both nodes of shards 6 and 7 among them: node 17 alone
		// holds those weights, and all five pull theirs of it (every value kept: they compute up from the start)
		{ "w3 five of a block's six storages wiped: all pull of the one left",
		  { "--fault", "wipe:6,7,8,15,16@5-8" }, { 0 }, 0, 1, 0,
		  "done, nothing recomputed: the weights of shards 6 to 8 come of node 17" },
		// both nodes of shard 4 come back with nothing: no KV cache, no log, no weights. They pull shard 4 of the storages
		// that hold it and compute from the request's first step, what each step takes asked of the logs of the nodes
		// that made or took it (read of their storage for them). No node
		// is stuck, and no attempt begins
		{ "w4 both nodes of a shard wiped at once: they compute up of the others' logs",
		  { "--store", "5", "--set", "checkpoint_copies=0", "--fault", "wipe:4,13@12-12.1" }, { 0 }, 0, 1, 0,
		  "no recomputation, no move: shard 4's nodes pull its weights and compute from the first step, the others' logs read for them" },
		// What a storage holds is held for whoever is to take it, wherever its node is: a node that went to shard 3,
		// stored it and went home again is found by its entry in the roster, which says what its storage holds (eight
		// stages, a shard each, two nodes a shard and four more).
		// The shard's last weights: with nodes 3 and 11 gone and node 19 the coordinator, node 16 goes to shard 3 and
		// pulls them of node 19. Then nodes 19, 0 and 8 are gone, and node 16, started again, is alone on its home shard,
		// 0, and stays there. Node 18 goes to shard 3
		{ "w5 a shard's last weights with a node that pulled them and left, unheard of",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "1", "--start", "160", "--fault", "kill:3,11@10",
		    "--fault", "kill:0,8,19@60", "--fault", "restart:16@60-60.5" }, { 0 }, 2, 2, 0, "node 18 pulls shard 3 of node 16; no recomputation" },
		// ... of a node that stores three shards besides its own: it says all of them (OffLayout). Node 16 goes to shard
		// 3, then to 2, then to 1, as each has no node left but the coordinator there is then (19, 18, 17), and pulls each
		// of that one. Alone on shard 1, it stays; node 8, back on shard 0, goes to shard 3 once node 3 is gone. (Node
		// 17, started again, may say yet that it follows node 19: node 18 steps down for that one, and takes the role again)
		{ "w6 a shard's last weights with a node that pulled two shards more since",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "1", "--start", "290", "--fault", "kill:9,10,11,12,13,14,15@10",
		    "--fault", "restart:17@10-125", "--fault", "restart:8@10-205", "--fault", "restart:3@10-60", "--fault", "kill:19@65", "--fault", "restart:2@80-130",
		    "--fault", "kill:18@160", "--fault", "kill:1@175", "--fault", "kill:3@230" }, { 0 }, 4, 3, 1, "node 8 pulls shard 3 of node 16; no recomputation" },
		// ... a checkpoint of the shard: node 16 alone holds shard 3's. Node 9, which goes there, has the weights of others; no
		// attempt begins for that checkpoint to be the start of, and node 9 computes from the request's first step,
		// what its steps take given of the others' logs
		{ "w7 a shard's checkpoint with a node that left it, unheard of: no attempt begins",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "2", "--start", "60", "--n-gen", "100", "--set", "checkpoint_copies=0",
		    "--set", "checkpoint_every=500", "--fault", "kill:3,10,11,18@5", "--fault", "kill:0,8@100", "--fault",
		    "restart:16@100-100.5" }, { 0 }, 2, 1, 0, "no recomputation: what the node sent to the shard takes is in the logs of the others" },
		// Node 0, its storage wiped, pulls shard 0 of node 1, which is wiped halfway and back in 0.1 s, before it is quiet.
		// Nodes 4 and 8, the shard's others, are killed: the request waits for node 0, and the rest of the weights are
		// with nodes 5 and 9 (Sources::of_its_pieces)
		{ "w8 a node wiped as it gives a shard's weights, and back at once",
		  { "--stages", "4", "--P", "1", "--replication", "2", "--spares", "2", "--store", "2", "--fault", "wipe:0@6-7", "--fault", "wipe:1@8.6-8.7",
		    "--fault", "kill:4,8@9" }, { 0 }, 0, 1, 1, "no recomputation: node 0 pulls the rest of the others that hold it, and its first steps "
		    "take their rows of another node", nullptr, true },
		// A read of a log that fails while the process runs. Two stages of one shard, two nodes each (0, 4 and 1, 3), node 2
		// with the role; no checkpoint. Node 3, of stage 1, is off from 8 s to 12 s:
		// back, its log is shorter than node 1's, and it fills it of node 1 before its weights are loaded. Node 1 holds
		// those steps in its log alone by then, and its first read fails. That storage is no storage to go on with, so
		// it is emptied whole and the process starts again at once, as a node wiped comes back, and pulls shard 1 of
		// node 3, which replays its log and takes of stage 0's nodes what the steps past it take
		{ "w9 a read of a log fails: the storage emptied, the process started again",
		  { "--stages", "2", "--P", "1", "--replication", "2", "--spares", "1", "--store", "1", "--load-ms", "200", "--set", "checkpoint_every=0", "--fault", "restart:3@8-12", "--fault", "unread:1@8" },
		  { 0 }, 0, 1, 0, "no recomputation; node 1 comes back with an empty storage and pulls shard 1, node 3 goes on",
		  nullptr, false, -1, -1, 0, -1, -1, 1 },
	};
	// The real number of shards, 5% of datagrams lost, a hundred shards down to one node and shard 5 lost: a
	// node goes to it; 8 steps, every value kept: no recomputation. (The coordinator's node, the first
	// of the order, is not among those killed. As the run begins nodes after it in the order may take the role too, by
	// what those before them said before they could be spared, each of them having found in the same quarter of a second
	// that it can, and step down for it)
	{
		Scenario q{ "q  320 shards, 5% loss, 100 shards down to one node, a shard lost",
			    { "--stages", "20", "--P", "16", "--replication", "2", "--spares", "0", "--store", "5", "--loss", "0.05", "--n-gen", "6",
			      "--seconds", "300", "--fault", "kill:5@36", "--fault", "kill:325@36" },
			    { 0 }, 1, 1, 2, "one move onto shard 5, no recomputation" };
		const int cl = at_order(0, 640);
		for (int n = 420; n < 520; n++)
			if (n != cl) {
				q.args.push_back("--fault");
				q.args.push_back("kill:" + std::to_string(n) + "@36");
			}
		all.push_back(q);
	}
	// broken on purpose: each must be reported
	const std::vector<Scenario> broken = {
		{ "x2 a node's KV caches changed", { "--fault", "corrupt:4@10" }, {}, -1, -1, 0, "its KV caches are not the reference's", "WRONG" },
		// a timeout no node reaches: the nodes killed are believed to hold what they held, and the coordinator never
		// finds shard 4 lost
		{ "x4 a fault never found", { "--seconds", "120", "--set", "failure_timeout_ms=1e9", "--fault", "kill:4@10", "--fault", "kill:13@10" },
		  {}, -1, -1, 0, "shard 4 lost, never found: no progress", "no progress" },
		// node 4's compute side gives no snapshot from 10 s on: at the next checkpoint step (18) the node asks for one and
		// waits for it for good, the next step's input in its memory; node 13 goes on, and the request is done
		{ "x5 a snapshot never given", { "--fault", "mute:4@10" }, {}, -1, -1, 0, "node 4 begins no step after step 18, with all the next one takes",
		  "a node idle" },
		// node 4's storage loses the logs it was given at 10 s, the node not told: its record says its stage's log is put
		// through a step whose values are neither in its memory nor in its storage
		{ "x6 a log lost by the storage", { "--fault", "forget:4@10" }, {}, -1, -1, 0, "node 4 says it has values of its log it has not",
		  "says it has" },
		// both nodes of shard 4 answer as ever and compute nothing from 10 s on: no fault for the protocol to find, and no
		// step more. Beside them node 5 is started again with an empty storage every 20 s, and pulls and loads its shard;
		// and the requester is stopped: none of it is why the request stands still
		{ "x7 a shard that computes nothing more",
		  { "--seconds", "400", "--fault", "hang:4,13@10", "--fault", "stop:r0@11-390", "--fault", "wipe:5@20-22", "--fault", "wipe:5@40-42", "--fault",
		    "wipe:5@60-62", "--fault", "wipe:5@80-82", "--fault", "wipe:5@100-102", "--fault", "wipe:5@120-122" },
		  {}, -1, -1, 0, "no step after shard 4's last: said in the time a recovery takes", "stands still" },
	};
	all.insert(all.end(), broken.begin(), broken.end());
	int missed = 0;
	std::erase_if(all, [&](const Scenario &s) { return !std::string(s.name).starts_with(base.only); });
	for (const Scenario &s : all) {
		SimulateOptions o = base;
		o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
		if (!parse(o, s.args))
			return 2;
		const RunResult r = run(o, o.seed, false);
		std::string miss;
		if (s.must) {		// broken on purpose: the problem must be there
			bool seen = false;
			for (const std::string &p : r.problems)
				seen = seen || p.find(s.must) != std::string::npos;
			std::println("{:<62} {}", s.name, seen ? "reported" : "MISSED: not reported");
			std::println("      predicted: {} (a problem with \"{}\")", s.says, s.must);
			for (size_t i = 0; i < r.problems.size() && i < 3; i++)
				std::println("      PROBLEM: {}", r.problems[i]);
			missed += !seen;
			continue;
		}
		if (r.recomputations != (uint64_t)s.recomputations)
			miss += std::format(" recomputations {} (predicted {})", r.recomputations, s.recomputations);
		if (s.moves >= 0 && (int)r.moves != s.moves)
			miss += std::format(" moves {} (predicted {})", r.moves, s.moves);
		if (s.take_overs >= 0 && ((int)r.take_overs < s.take_overs || (int)r.take_overs > s.take_overs + s.race))
			miss += std::format(" take-overs {} (predicted {}{})", r.take_overs, s.take_overs,
					    s.race ? std::format(" to {}", s.take_overs + s.race) : "");
		if ((r.rows_remote > 0) != s.rows_remote)
			miss += std::format(" rows from another node in {} steps", r.rows_remote);
		if (const uint64_t want = s.admissions >= 0 ? (uint64_t)s.admissions : (uint64_t)o.requests; s.admissions != -2 && r.admissions != want)
			miss += std::format(" admissions {} (predicted {})", r.admissions, want);
		if (s.completed >= 0 && r.checkpoints_completed != (uint64_t)s.completed)
			miss += std::format(" checkpoints completed {} (predicted {})", r.checkpoints_completed, s.completed);
		if (s.made_by > 0 && !(r.made > 0 && r.made < s.made_by))
			miss += std::format(" the last token made at {:.1f} s (predicted before {:.1f})", r.made, s.made_by);
		if (s.replayed >= 0 && r.replayed < (uint64_t)s.replayed)
			miss += std::format(" steps replayed {} (predicted {} at least)", r.replayed, s.replayed);
		if (s.taken_back >= 0 && r.taken_back != (uint64_t)s.taken_back)
			miss += std::format(" KV caches taken back {} (predicted {})", r.taken_back, s.taken_back);
		if (s.emptied >= 0 && r.emptied != (uint64_t)s.emptied)
			miss += std::format(" storages emptied {} (predicted {})", r.emptied, s.emptied);
		if ((r.steps_held_back > 0) != s.held_back)
			miss += std::format(" steps held back by a storage {} (predicted {})", r.steps_held_back, s.held_back ? "some" : "none");
		if (!r.done)
			miss += " not done";
		if (!r.ok)
			miss += " problems";
		std::println("{:<62} {}", s.name, miss.empty() ? "as predicted" : "MISSED:" + miss);
		std::println("      measured: done {:d}, pause {:.2f} s, first {:.2f} s, total {:.2f} s, recomputations {}, moves {}, take-overs {}, "
			     "checkpoints completed {}{}{}{}{}{}{}",
			     r.done, r.pause, r.first, r.total, r.recomputations, r.moves, r.take_overs, r.checkpoints_completed,
			     r.rows_remote ? std::format(", rows from another node in {} steps", r.rows_remote) : "",
			     s.made_by > 0 ? std::format(", the last token made at {:.2f} s", r.made) : "",
			     s.replayed >= 0 ? std::format(", steps replayed {}", r.replayed) : "",
			     s.taken_back >= 0 ? std::format(", KV caches taken back {}", r.taken_back) : "",
			     s.emptied >= 0 ? std::format(", storages emptied {}", r.emptied) : "",
			     s.held_back ? std::format(", steps held back {}, steps not written {}", r.steps_held_back, r.steps_unwritten) : "");
		std::println("      predicted: {}", s.says);
		for (const std::string &p : r.problems)
			std::println("      PROBLEM: {}", p);
		missed += !miss.empty();
	}
	std::println("{} scenarios, {} not as predicted", all.size(), missed);
	return missed ? 1 : 0;
}

}	// namespace simulator
