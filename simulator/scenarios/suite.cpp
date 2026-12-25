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
// order, the greatest id, that can be spared (Node::spare: a node of its shard with a lower id keeps up with it): node 21
// (shard 3's third), which the first request's requester takes as it. It takes the role (one take-over, counted), leaves
// its shard to the others, and holds the role from then on, between the requests too. The requests go one after another,
// or at once (the last ones). A prompt of 20 tokens, three chunks (steps 0 - 2), and 40 tokens: steps 0 - 41; the faults fall at
// 10 s, some ten tokens in. The settings' defaults: a checkpoint at step 2 and every 16 steps after; the values of a step
// kept while it is above the low watermark less 16.
//
// What follows from them. A node killed whose shard has another goes unnoticed but for its values asked of others. A
// shard lost (every node of it failed) is found by the coordinator a timeout after it asks its nodes and hears nothing;
// once it has heard from every node or taken it as absent, it wishes a node that can leave its shard (one of a shard
// another node of which is as far on: Node::leave_ok) onto it, preferring one whose storage holds it: one move. That node
// takes the attempt's start, the empty KV cache, and computes from the values kept: 10 s in, every value since step 0 is
// kept, so nothing is recomputed. Fewer values kept (retention_steps 2), the shard is stalled and the coordinator
// recomputes, from the newest checkpoint every shard's believed nodes hold: none of the shard lost is held by anyone (a
// node stores its own), so from the start. A coordinator heard of by nobody for a timeout is taken over by the first
// node of the order that can be spared, each one before it absent, or heard and unable to: node 20 if it is up; a
// coordinator that hears one before it in the order steps down. The pauses are measured, not predicted.
struct Scenario {
	const char *name;
	std::vector<std::string> args;
	std::vector<uint32_t> attempts;	// the greatest attempt begun of each request at the end (one: of every request)
	int moves;			// nodes wished onto another shard that went (-1: not predicted)
	int take_overs;			// the coordinator's role taken, the first time included (-1: not predicted)
	int race;			// ... and up to this many more: nodes that can take the role over at the same time both
					// may, the later in the order stepping down as it hears the other
	const char *says;
	const char *must = nullptr;	// broken on purpose: a problem with this in it must be reported
	bool rows_remote = false;	// a node of stage 0 has a step's rows from another node (it does not hold the tables)
	int admissions = -1;		// requests admitted into a lane (-1: each once; -2: not predicted)
	int completed = -1;		// checkpoints completed, of every request (-1: not predicted)
	double made_by = 0;		// the last token made by then, whoever is there to take it; s of the run (0: not predicted)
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
		// node 4 restarts at 10 s (its process new, its storage kept; loads of 0.2 s), takes node 13's KV cache (a
		// snapshot of it, packed by node 13), and has it before node 13 is killed at 13 s
		{ "b4 a node restarted takes its shard's KV cache, then the shard's other node killed",
		  { "--load-ms", "200", "--fault", "restart:4@10-10.5", "--fault", "kill:13@13" }, { 0 }, 0, 1, 0,
		  "nothing recomputed: node 4 caught up from node 13 before node 13 was killed" },
		// the fewest nodes a request can do with, one of them left behind. 19 nodes: two a shard and one more, which
		// holds the role. One step's values kept and no checkpoint: node 4, restarted at 10 s, is left behind, past the
		// retention. At 30 s one node of every other shard is killed, at 45 s the coordinator: ten nodes left, one a
		// shard and shard 4's second. One of shard 4's two takes the role over: the one that can be spared (Node::spare)
		{ "b5 ten nodes left, the coordinator killed: the role taken over by one of shard 4's two",
		  { "--spares", "1", "--n-gen", "60", "--set", "retention_steps=1", "--set", "checkpoint_every=0", "--fault", "restart:4@10-11",
		    "--fault", "kill:9@30", "--fault", "kill:10@30", "--fault", "kill:11@30", "--fault", "kill:12@30", "--fault", "kill:14@30",
		    "--fault", "kill:15@30", "--fault", "kill:16@30", "--fault", "kill:17@30", "--fault", "kill:c@45" },
		  { 0 }, 0, 2, 1, "no recomputation, no move; node 4 took node 13's KV cache, keeps up, and node 13 takes the role over" },
		// node 4 stays behind and computes no more: it is the one that can be spared, any node that ranks before it there
		{ "b6 the same, without catching up",
		  { "--spares", "1", "--n-gen", "60", "--set", "retention_steps=1", "--set", "checkpoint_every=0", "--set", "catch_up=0",
		    "--fault", "restart:4@10-11", "--fault", "kill:9@30", "--fault", "kill:10@30", "--fault", "kill:11@30", "--fault", "kill:12@30",
		    "--fault", "kill:14@30", "--fault", "kill:15@30", "--fault", "kill:16@30", "--fault", "kill:17@30", "--fault", "kill:c@45" },
		  { 0 }, 0, 2, 1, "no recomputation, no move; node 4, left behind, takes the role over" },
		// Two stages of one shard: a step of stage 0 takes tokens alone, which are kept for good. Node 4, started again with
		// no KV cache of its shard to take, computes from the request's first step; node 0, its shard's other node, is
		// killed while node 4 is far behind the low watermark, past the retention. It goes on all the same
		// (Graph::goes_on): what it takes is there, and what stage 1 waits for it makes
		{ "b7 one shard a stage: a node of stage 0, left behind, is all its shard keeps",
		  { "--stages", "2", "--P", "1", "--replication", "2", "--spares", "1", "--store", "1", "--n-gen", "200", "--set", "catch_up=0",
		    "--fault", "restart:4@8-9", "--fault", "kill:0@26" },
		  { 0 }, 0, 1, 0, "no recomputation, no move: node 4 comes up by computing, and stage 1 waits for it" },
		// ... and one whose shard no node can bring farther. Nodes 5 (shard 1) and 6 (shard 2) start again and take their
		// shards' KV caches after step 18, whose values they did not make; the nodes that did are killed. Node 10 (shard
		// 2), stopped a step behind, lacks what stage 1 handed on of it: stuck. Shard 3, cut off from shard 2 meanwhile,
		// lacks what stage 2 is to hand on of it: node 6 is past the step and node 10 comes to it no more
		// (Graph::to_make), so it is stuck as well, all of the shard
		{ "b8 a shard's one node past a step without its values, the other stuck before it",
		  { "--stages", "4", "--P", "1", "--replication", "3", "--spares", "0", "--store", "1", "--n-gen", "40", "--fault", "stop:10@11.31-60.91", "--fault",
		    "cut:3,7|2,6,10@12.36-65.91", "--fault", "restart:5@17.91-18.91", "--fault", "restart:6@17.91-18.91", "--fault", "kill:1,9,2@50.91" },
		  { 1 }, 0, 1, 1, "one recomputation: shard 3 says it is stuck once node 10 does" },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, { 0 }, 1, 1, 0,
		  "one move onto shard 4 (a node that stores it: 3, 12, 5 or 14); it takes the empty KV cache and computes from the "
		  "values kept: no recomputation" },
		{ "c2 the same, two steps' values kept",
		  { "--set", "retention_steps=2", "--fault", "kill:4@10", "--fault", "kill:13@10" }, { 1 }, 1, 1, 0,
		  "shard 4 stalled once its nodes are absent: one recomputation, from the start (shard 4's checkpoints went with "
		  "its nodes), and one move" },
		// node 13 stopped from 5 s, at step 3 or so; node 4 goes on, past the checkpoint at 18, and is killed at 39 s.
		// Node 13 runs again at 40 s with its KV cache of step 3, whose next step's values are gone; once node 4 is taken as
		// absent the shard is stalled, and the newest checkpoint every shard's believed nodes hold is step 2's (node 13
		// stored it): one recomputation, from it
		{ "c4 a node stopped in a step, its shard's other killed",
		  { "--fault", "stop:13@5-40", "--fault", "kill:4@39" }, { 1 }, 0, 1, 0,
		  "one recomputation, from X(·, 2), node 13 reading its own; no move" },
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
		// one node of every other shard. The coordinator takes them as absent and wishes a node of shard 0, 1 or 2 onto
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
		// the coordinator takes shard 4's nodes as absent (it does not hear them; they hear the others) and wishes a
		// node onto shard 4, which catches up from them. They take the coordinator as absent too, but neither takes the
		// role over: they hear the others, who hear it; and node 4 is its shard's lowest, and nodes 14 - 17, before node 13
		// in the order, can be spared
		{ "i  the coordinator cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|c@10-28" }, { 0 }, 1, 1, 0,
		  "one move onto shard 4; no recomputation; no take-over" },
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
		  "the new coordinator takes shard 4's nodes as absent and wishes a node onto it: one move, no recomputation" },
		// a wrong judgement: the coordinator's node stopped for longer than a timeout is taken as absent, and another
		// takes its role over; when it runs again, the other steps down
		{ "o  the coordinator's node stopped for 10 s: two coordinators, one steps down", { "--fault", "stop:c@10-20" }, { 0 }, 0, 2, 0,
		  "no recomputation, no move; the other coordinator steps down at 20 s" },
		{ "o2 the coordinator's node stopped for 15 s, a shard lost",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "stop:c@10-25" }, { 0 }, 1, 2, 0,
		  "the other coordinator's move onto shard 4, no recomputation; it steps down at 25 s" },
		{ "p  a prompt of 40 chunks, no fault", { "--prompt", "320" }, { 0 }, 0, 1, 0, "done" },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" }, { 0 }, 0, 1, 0,
		  "no recomputation: the other node of the shard computes the same chunks" },
		{ "p3 a shard lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" }, { 0 }, 1, 1, 0,
		  "one move; the prompt's values are kept (the low watermark is low): no recomputation" },
		// node 16 killed, then what node 7 (shard 7's only node) sends to the nodes it needs values from, and to the
		// coordinator, lost; what they send it arrives. The coordinator takes it as absent and wishes a node that stores
		// shard 7 onto it (6, 15, 8 or 17); node 7, though up, gives nothing
		{ "r  one way: shard 7's only node's messages lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, { 0 }, 1, 1, 0,
		  "one move onto shard 7, no recomputation" },
		// ---- requests at once, two lanes (--every S: each starts S seconds after the one before, done or not)
		{ "u1 two requests at once, no fault", { "--requests", "2", "--every", "0", "--set", "requests_at_once=2" }, { 0 }, 0, 1, 0,
		  "both done" },
		{ "u2 three requests at once, two lanes", { "--requests", "3", "--every", "0", "--set", "requests_at_once=2" }, { 0 }, 0, 1, 0,
		  "all done: the third admitted once one before it is done" },
		{ "u3 two at once, a node of shard 4 killed",
		  { "--requests", "2", "--every", "0", "--set", "requests_at_once=2", "--fault", "kill:4@10" }, { 0 }, 0, 1, 0,
		  "nothing recomputed, nothing moved: node 13 goes on with both" },
		// a node moved starts no step meanwhile, in either lane, and leaves as both let it (Node::leave_ok); the values of both
		// requests are kept
		{ "u4 two at once, both nodes of a shard killed",
		  { "--requests", "2", "--every", "0", "--set", "requests_at_once=2", "--fault", "kill:4@10", "--fault", "kill:13@10" }, { 0 }, 1, 1, 0,
		  "one move onto shard 4, for both; no recomputation" },
		{ "u5 the same, two steps' values kept",
		  { "--requests", "2", "--every", "0", "--set", "requests_at_once=2", "--set", "retention_steps=2", "--fault", "kill:4@10", "--fault",
		    "kill:13@10" }, { 1 }, 1, 1, 0, "shard 4 stalled in both: one recomputation of each, one move" },
		// (the requests come once the nodes have a coordinator, node 21)
		{ "u6 two at once, the coordinator's node killed",
		  { "--requests", "2", "--start", "6", "--every", "0", "--set", "requests_at_once=2", "--fault", "kill:c@15" }, { 0 }, 0, 2, 0,
		  "no recomputation, no move: a node takes the role over, of both" },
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
		// a node there, begin the attempt and make every token, to the last; it takes them as it runs again
		{ "v4 the requester stopped while a shard is lost and the rest computed",
		  { "--n-gen", "16", "--set", "retention_steps=2", "--fault", "stop:r0@6-50", "--fault", "kill:4,13@8" }, { 1 }, 1, 1, 0,
		  "one recomputation, one move, and the last token made before the requester runs again at 50 s", nullptr, false, -1, -1, 50 },
		// ... done: it says so until the coordinator says that every node knows. This one is gone 0.1 s after it heard, before
		// it told a node: the requester tells the next, and nothing is left of the request (Oracle::let_go)
		{ "v5 the coordinator gone as it hears that the request is done",
		  { "--stages", "4", "--P", "1", "--replication", "2", "--spares", "4", "--requests", "2", "--every", "5", "--fault", "kill:self@after-done#2+0.1" },
		  { 0 }, 0, 2, 0, "both done, nothing recomputed, the role taken over once more, nothing left of either" },
		// A storage wiped holds nothing: no checkpoint, no shard's weights, no tables. Its node says so of it (Self::storage)
		// and pulls its shard's weights again of a node whose storage holds them, then the tables the layout has it
		// hold. Node 4, back at 12 s, pulls shard 4 while node 13 goes on
		{ "w1 a node's storage wiped: it pulls its shard again", { "--fault", "wipe:4@10-12" }, { 0 }, 0, 1, 0,
		  "nothing recomputed, nothing moved: node 13 goes on while node 4 pulls shard 4" },
		// ... a node of stage 0, which reads the tables: back, it holds none, and takes each step's rows of a node that
		// does until it has pulled the tables too; from then it reads its rows of its own storage (200 tokens: the request
		// goes on until it computes again)
		{ "w2 a node of stage 0 wiped: its rows of another node until its tables are back",
		  { "--n-gen", "200", "--fault", "wipe:0@10-12" }, { 0 }, 0, 1, 0, "nothing recomputed; node 0's first steps take their rows of another node",
		  nullptr, true },
		// five of the six nodes whose storage holds shards 6 to 8, both nodes of shards 6 and 7 among them: node 17 alone
		// holds those weights, and all five pull theirs of it (every value kept: they compute up from the start)
		{ "w3 five of a block's six storages wiped: all pull of the one left",
		  { "--set", "retention_steps=64", "--fault", "wipe:6,7,8,15,16@5-8" }, { 0 }, 0, 1, 0,
		  "done, nothing recomputed: the weights of shards 6 to 8 come of node 17" },
		// both nodes of shard 4 lose their KV caches; the coordinator sees the shard stalled and asks what each storage
		// holds, and both storages, which said they hold step 2's checkpoint of it, are wiped before it begins the
		// attempt, from step 2, a poll period after it asked: so late that its polls, which go round the nodes meanwhile, do
		// not come to them again. Nobody can start there: a second attempt, from the start. The wipe counts as after the
		// first (Oracle::start_gone)
		{ "w4 a stalled shard's storages wiped as the coordinator asks what they hold",
		  { "--store", "5", "--set", "checkpoint_copies=0", "--set", "retention_steps=2", "--fault", "restart:4@12-12.1", "--fault", "restart:13@12-12.1",
		    "--fault", "wipe:mates@before-recompute+0.9-0.92" }, { 2 }, 0, 1, 0,
		  "two recomputations: from step 2, which is gone, then from the start" },
		// What the coordinator counts as held is held for whoever is to take it, wherever that is: a node that was sent to
		// shard 3, stored it and went home again is no node the next one sent there hears of itself (eight stages, a
		// shard each, two nodes a shard and four more; Coordinator::storing_for).
		// The shard's last weights: node 8 pulled them of node 19, which is gone; the coordinator since, node 17, is at
		// stage 1, and never heard that node 8 was on shard 3
		{ "w5 a shard's last weights with a node that pulled them and left, unheard of",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "1", "--start", "160", "--fault", "kill:3,9,10,11,12,18@10",
		    "--fault", "kill:0,16,19@60", "--fault", "restart:8@60-60.5" }, { 0 }, 2, 2, 0, "node 13 pulls shard 3 of node 8; no recomputation" },
		// ... of a node that stores three shards besides its own: it says all of them (OffLayout)
		{ "w6 a shard's last weights with a node that pulled two shards more since",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "1", "--start", "210", "--fault", "kill:11@10",
		    "--fault", "restart:3@10-60", "--fault", "kill:19@65", "--fault", "kill:10@80", "--fault", "restart:2@80-130", "--fault", "kill:18@135",
		    "--fault", "kill:1,9@150", "--fault", "kill:3@200" }, { 0 }, 4, 3, 0, "a node pulls shard 3 of node 8; no recomputation" },
		// ... the attempt's start: node 8 alone holds shard 3's checkpoint of it. Node 9, sent there, has the weights of
		// others and takes the start of node 8, and the attempt that begins with it is the only one
		{ "w7 a shard's start with a node that left it, unheard of",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "2", "--start", "60", "--n-gen", "100", "--set", "checkpoint_copies=0",
		    "--set", "retention_steps=2", "--set", "checkpoint_every=500", "--fault", "kill:3,10,11,18@5", "--fault", "kill:0@100", "--fault",
		    "restart:8@100-100.5" }, { 1 }, 2, 1, 0, "one recomputation, from step 2, which node 9 takes of node 8" },
		// Node 0, its storage wiped, pulls shard 0 of node 1, which is wiped halfway and back in 0.1 s, before it is quiet.
		// Nodes 4 and 8, the shard's others, are killed: the request waits for node 0, and the rest of the weights are
		// with nodes 5 and 9 (Sources::of_its_pieces)
		{ "w8 a node wiped as it gives a shard's weights, and back at once",
		  { "--stages", "4", "--P", "1", "--replication", "2", "--spares", "2", "--store", "2", "--fault", "wipe:0@6-7", "--fault", "wipe:1@8.6-8.7",
		    "--fault", "kill:4,8@9" }, { 0 }, 0, 1, 1, "no recomputation: node 0 pulls the rest of the others that hold it, and its first steps "
		    "take their rows of another node", nullptr, true },
	};
	// The real number of shards, 5% of datagrams lost, a hundred shards down to one node and shard 5 lost: the
	// coordinator wishes a node onto it; 8 steps, every value kept: no recomputation. (The coordinator's node, the first
	// of the order, is not among those killed)
	{
		Scenario q{ "q  320 shards, 5% loss, 100 shards down to one node, a shard lost",
			    { "--stages", "20", "--P", "16", "--replication", "2", "--spares", "0", "--store", "5", "--loss", "0.05", "--n-gen", "6",
			      "--seconds", "300", "--fault", "kill:5@36", "--fault", "kill:325@36" },
			    { 0 }, 1, 1, 0, "one move onto shard 5, no recomputation" };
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
		for (const auto &[k, a] : r.attempts) {
			const uint32_t want = s.attempts.size() == 1 ? s.attempts[0] : s.attempts.at(k - 1);
			if (a != want)
				miss += std::format(" request {} attempt {} (predicted {})", k, a, want);
		}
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
		if (!r.done)
			miss += " not done";
		if (!r.ok)
			miss += " problems";
		std::println("{:<62} {}", s.name, miss.empty() ? "as predicted" : "MISSED:" + miss);
		std::println("      measured: done {:d}, pause {:.2f} s, first {:.2f} s, total {:.2f} s, recomputations {}, moves {}, take-overs {}, "
			     "checkpoints completed {}{}{}",
			     r.done, r.pause, r.first, r.total, r.recomputations, r.moves, r.take_overs, r.checkpoints_completed,
			     r.rows_remote ? std::format(", rows from another node in {} steps", r.rows_remote) : "",
			     s.made_by > 0 ? std::format(", the last token made at {:.2f} s", r.made) : "");
		std::println("      predicted: {}", s.says);
		for (const std::string &p : r.problems)
			std::println("      PROBLEM: {}", p);
		missed += !miss.empty();
	}
	std::println("{} scenarios, {} not as predicted", all.size(), missed);
	return missed ? 1 : 0;
}

}	// namespace simulator
