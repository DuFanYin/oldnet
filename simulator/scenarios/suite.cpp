// simulate's scenarios (--suite).
#include <cmath>
#include <cstdio>
#include <format>
#include <print>

#include "protocol/base/names.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "simulator/scenarios/suite.h"

using namespace protocol;

namespace simulator {

// The scenarios, each with what must come of it, written down before the run; and the simulation's checks broken on
// purpose, each with the problem it must report (so that a check that stops seeing what it is for is found out).
//
// The layout: 3 stages of 3 shards, 22 nodes on their home shards (n % 9): shards 0 - 3 have three nodes each (n, n + 9,
// n + 18), shards 4 - 8 two (n, n + 9). Each node stores the shards of its home's block of three (homes 3 - 5 store
// shards 3 - 5); the nodes that store a shard of stage 0 hold the tables. Requester i speaks to the nodes from node i on,
// as many as it counts on, and to the next where one does not answer; whichever a requester comes to takes its request and
// tells it on, and every node computes the requests one at a time in the order of their numbers. A prompt of 20 tokens, three chunks (steps 0 - 2), and 40 tokens: steps 0 - 41; the faults fall at
// 10 s, some ten tokens in.
//
// What follows from them. A node killed whose shard has another goes unnoticed but for its values asked of others. A
// shard lost (every node of it failed) is found by each node a timeout after anyone heard one of its nodes last; one that
// can leave its shard (shard_to_fill) goes to it, before others one whose storage holds it: one move, at once. That node
// computes from the empty KV cache: what each of its steps takes is in the logs of the nodes that made or took it, its
// own among them when it is of the shard's stage (it replays that log), so no other node goes back: in memory a node
// has the values of the step it computes and of the one after alone. A node that lost its KV cache replays its own log,
// and no other node lets anything go for it. The pauses are measured, not predicted.
//
// A fault that is to fall once a request is made, or before it is, has its time of the run's own pace, not of a number of
// seconds that suits the settings' defaults: of when the first request's last token is to be made at the latest
// (made_within, run/build.h: as far over what its steps are to take as the oracle lets them be, whatever is switched
// off), and so have the times that follow from it (Timed).
struct Timed {
	std::vector<std::string> args;	// more of the scenario's arguments
	double made_by = 0;		// as Scenario::made_by
};
struct Scenario {
	const char *name;
	std::vector<std::string> args;
	int moves;			// nodes that went to another shard, one with no node on it (-1: not predicted)
	const char *says;
	const char *must = nullptr;	// broken on purpose: a problem with this in it must be reported
	bool rows_remote = false;	// a node of stage 0 has a step's rows from another node (it does not hold the tables)
	double made_by = 0;		// the last token made by then, whoever is there to take it; s of the run (0: not predicted)
	int replayed = -1;		// steps begun of a node's own log, at least (-1: not predicted)
	// KV caches a process let go of or took back while its request went on (-1: not predicted)
	int taken_back = -1;
	int emptied = -1;		// storages emptied as their own process asked (-1: not predicted)
	bool held_back = false;		// steps the nodes' storages held back: some (else none)
	int evicted = 0;		// times the nodes went from a request to one before it (-1: not predicted)
	// what follows from the run's pace: `made`, the second of the run by which the first request's last token is to be
	// made, and `within`, how long after its start that is (none: nothing)
	Timed (*timed)(double made, double within) = nullptr;
	int seeds = 1;			// run with so many seeds, from the one given on: the prediction is of each
	// What the protocol is known to do against the prediction and has yet to mend: a run whose one miss has this in it
	// is said to be owed, and is not counted as not as predicted; any other miss of it is. The scenarios that owe are
	// counted at the end, a list that is only to shrink
	const char *owed = nullptr;
	// the first request's last token made by then; s of the run (0: not predicted): what a scenario stands on whose
	// fault is to fall once that request is made, at a time written down
	double first_made_by = 0;
	bool rows_failed = false;	// reads of a step's rows that failed: some (else none)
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
		{ "a  no fault", {}, 0, "done, no move" },
		{ "b1 a node of shard 4 killed", { "--fault", "kill:4@10" }, 0, "nothing moved: node 13 goes on" },
		{ "b3 a node of shard 0 killed", { "--fault", "kill:0@10" }, 0, "the same: shard 0 is not special" },
		// the fewest nodes a request can do with, one of them started again. 19 nodes: two a shard and one more, which
		// is shard 0's third. Node 4, restarted at 10 s, replays its log and is level with node 13 again. At 30 s one node of
		// every other shard is killed, at 45 s node 18: ten nodes left, one a shard and shard 4's second. Node 4, its shard's
		// lowest, never leaves, and goes on as its shard's only node
		{ "b6 ten nodes left, the node that started again stays",
		  { "--spares", "1", "--n-gen", "60",
		    "--fault", "restart:4@10-11", "--fault", "kill:9@30", "--fault", "kill:10@30", "--fault", "kill:11@30", "--fault", "kill:12@30",
		    "--fault", "kill:14@30", "--fault", "kill:15@30", "--fault", "kill:16@30", "--fault", "kill:17@30", "--fault", "kill:18@45" },
		  0, "no move; node 4 stays on shard 4" },
		// Two stages of one shard: a step of stage 0 takes tokens alone, which are kept for good. Node 4, started again with
		// no KV cache of its shard to take, computes from the request's first step; node 0, its shard's other node, is
		// killed while node 4 is far behind. It goes on all the same: what it takes is there, and what stage 1 waits for
		// it makes
		{ "b7 one shard a stage: a node of stage 0, left behind, is all its shard keeps",
		  { "--stages", "2", "--P", "1", "--replication", "2", "--spares", "1", "--store", "1", "--n-gen", "200",
		    "--fault", "restart:2@8-9", "--fault", "kill:0@26" },
		  0, "no move: node 2 comes up by computing, and stage 1 waits for it" },
		// A node that lost its KV cache replays its own log. Node 13, started again at 11 s, has in its storage what each
		// of its steps took of others, reads it ahead of the step it computes and asks no one; past its log's end it goes
		// on by the steps the others have made since, what they take asked of the logs that hold it. No other node lets a
		// KV cache go for it
		{ "b8 a node of shard 4 started again: it replays its log",
		  { "--fault", "restart:13@10-11" }, 0,
		  "no move: node 13 replays the steps its log holds; no other node's KV cache goes back", nullptr, false, 0,
		  5, 0 },
		// ... its shard's only node: every other node waits for it
		{ "b9 the only node of shard 4 started again: it replays its log",
		  { "--fault", "kill:13@5", "--fault", "restart:4@10-11" }, 0,
		  "no move: node 4 replays the steps its log holds while the others wait for it", nullptr, false, 0, 5, 0 },
		// A node fills its log of its stage's nodes. Two stages of two shards, a node a shard and two more: node 3, shard
		// 3's only node, is killed at 8 s, and node 4 goes to shard 3 from stage 0: it has no log of stage 1. While
		// it pulls and loads shard 3's weights it asks node 2, on stage 1's other shard, for what each step node 2's
		// log holds took (the sums; what stage 0 handed on is in its own log of stage 0), and then replays those steps
		// from its own storage, asking no one
		{ "b10 a shard's only node killed, a node of another stage goes to it: it fills its log of its stage's other shard",
		  { "--stages", "2", "--P", "2", "--replication", "1", "--spares", "2", "--store", "2", "--n-gen", "40",
		    "--set", "verify=1", "--fault", "kill:3@8" },
		  1, "one move: node 4 replays the steps node 2's log holds; no KV cache goes back but its own of shard 0", nullptr,
		  false, 0, 5, 1 },
		// ... and a node back late: node 13 is off from 10 s to 20 s, and its log ends ten seconds of steps before those of
		// its stage's nodes. It replays its own log and fills the rest of theirs meanwhile
		{ "b11 a node of shard 4 started again late: it fills its log of its stage's nodes",
		  { "--fault", "restart:13@10-20" }, 0,
		  "no move: node 13 replays its own log and what it filled of the others'; no other node's KV cache goes back", nullptr,
		  false, 0, 12, 0 },
		// A storage slower than the steps' values come: 0.5 MB/s, and a prompt of 64 chunks, which stage 0 has whole from
		// the start. A node begins no step while two before it are not written, so its memory holds no more of them than
		// the budget counts (Node::held_most), and the steps go as fast as the storages write
		{ "b12 a prompt of 64 chunks, storages slower than the steps: the steps wait for them",
		  { "--prompt", "512", "--n-gen", "8", "--storage-mbs", "0.5", "--set", "verify=1", "--seconds", "600" }, 0,
		  "done, no move; no node holds more than two steps' values its storage has not written", nullptr, false, 0, -1, -1,
		  -1, true },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1,
		  "one move onto shard 4 (a node that stores it: 3, 12, 5 or 14), of shard 4's stage: it replays that stage's log in its "
		  "own storage" },
		// node 13 stopped from 5 s, at step 3 or so; node 4 goes on, and is killed at 39 s. Node 13 runs again at 40 s
		// with its KV cache of step 3: what its next steps take is in no memory by then, and in the logs of the stage
		// before's nodes and of its own stage's, which give it of their storage. It computes up step by step, and the
		// others wait for it
		{ "c4 a node stopped in a step, its shard's other killed",
		  { "--fault", "stop:13@5-40", "--fault", "kill:4@39" }, 0,
		  "no move: node 13 computes up from step 3, what its steps take given of the others' logs" },
		// the prompt of 320 tokens (40 chunks); shard 4's nodes killed at 1 s, before stage 1's first step: every
		// value is kept, and the node moved there goes on from the empty KV cache
		{ "c5 a shard lost at the start of a long prompt",
		  { "--prompt", "320", "--fault", "kill:4@1", "--fault", "kill:13@1" }, 1,
		  "the node moved takes the empty KV cache, every value after it kept" },
		{ "d  the three nodes of shard 0 killed", { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" },
		  1, "as c: a node that stores shard 0 (and so holds the tables) moves onto it" },
		// a cut shorter than a timeout: no node is taken as absent (a node first asked once it is no longer heard)
		{ "e1 cut in halves for 3 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" }, 0,
		  "nothing changes but the pause: both halves have every shard" },
		// each half has every shard: nothing stalls, no shard is without a node
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, 0,
		  "no move" },
		// the requester's side lacks shard 4: its nodes are on the other side, with one node of every other shard. A node of shard 0, 1 or 2 goes to
		// shard 4 (none on its side that stores it can leave), whose weights it pulls of nodes 12 and 14; every value is
		// kept, so nothing stalls
		{ "e4 the requester's side lacks shard 4 for 26 s", { "--fault", "cut:0-8,13@10-36" }, 1,
		  "one move" },
		// stage 1's shard 3 cannot reach stage 0: its input is asked of the nodes that hold it (the other shards of
		// stage 1 took it) or waits for the heal. Nothing is lost, nothing stalls
		{ "f  shard 3's nodes severed from stage 0's for 18 s", { "--fault", "cut:3,12|0-2,9-11,18-20@10-28" }, 0,
		  "no move" },
		{ "g  a node of shard 0 killed, then a shard lost", { "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" },
		  1, "as c" },
		// ten nodes left: shard 7 lost, every shard but 0 down to one node. Shard 0's
		// node that can leave goes to shard 7, its weights pulled of the nodes left that store it (6 and 8)
		{ "h  ten nodes left, two of them on shard 0",
		  { "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault", "kill:12@10", "--fault", "kill:13@10",
		    "--fault", "kill:14@10", "--fault", "kill:15@10", "--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10",
		    "--fault", "kill:19@10", "--fault", "kill:20@10" },
		  1, "one move onto shard 7, its weights pulled" },
		// shard 0 lost, and with it every node of stage 0 that could leave its shard: the node moved onto shard 0 is one
		// of stages 1 and 2, which stores no shard of stage 0 and so holds no tables. It pulls shard 0's weights of
		// nodes 1 and 2, and each step's rows of the tables come from them
		{ "j  shard 0 lost, the node moved without the tables",
		  { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10", "--fault", "kill:10@10", "--fault", "kill:19@10",
		    "--fault", "kill:11@10", "--fault", "kill:20@10" },
		  1, "as h: its weights pulled; then every step of shard 0 with its rows from another node", nullptr, true },
		// node 21 does not hear shard 4's nodes; but the others do, and tell each other so: no node goes to shard 4, which
		// has two
		{ "i  node 21 cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|21@10-28" }, 0, "no move" },
		{ "k  two requests, no fault", { "--requests", "2" }, 0, "both done, one after the other" },
		{ "l  two requests, both nodes of a shard killed in the first",
		  { "--requests", "2", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1, "as c; the second request on the nodes left" },
		{ "l2 three requests, two shards lost at once in the first",
		  { "--requests", "3", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:8@10", "--fault", "kill:17@10" }, 2, "two moves" },
		{ "p  a prompt of 40 chunks, no fault", { "--prompt", "320" }, 0, "done" },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" }, 0,
		  "the other node of the shard computes the same chunks" },
		{ "p3 a shard lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" }, 1,
		  "one move onto shard 4, which computes the prompt from its start" },
		// node 16 killed, then what node 7 (shard 7's only node) sends to the nodes it needs values from, and to
		// node 21, lost; what they send it arrives. Others hear it still (nodes 6 and 15 of its stage among them) and
		// tell so: no node goes to shard 7. What it makes comes by those that hear it
		{ "r  one way: shard 7's only node's messages lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, 0,
		  "no move" },
		// ---- requests one after another (--every S: each starts S seconds after the one before, done or not)
		{ "u1 three requests at once, no fault", { "--requests", "3", "--every", "0" }, 0,
		  "all done, one after another, in the order of their numbers; a node may begin with one before it hears of the first",
		  nullptr, false, 0, -1, -1, -1, false, -1 },
		{ "u3 two at once, a node of shard 4 killed", { "--requests", "2", "--every", "0", "--fault", "kill:4@10" }, 0,
		  "nothing moved: node 13 goes on with the first, and with the second", nullptr, false, 0, -1, -1, -1, false, -1 },
		{ "u4 two at once, both nodes of a shard killed",
		  { "--requests", "2", "--every", "0", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1,
		  "one move onto shard 4, which serves the second request too", nullptr, false, 0, -1, -1, -1, false, -1 },
		// the first request's requester is not heard from 10 s on: nothing goes by it. The first is computed to its last token,
		// then the second; its requester takes the tokens as it is heard again at 60 s
		{ "u8 a requester cut off for 50 s, another request queued behind its own",
		  { "--requests", "2", "--every", "5", "--fault", "cut:r0@10-60" }, 0,
		  "both done, the first computed first: no node leaves it for the second" },
		// Cut in halves before the requests come, each half with every shard and one of the two requesters: each
		// request is number 1, and its half computes it. Healed at 20 s, the queue is the same to all: the first requester's,
		// then the second. The half that computed the second goes to the first, whose logs the other half has, and all go
		// back to the second once the first is over, by their logs
		{ "u10 two requests, each come to one half of the nodes while they are cut in halves",
		  { "--requests", "2", "--every", "0", "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21,r1@0.5-20" }, 0,
		  "both done; the odd half puts the second request off for the first", nullptr, false, 0, -1, -1, -1, false, 1 },
		// ... and the half with the first request has every token of it by the time the cut heals, its requester stopped: the
		// other half, in the midst of the second, takes the tokens and goes on with what it computes.
		// Owed: in some seeds a node of that half goes to the first request as it hears of it, and back to the second
		// within milliseconds. It had heard of a node that is there that the first has every token; a node it takes for
		// gone says so too, and that word takes the first one's place; or it hears of the request before it hears that.
		// (A node that goes to a first request not made by the time the cut heals does as it is to: that run misses by
		// its own time, which is said, and is not owed)
		{ "u11 one half done with a request nobody takes, the other in the midst of the next",
		  { "--requests", "2", "--every", "18", "--n-gen", "16", "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21,r1@0.5-32", "--fault", "stop:r0@8-60" }, 0,
		  "both done; no node leaves the second request", nullptr, false, 60, -1, -1, -1, false, 0, nullptr, 20,
		  "went from a request to one before it", 32 },
		// Two requesters take their numbers at once: each takes number 1, and the queue has requester 22's first. Those
		// that hear requester 23's first compute it, and go to the other as they hear of it; once that one is done, they
		// go back to 23's, replaying what its logs hold
		{ "u12 two requesters take the same number at once",
		  { "--requests", "2", "--every", "0", "--n-gen", "20" }, 0,
		  "both done; the nodes that began the second go to the first (one switch, of seven nodes), then back", nullptr, false, 0, -1, -1, -1,
		  false, 1 },
		// node 4 is cut off in the first request, and heard again in the third: what it kept of the first goes as it hears of
		// the third
		{ "u9 a node cut off until the next request but one",
		  { "--requests", "3", "--fault", "cut:4@40-125" }, 0, "all done, nothing left on node 4" },
		// the first request's requester goes away in its midst, for good: nobody can tell the nodes so, and they compute it to
		// its last token, then the second
		{ "v1 a requester gone, another request queued behind its own",
		  { "--requests", "2", "--every", "5", "--fault", "kill:r0@10" }, 0,
		  "the first request computed to its end, then the second" },
		// ... stopped for longer than a timeout, it finds the tokens made meanwhile as it runs again
		{ "v2 a requester stopped for 10 s, another request queued behind its own",
		  { "--requests", "2", "--every", "5", "--fault", "stop:r0@10-20" }, 0,
		  "both done, the first computed first" },
		// ... the only one, stopped until every token is made, and every process started again meanwhile: each node has the
		// request and every token in its storage, and gives them. None is made again: the requester has them all as soon as
		// it runs. Every process is started again by when the last token is to be made at the latest, the requester runs
		// 20 s after that, and has 3 s to take them
		{ "v3 the requester stopped while the rest is computed, then every process started again",
		  { "--n-gen", "16" }, 0,
		  "done at once as the requester runs again; the last token made before every process is started again", nullptr, false, 0, -1, -1,
		  -1, false, 0,
		  [](double made, double) {
			  return Timed{ { "--fault", std::format("stop:r0@6-{:.0f}", made + 20), "--fault", std::format("restart:0-21@{:.0f}-{:.0f}", made, made + 1),
					  "--seconds", std::format("{:.0f}", made + 23) },
					made };
		  } },
		// ... stopped while a shard is lost: the nodes wait for it in nothing. They find the shard lost, send
		// a node there and make every token, to the last; it takes them as it runs again
		{ "v4 the requester stopped while a shard is lost and the rest computed",
		  { "--n-gen", "16", "--fault", "stop:r0@6-50", "--fault", "kill:4,13@8" }, 1,
		  "one move, and the last token made before the requester runs again at 50 s", nullptr, false, 50 },
		// A storage wiped holds nothing: no log, no shard's weights, no tables. Its node says so of it (Self::storage)
		// and pulls its shard's weights again of a node whose storage holds them, then the tables the layout has it
		// hold. Node 4, back at 12 s, pulls shard 4 while node 13 goes on
		{ "w1 a node's storage wiped: it pulls its shard again", { "--fault", "wipe:4@10-12" }, 0,
		  "nothing moved: node 13 goes on while node 4 pulls shard 4" },
		// five of the six nodes whose storage holds shards 6 to 8, both nodes of shards 6 and 7 among them: node 17 alone
		// holds those weights, and all five pull theirs of it (every value kept: they compute up from the start)
		{ "w3 five of a block's six storages wiped: all pull of the one left",
		  { "--fault", "wipe:6,7,8,15,16@5-8" }, 0,
		  "done: the weights of shards 6 to 8 come of node 17" },
		// both nodes of shard 4 come back with nothing: no KV cache, no log, no weights. They pull shard 4 of the storages
		// that hold it and compute from the request's first step, what each step takes asked of the logs of the nodes
		// that made or took it (read of their storage for them)
		{ "w4 both nodes of a shard wiped at once: they compute up of the others' logs",
		  { "--store", "5", "--fault", "wipe:4,13@12-12.1" }, 0,
		  "no move: shard 4's nodes pull its weights and compute from the first step, the others' logs read for them" },
		// What a storage holds is held for whoever is to take it, wherever its node is: a node that went to shard 3,
		// stored it and went home again is found by its entry in the roster, which says what its storage holds (eight
		// stages, a shard each, two nodes a shard and four more).
		// The shard's last weights: with nodes 3 and 11 gone and node 19 stopped, node 16 goes to shard 3 and pulls them
		// of node 19 once it runs again. Then nodes 19, 0 and 8 are gone, and node 16, started again, is alone on its home
		// shard, 0, and stays there. Node 18 goes to shard 3
		{ "w5 a shard's last weights with a node that pulled them and left, unheard of",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "1", "--start", "160", "--fault", "kill:3,11@10",
		    "--fault", "stop:19@10-30", "--fault", "kill:0,8,19@60", "--fault", "restart:16@60-60.5" }, 2, "node 18 pulls shard 3 of node 16" },
		// ... of a node that stores three shards besides its own: it says all of them (OffLayout). Node 16 goes to shard
		// 3, then to 2, then to 1, as each has no node left but one stopped for a while (19, 18, 17), and pulls each of
		// that one once it runs again. Its shard's lowest on shard 1, it stays; once node 3 is gone, node 17 goes to shard
		// 3, which leaves node 16 on shard 1 storing it
		{ "w6 a shard's last weights with a node that pulled two shards more since",
		  { "--stages", "8", "--P", "1", "--replication", "2", "--spares", "4", "--store", "1", "--start", "290", "--fault", "kill:9,10,11,12,13,14,15@10",
		    "--fault", "stop:19@10-30", "--fault", "stop:18@80-100", "--fault", "stop:17@175-195", "--fault", "restart:17@10-125", "--fault", "restart:8@10-205", "--fault", "restart:3@10-60", "--fault", "kill:19@65", "--fault", "restart:2@80-130",
		    "--fault", "kill:18@160", "--fault", "kill:1@175", "--fault", "kill:3@230" }, 4, "node 17 pulls shard 3 of node 16" },
		// Node 0, its storage wiped, pulls shard 0 of node 1, which is wiped halfway and back in 0.1 s, before it is quiet.
		// Nodes 4 and 8, the shard's others, are killed: the request waits for node 0, and the rest of the weights are
		// with nodes 5 and 9 (protocol/exchange/holders.h, Holders::holder)
		{ "w8 a node wiped as it gives a shard's weights, and back at once",
		  { "--stages", "4", "--P", "1", "--replication", "2", "--spares", "2", "--store", "2", "--fault", "wipe:0@6-7", "--fault", "wipe:1@8.6-8.7",
		    "--fault", "kill:4,8@9" }, 0, "node 0 pulls the rest of the others that hold it, and its first steps "
		    "take their rows of another node", nullptr, true },
		// A read of a log that fails while the process runs. Two stages of one shard, nodes 0, 2 and 4 on
		// stage 0, 1 and 3 on stage 1. Node 3, of stage 1, is off from 8 s to 12 s: back, its log is shorter than node 1's, and it fills
		// it of node 1 before its weights are loaded. Node 1 holds those steps in its log alone by then, and its first read
		// fails. That storage is no storage to go on with, so it is emptied whole and the process starts again at once, as
		// a node wiped comes back, and pulls shard 1 of node 3, which replays its log and takes of stage 0's nodes what the
		// steps past it take
		{ "w9 a read of a log fails: the storage emptied, the process started again",
		  { "--stages", "2", "--P", "1", "--replication", "2", "--spares", "1", "--store", "1", "--fault", "restart:3@8-12", "--fault", "unread:1@8" },
		  0, "node 1 comes back with an empty storage and pulls shard 1, node 3 goes on",
		  nullptr, false, 0, -1, -1, 1 },
		// A read of a step's rows that fails, and again as it is tried again, for some seconds. Four stages of one shard;
		// node 0's storage is wiped, and it asks others for the rows of the steps it replays, which none of those that
		// hold the tables can read for it until 15 s. The shard's other nodes go on meanwhile, whose compute side
		// reads the rows itself; then node 0 is given its rows and catches up. A read that failed is tried again at once,
		// and a step's rows go before all else a storage does: those that fail take the giver's storage meanwhile, and
		// its own log waits behind them, for which its step is to wait
		{ "w10 the reads of a step's rows fail for a while",
		  { "--stages", "4", "--P", "1", "--replication", "2", "--spares", "2", "--store", "2", "--n-gen", "60", "--fault", "wipe:0@6-7",
		    "--fault", "norows:1,2,3,4,5,6,7,8,9@6-15" }, 0, "the request goes on, and node 0 takes its rows once they are read again",
		  nullptr, true, 0, -1, -1, -1, false, 0, nullptr, 1, "steps held back by a storage", 0, true },
		// Nodes of two kinds of device: a third of them compute half as fast and have a storage half as fast. The three
		// nodes of shard 3 are lost, and shard 4 has nodes of the slow kind alone: each stage's steps are its own nodes'
		{ "y1 a third of the nodes of a slower kind, a shard lost",
		  { "--kind", "old:0,4,5,10,13,17,20:mem-gbs=0.25,storage-mbs=10", "--fault", "kill:3,12,21@10" }, 1, "one move onto shard 3, by as much slower as its stage's nodes are" },
	};
	// The real number of shards, 5% of datagrams lost, a hundred shards down to one node and shard 5 lost: a
	// node goes to it; 8 steps
	{
		Scenario q{ "q  320 shards, 5% loss, 100 shards down to one node, a shard lost",
			    { "--stages", "20", "--P", "16", "--replication", "2", "--spares", "0", "--store", "5", "--loss", "0.05", "--n-gen", "6",
			      "--seconds", "300", "--fault", "kill:5@36", "--fault", "kill:325@36" },
			    1, "one move onto shard 5" };
		for (int n = 420; n < 520; n++) {
			q.args.push_back("--fault");
			q.args.push_back("kill:" + std::to_string(n) + "@36");
		}
		all.push_back(q);
	}
	// broken on purpose: each must be reported
	const std::vector<Scenario> broken = {
		{ "x2 a node's KV caches changed", { "--fault", "corrupt:4@10" }, -1, "its KV caches are not the reference's", "WRONG" },
		// a timeout no node reaches: the nodes killed are believed to hold what they held, and nobody ever
		// finds shard 4 lost
		{ "x4 a fault never found", { "--seconds", "120", "--set", "failure_timeout_ms=1e9", "--fault", "kill:4@10", "--fault", "kill:13@10" },
		  -1, "shard 4 lost, never found: no progress", "no progress" },
		// node 4's storage loses the logs it was given at 10 s, the node not told: its record says its stage's log is put
		// through a step whose values are neither in its memory nor in its storage
		{ "x6 a log lost by the storage", { "--fault", "forget:4@10" }, -1, "node 4 says it has values of its log it has not",
		  "says it has" },
		// both nodes of shard 4 answer as ever and compute nothing from 10 s on: no fault for the protocol to find, and no
		// step more. Beside them node 5 is started again with an empty storage every 20 s, and pulls and loads its shard;
		// and the requester is stopped: none of it is why the request stands still
		{ "x7 a shard that computes nothing more",
		  { "--seconds", "400", "--fault", "hang:4,13@10", "--fault", "stop:r0@11-390", "--fault", "wipe:5@20-22", "--fault", "wipe:5@40-42", "--fault",
		    "wipe:5@60-62", "--fault", "wipe:5@80-82", "--fault", "wipe:5@100-102", "--fault", "wipe:5@120-122" },
		  -1, "no step after shard 4's last: said in the time a recovery takes", "stands still" },
	};
	all.insert(all.end(), broken.begin(), broken.end());
	int missed = 0;
	std::string owing;	// the scenarios with runs that miss by what is owed alone, each with how many
	size_t owed = 0;
	std::erase_if(all, [&](const Scenario &s) { return !std::string(s.name).starts_with(base.only); });
	for (const Scenario &s : all) {
		SimulateOptions o = base;
		o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
		if (!parse(o, s.args))
			return 2;
		double made_by = s.made_by;
		std::string timed;	// what follows from the run's pace, as said
		if (s.timed) {
			const double within = made_within(o), made = std::ceil(o.start + within);
			const Timed t = s.timed(made, within);
			if (!parse(o, t.args))
				return 2;
			made_by = t.made_by;
			timed = std::format("the first request's last token is to be made by {:.0f} s, and so:", made);
			for (const std::string &a : t.args)
				timed += " " + a;
		}
		if (s.must) {		// broken on purpose: the problem must be there
			const RunResult r = run(o, o.seed, false);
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
		// each seed's run against the prediction: what it misses, and whether that is what is owed alone
		struct Seed {
			uint64_t seed;
			RunResult r;
			std::vector<std::string> misses;
			bool owed = false;
			std::string miss() const
			{
				std::string all;
				for (const std::string &m : misses)
					all += " " + m;
				return all;
			}
		};
		std::vector<Seed> seeds;
		for (int i = 0; i < s.seeds; i++) {
			Seed d{ o.seed + (uint64_t)i, run(o, o.seed + (uint64_t)i, false), {} };
			const RunResult &r = d.r;
			std::vector<std::string> &miss = d.misses;
			if (s.moves >= 0 && (int)r.moves != s.moves)
				miss.push_back(std::format("moves {} (predicted {})", r.moves, s.moves));
			if ((r.rows_remote > 0) != s.rows_remote)
				miss.push_back(std::format("rows from another node in {} steps", r.rows_remote));
			if ((r.rows_failed > 0) != s.rows_failed)
				miss.push_back(std::format("reads of a step's rows that failed {} (predicted {})", r.rows_failed, s.rows_failed ? "some" : "none"));
			if (s.evicted >= 0 && r.evicted != (uint64_t)s.evicted)
				miss.push_back(std::format("went from a request to one before it {} times (predicted {})", r.evicted, s.evicted));
			if (made_by > 0 && !(r.made > 0 && r.made < made_by))
				miss.push_back(std::format("the last token made at {:.1f} s (predicted before {:.1f})", r.made, made_by));
			if (s.first_made_by > 0 && !(r.made_first > 0 && r.made_first < s.first_made_by))
				miss.push_back(std::format("the first request's last token made at {:.1f} s (predicted before {:.1f})", r.made_first, s.first_made_by));
			if (s.replayed >= 0 && r.replayed < (uint64_t)s.replayed)
				miss.push_back(std::format("steps replayed {} (predicted {} at least)", r.replayed, s.replayed));
			if (s.taken_back >= 0 && r.taken_back != (uint64_t)s.taken_back)
				miss.push_back(std::format("KV caches taken back {} (predicted {})", r.taken_back, s.taken_back));
			if (s.emptied >= 0 && r.emptied != (uint64_t)s.emptied)
				miss.push_back(std::format("storages emptied {} (predicted {})", r.emptied, s.emptied));
			if ((r.steps_held_back > 0) != s.held_back)
				miss.push_back(std::format("steps held back by a storage {} (predicted {})", r.steps_held_back, s.held_back ? "some" : "none"));
			if (!r.done)
				miss.push_back("not done");
			if (!r.ok)
				miss.push_back("problems");
			d.owed = s.owed && miss.size() == 1 && miss[0].find(s.owed) != std::string::npos;
			seeds.push_back(std::move(d));
		}
		const auto measured = [&](const RunResult &r) {
			return std::format("done {:d}, pause {:.2f} s, first {:.2f} s, total {:.2f} s, moves {}"
					   "{}{}{}{}{}{}{}",
					   r.done, r.pause, r.first, r.total, r.moves,
					   r.rows_remote ? std::format(", rows from another node in {} steps", r.rows_remote) : "",
					   made_by > 0 ? std::format(", the last token made at {:.2f} s", r.made) : "",
					   s.first_made_by > 0 ? std::format(", the first request's at {:.2f} s", r.made_first) : "",
					   s.replayed >= 0 ? std::format(", steps replayed {}", r.replayed) : "",
					   s.taken_back >= 0 ? std::format(", KV caches taken back {}", r.taken_back) : "",
					   s.emptied >= 0 ? std::format(", storages emptied {}", r.emptied) : "",
					   s.held_back ? std::format(", steps held back {}, steps not written {}", r.steps_held_back, r.steps_unwritten) : "");
		};
		// how many of the seeds are so, and which
		const auto which = [&](bool is_owed) {
			size_t n = 0;
			std::string of;
			for (const Seed &d : seeds)
				if (!d.misses.empty() && d.owed == is_owed)
					n++, of += (of.empty() ? "" : " ") + std::to_string(d.seed);
			return std::pair{ n, std::format("in {} of {} seeds ({})", n, seeds.size(), of) };
		};
		const auto [n_missed, in_missed] = which(false);
		const auto [n_owed, in_owed] = which(true);
		if (s.seeds == 1) {
			const Seed &d = seeds.front();
			std::println("{:<62} {}", s.name, d.misses.empty() ? "as predicted" : (d.owed ? "OWED:" : "MISSED:") + d.miss());
			std::println("      measured: {}", measured(d.r));
		} else {
			std::println("{:<62} {}", s.name,
				     n_missed ? "MISSED: " + in_missed + (n_owed ? "; owed " + in_owed : "") : n_owed ? "OWED: " + in_owed
												  : std::format("as predicted, in each of {} seeds", seeds.size()));
			for (const Seed &d : seeds)
				std::println("      seed {}: {}{}", d.seed, measured(d.r), d.misses.empty() ? "" : (d.owed ? "; owed:" : "; missed:") + d.miss());
		}
		if (s.timed)
			std::println("      timed: {}", timed);
		std::println("      predicted: {}", s.says);
		for (const Seed &d : seeds)
			for (const std::string &p : d.r.problems)
				std::println("      PROBLEM{}: {}", s.seeds == 1 ? "" : std::format(", seed {}", d.seed), p);
		missed += n_missed > 0;
		if (n_owed) {
			const std::string name = s.name;
			owing += std::format("{}{}: {}", owing.empty() ? "" : ", ", name.substr(0, name.find(' ')), n_owed);
			owed += n_owed;
		}
	}
	if (owed)
		std::println("owed: {} runs not as predicted by what the protocol is known to do and has yet to mend ({})", owed, owing);
	std::println("{} scenarios, {} not as predicted", all.size(), missed);
	return missed ? 1 : 0;
}

}	// namespace simulator
