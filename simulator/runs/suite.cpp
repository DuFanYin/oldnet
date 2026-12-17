// simulate's scenarios (--suite).
#include <cstdio>

#include "protocol/succession.h"
#include "simulator/runs/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

// The scenarios, each with what must happen, written down before the run; and the simulation's checks broken
// on purpose, each with the problem it must report (so that a check that stops seeing what it is for is found
// out). 22 nodes on their home shards: shards 0 - 3 have three nodes each (n, n + 9, n + 18), shards 4 - 8 two (n,
// n + 9); but node 20 (shard 2's third) leaves its shard at the start for the client's role of requests 1 and 2, the
// first of the nodes that can be spared in their order of succession (layout_first_client), and node 17 (shard 8's
// second) for request 3's. 40 tokens generated; the faults fall at 10 s, in the middle of them. g0: the time
// between two tokens with no fault, 3 x 0.26 s, and each stage's step pushed back by its nodes' cores' high work
// meanwhile (the device's core, base/core.h): its ticks, 1.7 ms, and its messages in and out, ~4 ms (0.802 before the
// core was charged; 0.829 s between tokens then, 0.847 since, measured 12-16 on a).
struct Scenario {
	const char *name;
	std::vector<std::string> args;
	uint64_t attempt;			// of every request at the end
	double pause_lo, pause_hi;	// the longest time between two tokens (-1: not predicted)
	int moves;			// nodes that changed shard (-1: not predicted)
	const char *why;		// the verdict every recomputation's shards must have ("": none; a|b: a or b). Not of
					// a shard, "information there" (Judge::recomputing) is shown, not predicted
	const char *says;
	const char *must = nullptr;	// broken on purpose: a problem with this in it must be reported
	std::vector<uint64_t> each = {};	// the attempt of each request at the end, when they differ
	bool rows_remote = false;	// a node of stage 0 has a step's rows from another node (it does not hold the
					// tables stage 0 reads: Layout::holds_tables), else none does
	int clients = -1;		// the clients the requests had, all of them (a take-over: one more; -1: not predicted)
};

int suite(const SimulateOptions &base)
{
	for (const char *k : { "stages", "P", "replicas", "spares", "store", "n-gen", "seconds", "fault", "requests", "stagger", "prompt",
			       "random" })
		if (base.given.count(k)) {
			fprintf(stderr, "--suite sets --%s itself, scenario by scenario\n", k);
			return 2;
		}
	// The scenarios are written for no checkpoints and one chunk of the prompt kept: a shard lost starts over from the
	// empty state (but c1-c7, which set them). The default takes checkpoints and keeps 16 chunks; the random sets run
	// with it (and with --set checkpoint_every=0 to compare). A shard lost: its new node, ready, takes the empty state
	// (the hold rule: its shard's front, with no checkpoint), and makes its steps again from there with the values the
	// others keep. What a node made it keeps while it is needed, and for speed (the cache) steps_kept steps (a prompt's
	// chunk chunks_kept) after the last stage: so once the last stage is past the prompt's one chunk kept, the shards the
	// lost one takes values of (the stage before it, and its own stage's others, whose partial sums it adds) hold none of
	// the prompt's first chunks. Each finds that none of the nodes there has them (asked of all) and starts over from the
	// empty state too: once the client has found the shard gone, its polls telling its stage at the empty state, so while
	// the node assigned loads. A shard of the last stage lost alike: its stage's others find the head's input of the
	// prompt's first chunks held by none (it stands for the stage's sums) and start over. The stages after the lost shard
	// keep their states. With 16 chunks kept the prompt's values stay until the last stage is 16 steps past them, and
	// nobody but the lost shard starts over (c7)
	for (const auto &[k, v] : { std::pair{ "checkpoint_every", 0 }, std::pair{ "chunks_kept", 1 } })
		if (base.given.count(std::string("set ") + k)) {
			fprintf(stderr, "--suite sets %s itself (%d)\n", k, v);
			return 2;
		}
	const double g0 = 0.802 + 0.018;
	// Every 8 tokens (checkpoint_every) each shard's checkpoint goes to its storers: of a request of 320 tokens' prompt
	// 2.2 MB, 1843 datagrams a copy, which its pusher's core sends (26 us each) and each storer's takes in (60 us), each
	// while it computes: that token's steps are pushed back, up to g_ckpt more between two tokens (measured 12-16 on c2 -
	// c5o: 0.09 - 0.10 s, before tokens 8, 16, 24, 32)
	const double g_ckpt = 0.12;
	// A shard lost: gone_ms (4) + the client's next period (<= 1) + the shard load (15) + two periods to
	// see the node ready and decide (<= 2) + the request computed again to where it was (the
	// prompt 1.6, ten tokens in the pipeline 2.9): 26.5 from the fault, less up to one token's time
	// since the last token before it. Every shard holds rows of the head: a step whose head waits at the fault
	// for the lost shard's rows gives its token once the node assigned is ready (gone_ms + the next period + the
	// load, 19-20.5 s from the fault: it gives them at once, of no state), and the pause is split there, the
	// computing again after it shorter. Whether a step's head waits so depends on where in it the fault falls (c3,
	// d, g and q do, c and o not; first written from 20 s, before the head went over every shard). (Written so
	// while a client recomputed the request from the start; the shards that start over now do so while the node
	// assigned loads, and the last stage waits for them where it is: not longer)
	const double lost_lo = 19, lost_hi = 28;
	const std::string B = "4,9-17,19,21";
	std::vector<Scenario> all = {
		{ "a  no fault", {}, 1, g0 - 0.03, g0 + 0.05, 0, "", "done, nothing started over, one client", nullptr, {}, false, 1 },
		{ "b1 the node of a shard that pushes its output killed", { "--fault", "kill:13@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "nothing started over; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b2 the node of a shard that pushes its partial sums killed", { "--fault", "kill:4@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "nothing started over; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b3 a node of shard 0 killed", { "--fault", "kill:0@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "", "the same: shard 0 is not special" },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1, lost_lo, lost_hi, 1, "",
		  "one assignment; stage 0 and shards 3 and 5 start over from the empty state (their prompt's outputs held by none), "
		  "which the node assigned takes; stage 2 keeps its state" },
		// The same with checkpoints (every 8 tokens; the prompt's three chunks are steps 0-2, a checkpoint after each
		// of them, chunks_kept 1, then at 10, 18 ...). Shard 4's nodes are 4 and 13 (13 pushes its output and its
		// checkpoints); its storers off the shard 2, 3, 11, 12, 20, 21. (The pauses written after a run of each, the
		// rest before.)
		{ "c1 the same with checkpoints",
		  { "--set", "checkpoint_every=8", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1, 19.0, 21.5, 1, "",
		  "only shard 4 starts over: the node assigned (a storer of shard 4) from its own checkpoint at step 10, the values "
		  "after it still kept" },
		{ "c2 a shard lost before the last stage's first step",
		  { "--set", "checkpoint_every=8", "--prompt", "320", "--fault", "kill:4@1", "--fault", "kill:13@1" }, 1, g0 - 0.03,
		  g0 + 0.05 + g_ckpt, 1, "", "only shard 4 starts over: the node assigned takes the empty state (every value after it is kept)" },
		// A prompt of 320 tokens (40 chunks, one a step; the first token at 19 s without a fault); shard 4's nodes
		// killed at 12 s, the last stage past step 20: the node assigned takes the newest checkpoint in the prompt at
		// or below the last stage's step (one after every chunks_kept chunks, the settings' 16: X(4, 15)), every value
		// after it still kept (first written for one after every chunk)
		{ "c5 a shard lost in the prompt, the last stage well into it",
		  { "--set", "checkpoint_every=8", "--set", "chunks_kept=16", "--prompt", "320", "--fault", "kill:4@12", "--fault", "kill:13@12" }, 1,
		  g0 - 0.03, g0 + 0.05 + g_ckpt, 1, "", "only shard 4 starts over: the node assigned from a storer's checkpoint in the prompt" },
		{ "c5o the same without checkpoints in the prompt",
		  { "--set", "checkpoint_every=8", "--set", "chunks_kept=16", "--set", "prompt_checkpoints=0", "--prompt", "320", "--fault",
		    "kill:4@12", "--fault", "kill:13@12" },
		  1, g0 - 0.03, g0 + 0.05 + g_ckpt, 1, "",
		  "the node assigned takes the empty state; the prompt's first chunks' values are gone (16 kept): stage 0 and shards 3 "
		  "and 5 start over from the empty state too, stage 2 keeps its state" },
		// node 13's messages to the storers lost from 19 s to 28.5 s: X(4, 26) is held by 4 and 13 alone, and is the
		// common checkpoint the client tells once they say it is written; then both are killed. The storers keep a
		// shard's checkpoints from the common one on: X(4, 18) went when 26 was told. (Their pauses written again after
		// a run on links that queue: nothing of the token in flight at the kill is left to come after it. Written again
		// after the head went over every shard, 25.0 - 27.5 s before: the token in flight at the kill waits for shard
		// 4's rows of the head, which the node assigned gives once ready, 19.5 s after the kill; the longest pause is
		// to it. Computing again from the start after it took 15 s while the client recomputed the request)
		{ "c3 the newest checkpoint on the shard only, shard lost",
		  { "--set", "checkpoint_every=8", "--fault", "oneway:13|2,3,11,12,20,21@19-28.5", "--fault", "kill:4@28.5", "--fault",
		    "kill:13@28.5" },
		  1, 19.0, 21.5, 1, "",
		  "no checkpoint of shard 4 is left (X(4, 26) on the nodes killed, X(4, 18) dropped): the node assigned takes the "
		  "empty state, and stage 0 and shards 3 and 5 start over from it (their values before the 16 steps kept are gone)" },
		// node 13 stopped in a step at 10 s (six all-reduces a step); node 4 goes on past two checkpoints and more
		// than steps_kept steps, and is killed at 29 s: node 13 comes back in a step whose values are gone
		{ "c4 a node stuck in a step, its shard's other killed",
		  { "--set", "checkpoint_every=8", "--allreduces", "6", "--fault", "stop:13@10-30", "--fault", "kill:4@29" }, 1, 7.5, 10.0, 0, "",
		  "only shard 4 starts over: node 13, back in a step whose values are gone, from a storer's X(4, 26)" },
		// A node takes a state with the values its giver made and keeps (transfer_values, off by default), and its
		// giver is killed while a node of the next stage still needs what it handed on before. One shard a stage (P = 1), so what a stage hands
		// on is held by that shard's nodes alone; 8 nodes, shard q's q and q + 3, and nodes 6 and 7 of shards 0 and 1;
		// node 4 leaves shard 1 at the start for the client's role (the first in request 1's order of those the layout
		// spares). Node 7 (shard 1) restarts at 5 s (loads of 0.2 s) and takes node 1's state; node 5 (shard 2) is
		// stopped from 4 to 7.5 s, its shard's other node 2 killed at 7 s, node 1 at 7.2 s: node 5 then needs stage 1's
		// outputs of the steps it missed, which node 1 made and node 7 did not. (Written as the scenario that showed it,
		// after a run: at P = 3 every node of the stage holds the sums, which stand for a shard's partial sums, and the
		// state's values are not needed. First written with 6 nodes and node 4 restarting, which since the client is in
		// the network holds the client)
		{ "c6 a node takes a state, then its giver is killed",
		  { "--P", "1", "--spares", "2", "--load-ms", "200", "--set", "transfer_values=1", "--fault", "restart:7@5-5.5", "--fault",
		    "stop:5@4-7.5", "--fault", "kill:2@7", "--fault", "kill:1@7.2" },
		  1, 1.3, 2.0, 0, "", "nothing started over: the state node 7 took carries what node 1 handed on, which it gives node 5",
		  nullptr, {}, false, 1 },
		// (pause first written 8.5 - 10.5 s while the client recomputed: it found the shard at a dead end; now node 7
		// finds stage 1's outputs held by none, asked of all, a second or two more)
		{ "c6o the same, a state without its values",
		  { "--P", "1", "--spares", "2", "--load-ms", "200", "--set", "transfer_values=0", "--fault", "restart:7@5-5.5", "--fault",
		    "stop:5@4-7.5", "--fault", "kill:2@7", "--fault", "kill:1@7.2" },
		  1, 8.5, 11.5, 0, "",
		  "stage 1's outputs of node 5's missed steps are held by none: stages 0 and 1 start over from the empty state, node 5 "
		  "keeps its state" },
		// Both nodes of a shard killed as in c, with the settings' 16 chunks of the prompt kept: at 10 s the last stage
		// is under 16 steps past the prompt's chunks (steps 0-2), so every value since the start is kept and the node
		// assigned goes on from the empty state. (Written after check c80's run of c with 16 kept, which showed it:
		// c, d, e4, g, h, j, l, l2 and n then recomputed nothing, c6o neither; pause 23.6 s)
		{ "c7 both nodes of a shard killed, the prompt's 16 chunks kept",
		  { "--set", "chunks_kept=16", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1, lost_lo, lost_hi, 1, "",
		  "only shard 4 starts over: the node assigned takes the empty state, every value after it still kept" },
		{ "d  the three nodes of shard 0 killed", { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" }, 1,
		  lost_lo, lost_hi, 1, "", "as c: shards 1 and 2 start over from the empty state, which the node assigned takes; stages 1 "
		  "and 2 keep their states" },
		{ "e1 cut in halves for 3 s",
		  { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "nothing started over: both halves have every shard and go on; where the pushing node is on the other side, a wait-then-pull" },
		// (the odd half hears of no client after gone_ms: node 21, the first of it that can be spared in the order,
		// takes the role over, and yields it once the cut heals; written so since the client is in the network. In e1 it
		// may too: 3 s of cut and the period before them, the client's last poll it heard up to a second before the cut:
		// not predicted. Wrong, it costs little: the node keeps its shard's weights, and is back on it ready)
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "the same; the odd half takes a client of its own, which yields as the cut heals", nullptr, {}, false, 2 },
		// (first written with the recomputation in the cut, "holders on the other side"; then it came as the cut healed,
		// "just reconnected", while the new node of shard 4 took the empty state and found it at a dead end a second
		// later. Since the client recomputes no more, the client's side starts over from the empty state as c, and the
		// other side goes on)
		{ "e4 the client's side lacks shard 4 for 23 s", { "--fault", "cut:" + B + "@10-33" }, 1, lost_lo, lost_hi, 1, "",
		  "one assignment on the client's side, whose stage 0 and shards 3 and 5 start over from the empty state, which its "
		  "node assigned takes; the other side, every shard on it, takes a client of its own and goes on; after the heal the "
		  "client's side catches up to it, and its client yields",
		  nullptr, {}, false, 2 },
		// (first written as 8.0 - 10.5 s: wrong, a token in flight when the cut begins still arrives)
		{ "e5 the same, healed after 8 s", { "--fault", "cut:" + B + "@10-18" }, 1, 8.0 - g0, 10.5, 1, "",
		  "the tokens come when the cut heals (8 s less a token in flight, + a period + g0); in the cut the client's side finds "
		  "shard 4 gone, and its stage 0 and shards 3 and 5 start over from the empty state and catch up after the heal; the "
		  "node assigned meanwhile takes the state whole" },
		// (first written as 1.5 - 3.8 s, asked through a third node after two periods: before a node waiting for a value
		// asked its own stage once the makers asked first were silent)
		// (first written with nodes 18 - 20: node 20, of stage 0 then, holds the client since it is in the network)
		{ "f  shard 3's nodes severed from stage 0's for 18 s",
		  { "--fault", "cut:3,12,21|0-2,9-11,18,19@10-28" }, 1, g0 - 0.03, g0 + 0.7, 0, "",
		  "nothing started over, no assignment: stage 0's output asked of stage 0 after ask_after_ms, and of shard 3's own stage once stage 0's nodes are silent (two answers missing)" },
		// (as c: the shard lost 0.2 s later, and the token after it maybe late by a wait-then-pull through shard 0, <= 0.6
		// s, as in b3. First written lost_hi + 0.5, when its head always waited at the fault: since the device's core
		// is charged it does not, and the pause is not split, 28.7 s)
		{ "g  a node of shard 0 killed, then a shard lost", { "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" },
		  1, lost_lo, lost_hi + 0.2 + 0.6, 1, "", "as c" },
		// (first written lost_lo - 3 .. lost_hi - 2 while the client recomputed from the start; now the shards of the
		// last stage start over at once, and the stages before it only once they find their prompt's outputs held by none)
		{ "h  9 nodes left, two of them on shard 0",
		  { "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault", "kill:12@10", "--fault", "kill:13@10",
		    "--fault", "kill:14@10", "--fault", "kill:15@10", "--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10",
		    "--fault", "kill:19@10", "--fault", "kill:21@10" },
		  1, lost_lo - 3, lost_hi, 1, "",
		  "(node 20, the client's, lives: first written with it killed) shard 0's other node goes to shard 7, of the last stage, "
		  "its shard fetched and read as it comes (12 s; c's read from storage, 15 s: 3 s less); shards 6 and 8 start over from "
		  "the empty state at once, stages 0 and 1 once they find their prompt's outputs held by none" },
		// The tables are held by the nodes that store a shard of stage 0 (homes 7, 8, 0, 1, 2: they store 3 shards
		// from their home). Shard 0's nodes killed, and with them the others of the shards of its storers 7 and 8 and
		// of stage 0's other shards: every node that holds the tables and is left is alone on its shard and stays,
		// and the node assigned (the lowest-numbered that can go, of shards 3 - 6) holds none: it fetches shard 0's
		// weights from node 7 or 8 and has each step's rows from a node that holds the tables (runtime/node/rows.h).
		// (Written before its first run; node 20, shard 2's third, killed too until it held the client.)
		{ "j  shard 0 lost, the node assigned without the tables",
		  { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10", "--fault", "kill:16@10", "--fault",
		    "kill:17@10", "--fault", "kill:10@10", "--fault", "kill:19@10", "--fault", "kill:11@10" },
		  1, lost_lo - 3, lost_hi - 2, 1, "",
		  "as d, the weights fetched and read as they come (3 s less than c); then every step of shard 0 with its rows from "
		  "another node", nullptr, {}, true },
		{ "i  the client cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|c@10-28" }, 1, g0 - 0.03, g0 + 0.1, 0, "",
		  "nothing changes: it asks them through other nodes" },
		// The client cannot reach shard 4's nodes, the nodes can, and nobody passes questions on (relay off): the
		// client hears of the two from their neighbours (ask_neighbours), and takes them to be there. Not asking
		// them, it takes the two to be gone: while the pipeline goes on, every node it assigns refuses (Assign's guard:
		// its state is farther on than the client last saw of the node named to stay), so a stall is added: stage
		// 0 cut from the rest for less than gone_ms. Then a node goes, is ready at once (loads of 0.2 s) and has no
		// state (no state transfer). (First written without the stall, in a long prompt: 45 assignments, 44 refused,
		// no recomputation; then with relays 0 for relay off, which the judge does not read: it took nodes 4 and 13
		// to be reachable through a third node, "just reconnected". Stage 0 cut with nodes 18 - 20 until node 20 held
		// the client.)
		{ "i2 the client cannot reach shard 4's nodes, their neighbours can; a stall",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "state_transfer=0", "--fault", "cut:4,13|c@2-60", "--fault",
		    "cut:0-2,9-11,18,19|3-8,12-17,21@10-13.9" },
		  1, 4.0, 7.0, 0, "", "nothing changes but the stall: the client hears of them from their neighbours" },
		// (first written so, with a recomputation in the stall; the cost of not asking the neighbours, which i2 does
		// not pay)
		{ "i3 the same, not asking the neighbours",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "state_transfer=0", "--set", "ask_neighbours=0", "--fault", "cut:4,13|c@2-60",
		    "--fault", "cut:0-2,9-11,18,19|3-8,12-17,21@10-13.9" },
		  1, -1, -1, 1, "",
		  "taken to be gone: the client's polls tell stage 1 at the empty state, and stage 0 and stage 1 (shard 4's nodes too, "
		  "once nobody has their prompt's outputs) start over from it; in the stall one assignment, its node, ready, takes the "
		  "empty state" },
		{ "k  two requests, no fault", { "--requests", "2", "--stagger", "0.4" }, 1, g0 - 0.03, 2 * g0 + 0.1, 0, "",
		  "both done; they share the nodes' compute: between g0 and 2 g0 a token; one client each", nullptr, {}, false, 2 },
		{ "l  two requests, both nodes of a shard killed",
		  { "--requests", "2", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1, -1, -1, 1, "",
		  "each as c; one node moves" },
		// (first written with shard 2's three nodes killed at 70 s: the requests are done by 64 s,
		// and node 11 has gone to shard 4 at 14 s. Then shard 2's nodes 2 and 20 killed at 45 s; since the client is in
		// the network node 20 holds requests 1 and 2's clients, and node 17 request 3's: shard 8, its other node 8 alone
		// on it, is the shard lost. Request 3, waiting its turn at stage 0, may still have every value after the empty
		// state at 10 s: then only shard 4 starts over)
		{ "l2 three requests, two shards lost one after the other",
		  { "--requests", "3", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:8@45" },
		  1, -1, -1, 2, "", "each request as c at the first loss and as h at the second (shard 8, of the last stage); two nodes move" },
		// The client's role taken over (protocol/succession.h). Node 21 (shard 3's third) is the first in request 1's
		// order of those the client finds can be spared, and is told so in its polls: it takes the role over once it
		// has heard of no client for gone_ms (4 s after the client's last poll it heard, 3 - 4 s after the fault), from
		// the request and tokens it has. Meanwhile the pipeline goes on, and the requester pulls the tokens of three
		// nodes once none has come for a poll period: a token up to a period and a pull's trip late, one more if the
		// three lack it. (First written with a delegate client the run started, given the user's tokens.)
		{ "m  the client's node killed: the next in the order takes the role over", { "--fault", "kill:c@10" }, 1, g0 - 0.03,
		  g0 + 2.1, 0, "", "nothing started over: node 21 takes the role over and goes on with the tokens it has",
		  nullptr, {}, false, 2 },
		// as c, the client's node killed half a second after the shard: node 21's client begins 3.5 - 4.5 s after the
		// fault, and has heard of no node yet: it takes nodes 4 and 13 to be gone gone_ms after it begins, where c's
		// client did 4 - 5 s after the fault
		{ "n  a shard lost, then the client's node killed",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:c@10.5" }, 1, lost_lo + 3.5, lost_hi + 5, 1,
		  "", "as c, once the new client finds shard 4 gone", nullptr, {}, false, 2 },
		// A wrong judgement: the client's node stopped longer than gone_ms looks gone. Node 21 takes the role over; when
		// node 20 runs again, its client polls, and node 21's, after it in the order, yields: two clients for a while
		{ "o  the client's node stopped for 6 s: two clients, one yields", { "--fault", "stop:c@10-16" }, 1, g0 - 0.03, g0 + 2.1,
		  0, "", "nothing started over; node 21's client yields at 16 s and the node goes back to shard 3", nullptr, {},
		  false, 2 },
		// the same with a shard lost at the stop: node 21's client takes nodes 4 and 13 to be gone gone_ms after it
		// begins (as in n) and assigns; node 20's, running again at 25 s, finds the node assigned loading, and node
		// 21's yields
		{ "o2 the client's node stopped for 15 s, a shard lost: the decisions of two clients",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "stop:c@10-25" }, 1, lost_lo + 3, lost_hi + 5, 1,
		  "", "one assignment (node 21's client); as c", nullptr, {}, false, 2 },
		// (first written for chunks of 64, one in flight: five chunks, the first token after 5 x
		// 4.45 s, 22.3 s measured; with the defaults measured on 240 nodes, rewritten after the run: 16.4 s)
		{ "p  a prompt of 40 chunks, no fault", { "--prompt", "320" }, 1, g0 - 0.03, g0 + 0.05, 0, "",
		  "done (chunks of 8, up to 14 in flight: not checked, the pause is)" },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "nothing started over: the other node of the shard computes the same chunk" },
		{ "p3 a shard lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" }, 1, -1, -1, 1,
		  "", "as c: the prompt's chunks before the last stage's held by none (one kept), stage 0 and shards 3 and 5 start over "
		  "from the empty state, the prompt again" },
		// what node 7 sends the nodes it needs values from is lost, what they send it arrives.
		// They ask it through others (they do not hear it), and it answers them that way too; it hears
		// them all the time, so it asks them through others, and answers the questions that come
		// directly through others too, only once they have not said for two periods that they hear it
		// (direct_both_ways; with it off: no progress until 60 s). They say so for two periods after they last
		// heard it (8 s): about four periods and a token. Written after a run of the same faults: 4.22 s
		// (as a cut both ways: 2.45 s)
		{ "r  one way: a node's own messages to the nodes it needs lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, 1, g0 - 0.03, 5.0, 0, "",
		  "nothing started over; the node asks and answers through others two periods after they last said they hear it" },
		// what the client sends the nodes that tell it the tokens (stages 0 and 2) is lost from the start, what
		// they send it arrives. Its polls reach them through stage 1's nodes, which pass them on: they hear of it
		// (heard_from), and push it the tokens, its address being its device's (from the plan), as with no fault.
		// (Predicted before the run: 0.81 s and the first token at 5.09 s, as the simulation gave when every node
		// reached every client. First written while a client was a host of its own, whose address the nodes learnt
		// from its polls passed on (relayed_from), as they now learn a requester's; node 20 among stage 0's then)
		{ "s  one way: the client's messages to stages 0 and 2 lost from the start", { "--fault", "oneway:c|0-2,6-11,15-19@0-60" },
		  1, g0 - 0.03, g0 + 0.05, 0, "",
		  "nothing started over; stages 0 and 2 hear of the client from its polls passed on through stage 1's nodes, and push "
		  "it the tokens" },
	};
	// The real number of shards, answers lost, most shards down to one node. A hundred shards lose
	// one node and shard 5 both, with one message in twenty lost. The client sees a node in a period
	// with probability 0.95 x 0.95; that all 224 shards answer within one period happens once in a
	// hundred thousand periods, so a client that needed that would never decide. Without loss
	// the same faults gave: shard 5 assigned at 14 s, read by 29 s, the recomputation at 31 s, the prompt's
	// three chunks and the token again 7.2 s later, 26.7 s after the token before the fault. With
	// loss, a second more for each answer of shard 5's new node that is lost (one in ten), three more
	// if the assignment is; and then the node assigned in its place may not store the shard: it fetches it
	// and reads it as it comes, 12 s, no more than a read from storage (first written as 15 s more, when a
	// fetched shard was read from storage after); the token before the fault may be late too, by a lost answer
	// (up to 2.8 s off the pause). (First written 29.5 - 51 s, then 27.5, with a prompt of one chunk: 30.3 s
	// without loss. The defaults measured on 240 nodes cut it into chunks of 8, 14 in flight: 3.6 s
	// sooner.) From 19 s since the head went over every shard (from 23.9 before): the token in flight at the fault
	// comes once shard 5's node is ready, as lost_lo says. The faults at 12 s since the device's core is charged:
	// the first token comes at 10.1 s (9.6 s before), and at 10 s they fell before it; the token before them
	// 1.9 s before them, not 0.4 s as when the pauses were written: 1.5 s more at most. (Written while the client
	// recomputed the request; now stage 0's other shards start over from the empty state, as in d)
	{
		Scenario q{ "q  224 shards, 5% loss, 100 shards down to one node, a shard lost",
			    { "--stages", "14", "--P", "16", "--replicas", "2", "--spares", "0", "--loss", "0.05", "--n-gen", "6", "--seconds",
			      "300", "--fault", "kill:5@12", "--fault", "kill:229@12" },
			    1, 19.0, 47.4 + 1.5, 1, "", "one assignment; as d, stage 0's other shards start over from the empty state" };
		// (node 389, shard 165's second, holds the client from the start: its shard is down to one node already, and
		// it lives; first written with nodes 324 - 423 killed)
		const int cl = layout_first_client(ring_layout(14, 16, 448, 3, 0), 1);
		for (int n = 324; n < 424; n++)
			if (n != cl) {
				q.args.push_back("--fault");
				q.args.push_back("kill:" + std::to_string(n) + "@12");
			}
		all.push_back(q);
	}
	// broken on purpose: each must be reported
	const std::vector<Scenario> broken = {
		// (both prompts at once: prompts_at_once 1 would put them in one order on every shard of stage 0)
		// (the requesters cut since the client is in the network: both requests' clients are on node 20, which gives a
		// shard the request it lacks only once it has polled it)
		{ "x2 a broken compute side: no yielding",
		  { "--hold", "--requests", "2", "--stagger", "0", "--set", "prompts_at_once=0", "--fault", "cut:r0|1,10,19@0-3", "--fault",
		    "cut:r1|0,9,18@0-3" },
		  0, -1, -1,
		  -1, "", "shard 0 begins request 1 first, shard 1 request 2: each holds what the other waits for, no progress",
		  "no progress" },
		{ "x3 a node's states changed", { "--fault", "corrupt:4@10" }, 0, -1, -1, -1, "", "its states are not the reference's", "WRONG" },
		// (x4 first written with the protocol set never to pull, quiet_ms and ask_after_ms 1e9: the
		// judge takes the protocol's waits as they are set, and allows a step that long)
		{ "x4 a broken network: no pull arrives", { "--no-pulls", "--fault", "kill:4@10" }, 0, -1, -1,
		  -1, "", "the values the killed node pushed are never pulled: no progress", "no progress" },
		// (first written with clients that never recomputed, while a client recomputed the request)
		{ "x5 a broken network: no pull arrives, a shard lost", { "--no-pulls", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 0,
		  -1, -1, -1, "", "nobody finds that nobody has the prompt's outputs (asked, none answers): no shard starts over, and the "
		  "judge says so", "no shard started over" },
	};
	all.insert(all.end(), broken.begin(), broken.end());
	int missed = 0;
	for (const Scenario &s : all) {
		SimulateOptions o = base;
		o.G = 3, o.P = 3, o.R = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
		o.set.checkpoint_every = 0;
		o.set.chunks_kept = 1;
		if (!parse(o, s.args))
			return 2;
		const RunResult r = run(o, o.seed, false);
		std::string miss;
		if (s.must) {		// broken on purpose: the problem must be there
			bool seen = false;
			for (const std::string &p : r.problems)
				seen = seen || p.find(s.must) != std::string::npos;
			printf("%-55s %s\n", s.name, seen ? "reported" : "MISSED: not reported");
			printf("      predicted: %s (a problem with \"%s\")\n", s.says, s.must);
			for (size_t i = 0; i < r.problems.size() && i < 3; i++)
				printf("      PROBLEM: %s\n", r.problems[i].c_str());
			missed += !seen;
			continue;
		}
		for (const auto &[k, rho] : r.attempts) {
			const uint64_t want = s.each.empty() ? s.attempt : s.each.at(k - 1);
			if (attempt_count(rho) != want)
				miss += " attempt " + std::to_string(attempt_count(rho)) + " (predicted " + std::to_string(want) + ")";
		}
		if (s.pause_lo >= 0 && (r.pause < s.pause_lo || r.pause > s.pause_hi))
			miss += " pause outside the prediction";
		if (s.moves >= 0 && (int)r.moves != s.moves)
			miss += " moves " + std::to_string(r.moves) + " (predicted " + std::to_string(s.moves) + ")";
		for (const auto &[why, n] : r.why)
			if (why != "information there" && ("|" + std::string(s.why) + "|").find("|" + why + "|") == std::string::npos)
				miss += " a recomputation for \"" + why + "\"";
		if ((r.rows_remote > 0) != s.rows_remote)
			miss += " rows from another node in " + std::to_string(r.rows_remote) + " steps";
		if (s.clients >= 0 && (int)r.clients != s.clients)
			miss += " clients " + std::to_string(r.clients) + " (predicted " + std::to_string(s.clients) + ")";
		if (!r.ok)
			miss += " problems";
		std::string why;
		for (const auto &[k, n] : r.why)
			why += " " + std::to_string(n) + " x \"" + k + "\"";
		printf("%-55s %s\n", s.name, miss.empty() ? "as predicted" : ("MISSED:" + miss).c_str());
		printf("      measured: done %d, pause %.2f s, first %.2f s, total %.2f s, recomputations %d%s, moves %llu, clients %llu%s%s\n", r.done,
		       r.pause, r.first, r.total, r.recomputations, why.c_str(), (unsigned long long)r.moves, (unsigned long long)r.clients,
		       r.rows_remote ? (", rows from another node in " + std::to_string(r.rows_remote) + " steps").c_str() : "",
		       r.redo ? (", steps made again " + std::to_string(r.redo)).c_str() : "");
		if (s.pause_lo >= 0)
			printf("      predicted: %s; pause %.2f - %.2f s\n", s.says, s.pause_lo, s.pause_hi);
		else
			printf("      predicted: %s\n", s.says);
		for (const std::string &p : r.problems)
			printf("      PROBLEM: %s\n", p.c_str());
		missed += !miss.empty();
	}
	printf("%zu scenarios, %d not as predicted\n", all.size(), missed);
	return missed ? 1 : 0;
}

}	// namespace simulator
