// simulate's scenarios (--suite).
#include <cstdio>
#include <filesystem>

#include "protocol/succession.h"
#include "simulator/simulate.h"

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
// meanwhile (the device's core, device/core.h): its ticks, 1.7 ms, and its messages in and out, ~4 ms (0.802 before the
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
	// The scenarios are written for no checkpoints and one chunk of the prompt kept: a shard lost is computed again
	// from the start (but c1 - c7, which set them). The default takes checkpoints and keeps 16 chunks; the random sets
	// run with it (and with --set checkpoint_every=0 to compare).
	// A shard lost: its new node, while it loads the shard, asks of what the first step from the attempt's start (the
	// empty state) needs, step 0's values, which the window let go once every shard was past the prompt's one chunk
	// kept: a dead end. Its record says it cannot go on, and the client recomputes before the node is ready, the shard
	// without a usable state: "no holder" (first written so, when the new node had nothing to take and said so at once;
	// then "holders cannot go on", while the node found the dead end only once ready, of the start it had taken). With
	// 16 chunks kept the prompt's values stay until every shard is 16 steps past them, so a shard lost before then goes
	// on from the empty state (c7)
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
	// A shard lost: gone_ms (4) + the client's next period (<= 1) + the shard load (15) + the request computed again to
	// where it was (the prompt 1.6, ten tokens in the pipeline 2.9): 24.5 from the fault, less up to one token's time
	// since the last token before it, and less what the stages before the lost shard's compute again while it loads.
	// The recomputation comes in the load: the new node's dead end (a pull's answers, <= 0.6 after the assignment) and
	// two periods to see it and decide. (First written 28, when the node found its dead end once ready: c measured
	// 27.6 then, 23.3 now.) Every shard holds rows of the head: a step whose head waits at the fault for the lost
	// shard's rows would give its token once the node assigned is ready (it gives them at once, of no state), but the
	// recomputation comes before, and that step is computed again with the rest: where the fault falls so (c3, q),
	// the pause is not split at the node's being ready, and where the stages before the lost shard's can compute
	// nothing meanwhile (q: it is on stage 0), the request ends a token's time later than when that token came first
	// (the steps before it went in flight together, their tokens known). Whether a step's head waits so depends on
	// where in it the fault falls (first written from 20 s, before the head went over every shard).
	const double lost_lo = 19, lost_hi = 26;
	const std::string B = "4,9-17,19,21";
	std::vector<Scenario> all = {
		{ "a  no fault", {}, 1, g0 - 0.03, g0 + 0.05, 0, "", "done, no recomputation, one client", nullptr, {}, false, 1 },
		{ "b1 the node of a shard that pushes its output killed", { "--fault", "kill:13@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b2 the node of a shard that pushes its partial sums killed", { "--fault", "kill:4@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b3 a node of shard 0 killed", { "--fault", "kill:0@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "", "the same: shard 0 is not special" },
		// Node 4 restarts at 10 s (loads of 0.2 s) beside node 13, takes node 13's whole state and goes on with it; node
		// 13 is killed at 13 s, and node 4 has the shard's state: as b1. Its twin without whole states: node 4 takes the
		// attempt's start, the empty state, and stays at its dead end at step 0 (the window let the values go), node 13
		// goes on; once node 13 is gone the shard is stuck, and the client recomputes from the start: gone_ms (4) + a
		// period to hear it and two to decide (<= 3) + the request computed again to where it was (the prompt 1.6, some 13
		// tokens in the pipeline 2.4 - 4), less up to one token's time since the last token before the fault
		{ "b4 a node restarted takes its shard's state, then the shard's other node killed",
		  { "--load-ms", "200", "--fault", "restart:4@10-10.5", "--fault", "kill:13@13" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation: node 4 caught up before node 13 was killed; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b4o the same without whole states",
		  { "--load-ms", "200", "--set", "state_transfer=0", "--fault", "restart:4@10-10.5", "--fault", "kill:13@13" }, 2, 8.0,
		  13.0, 0, "holders cannot go on", "one recomputation from the start: node 4 stayed at its dead end" },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, lost_lo, lost_hi, 1,
		  "no holder", "one assignment, one recomputation" },
		// The same with checkpoints (every 8 tokens; the prompt's three chunks are steps 0-2, a checkpoint at its last,
		// then at 10, 18 ...). A recomputation starts from the common checkpoint, if every shard's is written on a
		// holder that is there, else from the start; a shard lost does not go on from a checkpoint by itself. Shard 4's
		// nodes are 4 and 13 (13 pushes its output and its checkpoints); its storers off the shard 2, 3, 11, 12, 20, 21.
		// (First written with local repairs, each with a twin that left it out: the node assigned went on from its own
		// checkpoint, a stuck node took one, the storers kept the level below the common checkpoint, a state carried its
		// values. A recomputation from the common checkpoint stands for them all.)
		{ "c1 the same with checkpoints",
		  { "--set", "checkpoint_every=8", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, 19.0, 27.0, 1, "no holder",
		  "one recomputation, from the common checkpoint (X(·, 2) or X(·, 10)): the node assigned, a storer of shard 4, reads its own" },
		// A prompt of 320 tokens (40 chunks, one a step; the first token at 19 s without a fault); shard 4's nodes killed
		// at 1 s, before the last stage's first step: every shard's front is at the start, so the window keeps every
		// value, and the node assigned goes on from the empty state
		{ "c2 a shard lost before the last stage's first step",
		  { "--set", "checkpoint_every=8", "--prompt", "320", "--fault", "kill:4@1", "--fault", "kill:13@1" }, 1, g0 - 0.03,
		  g0 + 0.05 + g_ckpt, 1, "", "no recomputation: the node assigned takes the empty state (every value after it is kept)" },
		// The same prompt, 16 chunks kept, shard 4's nodes killed at 12 s, the last stage past step 20: step 0's values are
		// gone, the node assigned at a dead end; the recomputation starts from the newest checkpoint in the prompt that
		// every shard has written (one after every checkpoint_every chunks: X(·, 15)). The pause is between generated
		// tokens, after it
		{ "c5 a shard lost in the prompt, the last stage well into it",
		  { "--set", "checkpoint_every=8", "--set", "chunks_kept=16", "--prompt", "320", "--fault", "kill:4@12", "--fault", "kill:13@12" }, 2,
		  g0 - 0.03, g0 + 0.05 + g_ckpt, 1, "no holder", "one recomputation, from a checkpoint in the prompt" },
		{ "c5o the same without checkpoints in the prompt",
		  { "--set", "checkpoint_every=8", "--set", "chunks_kept=16", "--set", "prompt_checkpoints=0", "--prompt", "320", "--fault",
		    "kill:4@12", "--fault", "kill:13@12" },
		  2, g0 - 0.03, g0 + 0.05 + g_ckpt, 1, "no holder", "one recomputation, from the start" },
		// node 13's messages to the storers lost from 19 s to 28.5 s: X(4, 26) is held by 4 and 13 alone, and is the
		// common checkpoint once they say it is written; then both are killed. The common checkpoint only rises: nobody
		// holds it, and the recomputation starts from the start (the storers' X(4, 18), below it, they let go). The token in
		// flight at the kill waits for shard 4's rows of the head; the recomputation comes in the node assigned's load,
		// before it gives them, and that token is computed again with the rest: the pause runs from the token before the
		// kill to the first after the request is computed again, the load (19.5 s from the kill) and some 30 steps after
		// it, stage 0 ahead by steps_in_flight meanwhile. (Rewritten after the run, measured 30.3 s: 20.4 s before, when
		// the recomputation came after the node was ready, and the token in flight came then, splitting the pause; the
		// request ends 3.6 s sooner now. Pauses first written as a repair from X(4, 18), the level below)
		{ "c3 the common checkpoint on the shard only, shard lost",
		  { "--set", "checkpoint_every=8", "--fault", "oneway:13|2,3,11,12,20,21@19-28.5", "--fault", "kill:4@28.5", "--fault",
		    "kill:13@28.5" },
		  2, 28.5, 32.0, 1, "no holder", "one recomputation, from the start: X(4, 26) went with its holders" },
		// node 13 stopped in a step at 5 s (six all-reduces a step); node 4 goes on past three checkpoints and more than
		// steps_kept steps, and is killed at 29 s: node 13 comes back in a step whose values are gone, at a dead end. Once
		// node 4 is gone the shard is stuck, and the recomputation starts from X(·, 26). (First written as node 13 taking a
		// storer's X(4, 26) by itself, no recomputation, 7.5 - 10.0 s; then stopped from 10 s, when what was pushed to it
		// in its first 4 s stopped, until its pushers took it for gone, and what the window still kept left it no gap: it
		// went on, no recomputation, 6.9 s). The pause: node 4 gone 4 s after the kill, the next period, every node reading
		// X(·, 26) from its storage, the seven steps after it again (first written as c4o's, 9.5 - 12.0 s; 8.2 measured)
		{ "c4 a node stuck in a step, its shard's other killed",
		  { "--set", "checkpoint_every=8", "--allreduces", "6", "--fault", "stop:13@5-30", "--fault", "kill:4@29" }, 2, 7.5, 10.0, 0,
		  "holders cannot go on", "one recomputation, from X(·, 26)" },
		// A node takes a state, and its giver is killed while a node of the next stage still needs what it handed on
		// before. One shard a stage (P = 1), so what a stage hands on is held by that shard's nodes alone; 8 nodes, shard
		// q's q and q + 3, and nodes 6 and 7 of shards 0 and 1; node 4 leaves shard 1 at the start for the client's role
		// (the first in request 1's order of those the layout spares). Node 7 (shard 1) restarts at 5 s (loads of 0.2 s)
		// and takes node 1's state, the state alone; node 5 (shard 2) is stopped from 4 to 7.5 s, its shard's other node 2
		// killed at 7 s, node 1 at 7.2 s: node 5 then needs stage 1's outputs of the steps it missed, which node 1 made and
		// node 7 did not. (Written as the scenario that showed it, after a run; its twin, transfer_values, had the state
		// carry its giver's values and went on)
		{ "c6 a node takes a state, then its giver is killed",
		  { "--P", "1", "--spares", "2", "--load-ms", "200", "--fault", "restart:7@5-5.5", "--fault", "stop:5@4-7.5", "--fault", "kill:2@7",
		    "--fault", "kill:1@7.2" },
		  2, 8.5, 10.5, 0, "holders cannot go on", "one recomputation from -1: stage 1's outputs of node 5's missed steps are gone" },
		// Both nodes of a shard killed as in c, with the settings' 16 chunks of the prompt kept: at 10 s the last stage
		// is under 16 steps past the prompt's chunks (steps 0-2), so every value since the start is kept and the node
		// assigned goes on from the empty state. (Written after check c80's run of c with 16 kept, which showed it:
		// c, d, e4, g, h, j, l, l2 and n then recomputed nothing; pause 23.6 s)
		{ "c7 both nodes of a shard killed, the prompt's 16 chunks kept",
		  { "--set", "chunks_kept=16", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1, lost_lo, lost_hi, 1, "",
		  "no recomputation: the node assigned takes the empty state, every value after it still kept" },
		{ "d  the three nodes of shard 0 killed", { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" }, 2,
		  lost_lo, lost_hi, 1, "no holder", "as c" },
		{ "e1 cut in halves for 3 s",
		  { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "no recomputation: both halves have every shard and go on; where the pushing node is on the other side, a wait-then-pull" },
		// (the odd half hears of no client after gone_ms: node 21, the first of it that can be spared in the order,
		// takes the role over, and yields it once the cut heals; written so since the client is in the network. In e1 it
		// may too: 3 s of cut and the period before them, the client's last poll it heard up to a second before the cut:
		// not predicted. Wrong, it costs little: the node keeps its shard's weights, and is back on it ready)
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "the same; the odd half takes a client of its own, which yields as the cut heals", nullptr, {}, false, 2 },
		// The new node of shard 4 finds the start, the empty state, at a dead end while it loads; the recomputation comes
		// a period or two later, in the cut: shard 4's farthest states are on the other side. (First written for a cut of
		// 23 s, when the new node said at once that it had nothing to take; before that the recomputation came as the cut
		// healed, "just reconnected", while the new node found its dead end a second after it was ready; then, with the
		// dead end found once ready, at 30 s)
		{ "e4 the client's side lacks shard 4 for 26 s", { "--fault", "cut:" + B + "@10-36" }, 2, lost_lo, lost_hi, 1,
		  "holders on the other side",
		  "one assignment, one recomputation; the other side, every shard on it, takes a client of its own and goes on, "
		  "follows attempt 2 after the heal, and its client yields",
		  nullptr, {}, false, 2 },
		// The new node of shard 4, assigned at 14 s, finds the start at a dead end while it loads, and the client
		// recomputes at 17 s, before the cut heals: shard 4's nodes on the other side, taken for gone, could go on
		// ("holders on the other side"; the judge's fixed point finishes the request in attempt 1: "information there").
		// The pause is the cut's, as before: the tokens come when it heals; the request ends 6 s later, computed again
		// from the start. (First written with no recomputation, when the node found its dead end once ready, after the
		// heal, and took the state whole instead; first as 8.0 - 10.5 s: wrong, a token in flight when the cut begins
		// still arrives)
		{ "e5 the same, healed after 8 s", { "--fault", "cut:" + B + "@10-18" }, 2, 8.0 - g0, 10.5, 1, "holders on the other side",
		  "one recomputation, in the cut: the tokens come when the cut heals (8 s less a token in flight, + a period + g0)",
		  nullptr, {}, false, 2 },
		// (first written as 1.5 - 3.8 s, asked through a third node after two periods: before a node waiting for a value
		// asked its own stage once the makers asked first were silent)
		// (first written with nodes 18 - 20: node 20, of stage 0 then, holds the client since it is in the network)
		{ "f  shard 3's nodes severed from stage 0's for 18 s",
		  { "--fault", "cut:3,12,21|0-2,9-11,18,19@10-28" }, 1, g0 - 0.03, g0 + 0.7, 0, "",
		  "no recomputation, no assignment: stage 0's output asked of stage 0 after ask_after_ms, and of shard 3's own stage once stage 0's nodes are silent (two answers missing)" },
		// (as c: the shard lost 0.2 s later, and the token after it maybe late by a wait-then-pull through shard 0, <= 0.6
		// s, as in b3. First written lost_hi + 0.5, when its head always waited at the fault: since the device's core
		// is charged it does not, and the pause is not split, 28.7 s)
		{ "g  a node of shard 0 killed, then a shard lost", { "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" },
		  2, lost_lo, lost_hi + 0.2 + 0.6, 1, "no holder", "as c" },
		{ "h  9 nodes left, two of them on shard 0",
		  { "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault", "kill:12@10", "--fault", "kill:13@10",
		    "--fault", "kill:14@10", "--fault", "kill:15@10", "--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10",
		    "--fault", "kill:19@10", "--fault", "kill:21@10" },
		  2, lost_lo - 3, lost_hi - 2, 1, "no holder",
		  "(node 20, the client's, lives: first written with it killed) shard 0's other node goes to shard 7, its shard fetched and read as it comes (12 s; c's read from storage, 15 s: 3 s less)" },
		// The tables are held by the nodes that store a shard of stage 0 (homes 7, 8, 0, 1, 2: they store 3 shards
		// from their home). Shard 0's nodes killed, and with them the others of the shards of its storers 7 and 8 and
		// of stage 0's other shards: every node that holds the tables and is left is alone on its shard and stays,
		// and the node assigned (the lowest-numbered that can go, of shards 3 - 6) holds none: it fetches shard 0's
		// weights from node 7 or 8 and has each step's rows from a node that holds the tables (runtime/node/rows.h).
		// (Written before its first run; node 20, shard 2's third, killed too until it held the client.)
		{ "j  shard 0 lost, the node assigned without the tables",
		  { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10", "--fault", "kill:16@10", "--fault",
		    "kill:17@10", "--fault", "kill:10@10", "--fault", "kill:19@10", "--fault", "kill:11@10" },
		  2, lost_lo - 3, lost_hi - 2, 1, "no holder",
		  "as h: its weights fetched and read as they come (3 s less than c); then every step of shard 0 with its rows from another node", nullptr, {},
		  true },
		{ "i  the client cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|c@10-28" }, 1, g0 - 0.03, g0 + 0.1, 0, "",
		  "nothing changes: it asks them through other nodes" },
		// The client cannot reach shard 4's nodes, the nodes can, and nobody passes questions on (relay off): the
		// client hears of the two from their neighbours (ask_neighbours), and takes them to be there. Not asking
		// them, it takes the two to be gone: while the pipeline goes on, every node it assigns refuses (Assign's guard:
		// its state is farther on than the client last saw of the node named to stay), so a stall is added: stage
		// 0 cut from the rest for less than gone_ms. Then a node goes, is ready at once (loads of 0.2 s) and has no
		// state (no state transfer), and no token comes: a recomputation. (First written without the stall, in a
		// long prompt: 45 assignments, 44 refused, no recomputation; then with relays 0 for relay off, which the
		// judge does not read: it took nodes 4 and 13 to be reachable through a third node, "just reconnected". Stage 0
		// cut with nodes 18 - 20 until node 20 held the client.)
		{ "i2 the client cannot reach shard 4's nodes, their neighbours can; a stall",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "state_transfer=0", "--fault", "cut:4,13|c@2-60", "--fault",
		    "cut:0-2,9-11,18,19|3-8,12-17,21@10-13.9" },
		  1, 4.0, 7.0, 0, "", "nothing changes but the stall: the client hears of them from their neighbours" },
		// Not asking the neighbours, the client takes shard 4's nodes to be gone and assigns a node (refused while the
		// pipeline goes on, taken in the stall). Shard 4's front, by the records the client had of its nodes when the cut
		// began, stays at the prompt, so the window keeps every value since: the node assigned takes the empty state and
		// goes on from it, a third node of shard 4. The cost of not asking the neighbours, which i2 does not pay, is that
		// node moved. (First written as a recomputation in the stall, its node at once saying it had nothing to take, and
		// so measured: before the window went by the shards' fronts; once without a recomputation, the node finding its
		// dead end as the stall ended, when the tokens came again)
		{ "i3 the same, not asking the neighbours",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "state_transfer=0", "--set", "ask_neighbours=0", "--fault", "cut:4,13|c@2-60",
		    "--fault", "cut:0-2,9-11,18,19|3-8,12-17,21@10-13.9" },
		  1, 4.0, 7.0, 1, "",
		  "taken to be gone: in the stall one assignment; its node goes on from the empty state, every value since kept: no recomputation" },
		{ "k  two requests, no fault", { "--requests", "2", "--stagger", "0.4" }, 1, g0 - 0.03, 2 * g0 + 0.1, 0, "",
		  "both done; they share the nodes' compute: between g0 and 2 g0 a token; one client each", nullptr, {}, false, 2 },
		{ "l  two requests, both nodes of a shard killed",
		  { "--requests", "2", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, -1, -1, 1, "no holder",
		  "both recompute once; one node moves" },
		// (first written with shard 2's three nodes killed at 70 s: the requests are done by 64 s,
		// and node 11 has gone to shard 4 at 14 s; then with every request recomputed twice: request 3, waiting
		// its turn at stage 0, still has the values after the empty state when shard 4's new node takes it. Then shard 2's
		// nodes 2 and 20 killed at 45 s; since the client is in the network node 20 holds requests 1 and 2's clients,
		// and node 17 request 3's: shard 8, its other node 8 alone on it, is the shard lost)
		{ "l2 three requests, two shards lost one after the other",
		  { "--requests", "3", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:8@45" },
		  3, -1, -1, 2, "holders cannot go on|no holder", "requests 1 and 2 recompute twice, request 3 once; two nodes move", nullptr, { 3, 3, 2 } },
		// The client's role taken over (protocol/succession.h). Node 21 (shard 3's third) is the first in request 1's
		// order of those the client finds can be spared, and is told so in its polls: it takes the role over once it
		// has heard of no client for gone_ms (4 s after the client's last poll it heard, 3 - 4 s after the fault), from
		// the request and tokens it has. Meanwhile the pipeline goes on, and the requester pulls the tokens of three
		// nodes once none has come for a poll period: a token up to a period and a pull's trip late, one more if the
		// three lack it. (First written with a delegate client the run started, given the user's tokens.)
		{ "m  the client's node killed: the next in the order takes the role over", { "--fault", "kill:c@10" }, 1, g0 - 0.03,
		  g0 + 2.1, 0, "", "no recomputation, attempt 1: node 21 takes the role over and goes on with the tokens it has",
		  nullptr, {}, false, 2 },
		// as c, the client's node killed half a second after the shard: node 21's client begins 3.5 - 4.5 s after the
		// fault, and has heard of no node yet: it takes nodes 4 and 13 to be gone gone_ms after it begins, where c's
		// client did 4 - 5 s after the fault
		{ "n  a shard lost, then the client's node killed",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:c@10.5" }, 2, lost_lo + 3.5, lost_hi + 5, 1,
		  "no holder", "one recomputation, the new client's", nullptr, {}, false, 2 },
		// A wrong judgement: the client's node stopped longer than gone_ms looks gone. Node 21 takes the role over; when
		// node 20 runs again, its client polls, and node 21's, after it in the order, yields: two clients for a while
		{ "o  the client's node stopped for 6 s: two clients, one yields", { "--fault", "stop:c@10-16" }, 1, g0 - 0.03, g0 + 2.1,
		  0, "", "no recomputation, attempt 1; node 21's client yields at 16 s and the node goes back to shard 3", nullptr, {},
		  false, 2 },
		// the same with a shard lost at the stop: node 21's client takes nodes 4 and 13 to be gone gone_ms after it
		// begins (as in n) and assigns, and recomputes once the node assigned finds the start at a dead end while it
		// loads; node 20's, running again at 25 s, follows attempt 2, and node 21's yields. (First written with node 20's
		// client recomputing once the node was ready, when the node found its dead end then)
		{ "o2 the client's node stopped for 15 s, a shard lost: the decisions of two clients",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "stop:c@10-25" }, 2, lost_lo + 3, lost_hi + 5, 1,
		  "no holder", "one assignment and one recomputation (node 21's client): attempt 2", nullptr, {}, false, 2 },
		// (first written for chunks of 64, one in flight: five chunks, the first token after 5 x
		// 4.45 s, 22.3 s measured; with the defaults measured on 240 nodes, rewritten after the run: 16.4 s)
		{ "p  a prompt of 40 chunks, no fault", { "--prompt", "320" }, 1, g0 - 0.03, g0 + 0.05, 0, "",
		  "done (chunks of 8, up to 14 in flight: not checked, the pause is)" },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation: the other node of the shard computes the same chunk" },
		{ "p3 a shard lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" }, 2, -1, -1, 1,
		  "no holder", "one recomputation; the whole prompt again" },
		// what node 7 sends the nodes it needs values from is lost, what they send it arrives.
		// They ask it through others (they do not hear it), and it answers them that way too; it hears
		// them all the time, so it asks them through others, and answers the questions that come
		// directly through others too, only once they have not said for two periods that they hear it
		// (direct_both_ways; with it off: no progress until 60 s). They say so for two periods after they last
		// heard it (8 s): about four periods and a token. Written after a run of the same faults: 4.22 s
		// (as a cut both ways: 2.45 s)
		{ "r  one way: a node's own messages to the nodes it needs lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, 1, g0 - 0.03, 5.0, 0, "",
		  "no recomputation; the node asks and answers through others two periods after they last said they hear it" },
		// what the client sends the nodes that tell it the tokens (stages 0 and 2) is lost from the start, what
		// they send it arrives. Its polls reach them through stage 1's nodes, which pass them on: they hear of it
		// (heard_from), and push it the tokens, its address being its device's (from the plan), as with no fault.
		// (Predicted before the run: 0.81 s and the first token at 5.09 s, as the simulation gave when every node
		// reached every client. First written while a client was a host of its own, whose address the nodes learnt
		// from its polls passed on (relayed_from), as they now learn a requester's; node 20 among stage 0's then)
		{ "s  one way: the client's messages to stages 0 and 2 lost from the start", { "--fault", "oneway:c|0-2,6-11,15-19@0-60" },
		  1, g0 - 0.03, g0 + 0.05, 0, "",
		  "no recomputation; stages 0 and 2 hear of the client from its polls passed on through stage 1's nodes, and push it "
		  "the tokens" },
	};
	// The real number of shards, answers lost, most shards down to one node. A hundred shards lose
	// one node and shard 5 both, with one message in twenty lost. The client sees a node in a period
	// with probability 0.95 x 0.95; that all 224 shards answer within one period happens once in a
	// hundred thousand periods, so a client that needed that would never recompute. Without loss
	// the same faults give: shard 5 assigned at 14 s, read by 29 s, the recomputation at 31 s, the prompt's
	// three chunks and the token again 7.2 s later, 26.7 s after the token before the fault. With
	// loss, a second more for each answer of shard 5's new node that is lost (one in ten), three more
	// if the assignment is; and then the node assigned in its place may not store the shard: it fetches it
	// and reads it as it comes, 12 s, no more than a read from storage (first written as 15 s more, when a
	// fetched shard was read from storage after); the token before the fault may be late too, by a lost answer
	// (up to 2.8 s off the pause). (First written 29.5 - 51 s, then 27.5, with a prompt of one chunk: 30.3 s
	// without loss. The defaults measured on 240 nodes cut it into chunks of 8, 14 in flight: 3.6 s
	// sooner.) From 19 s since the head went over every shard (from 23.9 before): the token in flight at the fault
	// came once shard 5's node was ready, as lost_lo says, while the recomputation came after it; now that the node
	// finds its dead end while it loads, the recomputation comes before, and that token is computed again with the
	// rest: measured 31.0 s (22.0 before), the request ending 4.2 s later, a token's time on 14 stages (lost_hi
	// says why). The faults at 12 s since the device's core is charged
	// (item 122): the first token comes at 10.1 s (9.6 s before), and at 10 s they fell before it; the token before them
	// 1.9 s before them, not 0.4 s as when the pauses were written: 1.5 s more at most.
	{
		Scenario q{ "q  224 shards, 5% loss, 100 shards down to one node, a shard lost",
			    { "--stages", "14", "--P", "16", "--replicas", "2", "--spares", "0", "--loss", "0.05", "--n-gen", "6", "--seconds",
			      "300", "--fault", "kill:5@12", "--fault", "kill:229@12" },
			    2, 19.0, 47.4 + 1.5, 1, "no holder", "one assignment, one recomputation, as with no loss and two nodes on every shard" };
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
		// (x1 first written with node 4 killed: a node that is gone lacks nothing; x2 first with the two
		// requests 0.4 s apart: every node then begins them in the same order, and with no
		// yielding they still go on, one after the other)
		// (without state transfer, so that node 4, which takes the empty state, stays at its dead end at step 0: with it,
		// it would take node 13's state and go on. First written with the empty state taken only as a checkpoint, and that
		// switched off)
		{ "x1 broken clients: recompute as soon as one node cannot go on",
		  { "--blind", "--set", "state_transfer=0", "--fault", "restart:4@10-11" }, 0, -1, -1,
		  -1, "", "node 4 comes back ready, at a dead end, node 13 goes on: a recomputation that should not have been",
		  "could go on" },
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
		{ "x5 broken clients: never recompute", { "--no-recompute", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 0, -1, -1, -1,
		  "", "a shard lost and no recomputation: the judge says so", "no recomputation" },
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
		if (!base.trace.empty()) {
			std::filesystem::create_directories(base.trace);
			o.trace = base.trace + "/" + std::string(s.name).substr(0, std::string(s.name).find(' ')) + ".trace";
		}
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
		printf("      measured: done %d, pause %.2f s, first %.2f s, total %.2f s, recomputations %d%s, moves %llu, clients %llu%s\n", r.done,
		       r.pause, r.first, r.total, r.recomputations, why.c_str(), (unsigned long long)r.moves, (unsigned long long)r.clients,
		       r.rows_remote ? (", rows from another node in " + std::to_string(r.rows_remote) + " steps").c_str() : "");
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
