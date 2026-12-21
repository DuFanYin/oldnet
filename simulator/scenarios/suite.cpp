// simulate's scenarios (--suite).
#include <cstdio>
#include <filesystem>
#include <print>

#include "protocol/succession.h"
#include "simulator/run.h"
#include "simulator/scenarios/suite.h"

using namespace protocol;

namespace simulator {

// The scenarios, each with what must happen, written down before the run; and the simulation's checks broken
// on purpose, each with the problem it must report (so that a check that stops seeing what it is for is found
// out). 22 nodes on their home shards: shards 0 - 3 have three nodes each (n, n + 9, n + 18), shards 4 - 8 two (n,
// n + 9); but node 20 (shard 2's third) leaves its shard at the start for the coordinator's role of requests 1 and 2, the
// first of the nodes that can be spared in their order of succession (layout_first_coordinator), and node 17 (shard 8's
// second) for request 3's. 40 tokens generated; the faults fall at 10 s, in the middle of them. g0: the time
// between two tokens with no fault, 3 x 0.26 s, and each stage's step pushed back by its nodes' cores' high work
// meanwhile (the device's core, device/core.h; each input of the protocol charged its kind's average on this layout,
// simulator/cluster/config.h, ProtocolWork; a device's inputs a second here: 47 ticks, 3 other wakes, 5 of the
// compute's answers, 120 messages): its ticks, 1.3 ms, its messages in and out, ~1.5 ms, the answers, 0.2 ms, and
// what is charged while it waits at its all-reduces, which puts off its taking their sums in, ~1 ms: ~4 ms; and the network
// (the default links: 20 ms one way, 20 Mbit up): each stage's two all-reduces, ~30 ms each (a node's 8 KB partial sum
// to its tensor-parallel group's two other nodes, ~8 ms; then across and down); a stage's hand-on to the next stage
// joined to its last all-reduce, the 32 KB the next stage adds the handoff's partial sums to (R) its only more, ~13 ms
// of the link up: ~20 ms each of the two; the last stage's hand-on to the head, ~40 ms (the 32 KB, ~14 ms; then across
// and down), and the head's ~70 ms (its input out, its partial sums back, the token to stage 0).
struct Scenario {
	const char *name;
	std::vector<std::string> args;
	uint64_t attempt;			// of every request at the end
	double pause_lo, pause_hi;	// the longest time between two tokens (-1: not predicted)
	int moves;			// nodes that changed shard (-1: not predicted)
	const char *why;		// the verdict every recomputation's shards must have ("": none; a|b: a or b). Not of
					// a shard, "information there" (Oracle::recomputing) is shown, not predicted
	const char *says;
	const char *must = nullptr;	// broken on purpose: a problem with this in it must be reported
	std::vector<uint64_t> each = {};	// the attempt of each request at the end, when they differ
	bool rows_remote = false;	// a node of stage 0 has a step's rows from another node (it does not hold the
					// tables stage 0 reads: Layout::holds_tables), else none does
	int coordinators = -1;		// the coordinators the requests had, all of them (a take-over: one more; -1: not predicted)
	// ... and up to this many more: nodes that come to take the role over within a poll round of each other may both
	// take it, one stepping down once it hears the other (protocol/succession.h), as the network's timing has it
	int race = 0;
};

int suite(const SimulateOptions &base)
{
	for (const char *k : { "stages", "P", "replication", "spares", "store", "n-gen", "seconds", "fault", "requests", "stagger", "prompt",
			       "random" })
		if (base.given.count(k)) {
			std::println(stderr, "--suite sets --{} itself, scenario by scenario", k);
			return 2;
		}
	// The scenarios are written for no checkpoints and one chunk of the prompt kept: a shard lost is computed again
	// from the start (but c1 - c7, which set them). The default takes checkpoints and keeps 16 chunks; the random sets
	// run with it (and with --set checkpoint_every=0 to compare).
	// A shard lost: its new node, while it loads the shard, asks of what the first step from the attempt's start (the
	// empty KV cache) needs, step 0's values, which retention let go once every shard was past the prompt's one chunk
	// kept: a lost value. Its record says it cannot progress, and the coordinator recomputes before the node is ready, the shard
	// without a KV cache that can progress: "no location". With 16 chunks kept the prompt's values stay until every
	// shard is 16 steps past them, so a shard lost before then goes on from the empty KV cache (c7)
	for (const auto &[k, v] : { std::pair{ "checkpoint_every", 0 }, std::pair{ "retention_chunks", 1 } })
		if (base.given.count(std::string("set ") + k)) {
			std::println(stderr, "--suite sets {} itself ({})", k, v);
			return 2;
		}
	const double g0 = 0.802 + 3 * 0.004 + 3 * 2 * 0.03 + 2 * 0.02 + 0.04 + 0.07;
	// Every 8 tokens (checkpoint_every) each shard's checkpoint goes to its storage locations: of a request of 320 tokens' prompt
	// 2.2 MB, 1843 datagrams a copy, which a node of the shard's core sends (10.5 us each) and each storage location's takes in (36 us), each
	// while it computes: that token's steps are pushed back, up to g_ckpt more between two tokens
	const double g_ckpt = 0.08;
	// At the first decode step the nodes that push go back to the layout's order: in the prompt the node that pushes a
	// chunk's R (256 KB, ~105 ms of its link up) did its steps later than its shard's other by more than
	// missing_timeout_ms and fell behind (pushing_nodes.cpp); the first decode steps' records tell otherwise, and while
	// the nodes have them at different times a taker may be pushed a value by none: it pulls it, the all-reduce's wait
	// (missing_timeout_ms), an ask's round trip, the word of a node that does not push it awaited missing_timeout_ms, and
	// the value whole a round trip later. Up to g_flip more on that token
	const double g_flip = 0.14;
	// A shard lost: its representative's next poll (<= 1) + a period for it to owe its answer (1), when the shard is polled
	// whole + failure_timeout_ms (4) + the coordinator's next period (<= 1) + the shard load (15) + the request computed
	// again to the token in flight at the fault (the prompt's three chunks through the lost shard's stage and those after
	// it, ~3.1; the five or six tokens before the fault, ~0.5 each, the stages before ahead: 5.6 - 6.2): up to 28.2 from
	// the fault (first written 26.2, when every node was polled every period and failed failure_timeout_ms after it was last heard of),
	// less what the stages before the lost shard's compute again while it loads; and the pause runs from the last token
	// before the fault, up to a token's time (g0) before it.
	// The recomputation comes in the load: the new node's lost value (a pull's answers, <= 0.6 after the assignment) and
	// two periods to see it and decide. A step whose head waits at the fault for the lost shard's rows is computed
	// again with the rest: where the fault falls so (c3, q), the pause is not split at the node's being ready, and where
	// the stages before the lost shard's can compute nothing meanwhile (q: it is on stage 0), the request ends a token's
	// time later than when that token came first.
	const double lost_lo = 20, lost_hi = 28.2 + g0;
	// A shard pulled of k nodes that hold it (the stand-in model's 30 MB, at most five at once: Link::pulled_ns), then read
	// from storage as c's is: c's pause and the pull more, up to a tenth more and half a second (the ranges' asks hide
	// behind what comes; no loss, and the holders' links idle while the request waits on the shard)
	auto pulled = [&](int k) { return protocol::Link{}.pulled_ns(30000000, k) / 1e9; };
	const std::string B = "4,9-17,19,21";
	std::vector<Scenario> all = {
		{ "a  no fault", {}, 1, g0 - 0.03, g0 + 0.05 + g_flip, 0, "", "done, no recomputation, one coordinator", nullptr, {}, false, 1 },
		{ "b1 the node of a shard that pushes its output killed", { "--fault", "kill:13@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b2 the node of a shard that pushes its partial sums killed", { "--fault", "kill:4@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b3 a node of shard 0 killed", { "--fault", "kill:0@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "", "the same: shard 0 is not special" },
		// Node 4 restarts at 10 s (loads of 0.2 s) beside node 13, takes node 13's KV cache and goes on with it; node
		// 13 is killed at 13 s, and node 4 has the shard's KV cache: as b1. Its twin without KV caches: node 4 takes the
		// attempt's start, the empty KV cache, and stays at its lost value at step 0 (retention let the values go), node 13
		// goes on; once node 13 has failed the shard is stalled, and the coordinator recomputes from the start: failure_timeout_ms (4) + a
		// period to hear it and two to decide (<= 3) + the request computed again to where it was (the prompt 1.6, some 13
		// tokens in the pipeline 2.4 - 4), less up to one token's time since the last token before the fault
		{ "b4 a node restarted takes its shard's KV cache, then the shard's other node killed",
		  { "--load-ms", "200", "--fault", "restart:4@10-10.5", "--fault", "kill:13@13" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation: node 4 caught up before node 13 was killed; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b4o the same without KV caches",
		  { "--load-ms", "200", "--set", "kv_cache_transfer=0", "--fault", "restart:4@10-10.5", "--fault", "kill:13@13" }, 2, 8.0,
		  13.0, 0, "locations cannot progress", "one recomputation from the start: node 4 stayed at its lost value" },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, lost_lo, lost_hi, 1,
		  "no location", "one assignment, one recomputation" },
		// The same with checkpoints (every 8 tokens; the prompt's three chunks are steps 0-2, a checkpoint at its last,
		// then at 10, 18 ...). A recomputation starts from the completed checkpoint, if every shard's is written on a
		// location that is alive, else from the start; a shard lost does not go on from a checkpoint by itself. Shard 4's
		// nodes are 4 and 13 (13 pushes its output; the two share its checkpoints' copies); its storage locations off the shard
		// 3, 12, 21, 5, 14 (homes 3 and 5: the block of homes 3 - 5 stores shards 3 - 5).
		// (First written with local repairs, each with a twin that left it out: the node assigned went on from its own
		// checkpoint, a node that could not progress took one, the storage locations kept the level below the completed checkpoint, a KV cache carried its
		// values. A recomputation from the completed checkpoint stands for them all.)
		{ "c1 the same with checkpoints",
		  { "--set", "checkpoint_every=8", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, 19.0, 27.0, 1, "no location",
		  "one recomputation, from the completed checkpoint (X(·, 2) or X(·, 10)): the node assigned, a storage location of shard 4, reads its own" },
		// A prompt of 320 tokens (40 chunks, one a step; the first token at 19 s without a fault); shard 4's nodes killed
		// at 1 s, before the last stage's first step: every shard's progress is at the start, so retention keeps every
		// value, and the node assigned goes on from the empty KV cache
		{ "c2 a shard lost before the last stage's first step",
		  { "--set", "checkpoint_every=8", "--prompt", "320", "--fault", "kill:4@1", "--fault", "kill:13@1" }, 1, g0 - 0.03,
		  g0 + 0.05 + g_ckpt + g_flip, 1, "", "no recomputation: the node assigned takes the empty KV cache (every value after it is kept)" },
		// The same prompt, 16 chunks kept, shard 4's nodes killed at 19 s, the last stage past step 20 (at 18.3 s): step 0's
		// values are gone, the node assigned at a lost value; the recomputation starts from the newest checkpoint in the
		// prompt that every shard has written (one after every checkpoint_every chunks: X(·, 15), taken at 14.5 s and on its
		// three storage locations 2.7 s later, 2.2 MB each at 20 Mbit; X(·, 23) is taken at 20.5 s). The pause is between
		// generated tokens, after it
		{ "c5 a shard lost in the prompt, the last stage well into it",
		  { "--set", "checkpoint_every=8", "--set", "retention_chunks=16", "--prompt", "320", "--fault", "kill:4@19", "--fault", "kill:13@19" }, 2,
		  g0 - 0.03, g0 + 0.05 + g_ckpt + g_flip, 1, "no location", "one recomputation, from a checkpoint in the prompt" },
		{ "c5o the same without checkpoints in the prompt",
		  { "--set", "checkpoint_every=8", "--set", "retention_chunks=16", "--set", "prompt_checkpoints=0", "--prompt", "320", "--fault",
		    "kill:4@19", "--fault", "kill:13@19" },
		  2, g0 - 0.03, g0 + 0.05 + g_ckpt + g_flip, 1, "no location", "one recomputation, from the start" },
		// nodes 4 and 13's messages to the storage locations lost from 19 s to 28.5 s (the two share the copies of shard 4's
		// checkpoints, each sending to half the locations): X(4, 26) is held by 4 and 13 alone, and is the
		// completed checkpoint once they say it is written; then both are killed. The completed checkpoint only rises: nobody
		// holds it, and the recomputation starts from the start (the storage locations' X(4, 18), below it, they let go). The token in
		// flight at the kill waits for shard 4's rows of the head; the recomputation comes in the node assigned's load,
		// before it gives them, and that token is computed again with the rest: the pause runs from the token before the
		// kill (up to a token's time before it: in the one-way cut, the checkpoints' copies lost and pulled again, ~1.4 s)
		// to the first after the request is computed again, the load (up to 21.5 s from the kill: first written 19.5, when
		// the shard's nodes failed failure_timeout_ms after they were last heard of, as with lost_hi) and some 30 steps
		// after it, stage 0 ahead by steps_in_flight meanwhile.
		{ "c3 the completed checkpoint on the shard only, shard lost",
		  { "--set", "checkpoint_every=8", "--fault", "oneway:4,13|3,5,12,14,21@19-28.5", "--fault", "kill:4@28.5", "--fault",
		    "kill:13@28.5" },
		  2, 29.5, 34.0 + 1.4, 1, "no location", "one recomputation, from the start: X(4, 26) went with its locations" },
		// node 13 stopped in a step at 5 s (step 3; six all-reduces a step, a token every 1.57 s); node 4 goes on past the
		// checkpoints at 10 and 18 and more than retention_steps steps (step 24 at 39 s), and is killed at 39 s: node 13 comes
		// back at 40 s in a step whose values are gone, at a lost value. Once node 4 has failed the shard is stalled, and the
		// recomputation starts from X(·, 18). The pause, from the last token before the stall: that token is of the last step
		// node 4 finished, which comes 0.67 s after it, a step every 1.56 s: from 0.67 s after the kill to 0.89 s before it.
		// Then node 4 found failed 4 s after the kill, node 13's lost value one or two periods later, its record and the
		// coordinator's decision on the answers to its next poll up to two periods more (5 - 8 s); then every node reading
		// X(·, 18) from its storage and the six steps after it again (their tokens known: a stage's step each, 0.55 s with
		// six all-reduces, the stages one step apart) and the token through the head (4.2 - 4.6 s): 8.5 - 13.5 s. (First
		// written up to 12.0 s, with the last token at the kill at the latest. Stopped until 30 s, node 4 killed at 29 s,
		// node 13 is 14 steps behind: it catches up from the values kept, with no recomputation.)
		{ "c4 a node stopped in a step, its shard's other killed",
		  { "--set", "checkpoint_every=8", "--allreduces", "6", "--fault", "stop:13@5-40", "--fault", "kill:4@39" }, 2, 8.5, 13.5, 0,
		  "locations cannot progress", "one recomputation, from X(·, 18)" },
		// A node takes a KV cache, and its giver is killed while a node of the next stage still needs what it handed on
		// before. One shard a stage (P = 1), so what a stage hands on is held by that shard's nodes alone; 8 nodes, shard
		// q's q and q + 3, and nodes 6 and 7 of shards 0 and 1; node 4 leaves shard 1 at the start for the coordinator's role
		// (the first in request 1's order of those the layout spares). Node 5 (shard 2) is stopped from 3 to 7.5 s, its
		// shard's other node 2 killed at 7 s, node 1 at 7.2 s; node 7 (shard 1) restarts at 4.3 s (loads of 0.2 s) and
		// takes node 1's KV cache. Node 5 then needs stage 1's outputs of steps that node 1 alone made: those after node 5
		// is pushed to no longer (its last record at 2.1 s, renewed till 4.6 s: from step 8 on) and up to the one whose KV
		// cache node 7 took (asked a poll period after it took the empty one, catch_up_hint: ~5.7 s, step 10 or 11, in by
		// ~6.0 - 6.4 s). Asked between 4.65 and 6.8 s it is so. (Written as the scenario that showed it, after a run, with
		// node 5 stopped at 4 s and node 7 restarting at 5 s: node 7's KV cache then came close to node 1's kill)
		{ "c6 a node takes a KV cache, then its giver is killed",
		  { "--P", "1", "--spares", "2", "--load-ms", "200", "--fault", "restart:7@3.8-4.3", "--fault", "stop:5@3-7.5", "--fault", "kill:2@7",
		    "--fault", "kill:1@7.2" },
		  2, 8.5, 10.5, 0, "locations cannot progress", "one recomputation from -1: stage 1's outputs of node 5's missed steps are lost" },
		// Both nodes of a shard killed as in c, with the settings' 16 chunks of the prompt kept: at 10 s the last stage
		// is under 16 steps past the prompt's chunks (steps 0-2), so every value since the start is kept and the node
		// assigned goes on from the empty KV cache. (Written after check c80's run of c with 16 kept, which showed it:
		// c, d, e4, g, h, j, l, l2 and n then recomputed nothing; pause 23.6 s)
		{ "c7 both nodes of a shard killed, the prompt's 16 chunks kept",
		  { "--set", "retention_chunks=16", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 1, lost_lo, lost_hi, 1, "",
		  "no recomputation: the node assigned takes the empty KV cache, every value after it still kept" },
		{ "d  the three nodes of shard 0 killed", { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" }, 2,
		  lost_lo, lost_hi, 1, "no location", "as c" },
		{ "e1 cut in halves for 3 s",
		  { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "no recomputation: both halves have every shard and go on; where the pushing node is on the other side, a wait-then-pull" },
		// (the odd half hears of no coordinator after failure_timeout_ms: node 21, the first of it that can be spared in the order,
		// takes the role over, and steps down once the cut heals; written so since the coordinator is in the network. In e1 it
		// may too: 3 s of cut and the period before them, the coordinator's last poll it heard up to a second before the cut:
		// not predicted. Wrong, it costs little: the node keeps its shard's weights, and is back on it ready. In e2, node 21
		// can leave shard 3 only once node 12 of it is seen to progress again, about 13.6 s; node 19, twelfth, could since
		// the side heard of no coordinator, and its place's wait (twelve poll rounds) ends within tens of ms of then: it
		// takes the role too if that is before node 21's first poll has crossed the network to it, and steps down at once,
		// as in e4: one coordinator more, or none, as the timing has it. First written with none, when a node told its
		// record every period and node 12's progress was seen earlier)
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "the same; the odd half takes a coordinator of its own (and maybe one more, which steps down at once), which steps "
		  "down as the cut heals",
		  nullptr, {}, false, 2, 1 },
		// The new node of shard 4 finds the start, the empty KV cache, at a lost value while it loads; the recomputation comes
		// a period or two later, in the cut: shard 4's farthest KV caches are on the other side. (First written for a cut of
		// 23 s, when the new node said at once that it had nothing to take; before that the recomputation came as the cut
		// healed, "just reconnected", while the new node found its lost value a second after it was ready; then, with the
		// lost value found once ready, at 30 s.) On the other side node 21, the first in the order, can leave shard 3 only
		// once node 12 of it is seen to progress again (13.88 s); node 19, eleventh, could since the side heard of no
		// coordinator, and its place's wait ends within tens of ms of then: it takes the role too if that is before node
		// 21's first poll has crossed the network to it, and steps down at once (the order holds among nodes that can
		// take the role within a poll round of each other): one coordinator more, or none, as the timing has it
		{ "e4 the coordinator's side lacks shard 4 for 26 s", { "--fault", "cut:" + B + "@10-36" }, 2, lost_lo, lost_hi, 1,
		  "locations on the other side",
		  "one assignment, one recomputation; the other side, every shard on it, takes a coordinator of its own (and maybe one "
		  "more, which steps down at once) and goes on, follows attempt 2 after the heal, and its coordinator steps down",
		  nullptr, {}, false, 2, 1 },
		// The cut heals before the coordinator's side can tell shard 4's KV caches lost: the new node of shard 4, assigned
		// at about 17 s (as lost_hi: its representative owes its answer a period after its poll, and shard 4's nodes on the
		// other side fail failure_timeout_ms after the shard is polled whole), asks those nodes for what the start needs
		// only then, and takes them as failed failure_timeout_ms on, after the heal: no recomputation, the request goes on
		// in attempt 1 with the KV caches of the other side. The pause is the cut's: the tokens come when it heals. (First
		// written with a recomputation at 17 s, in the cut, when every node was polled every period and failed
		// failure_timeout_ms after it was last heard of; that path, a recomputation in the cut from the locations on the
		// other side, is e4's; first as 8.0 - 10.5 s: wrong, a token in flight when the cut begins still arrives)
		{ "e5 the same, healed after 8 s", { "--fault", "cut:" + B + "@10-18" }, 1, 8.0 - g0, 10.5, 1, "",
		  "no recomputation: the cut heals before the new node takes the other side's nodes as failed; the tokens come when the "
		  "cut heals (8 s less a token in flight, + a period + g0); the other side takes the role over, as in e4",
		  nullptr, {}, false, 2, 1 },
		// The cut begins as stage 1 waits for step 8's input, before stage 0 has made it: shard 3's nodes ask stage 0's after
		// ask_after_ms (0.5 s), across the cut, and the question goes through a third node once it has gone unanswered
		// directly for two poll periods (Contact::relay_due); stage 1's other shards keep no input they took, so it comes
		// from stage 0's nodes that way, its answer back through the third node (two legs, ~0.1 s): up to g0 + 2.6 s. (First
		// written up to g0 + 1.4 s, then g0 + 2.5 s with the pull of its pieces, when a pull silent for two missing answers,
		// ~0.13 s, went through a third node at once)
		{ "f  shard 3's nodes severed from stage 0's for 18 s",
		  { "--fault", "cut:3,12,21|0-2,9-11,18,19@10-28" }, 1, g0 - 0.03, g0 + 2.6, 0, "",
		  "no recomputation, no assignment: stage 0's output asked of stage 0 after ask_after_ms, and through a third node once the "
		  "question has gone unanswered directly for two poll periods" },
		// (as c: the shard lost 0.2 s later, and the token after it maybe late by a wait-then-pull through shard 0, <= 0.6
		// s, as in b3. First written lost_hi + 0.5, when its head always waited at the fault: since the device's core
		// is charged it does not, and the pause is not split, 28.7 s)
		{ "g  a node of shard 0 killed, then a shard lost", { "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" },
		  2, lost_lo, lost_hi + 0.2 + 0.6, 1, "no location", "as c" },
		{ "h  9 nodes left, two of them on shard 0",
		  { "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault", "kill:12@10", "--fault", "kill:13@10",
		    "--fault", "kill:14@10", "--fault", "kill:15@10", "--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10",
		    "--fault", "kill:19@10", "--fault", "kill:21@10" },
		  2, lost_lo + 1 + pulled(2), lost_hi + 1 + pulled(2) / 0.59 + 0.5, 1, "no location",
		  "(node 20, the coordinator's, lives: first written with it killed) shard 0's other node goes to shard 7, its weights pulled of the two "
		  "nodes left that hold them (6 and 8), then read from its storage: c's pause and the pull, and a period: the spares killed, who "
		  "can go is on a shard whose representative alone is polled, suspect, and asked first (first written without it, when every "
		  "node was polled every period). The pull as measured: 59% of its two holders' links up (30 MB in 10.2 s, against 6.2 s), "
		  "why not yet known (first written up to a tenth more than on idle links)" },
		// The tables are held by the nodes that store a shard of stage 0: those of homes 0, 1, 2, the block of stage 0's
		// shards. Shard 0's nodes killed, and with them the others of stage 0's other shards: every node that holds the
		// tables and is left is alone on its shard and stays (1, 2; node 20 holds the coordinator), and the node assigned
		// (the lowest-numbered that can go, of shards 3 - 8) holds none: it pulls shard 0's weights of the three nodes left that
		// hold them (1, 2, 20) and has each step's rows from a node that holds the tables. (Written before its first run;
		// node 20, shard 2's third, killed too until it held the coordinator. With each node storing its home and the two
		// shards after it, homes 7 and 8 stored shard 0 too, and the other nodes of shards 7 and 8 were killed with them.)
		{ "j  shard 0 lost, the node assigned without the tables",
		  { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10", "--fault", "kill:10@10", "--fault",
		    "kill:19@10", "--fault", "kill:11@10" },
		  2, lost_lo + pulled(3), lost_hi + 1.1 * pulled(3) + 0.5, 1, "no location",
		  "as h: its weights pulled of the three left that hold them, and read; then every step of shard 0 with its rows from another node",
		  nullptr, {},
		  true },
		{ "i  the coordinator cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|c@10-28" }, 1, g0 - 0.03, g0 + 0.1 + g_flip, 0, "",
		  "nothing changes: it asks them through other nodes" },
		// The coordinator cannot reach shard 4's nodes, the nodes can, and nobody passes questions on (relay off): the
		// coordinator hears of the two from their neighbours (ask_neighbours), and takes them to be alive. Not asking
		// them, it takes the two to have failed: while the pipeline goes on, every node it assigns refuses (Assign's guard:
		// its KV cache is farther on than the coordinator last saw of the node named to stay), so a stall is added: stage
		// 0 cut from the rest for less than failure_timeout_ms. Then a node goes, is ready at once (loads of 0.2 s) and has no
		// KV cache (no KV cache transfer), and no token comes: a recomputation.
		{ "i2 the coordinator cannot reach shard 4's nodes, their neighbours can; a stall",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "kv_cache_transfer=0", "--fault", "cut:4,13|c@2-60", "--fault",
		    "cut:0-2,9-11,18,19|3-8,12-17,21@10-13.9" },
		  1, 4.0, 7.0, 0, "", "nothing changes but the stall: the coordinator hears of them from their neighbours" },
		// Not asking the neighbours, the coordinator takes shard 4's nodes to have failed and assigns a node (refused while the
		// pipeline goes on, taken in the stall). Shard 4's progress, by the records the coordinator had of its nodes when the cut
		// began, stays at the prompt, so retention keeps every value since: the node assigned takes the empty KV cache and
		// goes on from it, a third node of shard 4. The cost of not asking the neighbours, which i2 does not pay, is that
		// node moved. (First written as a recomputation in the stall, its node at once saying it had nothing to take, and
		// so measured: before retention went by the shards' progress; once without a recomputation, the node finding its
		// lost value as the stall ended, when the tokens came again)
		{ "i3 the same, not asking the neighbours",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "kv_cache_transfer=0", "--set", "ask_neighbours=0", "--fault", "cut:4,13|c@2-60",
		    "--fault", "cut:0-2,9-11,18,19|3-8,12-17,21@10-13.9" },
		  1, 4.0, 7.0, 1, "",
		  "taken to have failed: in the stall one assignment; its node goes on from the empty KV cache, every value since kept: no recomputation" },
		{ "k  two requests, no fault", { "--requests", "2", "--stagger", "0.4" }, 1, g0 - 0.03, 2 * g0 + 0.1, 0, "",
		  "both done; they share the nodes' compute: between g0 and 2 g0 a token; one coordinator each", nullptr, {}, false, 2 },
		{ "l  two requests, both nodes of a shard killed",
		  { "--requests", "2", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, -1, -1, 1, "no location",
		  "both recompute once; one node moves" },
		// node 20 holds requests 1 and 2's coordinators and node 17 request 3's: shard 8, its other node 8 alone on it, is the
		// shard lost
		{ "l2 three requests, two shards lost one after the other",
		  { "--requests", "3", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:8@45" },
		  3, -1, -1, 2, "locations cannot progress|no location", "requests 1 and 2 recompute twice, request 3 once; two nodes move", nullptr, { 3, 3, 2 } },
		// The coordinator's role taken over (protocol/succession.h). The first in request 1's order of those the
		// coordinator finds can be spared is told so in its polls: node 21 (shard 3's third), or node 15 (shard 6's second)
		// when node 21 is the farthest on of its shard as the coordinator polls (the guard keeps it there), as at 10 s. It
		// takes the role over once it has heard of no coordinator for failure_timeout_ms (4 s after the coordinator's last poll it
		// heard, 3 - 4 s after the fault), from the request and tokens it has. Node 10, the next, may take it too: it heard
		// of the coordinator last a poll round before node 15 did, and steps down as it hears of node 15's. Meanwhile the
		// pipeline goes on, and the requester pulls the tokens of three nodes once none has come for a poll period: a token
		// up to a period and a pull's trip late, one more if the three lack it. (First written with a delegate coordinator
		// the run started, given the user's tokens.)
		{ "m  the coordinator's node killed: the next in the order takes the role over", { "--fault", "kill:c@10" }, 1, g0 - 0.03,
		  g0 + 2.1, 0, "", "no recomputation, attempt 1: the next in the order takes the role over and goes on with the tokens it has",
		  nullptr, {}, false, 2, 1 },
		// as c, the coordinator's node killed half a second after the shard: node 21's coordinator begins 3.5 - 4.5 s after the
		// fault, and has heard of no node yet: it takes nodes 4 and 13 to have failed failure_timeout_ms after it begins, where c's
		// coordinator did 4 - 5 s after the fault
		{ "n  a shard lost, then the coordinator's node killed",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:c@10.5" }, 2, lost_lo + 3.5, lost_hi + 5, 1,
		  "no location", "one recomputation, the new coordinator's", nullptr, {}, false, 2 },
		// A wrong judgement: the coordinator's node stopped longer than failure_timeout_ms looks failed. The next in the order
		// takes the role over (as in m, and node 10 with it for a moment); when node 20 runs again, its coordinator polls,
		// and the other's, after it in the order, steps down: two coordinators for a while
		{ "o  the coordinator's node stopped for 6 s: two coordinators, one steps down", { "--fault", "stop:c@10-16" }, 1, g0 - 0.03, g0 + 2.1,
		  0, "", "no recomputation, attempt 1; the other coordinator steps down at 16 s and its node goes back to its shard", nullptr, {},
		  false, 2, 1 },
		// the same with a shard lost at the stop: node 21's coordinator takes nodes 4 and 13 to have failed failure_timeout_ms after it
		// begins (as in n) and assigns, and recomputes once the node assigned finds the start at a lost value while it
		// loads; node 20's, running again at 25 s, follows attempt 2, and node 21's steps down.
		{ "o2 the coordinator's node stopped for 15 s, a shard lost: the decisions of two coordinators",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "stop:c@10-25" }, 2, lost_lo + 3, lost_hi + 5, 1,
		  "no location", "one assignment and one recomputation (node 21's coordinator): attempt 2", nullptr, {}, false, 2 },
		{ "p  a prompt of 40 chunks, no fault", { "--prompt", "320" }, 1, g0 - 0.03, g0 + 0.05 + g_flip, 0, "",
		  "done (chunks of 8, up to 14 in flight: not checked, the pause is)" },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation: the other node of the shard computes the same chunk" },
		{ "p3 a shard lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" }, 2, -1, -1, 1,
		  "no location", "one recomputation; the whole prompt again" },
		// what node 7 sends the nodes it needs values from is lost, what they send it arrives.
		// They ask it through others (they do not hear it), and it answers them that way too; it hears
		// them all the time, so it asks them through others, and answers the questions that come
		// directly through others too, only once they have not said for two periods that they hear it
		// (Contact::hears_back; without it: no progress until 60 s). They say so for two periods after they last
		// heard it (8 s): about four periods and a token. Written after a run of the same faults: 4.22 s
		// (as a cut both ways: 2.45 s)
		{ "r  one way: a node's own messages to the nodes it needs lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, 1, g0 - 0.03, 5.0, 0, "",
		  "no recomputation; the node asks and answers through others two periods after they last said they hear it" },
		// what the coordinator sends the nodes that tell it the tokens (stages 0 and 2) is lost from the start, what
		// they send it arrives. Its polls reach them through stage 1's nodes, which pass them on: they hear of it
		// (heard_from), and push it the tokens, its address being its device's (from the plan), as with no fault.
		// (Predicted before the run: 0.81 s and the first token at 5.09 s, as the simulation gave when every node
		// reached every coordinator. First written while a coordinator was a host of its own, whose address the nodes learnt
		// from its polls passed on (relayed_from), as they now learn a requester's; node 20 among stage 0's then)
		{ "s  one way: the coordinator's messages to stages 0 and 2 lost from the start", { "--fault", "oneway:c|0-2,6-11,15-19@0-60" },
		  1, g0 - 0.03, g0 + 0.05 + g_flip, 0, "",
		  "no recomputation; stages 0 and 2 hear of the coordinator from its polls passed on through stage 1's nodes, and push it "
		  "the tokens" },
	};
	// The real number of shards, answers lost, most shards down to one node: a hundred shards lose one node and shard
	// 5 both, with one message in twenty lost. The recomputation comes once shard 5's new node has the shard (assigned,
	// then reading or fetching it); the token in flight at the fault is computed again with the rest.
	{
		Scenario q{ "q  320 shards, 5% loss, 100 shards down to one node, a shard lost",
			    { "--stages", "20", "--P", "16", "--replication", "2", "--spares", "0", "--store", "5", "--loss", "0.05", "--n-gen", "6",
			      "--seconds", "300", "--fault", "kill:5@36", "--fault", "kill:325@36" },
			    2, 19.0, 39.2 + 22.2, 1, "no location", "one assignment, one recomputation, as with no loss and two nodes on every shard" };
		// At 20 x 16 (first written for 14 x 16, 448 nodes). The faults come midway between the first token and the
		// second, so that the pause is the recovery's: with one message in twenty lost the first token comes at 29 to
		// 31.6 s (seeds 1 to 5), the next some 11 s later. (At 30 s, as first written, the faults raced the first
		// token, and once it came after them the pause was two later tokens'.) Without loss the token before the faults
		// comes 2.7 s before them (a token every 8.3 s, the first at 16.7 s), shard 5 is assigned 4.65 s after them,
		// read by 15 s later, and the prompt's three chunks and the token computed again 16.9 s after: 39.2 s. Loss
		// adds what it added at 14 x 16, its terms the protocol's periods and not the layout's (a lost answer of the
		// new node, the assignment lost, the token before the faults late): 22.2 s. The least, the token in flight at
		// the faults coming once shard 5's node is ready, is the failure found and the shard read: 19 s. (The node
		// holding the coordinator from the start is not killed: its shard is down to one node already, and it lives)
		const int cl = layout_first_coordinator(block_layout(20, 16, 640, 5), 1);
		for (int n = 420; n < 520; n++)
			if (n != cl) {
				q.args.push_back("--fault");
				q.args.push_back("kill:" + std::to_string(n) + "@36");
			}
		all.push_back(q);
	}
	// broken on purpose: each must be reported
	const std::vector<Scenario> broken = {
		// (both prompts at once: prompts_at_once 1 would put them in one order on every shard of stage 0)
		// (the requesters cut since the coordinator is in the network: both requests' coordinators are on node 20, which gives a
		// shard the request it lacks only once it has polled it)
		{ "x1 a broken compute side: no yielding",
		  { "--hold", "--requests", "2", "--stagger", "0", "--set", "prompts_at_once=0", "--fault", "cut:r0|1,10,19@0-3", "--fault",
		    "cut:r1|0,9,18@0-3" },
		  0, -1, -1,
		  -1, "", "shard 0 begins request 1 first, shard 1 request 2: each holds what the other waits for, no progress",
		  "no progress" },
		{ "x2 a node's KV caches changed", { "--fault", "corrupt:4@10" }, 0, -1, -1, -1, "", "its KV caches are not the reference's", "WRONG" },
		{ "x3 a broken network: no pull arrives", { "--no-pulls", "--fault", "kill:4@10" }, 0, -1, -1,
		  -1, "", "the values the killed node pushed are never pulled: no progress", "no progress" },
		{ "x4 broken coordinators: never recompute", { "--no-recompute", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 0, -1, -1, -1,
		  "", "a shard lost and no recomputation: the oracle says so", "no recomputation" },
	};
	all.insert(all.end(), broken.begin(), broken.end());
	int missed = 0;
	for (const Scenario &s : all) {
		SimulateOptions o = base;
		o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
		o.set.checkpoint_every = 0;
		o.set.retention_chunks = 1;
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
			std::println("{:<55} {}", s.name, seen ? "reported" : "MISSED: not reported");
			std::println("      predicted: {} (a problem with \"{}\")", s.says, s.must);
			for (size_t i = 0; i < r.problems.size() && i < 3; i++)
				std::println("      PROBLEM: {}", r.problems[i]);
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
		if (s.coordinators >= 0 && ((int)r.coordinators < s.coordinators || (int)r.coordinators > s.coordinators + s.race))
			miss += " coordinators " + std::to_string(r.coordinators) + " (predicted " + std::to_string(s.coordinators) +
				(s.race ? " to " + std::to_string(s.coordinators + s.race) : "") + ")";
		if (!r.ok)
			miss += " problems";
		std::string why;
		for (const auto &[k, n] : r.why)
			why += " " + std::to_string(n) + " x \"" + k + "\"";
		std::println("{:<55} {}", s.name, miss.empty() ? "as predicted" : "MISSED:" + miss);
		std::println("      measured: done {:d}, pause {:.2f} s, first {:.2f} s, total {:.2f} s, recomputations {}{}, moves {}, coordinators {}{}", r.done,
		       r.pause, r.first, r.total, r.recomputations, why, r.moves, r.coordinators,
		       r.rows_remote ? (", rows from another node in " + std::to_string(r.rows_remote) + " steps").c_str() : "");
		if (s.pause_lo >= 0)
			std::println("      predicted: {}; pause {:.2f} - {:.2f} s", s.says, s.pause_lo, s.pause_hi);
		else
			std::println("      predicted: {}", s.says);
		for (const std::string &p : r.problems)
			std::println("      PROBLEM: {}", p);
		missed += !miss.empty();
	}
	std::println("{} scenarios, {} not as predicted", all.size(), missed);
	return missed ? 1 : 0;
}

}	// namespace simulator
