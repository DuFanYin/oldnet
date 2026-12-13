// simulate's scenarios (--suite).
#include <cstdio>

#include "simulator/simulation.h"

// The scenarios, each with what must happen, written down before the run; and the simulation's checks broken
// on purpose, each with the problem it must report (so that a check that stops seeing what it is for is found
// out). 22 nodes, all on their home shards: shards 0 - 3 have three nodes each (n, n + 9, n + 18), shards
// 4 - 8 two (n, n + 9). 40 tokens generated; the faults fall at 10 s, in the middle of them. g0: the time
// between two tokens with no fault, 3 x 0.26 s.
struct Scenario {
	const char *name;
	std::vector<std::string> args;
	uint64_t attempt;			// of every request at the end
	double pause_lo, pause_hi;	// the longest time between two tokens (-1: not predicted)
	int moves;			// nodes that changed shard (-1: not predicted)
	const char *why;		// the verdict every recomputation's shards must have ("": none)
	const char *says;
	const char *must = nullptr;	// broken on purpose: a problem with this in it must be reported
};

int suite(const Options &base)
{
	for (const char *k : { "stages", "P", "replicas", "spares", "store", "n-gen", "seconds", "fault", "requests", "stagger", "prompt",
			       "delegate", "second", "random" })
		if (base.given.count(k)) {
			fprintf(stderr, "--suite sets --%s itself, scenario by scenario\n", k);
			return 2;
		}
	// The scenarios are written for no checkpoints: a shard lost is computed again from the start. The
	// default takes checkpoints; the random sets run with it (and with --set checkpoint_every=0 to compare)
	if (base.given.count("set checkpoint_every")) {
		fprintf(stderr, "--suite sets checkpoint_every itself (0)\n");
		return 2;
	}
	const double g0 = 0.802;
	// A shard lost: gone_ms (4) + the client's next period (<= 1) + the shard load (15) + two periods to
	// see the node ready and decide (<= 2) + the request computed again to where it was (the
	// prompt 1.6, ten tokens in the pipeline 2.9): 26.5 from the fault, less up to one token's time
	// since the last token before it.
	const double lost_lo = 20, lost_hi = 28;
	const std::string B = "4,9-17,19,21";
	std::vector<Scenario> all = {
		{ "a  no fault", {}, 1, g0 - 0.03, g0 + 0.05, 0, "", "done, no recomputation" },
		{ "b1 the node of a shard that pushes its output killed", { "--fault", "kill:13@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b2 the node of a shard that pushes its partial sums killed", { "--fault", "kill:4@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no recomputation; a token late by one wait-then-pull (<= 0.6 s)" },
		{ "b3 a node of shard 0 killed", { "--fault", "kill:0@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "", "the same: shard 0 is not special" },
		{ "c  both nodes of a shard killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, lost_lo, lost_hi, 1, "no holder",
		  "one assignment, one recomputation" },
		{ "d  the three nodes of shard 0 killed", { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" }, 2,
		  lost_lo, lost_hi, 1, "no holder", "as c" },
		{ "e1 cut in halves for 3 s",
		  { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "no recomputation: both halves have every shard and go on; where the pushing node is on the other side, a wait-then-pull" },
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "the same" },
		{ "e4 the client's side lacks shard 4 for 23 s", { "--fault", "cut:" + B + "@10-33" }, 2, lost_lo, lost_hi, 1,
		  "holders on the other side", "one assignment, one recomputation; the other side catches up after the heal" },
		// (first written as 8.0 - 10.5 s: wrong, a token in flight when the cut begins still arrives)
		{ "e5 the same, healed after 8 s", { "--fault", "cut:" + B + "@10-18" }, 1, 8.0 - g0, 10.5, 1, "",
		  "no recomputation: the tokens come when the cut heals (8 s less a token in flight, + a period + g0); the node assigned meanwhile takes the state whole" },
		{ "f  shard 3's nodes severed from stage 0's for 18 s",
		  { "--fault", "cut:3,12,21|0-2,9-11,18-20@10-28" }, 1, 1.5, 3.8, 0, "",
		  "no recomputation, no assignment: asked through a third node after two periods" },
		{ "g  a node of shard 0 killed, then a shard lost", { "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" },
		  2, lost_lo, lost_hi + 0.5, 1, "no holder", "as c" },
		{ "h  9 nodes left, two of them on shard 0",
		  { "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault", "kill:12@10", "--fault", "kill:13@10",
		    "--fault", "kill:14@10", "--fault", "kill:15@10", "--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10",
		    "--fault", "kill:19@10", "--fault", "kill:20@10", "--fault", "kill:21@10" },
		  2, lost_lo + 12, lost_hi + 13, 1, "no holder", "shard 0's other node goes to shard 7, its shard fetched first (+ 12 s)" },
		{ "i  the client cannot reach shard 4's two nodes for 18 s", { "--fault", "cut:4,13|c@10-28" }, 1, g0 - 0.03, g0 + 0.1, 0, "",
		  "nothing changes: it asks them through other nodes" },
		// The client cannot reach shard 4's nodes, the nodes can, and nobody passes questions on (relay off): the
		// client hears of the two from their neighbours (ask_neighbours), and takes them to be there. Not asking
		// them, it takes the two to be gone: while the pipeline goes on, every node it assigns refuses (R9's guard:
		// its state is farther on than the client last saw of the node named to stay), so a stall is added: stage
		// 0 cut from the rest for less than gone_ms. Then a node goes, is ready at once (loads of 0.2 s) and has no
		// state (no state transfer), and no token comes: a recomputation. (First written without the stall, in a
		// long prompt: 45 assignments, 44 refused, no recomputation; then with relays 0 for relay off, which the
		// judge does not read: it took nodes 4 and 13 to be reachable through a third node, "just reconnected".)
		{ "i2 the client cannot reach shard 4's nodes, their neighbours can; a stall",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "state_transfer=0", "--fault", "cut:4,13|c@2-60", "--fault",
		    "cut:0-2,9-11,18-20|3-8,12-17,21@10-13.9" },
		  1, 4.0, 7.0, 0, "", "nothing changes but the stall: the client hears of them from their neighbours" },
		{ "i3 the same, not asking the neighbours",
		  { "--load-ms", "200", "--set", "relay=0", "--set", "state_transfer=0", "--set", "ask_neighbours=0", "--fault", "cut:4,13|c@2-60",
		    "--fault", "cut:0-2,9-11,18-20|3-8,12-17,21@10-13.9" },
		  2, -1, -1, 1, "holders on the other side", "taken to be gone: in the stall one assignment, one recomputation" },
		{ "k  two requests, no fault", { "--requests", "2", "--stagger", "0.4" }, 1, g0 - 0.03, 2 * g0 + 0.1, 0, "",
		  "both done; they share the nodes' compute: between g0 and 2 g0 a token" },
		{ "l  two requests, both nodes of a shard killed",
		  { "--requests", "2", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, -1, -1, 1, "no holder",
		  "both recompute once; one node moves" },
		// (first written with shard 2's three nodes killed at 70 s: the requests are done by 64 s,
		// and node 11 has gone to shard 4 at 14 s)
		{ "l2 three requests, two shards lost one after the other",
		  { "--requests", "3", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:2@45", "--fault",
		    "kill:20@45" },
		  3, -1, -1, 2, "no holder", "each recomputes twice; two nodes move" },
		{ "m  a delegate takes over, nothing wrong with the system", { "--fault", "cut:0-21|c0@10-33", "--delegate", "10.2" }, 1,
		  g0 - 0.03, g0 + 1.8, 0, "", "no recomputation, attempt 1: the delegate polls for records and pulls the tokens it lacks" },
		{ "n  a shard lost and a delegate takes over",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "cut:0-21|c0@10.5", "--delegate", "11" }, 2, lost_lo + 1,
		  lost_hi + 2, 1, "no holder", "one recomputation, the delegate's (its own waiting starts 1 s later)" },
		{ "o  two clients of one request, a shard lost", { "--second", "1.02", "--fault", "kill:4@10", "--fault", "kill:13@10" },
		  2, lost_lo, lost_hi, 1, "no holder", "both decide; the attempt ends 2, not 3; one node moves" },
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
		// (relay_heard; with it off: no progress until 60 s). They say so for two periods after they last
		// heard it (8 s): about four periods and a token. Written after a run of the same faults: 4.22 s
		// (as a cut both ways: 2.45 s)
		{ "r  one way: a node's own messages to the nodes it needs lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, 1, g0 - 0.03, 5.0, 0, "",
		  "no recomputation; the node asks and answers through others two periods after they last said they hear it" },
		// what the client sends the nodes that tell it the tokens (stages 0 and 2) is lost from the start, what
		// they send it would arrive. They never had a datagram from it, but the client asks them through stage
		// 1's nodes, which pass its polls on with its address (relayed_from): they learn it before the first
		// token and push it the tokens, as with no fault (predicted before the run: 0.81 s and the first token
		// at 5.09 s, as the simulation gave when every node reached every client). Were the address not passed
		// on, what they push the client would be lost, and each token would come with the client's next poll's
		// answers: 1.00 s apart at most, the first at 6.00 s
		{ "s  one way: the client's messages to stages 0 and 2 lost from the start", { "--fault", "oneway:c|0-2,6-11,15-20@0-60" },
		  1, g0 - 0.03, g0 + 0.05, 0, "",
		  "no recomputation; stages 0 and 2 learn the client's address from its polls passed on through stage 1's nodes, "
		  "and push it the tokens" },
	};
	// The real number of shards, answers lost, most shards down to one node. A hundred shards lose
	// one node and shard 5 both, with one message in twenty lost. The client sees a node in a period
	// with probability 0.95 x 0.95; that all 224 shards answer within one period happens once in a
	// hundred thousand periods, so a client that needed that would never recompute. Without loss
	// the same faults give: shard 5 assigned at 14 s, read by 29 s, the recomputation at 31 s, the prompt's
	// three chunks and the token again 7.2 s later, 26.7 s after the token before the fault. With
	// loss, a second more for each answer of shard 5's new node that is lost (one in ten), three more
	// if the assignment is; and then the node assigned in its place may not store the shard: 15 s
	// more to fetch it; the token before the fault may be late too, by a lost answer (up to 2.8 s off
	// the pause). (First written 29.5 - 51 s, then 27.5, with a prompt of one chunk: 30.3 s
	// without loss. The defaults measured on 240 nodes cut it into chunks of 8, 14 in flight: 3.6 s
	// sooner.)
	{
		Scenario q{ "q  224 shards, 5% loss, 100 shards down to one node, a shard lost",
			    { "--stages", "14", "--P", "16", "--replicas", "2", "--spares", "0", "--loss", "0.05", "--n-gen", "6", "--seconds",
			      "300", "--fault", "kill:5@10", "--fault", "kill:229@10" },
			    2, 23.9, 47.4, 1, "no holder", "one assignment, one recomputation, as with no loss and two nodes on every shard" };
		for (int n = 324; n < 424; n++) {
			q.args.push_back("--fault");
			q.args.push_back("kill:" + std::to_string(n) + "@10");
		}
		all.push_back(q);
	}
	// broken on purpose: each must be reported
	const std::vector<Scenario> broken = {
		// (x1 first written with node 4 killed: a node that is gone lacks nothing; x2 first with the two
		// requests 0.4 s apart: every node then begins them in the same order, and with no
		// yielding they still go on, one after the other)
		{ "x1 broken clients: recompute as soon as one node lacks a state", { "--blind", "--fault", "restart:4@10-11" }, 0, -1, -1,
		  -1, "", "node 4 comes back ready and without states: a recomputation that should not have been", "could go on" },
		// (both prompts at once: n_pre 1 would put them in one order on every shard of stage 0)
		{ "x2 a broken compute side: no yielding",
		  { "--hold", "--requests", "2", "--stagger", "0", "--set", "n_pre=0", "--fault", "cut:c0|1,10,19@0-3", "--fault",
		    "cut:c1|0,9,18@0-3" },
		  0, -1, -1,
		  -1, "", "shard 0 begins request 1 first, shard 1 request 2: each holds what the other waits for, no progress",
		  "no progress" },
		{ "x3 a node's states changed", { "--fault", "corrupt:4@10" }, 0, -1, -1, -1, "", "its states are not the reference's", "WRONG" },
		// (x4 first written with the protocol set never to pull, quiet_ms and wait_in_ms 1e9: the
		// judge takes the protocol's waits as they are set, and allows a step that long)
		{ "x4 a broken network: no pull arrives", { "--no-pulls", "--fault", "kill:4@10" }, 0, -1, -1,
		  -1, "", "the values the killed node pushed are never pulled: no progress", "no progress" },
		{ "x5 broken clients: never recompute", { "--no-recompute", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 0, -1, -1, -1,
		  "", "a shard lost and no recomputation: the judge says so", "no recomputation" },
	};
	all.insert(all.end(), broken.begin(), broken.end());
	int missed = 0;
	for (const Scenario &s : all) {
		Options o = base;
		o.G = 3, o.P = 3, o.R = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
		o.set.checkpoint_every = 0;
		if (!parse(o, s.args))
			return 2;
		const Result r = run(o, o.seed, false);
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
		for (const auto &[k, rho] : r.attempts)
			if (attempt_count(rho) != s.attempt)
				miss += " attempt " + std::to_string(attempt_count(rho)) + " (predicted " + std::to_string(s.attempt) + ")";
		if (s.pause_lo >= 0 && (r.pause < s.pause_lo || r.pause > s.pause_hi))
			miss += " pause outside the prediction";
		if (s.moves >= 0 && (int)r.moves != s.moves)
			miss += " moves " + std::to_string(r.moves) + " (predicted " + std::to_string(s.moves) + ")";
		for (const auto &[why, n] : r.why)
			if (why != s.why)
				miss += " a recomputation for \"" + why + "\"";
		if (!r.ok)
			miss += " problems";
		std::string why;
		for (const auto &[k, n] : r.why)
			why += " " + std::to_string(n) + " x \"" + k + "\"";
		printf("%-55s %s\n", s.name, miss.empty() ? "as predicted" : ("MISSED:" + miss).c_str());
		printf("      measured: done %d, pause %.2f s, first %.2f s, total %.2f s, recomputations %d%s, moves %llu\n", r.done, r.pause,
		       r.first, r.total, r.recomputations, why.c_str(), (unsigned long long)r.moves);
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
