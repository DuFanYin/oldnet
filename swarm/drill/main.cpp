// swarm-drill: the protocol cores of a run in one process, the conversations' clients, made-up
// compute, a made-up network, virtual time, faults (the design notes, section 12). The same
// seed gives the same run.
//
// usage: swarm-drill [--groups 14] [--P 16] [--copies 2] [--spares 0] [--store 3] [--leaf 0]
//                     [--convs 1] [--stagger 2] [--n-gen 16] [--prompt 20] [--seconds 600] [--settle 15]
//                     [--seed 1] [--set name=value]...  (the core's settings, swarm/core/layout.h)
//                     the network: [--loss 0] [--jitter 0] [--queue] [--dup P] [--late P] [--late-s 5]
//                     the compute side: [--step-ms 260] [--syncs 2] [--cb-ms 1] [--late-cb P] [--mem-mb M]
//                                       [--tiny-states] [--cold] [--slow N]...
//                     broken on purpose, to check the checks: [--hold] [--blind] [--no-startover]
//                     [--delegate T]  (a second client takes conversation 1 over at T seconds, with
//                                      the tokens the user has)
//                     [--second T]    (a second client of conversation 1 from T seconds on)
//                     [--fault SPEC]... (faults.cpp) [--verbose] [--no-judge] [--twice] [--other-seed S]
//        swarm-drill --suite                     the model's scenarios, each with its prediction, and
//                                                the checks broken on purpose, each with what it must report
//        swarm-drill --random N [--first SEED] [--hard] [--long] [--csever] [--deleg] [--prefill] [--each]
//                     [--oneway]  (M47: half the cuts drawn between two sets, two thirds of those
//                                  between nodes and a client, are one way)
//                                                 N runs with faults and switches drawn from the seed
//                                                 (--each: a line for every seed that has a start-over)
//   --twice: run again with the same seed: every event must be the same
//   --other-seed S: run again with seed S (other timing): the tokens must be the same
// Checks (World::verify): every conversation gets its tokens, the reference's; nothing logged WRONG
// (by the compute side, which holds the core to its contract, or the cores); every seat ends with a
// ready node; every ready node ends with every conversation's state at its end, bit for bit the
// reference's; no start-over that was not needed (World::on_startover); no assignment that took a
// seat's last usable state away; the drill's judge (judge.cpp, on unless --no-judge) agrees, and saw
// no chain broken without a start-over, nor whole without progress. One line of key=value pairs
// ("drill-result: ...") a run.
#include <cstdio>

#include "swarm/drill/drill.h"

int main(int argc, char **argv)
{
	Options o;
	if (!parse(o, std::vector<std::string>(argv + 1, argv + argc)))
		return 2;
	if (o.suite)
		return suite(o);
	if (o.random)
		return random_runs(o);
	Result r = run(o, o.seed, true);
	bool ok = r.ok;
	if (o.twice) {
		const Result r2 = run(o, o.seed, false);
		const bool same = r2.hash == r.hash;
		printf("again with the same seed: %s\n", same ? "the same events" : "DIFFERENT events");
		ok = ok && same;
	}
	if (o.other) {
		const Result r2 = run(o, o.other, false);
		const bool same = r2.tokens == r.tokens && r2.ok;
		printf("again with seed %llu: %s\n", (unsigned long long)o.other, same ? "the same tokens" : "DIFFERENT tokens or problems");
		ok = ok && same;
	}
	return ok ? 0 : 1;
}
