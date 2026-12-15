// simulate: the nodes' protocols of a run in one process, the requests' clients, made-up
// compute, a made-up network, virtual time, faults (docs/simulation.md). The same seed gives the same run.
//
// usage: simulate [--stages 14] [--P 16] [--replicas 2] [--spares 0] [--store 3] [--domain-size 0]
//                     [--requests 1] [--stagger 2] [--n-gen 16] [--prompt 20] [--seed 1]
//                     [--seconds S] [--settle S]  (the longest a run goes on, how long nothing happens before
//                                                  the checks; not given: from the run's facts, run.cpp)
//                     [--set name=value]...  (the protocol's settings, protocol/settings.h)
//                     the network: [--loss 0] [--jitter 0] [--dup P] [--late P] [--late-s 5] [--rate-mbit 100]
//                     the compute side: [--step-ms 260] [--allreduces 2] [--own-bytes 0] [--cb-ms 1] [--late-cb P] [--mem-mb M]
//                                       [--mem-gbs 0.4]
//                                       [--core-us 60.256,26.432,6720]  (the device's core, us: a message taken
//                                                 in, a datagram sent, a second's ticks; 0,0,0: none charged)
//                                       [--load-ms 15000] [--fetch-ms 12000] [--storage-mbs 20] [--storage-ms 0]
//                                       [--tiny-states]
//                                       [--cold] [--slow N]...
//                     broken on purpose, to check the checks: [--hold] [--blind] [--no-recompute] [--no-pulls]
//                     [--delegate T]  (a second client takes request 1 over at T seconds, with
//                                      the tokens the user has)
//                     [--second T]    (a second client of request 1 from T seconds on)
//                     [--fault SPEC]... (faults.cpp) [--verbose] [--no-judge] [--twice] [--other-seed S]
//                     [--done-at-once]  (the clients say they have every token at once, not after the checks)
//        simulate --suite                     the scenarios, each with its prediction, and
//                                                the checks broken on purpose, each with what it must report
//        simulate --check-net                 the links, on messages sent by hand
//        simulate --check-judge               the judge's times, each against what it is made of
//        simulate --odds [the layout's options] the odds the layout survives some of its domains (one
//                                                domain: nodes) lost for good at once, drawn at random (odds.cpp)
//        simulate --random N [--first SEED] [--hard] [--long] [--csever] [--deleg] [--prefill] [--each]
//                     [--oneway]  (half the cuts drawn between two sets, two thirds of those
//                                  between nodes and a client, are one way)
//                     [--wipes]   (the restarts drawn wipe the node's storage)
//                                                 N runs with faults and switches drawn from the seed
//                                                 (--each: a line for every seed that has a recomputation)
//   --twice: run again with the same seed: every event must be the same
//   --other-seed S: run again with seed S (other timing): the tokens must be the same
// Checks (Judge::verify, judge/invariants.cpp): every request gets its tokens, the reference's; nothing logged WRONG
// (by the compute side, which holds the protocol to its contract, or the protocols); every shard ends with a
// ready node; every ready node ends with every request's state at its end, bit for bit the
// reference's; no recomputation that was not needed (Judge::recomputing); no assignment that took a
// shard's last usable state away; the simulation's judge (judge/facts.cpp, on unless --no-judge) agrees, and saw
// no chain broken without a recomputation, nor whole without progress; a few poll periods after the clients'
// word that they have every token can have come, every node they reach has let the request go (Judge::let_go). One
// line of key=value pairs
// ("simulation-result: ...") a run.
#include <cstdio>

#include "simulator/runs/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {


}	// namespace simulator

using namespace simulator;

int main(int argc, char **argv)
{
	SimulateOptions o;
	if (!parse(o, std::vector<std::string>(argv + 1, argv + argc)))
		return 2;
	if (o.suite)
		return suite(o);
	if (o.check_net)
		return check_net();
	if (o.check_judge)
		return check_judge();
	if (o.odds)
		return odds(o);
	if (o.random)
		return random_runs(o);
	RunResult r = run(o, o.seed, true);
	bool ok = r.ok;
	if (o.twice) {
		const RunResult r2 = run(o, o.seed, false);
		const bool same = r2.hash == r.hash;
		printf("again with the same seed: %s\n", same ? "the same events" : "DIFFERENT events");
		ok = ok && same;
	}
	if (o.other) {
		const RunResult r2 = run(o, o.other, false);
		const bool same = r2.tokens == r.tokens && r2.ok;
		printf("again with seed %llu: %s\n", (unsigned long long)o.other, same ? "the same tokens" : "DIFFERENT tokens or problems");
		ok = ok && same;
	}
	return ok ? 0 : 1;
}
