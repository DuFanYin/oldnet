// Tests of what a run keeps of the others' word of its request (protocol/exchange/of_run.h): how far the logs of its
// stage are, and how far each stage has made the request.
#include <cstdint>
#include <vector>

#include "protocol/exchange/of_run.h"
#include "tests/check.h"
#include "tests/protocol/exchange/peers_fixture.h"

using namespace protocol;
using namespace peers_fixture;

// The first time every node heard is looked at; after, those of which what is heard is other, and no other. The
// farthest log of its own stage is what its own is filled by; a stage has made every step a node of it, or of a stage
// after it, said its KV cache was after, and the node's own, and stays so whatever is said later
TEST(of_run_keeps_how_far_the_others_are)
{
	World w;	// nodes 0 and 2 on shard 0 (stage 0), 1 and 3 on shard 1 (stage 1); node 1 asks
	OfRun of(w.layout);
	CHECK(of.log_heard == NONE && of.request_said == -1 && of.made.to(0, EMPTY) == EMPTY && of.made.to(-1, 7) == EMPTY);
	w.log_to = 5;
	w.says(3, 1, 4, 150, 200);
	w.log_to = 9;
	w.says(2, 0, 6, 150, 200);
	of.hear(w.env, verify_on, w.peers.ev, w.request, 1, 2, 300, {});	// (it begins: none named, all looked at)
	CHECK(of.log_heard == 5 && of.far.most(0) == 9 && of.far == w.far(300));
	// node 3, of stage 1, was after step 4: so were stage 0's; node 2, of stage 0, after step 6
	CHECK(of.made.to(1, EMPTY) == 4 && of.made.to(0, EMPTY) == 6 && of.made.to(1, 5) == 5);
	// node 3 says more, node 2 too: only the one named is looked at again
	w.log_to = 7;
	w.says(3, 1, 3, 350, 400);	// (its KV cache went back: what was made was made)
	w.log_to = 11;
	w.says(2, 0, 6, 350, 400);
	of.hear(w.env, verify_off, w.peers.ev, w.request, 1, 2, 500, { 3 });
	CHECK(of.log_heard == 7 && of.far.most(0) == 9 && of.made.to(1, EMPTY) == 4);
	of.hear(w.env, verify_on, w.peers.ev, w.request, 1, 8, 500, { 2 });
	CHECK(of.far.most(0) == 11 && of.far == w.far(500) && of.made.to(1, EMPTY) == 8 && of.made.to(0, EMPTY) == 8);
	// on no shard: no log of a stage of its own
	of.hear(w.env, verify_on, w.peers.ev, w.request, -1, 8, 500, {});
	CHECK(of.log_heard == NONE);
}
