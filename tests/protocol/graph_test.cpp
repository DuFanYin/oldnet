// Tests of the value graph (protocol/graph.h): who may hold a value, who makes it, what a node holds by its record. Two
// stages of two shards, nine nodes (node n's home is n mod 4: shard 0 has three), as a local run has them.
#include <map>
#include <set>
#include <vector>

#include "protocol/graph.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = block_layout(2, 2, 9, 1);
const std::map<int32_t, std::set<int32_t>> none;

Told told_of()
{
	Told t;
	t.request = 1;
	t.requester = 9;
	t.attempt = Attempt{ 1, EMPTY };
	t.watermark = 4;
	return t;
}

// a node on shard q in the attempt, its KV cache after step `cache`, computing step `step` past all-reduce `round`
Record on(int32_t q, int32_t cache, int32_t step = NONE, int32_t round = -1)
{
	Record r;
	r.request = 1;
	r.shard = q;
	r.loaded = true;
	r.attempt = Attempt{ 1, EMPTY };
	r.cache = cache;
	r.step = step;
	r.round = round;
	return r;
}

}	// namespace

TEST(graph_candidates)
{
	const Graph g(layout);
	CHECK(g.nodes_on(0, none) == (std::vector<int32_t>{ 0, 4, 8 }) && g.nodes_on(1, none) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.nodes_of_stage(0, none) == (std::vector<int32_t>{ 0, 4, 8, 1, 5 }));
	// a node off its home, as the coordinator tells: on the shard's list after its own
	const std::map<int32_t, std::set<int32_t>> guests{ { 1, { 6 } } };
	CHECK(g.nodes_on(1, guests) == (std::vector<int32_t>{ 1, 5, 6 }));
	CHECK(g.candidates(part_name(1, 3, 5), none, 9) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.candidates(sum_name(0, 3, 5), none, 9) == g.nodes_of_stage(0, none));
	CHECK(g.candidates(sum_name(0, handoff_round, 5), none, 9) == g.nodes_of_stage(1, none));	// added by the next stage
	CHECK(g.candidates(handed_name(0, 5), none, 9) == g.nodes_of_stage(0, none));
	std::vector<int32_t> tokens = g.nodes_of_stage(1, none);
	tokens.push_back(9);
	CHECK(g.candidates(token_name(5), none, 9) == tokens && g.candidates(request_name(), none, 9) == (std::vector<int32_t>{ 9 }));
	CHECK(g.candidates(snapshot_name(2, 7, 6), none, 9) == (std::vector<int32_t>{ 6 }));
	// a shard's weights: the nodes whose storage holds it, then those on it
	CHECK(g.candidates(weights_name(1, 0), none, 9) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.hands_off(0) && !g.hands_off(1) && g.adding_stage(0, handoff_round) == 1 && g.adding_stage(0, 3) == 0);
}

// what a node holds by its record: of an all-reduce, its own part from when it made it until its step is done, the sum
// once it is past it; what its step made, within retention
TEST(graph_holds)
{
	const Graph g(layout);
	const Told t = told_of();
	const Record r = on(1, 4, 5, 3);	// shard 1, step 5 past all-reduce 3
	CHECK(g.holds(1, r, t, 2, part_name(1, 3, 5)) && g.holds(1, r, t, 2, part_name(1, 2, 5)));
	CHECK(!g.holds(1, r, t, 2, part_name(1, 4, 5)) && !g.holds(1, r, t, 2, part_name(1, 3, 6)) && !g.holds(1, r, t, 2, part_name(0, 3, 5)));
	CHECK(g.holds(1, r, t, 2, slice_name(part_name(1, 3, 5), 0)));
	CHECK(g.holds(1, r, t, 2, sum_name(0, 2, 5)) && !g.holds(1, r, t, 2, sum_name(0, 3, 5)));	// past 2, not 3
	// another attempt's, another request's: nothing
	Told later = t;
	later.attempt = Attempt{ 2, EMPTY };
	CHECK(!g.holds(1, r, later, 2, part_name(1, 3, 5)) && !g.holds(1, r, later, 2, sum_name(0, 2, 5)));
	later = t;
	later.request = 2;
	CHECK(!g.holds(1, r, later, 2, part_name(1, 3, 5)));
	// the steps it made: within retention (the low watermark 4, two kept: after step 2), from after its since
	CHECK(g.holds(1, r, t, 2, handed_name(0, 4)) && g.holds(1, r, t, 2, handed_name(0, 3)) && !g.holds(1, r, t, 2, handed_name(0, 2)));
	CHECK(!g.holds(1, r, t, 2, handed_name(0, 5)) && !g.holds(1, r, t, 2, handed_name(1, 4)));
	CHECK(g.holds(1, r, t, 2, sum_name(0, 9, 4)) && g.holds(1, r, t, 2, part_name(1, handoff_round, 4)));
	CHECK(!g.holds(1, r, t, 2, part_name(1, handoff_round, 5)) && !g.holds(1, r, t, 2, part_name(0, handoff_round, 4)));
	Record caught = r;
	caught.since = 3;	// its KV cache taken after step 3: it made step 4 alone
	CHECK(g.holds(1, caught, t, 2, handed_name(0, 4)) && !g.holds(1, caught, t, 2, handed_name(0, 3)));
	// the handoff's sum: of the next stage, once it made the step
	CHECK(g.holds(2, on(2, 4), t, 2, sum_name(0, handoff_round, 4)) && !g.holds(1, r, t, 2, sum_name(0, handoff_round, 4)));
	// tokens: those it has, and those its last stage's step made
	Record tok = on(2, 4);
	tok.tokens = 2;
	CHECK(g.holds(2, tok, t, 2, token_name(1)) && g.holds(2, tok, t, 2, token_name(4)) && !g.holds(2, tok, t, 2, token_name(5)));
	// a checkpoint: of the node that packed it, its storage holding it; weights: loaded on the shard
	Record st = on(0, 4);
	st.stored = { { 0, 3 } };
	CHECK(g.holds(4, st, t, 2, snapshot_name(0, 3, 4)) && !g.holds(8, st, t, 2, snapshot_name(0, 3, 4)) && !g.holds(4, st, t, 2, snapshot_name(0, 4, 4)));
	CHECK(g.holds(4, st, t, 2, weights_name(0, 7)) && !g.holds(4, st, t, 2, weights_name(1, 7)));
	st.loaded = false;
	CHECK(!g.holds(4, st, t, 2, weights_name(0, 7)));
	// the coordinator's role: no shard, nothing of it
	Record role = on(-1, NONE);
	role.role = true;
	CHECK(!g.holds(7, role, t, 2, handed_name(1, 4)) && !g.holds(7, role, t, 2, part_name(3, 0, 5)));
}

// what a node makes, by its record: the values of steps after its KV cache, of its shard or stage; a sum's slice only of
// its rank; the head's part of a stage before the last at any step
TEST(graph_makes)
{
	const Graph g(layout);
	const Told t = told_of();
	const Record r = on(1, 4);
	CHECK(g.makes(1, r, t, part_name(1, 3, 5)) && !g.makes(1, r, t, part_name(1, 3, 4)) && !g.makes(1, r, t, part_name(0, 3, 5)));
	CHECK(g.makes(1, r, t, sum_name(0, 3, 5)) && g.makes(1, r, t, slice_name(sum_name(0, 3, 5), 1)) &&
	      !g.makes(1, r, t, slice_name(sum_name(0, 3, 5), 0)));
	CHECK(!g.makes(1, r, t, sum_name(0, handoff_round, 5)) && g.makes(2, on(2, 4), t, sum_name(0, handoff_round, 5)));
	CHECK(g.makes(1, r, t, handed_name(0, 5)) && !g.makes(1, r, t, handed_name(1, 5)) && !g.makes(1, r, t, token_name(5)));
	CHECK(g.makes(3, on(3, 4), t, token_name(5)));
	CHECK(g.makes(1, r, t, part_name(1, head_round, 2)) && !g.makes(3, on(3, 4), t, part_name(3, head_round, 2)));
	Record other = r;
	other.attempt = Attempt{ 0, EMPTY };
	CHECK(!g.makes(1, other, t, part_name(1, 3, 5)));
	// weights: of its storage, or loaded; rows: of a node whose storage holds the stage's tables
	CHECK(g.makes(5, on(2, 4), t, weights_name(1, 0)) && g.makes(6, on(2, 4), t, weights_name(2, 0)) && !g.makes(6, on(1, 4), t, weights_name(3, 0)));
	CHECK(g.makes(0, r, t, rows_name(0, 5)) && !g.makes(2, r, t, rows_name(0, 5)) && !g.makes(0, r, t, rows_name(1, 5)));
	CHECK(g.takes_rows(2, 0) && !g.takes_rows(0, 0) && !g.takes_rows(2, 1));
}
