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
const RequestId r1{ 9, 1 };
const std::map<int32_t, std::set<int32_t>> none;

Told told_of()
{
	Told t;
	t.admission = Admission{ 1, r1 };
	t.attempt = Attempt{ 1, EMPTY };
	t.watermark = 4;
	return t;
}

// a node on shard q in the attempt, its KV cache after step `cache`, computing step `step` past all-reduce `round`
struct Says {
	Self self;
	LaneRecord lane;
};
Says on(int32_t q, int32_t cache, int32_t step = NONE, int32_t round = -1)
{
	Says r;
	r.self.shard = q;
	r.self.loaded = true;
	r.lane.attempt = Attempt{ 1, EMPTY };
	r.lane.cache = cache;
	r.lane.step = step;
	r.lane.round = round;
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
	CHECK(g.candidates(part_name(r1, 1, 3, 5), none) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.candidates(sum_name(r1, 0, 3, 5), none) == g.nodes_of_stage(0, none));
	CHECK(g.candidates(sum_name(r1, 0, handoff_round, 5), none) == g.nodes_of_stage(1, none));	// added by the next stage
	CHECK(g.candidates(handed_name(r1, 0, 5), none) == g.nodes_of_stage(0, none));
	std::vector<int32_t> tokens = g.nodes_of_stage(1, none);
	tokens.push_back(9);
	CHECK(g.candidates(token_name(r1, 5), none) == tokens && g.candidates(request_name(r1), none) == (std::vector<int32_t>{ 9 }));
	CHECK(g.candidates(snapshot_name(r1, 2, 7, 6), none) == (std::vector<int32_t>{ 6 }));
	// a shard's weights: the nodes whose storage holds it, then those on it
	CHECK(g.candidates(weights_name(1, 0), none) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.hands_off(0) && !g.hands_off(1) && g.adding_stage(0, handoff_round) == 1 && g.adding_stage(0, 3) == 0);
}

// what a node holds by its record: of an all-reduce, its own part from when it made it until its step is done, the sum
// once it is past it; what its step made, within retention
TEST(graph_holds)
{
	const Graph g(layout);
	const Told t = told_of();
	const Says r = on(1, 4, 5, 3);	// shard 1, step 5 past all-reduce 3
	CHECK(g.holds(1, r.self, r.lane, t, 2, part_name(r1, 1, 3, 5)) && g.holds(1, r.self, r.lane, t, 2, part_name(r1, 1, 2, 5)));
	CHECK(!g.holds(1, r.self, r.lane, t, 2, part_name(r1, 1, 4, 5)) && !g.holds(1, r.self, r.lane, t, 2, part_name(r1, 1, 3, 6)) && !g.holds(1, r.self, r.lane, t, 2, part_name(r1, 0, 3, 5)));
	CHECK(g.holds(1, r.self, r.lane, t, 2, slice_name(part_name(r1, 1, 3, 5), 0)));
	CHECK(g.holds(1, r.self, r.lane, t, 2, sum_name(r1, 0, 2, 5)) && !g.holds(1, r.self, r.lane, t, 2, sum_name(r1, 0, 3, 5)));	// past 2, not 3
	// another attempt's: nothing
	Told later = t;
	later.attempt = Attempt{ 2, EMPTY };
	CHECK(!g.holds(1, r.self, r.lane, later, 2, part_name(r1, 1, 3, 5)) && !g.holds(1, r.self, r.lane, later, 2, sum_name(r1, 0, 2, 5)));
	// the steps it made: within retention (the low watermark 4, two kept: after step 2), from after its since
	CHECK(g.holds(1, r.self, r.lane, t, 2, handed_name(r1, 0, 4)) && g.holds(1, r.self, r.lane, t, 2, handed_name(r1, 0, 3)) && !g.holds(1, r.self, r.lane, t, 2, handed_name(r1, 0, 2)));
	CHECK(!g.holds(1, r.self, r.lane, t, 2, handed_name(r1, 0, 5)) && !g.holds(1, r.self, r.lane, t, 2, handed_name(r1, 1, 4)));
	CHECK(g.holds(1, r.self, r.lane, t, 2, sum_name(r1, 0, 9, 4)) && g.holds(1, r.self, r.lane, t, 2, part_name(r1, 1, handoff_round, 4)));
	CHECK(!g.holds(1, r.self, r.lane, t, 2, part_name(r1, 1, handoff_round, 5)) && !g.holds(1, r.self, r.lane, t, 2, part_name(r1, 0, handoff_round, 4)));
	Says caught = r;
	caught.lane.since = 3;	// its KV cache taken after step 3: it made step 4 alone
	CHECK(g.holds(1, caught.self, caught.lane, t, 2, handed_name(r1, 0, 4)) && !g.holds(1, caught.self, caught.lane, t, 2, handed_name(r1, 0, 3)));
	// the handoff's sum: of the next stage, once it made the step
	CHECK(g.holds(2, on(2, 4).self, on(2, 4).lane, t, 2, sum_name(r1, 0, handoff_round, 4)) && !g.holds(1, r.self, r.lane, t, 2, sum_name(r1, 0, handoff_round, 4)));
	// tokens: those it has, and those its last stage's step made
	Says tok = on(2, 4);
	tok.lane.tokens = 2;
	CHECK(g.holds(2, tok.self, tok.lane, t, 2, token_name(r1, 1)) && g.holds(2, tok.self, tok.lane, t, 2, token_name(r1, 4)) && !g.holds(2, tok.self, tok.lane, t, 2, token_name(r1, 5)));
	// a checkpoint: of the node that packed it, its storage holding it; weights: loaded on the shard
	Says st = on(0, 4);
	st.lane.stored = { { 0, 3 } };
	CHECK(g.holds(4, st.self, st.lane, t, 2, snapshot_name(r1, 0, 3, 4)) && !g.holds(8, st.self, st.lane, t, 2, snapshot_name(r1, 0, 3, 4)) && !g.holds(4, st.self, st.lane, t, 2, snapshot_name(r1, 0, 4, 4)));
	CHECK(g.holds(4, st.self, st.lane, t, 2, weights_name(0, 7)) && !g.holds(4, st.self, st.lane, t, 2, weights_name(1, 7)));
	st.self.loaded = false;
	CHECK(!g.holds(4, st.self, st.lane, t, 2, weights_name(0, 7)));
	// the coordinator's role: no shard, nothing of it
	Says role = on(-1, NONE);
	role.self.role = true;
	CHECK(!g.holds(7, role.self, role.lane, t, 2, handed_name(r1, 1, 4)) && !g.holds(7, role.self, role.lane, t, 2, part_name(r1, 3, 0, 5)));
}

// what a node makes, by its record: the values of steps after its KV cache, of its shard or stage; a sum's slice only of
// its rank; the head's part of a stage before the last at any step
TEST(graph_makes)
{
	const Graph g(layout);
	const Told t = told_of();
	const Says r = on(1, 4);
	CHECK(g.makes(1, r.self, r.lane, t, part_name(r1, 1, 3, 5)) && !g.makes(1, r.self, r.lane, t, part_name(r1, 1, 3, 4)) && !g.makes(1, r.self, r.lane, t, part_name(r1, 0, 3, 5)));
	CHECK(g.makes(1, r.self, r.lane, t, sum_name(r1, 0, 3, 5)) && g.makes(1, r.self, r.lane, t, slice_name(sum_name(r1, 0, 3, 5), 1)) &&
	      !g.makes(1, r.self, r.lane, t, slice_name(sum_name(r1, 0, 3, 5), 0)));
	CHECK(!g.makes(1, r.self, r.lane, t, sum_name(r1, 0, handoff_round, 5)) && g.makes(2, on(2, 4).self, on(2, 4).lane, t, sum_name(r1, 0, handoff_round, 5)));
	CHECK(g.makes(1, r.self, r.lane, t, handed_name(r1, 0, 5)) && !g.makes(1, r.self, r.lane, t, handed_name(r1, 1, 5)) && !g.makes(1, r.self, r.lane, t, token_name(r1, 5)));
	CHECK(g.makes(3, on(3, 4).self, on(3, 4).lane, t, token_name(r1, 5)));
	CHECK(g.makes(1, r.self, r.lane, t, part_name(r1, 1, head_round, 2)) && !g.makes(3, on(3, 4).self, on(3, 4).lane, t, part_name(r1, 3, head_round, 2)));
	Says other = r;
	other.lane.attempt = Attempt{ 0, EMPTY };
	CHECK(!g.makes(1, other.self, other.lane, t, part_name(r1, 1, 3, 5)));
	// weights: of its storage, or loaded; rows: of a node whose storage holds the stage's tables
	CHECK(g.makes(5, on(2, 4).self, on(2, 4).lane, t, weights_name(1, 0)) && g.makes(6, on(2, 4).self, on(2, 4).lane, t, weights_name(2, 0)) && !g.makes(6, on(1, 4).self, on(1, 4).lane, t, weights_name(3, 0)));
	CHECK(g.makes(0, r.self, r.lane, t, rows_name(r1, 0, 5)) && !g.makes(2, r.self, r.lane, t, rows_name(r1, 0, 5)) && !g.makes(0, r.self, r.lane, t, rows_name(r1, 1, 5)));
	CHECK(g.takes_rows(2, 0) && !g.takes_rows(0, 0) && !g.takes_rows(2, 1));
}
