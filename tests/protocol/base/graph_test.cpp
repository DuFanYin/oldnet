// Tests of the value graph (protocol/base/graph.h): who may hold a value, who makes it, what a node holds by its record. Two
// stages of two shards, nine nodes (node n's home is n mod 4: shard 0 has three), as a local run has them.
#include <algorithm>
#include <map>
#include <set>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/reduce.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = block_layout(2, 2, 9, 1);
const RequestId r1{ 9, 1 };

// the group's terms with a model's shape of layout l: a step of stage g waits at rounds[g] all-reduces besides the
// handoff's and the head's (none said: none), and a shard's weights are `ranges` ranges, as the tables a stage reads
Terms terms_on(const Layout &l, const std::vector<int> &rounds = {}, int ranges = 1)
{
	Terms t;
	t.model = ModelShape(l.G);
	for (size_t g = 0; g < rounds.size(); g++)
		t.model.stages[g].allreduces.resize((size_t)rounds[g]);
	for (int g = 0; g < l.G; g++) {
		t.model.stages[(size_t)g].shard_bytes = (uint64_t)ranges * t.range_bytes;
		t.model.stages[(size_t)g].tables_bytes = l.reads_tables(g) ? (uint64_t)ranges * t.range_bytes : 0;
	}
	return t;
}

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
	const Graph g(layout, terms_on(layout));
	CHECK(g.nodes_on(0) == (std::vector<int32_t>{ 0, 4, 8 }) && g.nodes_on(1) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.nodes_of_stage(0) == (std::vector<int32_t>{ 0, 4, 8, 1, 5 }));
	// a node off its home, as it said: on the shard's list after its own, and on its home's all the same; the tables
	// change when where it is does, and only then
	Graph moved(layout, terms_on(layout));
	CHECK(moved.said(6, 1, {}, {}) && !moved.said(6, 1, {}, {}) && moved.nodes_on(1) == (std::vector<int32_t>{ 1, 5, 6 }) && moved.nodes_on(2) == g.nodes_on(2));
	CHECK(moved.nodes_of_stage(0) == (std::vector<int32_t>{ 0, 4, 8, 1, 5, 6 }) && moved.candidates(weights_name(1, 0)).list() == (std::vector<int32_t>{ 1, 5, 6 }));
	CHECK(moved.guest_on(6) == 1 && moved.listed_on(6, 1) && moved.listed_on(6, 2) && !moved.listed_on(6, 3));
	CHECK(moved.said(6, 3, {}, {}) && moved.nodes_on(1) == g.nodes_on(1) && moved.nodes_on(3).back() == 6 && moved.said(6, 2, {}, {}) && !moved.said(6, -1, {}, {}));
	CHECK(moved.guest_on(6) == -1 && moved.nodes_on(3) == g.nodes_on(3) && moved.nodes_of_stage(1) == g.nodes_of_stage(1) && !moved.said(layout.N, 0, {}, {}));
	CHECK(g.candidates(part_name(r1, 1, 3, 5)).list() == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.candidates(sum_name(r1, 0, 3, 5)).list() == g.nodes_of_stage(0));
	CHECK(g.candidates(sum_name(r1, 0, handoff_round, 5)).list() == g.nodes_of_stage(1));	// added by the next stage
	// what a stage hands on: its nodes, which make it, then the next stage's, which take it
	std::vector<int32_t> handed = g.nodes_of_stage(0);
	for (int32_t x : g.nodes_of_stage(1))
		handed.push_back(x);
	CHECK(g.candidates(handed_name(r1, 0, 5)).list() == handed && g.candidates(handed_name(r1, 1, 5)).list() == g.nodes_of_stage(1));
	// a token: the nodes of the last stage, which make it; those of stage 0, which take it and hold it as long as the run;
	// its requester
	std::vector<int32_t> tokens = g.nodes_of_stage(1);
	for (int32_t x : g.nodes_of_stage(0))
		tokens.push_back(x);
	tokens.push_back(9);
	CHECK(g.candidates(token_name(r1, 5)).list() == tokens && g.candidates(request_name(r1)).list() == (std::vector<int32_t>{ 9 }));
	// a snapshot: the nodes on its shard, and those whose storage holds its shard's weights
	CHECK(g.candidates(snapshot_name(r1, 2, 7)).list() == g.nodes_on(2));
	// a shard's weights: the nodes whose storage holds it, then those on it
	CHECK(g.candidates(weights_name(1, 0)).list() == (std::vector<int32_t>{ 1, 5 }));
	// a stage's tables: the nodes whose storage holds them by the layout, as its rows'
	CHECK(g.candidates(tables_name(0, 0)).list() == g.candidates(rows_name(r1, 0, 3)).list() && !g.candidates(tables_name(0, 0)).list().empty());
	// ... range by range of another of them, in turn from the asker's place; never of the asker itself
	CHECK(g.counterpart(weights_name(1, 0), 1, 6) == 1 && g.counterpart(weights_name(1, 1), 1, 6) == 5 && g.counterpart(weights_name(1, 2), 1, 6) == 1);
	CHECK(g.counterpart(weights_name(1, 0), 1, 1) == 5 && g.counterpart(weights_name(1, 1), 1, 1) == 5);
	CHECK(g.hands_off(0) && !g.hands_off(1) && g.adding_stage(0, handoff_round) == 1 && g.adding_stage(0, 3) == 0);
	// a node that holds what it made on a shard it is on no more: asked for what is made there after the nodes on it,
	// and on no list of the shard's; as it says itself, these shards and no other
	Graph held(layout, terms_on(layout));
	CHECK(held.said(6, 2, { 1 }, {}) && !held.said(6, 2, { 1 }, {}) && held.nodes_on(1) == g.nodes_on(1) && held.nodes_of_stage(0) == g.nodes_of_stage(0));
	CHECK(held.candidates(part_name(r1, 1, 3, 5)).list() == (std::vector<int32_t>{ 1, 5, 6 }) && held.candidates(snapshot_name(r1, 1, 7)).list() == (std::vector<int32_t>{ 1, 5, 6 }));
	// (what stage 0 hands on: its nodes and that one, then stage 1's others, which take it)
	std::vector<int32_t> handed_held{ 0, 4, 8, 1, 5, 6 };
	for (int32_t x : g.nodes_of_stage(1))
		if (x != 6)
			handed_held.push_back(x);
	CHECK(held.candidates(handed_name(r1, 0, 5)).list() == handed_held && held.candidates(weights_name(1, 0)).list() == (std::vector<int32_t>{ 1, 5 }));
	CHECK(held.said(6, 2, { 0 }, {}) && !held.said(6, 2, { 0, 0 }, {}) && held.candidates(part_name(r1, 1, 3, 5)).list() == (std::vector<int32_t>{ 1, 5 }));
	CHECK(held.candidates(part_name(r1, 0, 3, 5)).list() == (std::vector<int32_t>{ 0, 4, 8, 6 }));
	CHECK(held.said(6, 2, {}, {}) && held.candidates(handed_name(r1, 0, 5)).list() == handed && !held.said(layout.N, 0, { 1 }, {}));
	CHECK(held.said(5, 1, { 1 }, {}) && held.candidates(part_name(r1, 1, 3, 5)).list() == (std::vector<int32_t>{ 1, 5 }));	// one on the shard: there already
	// the nodes whose storage holds a shard's weights besides the layout's, as each says itself, these shards' and no
	// other: asked for the weights after the layout's and those on the shard, and for its snapshots
	const auto weights = [&](int32_t q) { return held.candidates(weights_name(q, 0)).list(); };
	CHECK(held.said(6, 2, {}, { 1 }) && !held.said(6, 2, {}, { 1 }) && held.said(0, 0, {}, { 1 }) && weights(1) == (std::vector<int32_t>{ 1, 5, 0, 6 }));
	CHECK(held.candidates(snapshot_name(r1, 1, 7)).list() == (std::vector<int32_t>{ 1, 5, 0, 6 }) && held.candidates(part_name(r1, 1, 3, 5)).list() == (std::vector<int32_t>{ 1, 5 }));
	CHECK(held.said(6, 2, {}, { 3, 0 }) && weights(1) == (std::vector<int32_t>{ 1, 5, 0 }) && weights(0) == (std::vector<int32_t>{ 0, 4, 8, 6 }) &&
	      weights(3) == (std::vector<int32_t>{ 3, 7, 6 }) && weights(2) == g.candidates(weights_name(2, 0)).list());
	CHECK(!held.said(6, 2, {}, { 0, 3, 3 }) && held.said(6, 2, {}, {}) && weights(0) == g.candidates(weights_name(0, 0)).list() && !held.said(layout.N, 0, {}, { 0 }));
	// every list a node's saying changes, and no other: the stage's of the shard, and what the stage before hands on
	const Layout three = block_layout(3, 3, 22, 3);
	Graph far(three, terms_on(three));
	const Graph plain(three, terms_on(three));
	CHECK(far.said(20, 7, { 0 }, { 3 }) && far.said(20, three.home(20), {}, {}));
	for (int g2 = 0; g2 < three.G; g2++)
		CHECK(far.nodes_of_stage(g2) == plain.nodes_of_stage(g2) && far.candidates(handed_name(r1, g2, 5)).list() == plain.candidates(handed_name(r1, g2, 5)).list());
	CHECK(far.candidates(token_name(r1, 5)).list() == plain.candidates(token_name(r1, 5)).list());
}

// a step's recipe: what it begins with, the all-reduces it waits at in their order, what it gives; and where each value
// is made, which says the same the other way round
TEST(graph_recipe)
{
	const Layout three = block_layout(3, 3, 22, 3);
	const Graph g(three, terms_on(three, { 2, 1, 0 }));	// a step waits at two all-reduces on stage 0, one on stage 1
	const RequestSteps steps(20, 8, 4);	// 3 prompt steps (M = 3), 6 steps in all; tokens from step 2 on
	CHECK(steps.M() == 3 && steps.L() == 6 && !steps.final(1) && steps.final(2));
	// stage 0, a prompt step: the prompt's tokens are the request's; its own two all-reduces; it hands on, and its part of
	// the handoff. A node that holds no tables of the stage takes its rows
	const Recipe first = g.recipe(r1, steps, 1, 1, {}, 1);
	CHECK(!first.input && !first.rows && first.rounds.size() == 2 && first.rounds[0].stage == 0 && first.rounds[1].round == 1);
	CHECK(first.rounds[0].sum == sum_name(r1, 0, 0, 1) && first.rounds[0].parts == (std::vector<Name>{ part_name(r1, 0, 0, 1), part_name(r1, 1, 0, 1), part_name(r1, 2, 0, 1) }));
	CHECK(first.gives == (std::vector<Name>{ handed_name(r1, 0, 1), part_name(r1, 1, handoff_round, 1) }));
	CHECK(g.recipe(r1, steps, 1, 21, {}, 1).rows == rows_name(r1, 0, 1));	// node 21: its storage holds stage 1's shards
	// ... a step past the prompt: the token of the step before
	CHECK(g.recipe(r1, steps, 1, 1, {}, 3).input == token_name(r1, 2));
	// stage 1: what stage 0 hands on, and its handoff first, whose parts are stage 0's
	const Recipe mid = g.recipe(r1, steps, 4, 4, {}, 1);
	CHECK(mid.input == handed_name(r1, 0, 1) && mid.rounds.size() == 2 && mid.rounds[0].stage == 0 && mid.rounds[0].round == handoff_round);
	CHECK(mid.rounds[0].sum == sum_name(r1, 0, handoff_round, 1) && mid.rounds[0].parts[2] == part_name(r1, 2, handoff_round, 1) && mid.rounds[1].stage == 1);
	// the last stage: no handoff of its own; at a step that gives a token the head's all-reduce last, its shard gathering
	// the parts of the shards it is the partner of, and the token
	const Recipe quiet = g.recipe(r1, steps, 7, 7, {}, 1), last = g.recipe(r1, steps, 7, 7, {}, 2);
	CHECK(quiet.rounds.size() == 1 && quiet.gives.empty());
	CHECK(last.rounds.size() == 2 && last.rounds[1].round == head_round && last.rounds[1].stage == 2 && last.rounds[1].parts.size() == 3);
	CHECK(last.rounds[1].gathered == (std::vector<Name>{ part_name(r1, 3, head_round, 2), part_name(r1, 4, head_round, 2), part_name(r1, 5, head_round, 2) }));
	CHECK(last.gives == (std::vector<Name>{ handed_name(r1, 2, 2), token_name(r1, 2) }));
	// one shard a stage: no handoff, and the head's all-reduce all the same (the last stage gathers the others' parts)
	const Layout chain = block_layout(2, 1, 5, 1);
	const Recipe alone = Graph(chain, terms_on(chain)).recipe(r1, steps, 1, 1, {}, 2);
	CHECK(alone.rounds.size() == 1 && alone.rounds[0].round == head_round && alone.rounds[0].gathered == (std::vector<Name>{ part_name(r1, 0, head_round, 2) }));
	// where a value is made: every value of a recipe is made on the stage and shard the recipe is of (the handoff's sum:
	// added by the stage that takes it), and every part by its shard; and a node of that shard makes it
	for (int32_t q = 0; q < three.S; q++)
		for (int32_t i = 0; i < steps.L(); i++) {
			const Recipe r = g.recipe(r1, steps, q, q, {}, i);
			for (const Name &v : r.gives)
				CHECK(g.makes_on(g.made_on(v), q) && (v.kind == Kind::part) == (g.made_on(v).shard == q));
			for (const Round &a : r.rounds) {
				CHECK(g.makes_on(g.made_on(a.sum), q) && g.added_stage(three.stage(q), a.round) == a.stage && g.adding_stage(a.stage, a.round) == three.stage(q));
				CHECK(g.makes_on(g.made_on(slice_name(a.sum, three.rank(q))), q) && !g.makes_on(g.made_on(slice_name(a.sum, (three.rank(q) + 1) % 3)), q));
				for (const Name &p : a.parts)
					CHECK(g.made_on(p).shard == p.at && g.made_on(p).stage == a.stage && g.makes_on(g.made_on(p), p.at));
			}
			if (r.input)	// ... and what it begins with is made by another stage: the one before, or the last
				CHECK(g.made_on(*r.input).stage == (three.stage(q) > 0 ? three.stage(q) - 1 : 2) && !g.makes_on(g.made_on(*r.input), q));
		}
	CHECK(g.made_on(request_name(r1)).stage < 0 && g.made_on(rows_name(r1, 0, 1)).stage < 0 && g.made_on(snapshot_name(r1, 1, 2)).stage < 0);
}

// what is made together: the parts of one all-reduce of a step, in slices or whole; what a stage hands on and its parts
// of the handoff; the slices of one sum. And what is made when asked for
TEST(graph_made_together)
{
	const Layout three = block_layout(3, 3, 22, 3);
	const Graph g(three, terms_on(three));
	CHECK(g.made_together(part_name(r1, 0, 1, 3), part_name(r1, 2, 1, 3)) && g.made_together(slice_name(part_name(r1, 0, 1, 3), 1), part_name(r1, 2, 1, 3)));
	CHECK(!g.made_together(part_name(r1, 0, 1, 3), part_name(r1, 2, 0, 3)) && !g.made_together(part_name(r1, 0, 1, 3), part_name(r1, 2, 1, 4)));
	CHECK(!g.made_together(part_name(r1, 0, 1, 3), part_name(r1, 3, 1, 3)));	// of another stage
	CHECK(g.made_together(handed_name(r1, 0, 3), part_name(r1, 1, handoff_round, 3)) && !g.made_together(handed_name(r1, 1, 3), part_name(r1, 1, handoff_round, 3)));
	CHECK(!g.made_together(handed_name(r1, 2, 3), handed_name(r1, 2, 3)));	// the last stage hands nothing off
	CHECK(g.made_together(slice_name(sum_name(r1, 0, 1, 3), 0), slice_name(sum_name(r1, 0, 1, 3), 2)));
	CHECK(!g.made_together(sum_name(r1, 0, 1, 3), slice_name(sum_name(r1, 0, 1, 3), 2)) && !g.made_together(slice_name(sum_name(r1, 0, 1, 3), 0), slice_name(part_name(r1, 0, 1, 3), 2)));
	CHECK(!g.made_together(token_name(r1, 3), token_name(r1, 3)) && !g.made_together(part_name(r1, 0, 1, 3), part_name(RequestId{ 9, 2 }, 2, 1, 3)));
	// one shard a stage: no handoff, so what a stage hands on is made with nothing
	const Layout chain = block_layout(2, 1, 5, 1);
	CHECK(!Graph(chain, terms_on(chain)).made_together(handed_name(r1, 0, 3), handed_name(r1, 0, 3)));
	CHECK(g.made_when_asked(rows_name(r1, 0, 1)) && g.made_when_asked(weights_name(1, 0)) && g.made_when_asked(part_name(r1, 3, head_round, 2)));
	CHECK(!g.made_when_asked(part_name(r1, 7, head_round, 2)) && !g.made_when_asked(part_name(r1, 3, 0, 2)) && !g.made_when_asked(handed_name(r1, 0, 2)));
}

// a value made soon: of a step no more than the steps asked ahead past the one its maker works from, or on demand
TEST(graph_makes_soon)
{
	const Graph g(layout, terms_on(layout));
	const Told told = told_of();
	const Says near = on(0, 4), far = on(0, 1);	// (the low watermark is 4: one working from step 1 is within retention)
	CHECK(g.makes(0, near.self, near.lane, told, 16, handed_name(r1, 0, 6)) && g.makes_soon(0, near.self, near.lane, told, 16, handed_name(r1, 0, 6)));
	CHECK(g.makes(0, near.self, near.lane, told, 16, handed_name(r1, 0, 7)) && !g.makes_soon(0, near.self, near.lane, told, 16, handed_name(r1, 0, 7)));
	CHECK(g.makes(0, far.self, far.lane, told, 16, handed_name(r1, 0, 6)) && !g.makes_soon(0, far.self, far.lane, told, 16, handed_name(r1, 0, 6)));
	CHECK(g.makes_soon(0, far.self, far.lane, told, 16, handed_name(r1, 0, 3)) && !g.makes_soon(0, far.self, far.lane, told, 16, handed_name(r1, 1, 3)));
	// what is made on demand: the head's part of a stage before the last, whatever step its maker works from
	CHECK(g.makes_soon(0, far.self, far.lane, told, 16, part_name(r1, 0, head_round, 9)));
}

// the node an asker takes a value of: the one at its own place on the shard that makes it for it, so that the askers
// of a value are one to a maker. Three stages of three shards, two nodes a shard and a third on shard 3 (node 21, as the
// standard layout of a simulated run has its coordinator)
TEST(graph_counterpart)
{
	const Layout three = block_layout(3, 3, 22, 3);
	const Graph g(three, terms_on(three));
	CHECK(g.nodes_on(3) == (std::vector<int32_t>{ 3, 12, 21 }) && g.nodes_on(0) == (std::vector<int32_t>{ 0, 9, 18 }));
	// what stage 1 hands on, taken by stage 2: the six takers of six givers, each of its rank and its place on its shard
	std::set<int32_t> givers;
	for (int32_t x : g.nodes_of_stage(2))
		givers.insert(g.counterpart(handed_name(r1, 1, 5), three.home(x), x));
	CHECK(givers == (std::set<int32_t>{ 3, 4, 5, 12, 13, 14 }));
	CHECK(g.counterpart(handed_name(r1, 1, 5), 7, 7) == 4 && g.counterpart(handed_name(r1, 1, 5), 7, 16) == 13);
	// what stage 0 hands on: three nodes on each of its shards, so the third node on shard 3 has a giver of its own
	CHECK(g.counterpart(handed_name(r1, 0, 5), 3, 3) == 0 && g.counterpart(handed_name(r1, 0, 5), 3, 12) == 9 &&
	      g.counterpart(handed_name(r1, 0, 5), 3, 21) == 18 && g.counterpart(handed_name(r1, 0, 5), 4, 13) == 10);
	// a part, of its shard's nodes; a slice of a sum, of the nodes of the shard of its rank in the stage that adds it;
	// a token, of the last stage's shard of the asker's rank
	CHECK(g.counterpart(part_name(r1, 4, 0, 5), 3, 12) == 13 && g.counterpart(slice_name(part_name(r1, 4, handoff_round, 5), 0), 6, 6) == 4);
	CHECK(g.counterpart(slice_name(sum_name(r1, 1, 0, 5), 1), 3, 3) == 4 && g.counterpart(slice_name(sum_name(r1, 1, 0, 5), 1), 5, 14) == 13);
	CHECK(g.counterpart(slice_name(sum_name(r1, 0, handoff_round, 5), 2), 3, 12) == 14 && g.counterpart(token_name(r1, 5), 1, 10) == 16);
	// more askers on a shard than makers: in turn (a guest on shard 7 is its third node). None of what it makes itself,
	// of a sum whole (any node that added it holds it), of a value one node holds
	Graph with_guest(three, terms_on(three));
	with_guest.said(20, 7, {}, {});
	CHECK(with_guest.counterpart(handed_name(r1, 1, 5), 7, 20) == 4 && with_guest.counterpart(handed_name(r1, 1, 5), 7, 16) == 13);
	CHECK(g.counterpart(part_name(r1, 4, 0, 5), 4, 4) == -1 && g.counterpart(slice_name(sum_name(r1, 1, 0, 5), 1), 4, 13) == -1);
	CHECK(g.counterpart(sum_name(r1, 1, 0, 5), 3, 3) == -1 && g.counterpart(snapshot_name(r1, 4, 5), 4, 4) == -1 &&
	      g.counterpart(token_name(r1, 5), 7, 7) == -1);
}

// what a node holds by its record: of an all-reduce, its own part from when it made it until its step is done, the sum
// once it is past it; what its step made, within retention
TEST(graph_holds)
{
	const Graph g(layout, terms_on(layout));
	const Told t = told_of();
	const Says r = on(1, 4, 5, 3);	// shard 1, step 5 past all-reduce 3
	CHECK(g.holds(r.self, r.lane, t, 2, part_name(r1, 1, 3, 5)) && g.holds(r.self, r.lane, t, 2, part_name(r1, 1, 2, 5)));
	CHECK(!g.holds(r.self, r.lane, t, 2, part_name(r1, 1, 4, 5)) && !g.holds(r.self, r.lane, t, 2, part_name(r1, 1, 3, 6)) && !g.holds(r.self, r.lane, t, 2, part_name(r1, 0, 3, 5)));
	CHECK(g.holds(r.self, r.lane, t, 2, slice_name(part_name(r1, 1, 3, 5), 0)));
	CHECK(g.holds(r.self, r.lane, t, 2, sum_name(r1, 0, 2, 5)) && !g.holds(r.self, r.lane, t, 2, sum_name(r1, 0, 3, 5)));	// past 2, not 3
	// another attempt's: nothing
	Told later = t;
	later.attempt = Attempt{ 2, EMPTY };
	CHECK(!g.holds(r.self, r.lane, later, 2, part_name(r1, 1, 3, 5)) && !g.holds(r.self, r.lane, later, 2, sum_name(r1, 0, 2, 5)));
	// the steps it made: within retention (the low watermark 4, two kept: after step 2), from after its since
	CHECK(g.holds(r.self, r.lane, t, 2, handed_name(r1, 0, 4)) && g.holds(r.self, r.lane, t, 2, handed_name(r1, 0, 3)) && !g.holds(r.self, r.lane, t, 2, handed_name(r1, 0, 2)));
	CHECK(!g.holds(r.self, r.lane, t, 2, handed_name(r1, 0, 5)) && !g.holds(r.self, r.lane, t, 2, handed_name(r1, 1, 4)));
	CHECK(g.holds(r.self, r.lane, t, 2, sum_name(r1, 0, 9, 4)) && g.holds(r.self, r.lane, t, 2, part_name(r1, 1, handoff_round, 4)));
	CHECK(!g.holds(r.self, r.lane, t, 2, part_name(r1, 1, handoff_round, 5)) && !g.holds(r.self, r.lane, t, 2, part_name(r1, 0, handoff_round, 4)));
	Says caught = r;
	caught.lane.since = 3;	// its KV cache taken after step 3: it made step 4 alone
	CHECK(g.holds(caught.self, caught.lane, t, 2, handed_name(r1, 0, 4)) && !g.holds(caught.self, caught.lane, t, 2, handed_name(r1, 0, 3)));
	// of the step it computes: what its stage hands on, once its record says it is made; at the last stage its part of the
	// head's all-reduce, once its record's last all-reduce is the head's
	Says head = on(2, 4, 5, 3);
	CHECK(!g.holds(head.self, head.lane, t, 2, handed_name(r1, 1, 5)) && !g.holds(head.self, head.lane, t, 2, part_name(r1, 2, head_round, 5)));
	CHECK(!g.holds(head.self, head.lane, t, 2, sum_name(r1, 1, 3, 5)) && g.holds(head.self, head.lane, t, 2, sum_name(r1, 1, 2, 5)));
	head.lane.handed = true;	// past every all-reduce of its stage: their sums too
	CHECK(g.holds(head.self, head.lane, t, 2, sum_name(r1, 1, 3, 5)) && g.holds(head.self, head.lane, t, 2, sum_name(r1, 1, 9, 5)) && !g.holds(head.self, head.lane, t, 2, sum_name(r1, 1, 3, 6)));
	CHECK(g.holds(head.self, head.lane, t, 2, handed_name(r1, 1, 5)) && !g.holds(head.self, head.lane, t, 2, handed_name(r1, 1, 6)) && !g.holds(head.self, head.lane, t, 2, handed_name(r1, 0, 5)));
	CHECK(!g.holds(head.self, head.lane, t, 2, part_name(r1, 2, head_round, 5)) && !g.holds(head.self, head.lane, later, 2, handed_name(r1, 1, 5)));
	head.lane.round = head_round;
	CHECK(g.holds(head.self, head.lane, t, 2, part_name(r1, 2, head_round, 5)) && g.holds(head.self, head.lane, t, 2, part_name(r1, 2, 3, 5)) && g.holds(head.self, head.lane, t, 2, sum_name(r1, 1, 3, 5)));
	CHECK(!g.holds(head.self, head.lane, t, 2, part_name(r1, 3, head_round, 5)) && !g.holds(head.self, head.lane, t, 2, part_name(r1, 2, handoff_round, 5)) && !g.holds(head.self, head.lane, t, 2, part_name(r1, 2, head_round, 6)));
	// the handoff's sum: of the next stage, once it made the step
	CHECK(g.holds(on(2, 4).self, on(2, 4).lane, t, 2, sum_name(r1, 0, handoff_round, 4)) && !g.holds(r.self, r.lane, t, 2, sum_name(r1, 0, handoff_round, 4)));
	// tokens: those it has, and those its last stage's step made
	Says tok = on(2, 4);
	tok.lane.tokens = 2;
	CHECK(g.holds(tok.self, tok.lane, t, 2, token_name(r1, 1)) && g.holds(tok.self, tok.lane, t, 2, token_name(r1, 4)) && !g.holds(tok.self, tok.lane, t, 2, token_name(r1, 5)));
	// a snapshot: one its storage holds, a checkpoint, of whichever shard; one of its shard it holds whole in its memory;
	// weights: none (a range is read of a storage when asked for: makes)
	Says st = on(0, 4);
	st.lane.stored = { { 0, 3 }, { 1, 3 } };
	CHECK(g.holds(st.self, st.lane, t, 2, snapshot_name(r1, 0, 3)) && g.holds(st.self, st.lane, t, 2, snapshot_name(r1, 1, 3)) && !g.holds(st.self, st.lane, t, 2, snapshot_name(r1, 0, 4)));
	st.lane.packed = 4;
	CHECK(g.holds(st.self, st.lane, t, 2, snapshot_name(r1, 0, 4)) && !g.holds(st.self, st.lane, t, 2, snapshot_name(r1, 1, 4)) && !g.holds(st.self, st.lane, t, 2, snapshot_name(r1, 0, 5)));
	CHECK(!g.holds(st.self, st.lane, t, 2, weights_name(0, 7)) && !g.holds(st.self, st.lane, t, 2, weights_name(1, 7)));
	// the coordinator's role: no shard, nothing of it
	Says role = on(-1, NONE);
	role.self.role = true;
	CHECK(!g.holds(role.self, role.lane, t, 2, handed_name(r1, 1, 4)) && !g.holds(role.self, role.lane, t, 2, part_name(r1, 3, 0, 5)));
	// What it made with a KV cache it let go of since, it holds still, wherever it is now: steps 2 to 4 on shard 1, and
	// it is on shard 2 with no KV cache. Within retention, in the attempt; its part of the handoff, of the shard it made
	// it on. Holding the coordinator's role, the same
	Says left = on(2, NONE);
	left.lane.made = { Made{ 1, 1, 4 } };
	CHECK(g.holds(left.self, left.lane, t, 2, handed_name(r1, 0, 4)) && g.holds(left.self, left.lane, t, 2, handed_name(r1, 0, 3)));
	CHECK(!g.holds(left.self, left.lane, t, 2, handed_name(r1, 0, 2)) && !g.holds(left.self, left.lane, t, 2, handed_name(r1, 0, 5)) && !g.holds(left.self, left.lane, t, 2, handed_name(r1, 1, 4)));
	CHECK(g.holds(left.self, left.lane, t, 2, part_name(r1, 1, handoff_round, 4)) && !g.holds(left.self, left.lane, t, 2, part_name(r1, 0, handoff_round, 4)));
	CHECK(g.holds(left.self, left.lane, t, 2, sum_name(r1, 0, 9, 4)) && !g.holds(left.self, left.lane, later, 2, handed_name(r1, 0, 4)));
	left.self.role = true;
	CHECK(g.holds(left.self, left.lane, t, 2, handed_name(r1, 0, 4)) && !g.holds(left.self, left.lane, t, 2, handed_name(r1, 1, 4)));
	// ... but of a step it has made again since, with the KV cache it has, on a shard of another stage: of a step a
	// node keeps what one stage makes of it (Graph::kept)
	Says again = on(2, 4);
	again.lane.since = 3;
	again.lane.made = { Made{ 1, 1, 4 } };
	CHECK(g.holds(again.self, again.lane, t, 2, handed_name(r1, 0, 3)) && !g.holds(again.self, again.lane, t, 2, handed_name(r1, 0, 4)));
	CHECK(g.holds(again.self, again.lane, t, 2, handed_name(r1, 1, 4)) && !g.holds(again.self, again.lane, t, 2, part_name(r1, 1, handoff_round, 4)));
}

// what a node makes, by its record: one that can go on by computing (it works from no more than the retention before the
// low watermark, its shard's weights loaded) makes the values of the steps after the one it works from, of its shard or
// stage; a sum's slice only of its rank; its shard's KV cache as it has it next between two steps. On demand, whatever it works
// from: the head's part of a stage before the last, the tables' rows, a shard's weights
// What a node is yet to make, by what it says alone: it is where the value is made and has not come to its step.
// Whether it can go on is not looked at (its own to say): one left behind by the low watermark, or with its weights
// not loaded, is yet to make what is after its KV cache all the same; one past the step is not, nor one elsewhere, nor
// one holding the coordinator's role
TEST(graph_to_make)
{
	const Graph g(layout, terms_on(layout));
	const Told t = told_of();	// the low watermark 4
	auto to_make = [&](int32_t x, const Says &s, const Name &n) { return g.to_make(x, s.self, s.lane, t, n); };
	const Says r = on(1, 4);
	CHECK(to_make(1, r, part_name(r1, 1, 3, 5)) && !to_make(1, r, part_name(r1, 1, 3, 4)) && !to_make(1, r, part_name(r1, 0, 3, 5)));
	CHECK(to_make(1, r, handed_name(r1, 0, 5)) && !to_make(1, r, handed_name(r1, 0, 4)) && !to_make(1, r, token_name(r1, 5)));
	CHECK(to_make(3, on(3, 4), token_name(r1, 5)));
	Says behind = on(1, 1), unloaded = r, role = r;
	unloaded.self.loaded = false;
	role.self.role = true;
	CHECK(!g.can_progress(behind.self, behind.lane, t, 2) && to_make(1, behind, part_name(r1, 1, 3, 5)) && to_make(1, behind, handed_name(r1, 0, 2)));
	CHECK(to_make(1, unloaded, part_name(r1, 1, 3, 5)) && !to_make(1, role, part_name(r1, 1, 3, 5)));
	// one that follows another attempt works from this one's start: yet to make every step after it
	Says other = r;
	other.lane.attempt = Attempt{ 0, EMPTY };
	CHECK(to_make(1, other, part_name(r1, 1, 3, 4)));
	// one that says it is stuck in the attempt comes to no step more; what is made when asked it makes all the same. That
	// it was stuck in an attempt before is no matter
	Says stuck = r;
	stuck.lane.stuck = true;
	CHECK(!to_make(1, stuck, part_name(r1, 1, 3, 5)) && !to_make(1, stuck, handed_name(r1, 0, 5)));
	CHECK(to_make(1, stuck, part_name(r1, 1, head_round, 5)) && to_make(1, stuck, weights_name(1, 0)) && to_make(1, stuck, snapshot_name(r1, 1, 4)));
	other.lane.stuck = true;
	CHECK(to_make(1, other, part_name(r1, 1, 3, 4)));
	// the tokens up to the start come with the last stage's: a node there with no KV cache in the attempt yet is to have
	// them, one with the start has them (it says so), and no node of another stage; no other value of those steps comes
	Told from2 = t;
	from2.attempt = Attempt{ 3, 2 };
	Says last = on(3, NONE), first = on(1, NONE);
	last.lane.attempt = first.lane.attempt = from2.attempt;
	const auto comes = [&](int32_t x, const Says &s, const Name &n) { return g.to_make(x, s.self, s.lane, from2, n); };
	CHECK(comes(3, last, token_name(r1, 2)) && comes(3, last, token_name(r1, 1)) && comes(3, last, token_name(r1, 3)));
	CHECK(!comes(1, first, token_name(r1, 2)) && !comes(1, first, handed_name(r1, 0, 2)) && comes(1, first, handed_name(r1, 0, 3)));
	last.lane.cache = 2;
	CHECK(!comes(3, last, token_name(r1, 2)) && comes(3, last, token_name(r1, 3)));
	last.lane.cache = NONE;
	last.lane.stuck = true;		// the start is gone: neither they nor anything after it comes in the attempt
	CHECK(!comes(3, last, token_name(r1, 2)));
}

TEST(graph_makes)
{
	const Graph g(layout, terms_on(layout));
	const Told t = told_of();	// the low watermark 4
	const int K = 2;
	auto makes = [&](int32_t x, const Says &s, const Name &n, const Told &told) { return g.makes(x, s.self, s.lane, told, K, n); };
	const Says r = on(1, 4), last = on(3, 4);
	CHECK(makes(1, r, part_name(r1, 1, 3, 5), t) && !makes(1, r, part_name(r1, 1, 3, 4), t) && !makes(1, r, part_name(r1, 0, 3, 5), t));
	CHECK(makes(1, r, sum_name(r1, 0, 3, 5), t) && makes(1, r, slice_name(sum_name(r1, 0, 3, 5), 1), t) && !makes(1, r, slice_name(sum_name(r1, 0, 3, 5), 0), t));
	CHECK(!makes(1, r, sum_name(r1, 0, handoff_round, 5), t) && makes(2, on(2, 4), sum_name(r1, 0, handoff_round, 5), t));
	CHECK(makes(1, r, handed_name(r1, 0, 5), t) && !makes(1, r, handed_name(r1, 1, 5), t) && !makes(1, r, token_name(r1, 5), t));
	CHECK(makes(3, last, token_name(r1, 5), t));
	// one that can go on: within the retention of the low watermark, its weights loaded, not the coordinator's role
	Says behind = on(1, 1), unloaded = r, role = r;
	unloaded.self.loaded = false;
	role.self.role = true;
	CHECK(g.can_progress(r.self, r.lane, t, K) && g.can_progress(on(1, 2).self, on(1, 2).lane, t, K));
	CHECK(!g.can_progress(behind.self, behind.lane, t, K) && !g.can_progress(unloaded.self, unloaded.lane, t, K) && !g.can_progress(role.self, role.lane, t, K));
	// ... one that cannot makes no step's value, though the step is after its KV cache: nothing is counted on from it
	CHECK(!makes(1, behind, part_name(r1, 1, 3, 5), t) && !makes(1, behind, handed_name(r1, 0, 5), t) && !makes(1, unloaded, part_name(r1, 1, 3, 5), t));
	// one that follows another attempt, or has no KV cache, works from the attempt's start, which it will take
	Says other = r, none_yet = on(1, NONE);
	other.lane.attempt = Attempt{ 0, EMPTY };
	Told early = t;
	early.watermark = 1;
	CHECK(works_from(r.lane, t) == 4 && works_from(other.lane, t) == EMPTY && works_from(none_yet.lane, t) == EMPTY);
	CHECK(!makes(1, other, part_name(r1, 1, 3, 5), t) && !makes(1, none_yet, part_name(r1, 1, 3, 5), t));	// the start, out of the retention
	CHECK(makes(1, other, part_name(r1, 1, 3, 0), early) && makes(1, none_yet, part_name(r1, 1, 3, 5), early));
	// the head's part of a stage before the last: of the head's input, with no KV cache, whatever the node works from
	CHECK(makes(1, r, part_name(r1, 1, head_round, 2), t) && makes(1, behind, part_name(r1, 1, head_round, 2), t) && !makes(1, unloaded, part_name(r1, 1, head_round, 2), t));
	CHECK(!makes(3, last, part_name(r1, 3, head_round, 2), t) && makes(3, last, part_name(r1, 3, head_round, 5), t));	// the last stage's: its step's
	// its shard's KV cache as it has it next between two steps, where it packs it: with no step begun, the one it has;
	// with one begun, the one after that step. No step's farther on, none of a step past, none of another shard
	CHECK(makes(1, r, snapshot_name(r1, 1, 4), t) && !makes(1, r, snapshot_name(r1, 1, 5), t) && !makes(1, r, snapshot_name(r1, 1, 3), t) && !makes(1, r, snapshot_name(r1, 0, 4), t));
	const Says stepping = on(1, 4, 5);
	CHECK(makes(1, stepping, snapshot_name(r1, 1, 5), t) && !makes(1, stepping, snapshot_name(r1, 1, 4), t) && !makes(1, stepping, snapshot_name(r1, 1, 6), t));
	// ... while it holds none of another step whole; one that cannot go on, or follows another attempt, packs none
	Says holding = r;
	holding.lane.packed = 2;
	CHECK(!makes(1, holding, snapshot_name(r1, 1, 4), t));
	holding.lane.packed = 4;
	CHECK(makes(1, holding, snapshot_name(r1, 1, 4), t));
	CHECK(!makes(1, behind, snapshot_name(r1, 1, 1), t) && !makes(1, unloaded, snapshot_name(r1, 1, 4), t) && !makes(1, other, snapshot_name(r1, 1, 4), t));
	// weights: of its storage, as the node says of it: the layout's unless it says other (a shard it holds besides, the
	// one it was moved onto; one of the layout's it lacks, its storage emptied); rows: of a node whose storage holds the
	// stage's tables, unless it says they are gone
	// (each node's storage holds its home shard: node 5 shard 1's, node 6 shard 2's, node 0 shard 0's and stage 0's tables)
	Says moved = on(2, 4), emptied = on(2, 4);
	moved.self.storage = layout.off_layout(5, { 1, 2 }, layout.tables_held(5));
	emptied.self.storage = layout.off_layout(6, {}, {});
	CHECK(moved.self.storage.holds_besides(2) && !moved.self.storage.holds_besides(1) && moved.self.storage.lacks == 0 && emptied.self.storage.lacks == 1 && !emptied.self.storage.no_tables);
	CHECK(makes(5, on(2, 4), weights_name(1, 0), t) && makes(6, on(2, 4), weights_name(2, 0), t) && !makes(6, on(1, 4), weights_name(3, 0), t));
	CHECK(!makes(5, on(2, 4), weights_name(2, 0), t) && makes(5, moved, weights_name(2, 0), t) && makes(5, moved, weights_name(1, 0), t) &&
	      !makes(6, emptied, weights_name(2, 0), t));
	Says no_tables = r;
	no_tables.self.storage = layout.off_layout(0, { 0 }, {});
	CHECK(no_tables.self.storage.no_tables && no_tables.self.storage.lacks == 0);
	CHECK(makes(0, r, rows_name(r1, 0, 5), t) && !makes(2, r, rows_name(r1, 0, 5), t) && !makes(0, r, rows_name(r1, 1, 5), t) &&
	      !makes(0, no_tables, rows_name(r1, 0, 5), t));
	CHECK(g.takes_rows(2, {}, 0) && !g.takes_rows(0, {}, 0) && !g.takes_rows(2, {}, 1) && g.takes_rows(0, no_tables.self.storage, 0));
	// a storage's shards, as said: the layout's less those lacked, and those besides
	CHECK(layout.stored(5, moved.self.storage) == (std::set<int>{ 1, 2 }) && layout.stored(6, emptied.self.storage).empty() &&
	      layout.stored(6, {}) == (std::set<int>{ 2 }));
}

// a step's value a node holds is still kept, at its own place: a node on shard 1, its KV cache at step 5, the values of
// steps up to 2 kept no more
TEST(graph_kept)
{
	const Graph g(layout, terms_on(layout));
	std::set<Name> has, says;	// says: what its own record says it holds (Graph::holds of it)
	auto kept = [&](const Name &n, int32_t cache = 5) {
		return g.kept(n, 2, 1, cache, [&](const Name &s) { return has.count(s) > 0; }, [&](const Name &s) { return says.count(s) > 0; });
	};
	CHECK(!kept(handed_name(r1, 0, 2)) && kept(handed_name(r1, 0, 3)) && !kept(rows_name(r1, 0, 2)) && kept(rows_name(r1, 0, 3)));
	CHECK(!kept(sum_name(r1, 0, 3, 2)) && !kept(part_name(r1, 0, 3, 2)) && !kept(part_name(r1, 1, handoff_round, 2)));
	// ... but of the steps its KV cache is next to pass, however far the low watermark is past them: a node behind reads
	// what they take of its log. Its KV cache after step 0: steps 1 and 2; the empty one: steps 0 and 1; none: no step
	CHECK(kept(handed_name(r1, 0, 2), 0) && kept(rows_name(r1, 0, 1), 0) && kept(sum_name(r1, 0, 3, 2), 0) && !kept(handed_name(r1, 0, 0), 0));
	CHECK(kept(handed_name(r1, 0, 0), EMPTY) && kept(handed_name(r1, 0, 1), EMPTY) && !kept(handed_name(r1, 0, 2), EMPTY));
	CHECK(!kept(handed_name(r1, 0, 0), NONE) && !kept(handed_name(r1, 0, 1), NONE));
	// a sum's slice and another shard's part, until it holds the sum; its own part, until it also finished the step
	const Name sum = sum_name(r1, 0, 3, 5), later = sum_name(r1, 0, 3, 6);
	CHECK(kept(slice_name(sum, 1)) && kept(part_name(r1, 0, 3, 5)) && kept(part_name(r1, 1, 3, 5)) && kept(part_name(r1, 1, 3, 6)));
	has = { sum, later };
	CHECK(kept(sum) && !kept(slice_name(sum, 1)) && !kept(part_name(r1, 0, 3, 5)) && !kept(part_name(r1, 1, 3, 5)));
	CHECK(!kept(part_name(r1, 0, 3, 6)) && kept(part_name(r1, 1, 3, 6)) && !kept(part_name(r1, 1, 3, 6), 6));
	// its own part of the handoff: while it keeps the step's values, whatever sum it holds (that one is the next stage's)
	has.insert(sum_name(r1, 0, handoff_round, 5));
	CHECK(kept(part_name(r1, 1, handoff_round, 5)) && !kept(part_name(r1, 0, handoff_round, 5)));
	// ... and its own of a shard it made the step on before it let go of that KV cache, while its record says it holds
	// it (not once it made the step again with the KV cache it has: the record says so no more); of no step kept no more
	says = { part_name(r1, 0, handoff_round, 5), part_name(r1, 0, handoff_round, 2) };
	CHECK(kept(part_name(r1, 0, handoff_round, 5)) && !kept(part_name(r1, 0, handoff_round, 2)));
	says.clear();
	CHECK(!kept(part_name(r1, 0, handoff_round, 5)));
	// what its record says it holds is kept whatever else: a record never says more than is there
	says = { part_name(r1, 0, 3, 5) };
	CHECK(kept(part_name(r1, 0, 3, 5)));
	says.clear();
	// Of a step, what one stage makes of it. Four stages of one shard, a node on shard 2: what its step begins with and
	// hands on, the handoff it adds (none here: one shard a stage), and what the last stage hands on, of which the head's
	// parts are made; nothing of another stage's steps, but what it made there before of a step it has not made since
	const Layout four = block_layout(4, 1, 9, 1);
	const Graph g4(four, terms_on(four));
	std::set<Name> before;
	auto kept4 = [&](const Name &n) {
		return g4.kept(n, 2, 2, 5, [](const Name &) { return false; }, [&](const Name &s) { return before.count(s) > 0; });
	};
	CHECK(kept4(handed_name(r1, 1, 4)) && kept4(handed_name(r1, 2, 4)) && kept4(handed_name(r1, 3, 4)) && !kept4(handed_name(r1, 0, 4)));
	CHECK(kept4(sum_name(r1, 2, 0, 4)) && !kept4(sum_name(r1, 0, 0, 4)) && !kept4(rows_name(r1, 0, 4)) && !kept4(part_name(r1, 0, 0, 4)));
	before = { handed_name(r1, 0, 3) };	// (step 4 made again since with the KV cache it has: its record says of its shard's)
	CHECK(kept4(handed_name(r1, 0, 3)) && !kept4(handed_name(r1, 0, 4)) && !kept4(sum_name(r1, 0, 0, 4)));
	before = { handed_name(r1, 0, 3), handed_name(r1, 0, 4), sum_name(r1, 0, 0, 4) };
	CHECK(kept4(handed_name(r1, 0, 4)) && kept4(sum_name(r1, 0, 0, 4)));
	CHECK(g4.of_step(handed_name(r1, 3, 4), -1) && !g4.of_step(handed_name(r1, 1, 4), -1) && g4.given_by_step(handed_name(r1, 0, 4), 0) && !g4.given_by_step(handed_name(r1, 0, 4), 1));
	// what is of no step's retention is not this judgment's to let go
	CHECK(kept(token_name(r1, 1)) && kept(request_name(r1)));
}

// What a node holds by its log, as its record says how far the log is put: each value the log of its stage holds of a
// step through there, whatever its KV cache and the attempt, its shard's part of the handoff through the step it says of
// those (a log filled of its stage's has none yet), and each slice of one (cut of the whole when asked for);
// none of a later step, of another shard's part, of a part of another all-reduce, nor the tables' rows
TEST(graph_holds_by_its_log)
{
	const Graph g(layout, terms_on(layout, { 1, 1 }));
	Told t = told_of();
	t.attempt = Attempt{ 2, EMPTY };	// (its record is of the attempt before: it has no KV cache in this one)
	Says r = on(1, NONE);
	r.lane.log_to = LogTo{ 3, 3 };
	const auto holds = [&](const Name &n) { return g.holds(r.self, r.lane, t, 2, n); };
	const Name handed = handed_name(r1, 0, 3), sum = sum_name(r1, 0, 0, 3), part = part_name(r1, 1, handoff_round, 3);
	CHECK(holds(handed) && holds(sum) && holds(part) && holds(handed_name(r1, 0, 0)));
	CHECK(holds(slice_name(sum, 0)) && holds(slice_name(sum, 1)) && holds(slice_name(part, 0)) && holds(slice_name(part, 1)));
	CHECK(!holds(handed_name(r1, 0, 4)) && !holds(slice_name(sum_name(r1, 0, 0, 4), 0)) && !holds(slice_name(part_name(r1, 1, handoff_round, 4), 1)));
	CHECK(!holds(part_name(r1, 0, handoff_round, 3)) && !holds(slice_name(part_name(r1, 0, handoff_round, 3), 0)));
	CHECK(!holds(part_name(r1, 1, 0, 3)) && !holds(slice_name(part_name(r1, 1, 0, 3), 0)) && !holds(rows_name(r1, 0, 3)));
	r.lane.log_to = LogTo{ 3, 1 };
	CHECK(holds(handed) && holds(slice_name(sum, 1)) && !holds(part) && !holds(slice_name(part, 1)));
	CHECK(holds(part_name(r1, 1, handoff_round, 1)) && !holds(part_name(r1, 1, handoff_round, 2)));
	// what its record says anew of either is of the steps it moved by, for one that keeps what it worked out of the last
	LaneRecord was = r.lane;
	was.log_to = LogTo{ 3, 0 };
	const Steps parts = g.steps_other(was, r.lane, t);
	was.log_to = LogTo{ 1, 1 };
	const Steps shared = g.steps_other(was, r.lane, t);
	CHECK(parts.has(1) && !parts.has(0) && !parts.has(2) && shared.has(2) && shared.has(3) && !shared.has(1));
}

// A slice is cut of the whole value by the model's bytes a token: the slices of a sum, joined, are the sum; of a part,
// the slice of its shard's rank begins with the part's own bytes and the others have none of them. None of a value
// that is not whole tokens, and none by a name that is no slice
TEST(graph_cuts_a_slice_of_the_whole)
{
	const Layout three = block_layout(3, 3, 22, 3);
	Terms t = terms_on(three, { 1, 0, 0 });
	t.model.stages[0].allreduces[0] = AllreduceBytes{ 2, 8 };	// a token: 2 bytes of its own, 8 added
	const Graph g(three, t);
	const auto bytes = [](size_t n) {
		std::vector<char> b(n);
		for (size_t i = 0; i < n; i++)
			b[i] = (char)('a' + i);
		return b;
	};
	// a sum of two tokens: three shards' own bytes, then what is added
	const std::vector<char> sum = bytes(2 * (3 * 2 + 8));
	const Name s = sum_name(r1, 0, 0, 4);
	std::vector<std::vector<char>> cuts;
	for (int k = 0; k < 3; k++) {
		const std::optional<std::vector<char>> c = g.cut(slice_name(s, k), sum);
		CHECK(c.has_value());
		cuts.push_back(*c);
	}
	CHECK(join_slices({ &cuts[0], &cuts[1], &cuts[2] }, 4) == sum);
	// shard 1's part of two tokens (its rank 1): its own bytes, then what it adds, 16 bytes in slices of 4, 4 and 8
	const std::vector<char> part = bytes(2 * (2 + 8));
	const Name p = part_name(r1, 1, 0, 4);
	CHECK(g.cut(slice_name(p, 0), part) == std::vector<char>(part.begin() + 4, part.begin() + 8));
	std::vector<char> own_first(part.begin(), part.begin() + 4);
	own_first.insert(own_first.end(), part.begin() + 8, part.begin() + 12);
	CHECK(g.cut(slice_name(p, 1), part) == own_first);
	CHECK(g.cut(slice_name(p, 2), part) == std::vector<char>(part.begin() + 12, part.end()));
	CHECK(!g.cut(p, part) && !g.cut(s, sum) && !g.cut(slice_name(p, 0), bytes(7)) && !g.cut(slice_name(handed_name(r1, 0, 4), 0), part));
}

// A name of the layout's values: every name the protocol makes of it is one; one of a stage, shard, slice or node the
// layout has none of, of an all-reduce the model has none of on that stage or a range past the shard's weights, of a
// step before the first, or with a number its kind has none of, is not
TEST(graph_of_layout)
{
	const Graph g(layout, terms_on(layout, { 6, 6 }, 41));	// 2 x 2, nine nodes; six all-reduces a step, 41 ranges a shard
	for (const Name &n : { request_name(r1), token_name(r1, 0), handed_name(r1, 1, 7), part_name(r1, 3, head_round, 0), part_name(r1, 0, handoff_round, 2),
			       sum_name(r1, 1, 5, 9), slice_name(sum_name(r1, 0, 5, 9), 1), slice_name(part_name(r1, 2, 5, 9), 0), snapshot_name(r1, 3, 16),
			       snapshot_name(r1, 0, 0), weights_name(3, 40), rows_name(r1, 0, 0), tables_name(0, 40) })
		CHECK(g.of_layout(n));
	for (const Name &n : { token_name(r1, -1), handed_name(r1, 2, 0), handed_name(r1, 0, -7), part_name(r1, 4, 0, 0), part_name(r1, -1, 0, 0), sum_name(r1, 2, 0, 0),
			       slice_name(sum_name(r1, 0, 5, 9), 2), slice_name(part_name(r1, 0, 5, 9), -2), slice_name(handed_name(r1, 0, 0), 0),
			       snapshot_name(r1, 4, 0), snapshot_name(r1, 0, NONE), snapshot_name(r1, 0, EMPTY),
			       weights_name(4, 0), weights_name(0, -1), rows_name(r1, 2, 0), rows_name(r1, 0, -7),
			       // a seventh all-reduce; the handoff of the last stage; the head's sum of another stage than the last; a 42nd range
			       sum_name(r1, 0, 6, 0), part_name(r1, 1, 6, 0), sum_name(r1, 1, handoff_round, 0), part_name(r1, 2, handoff_round, 0),
			       sum_name(r1, 0, head_round, 0), weights_name(3, 41), tables_name(0, 41), tables_name(1, 0), tables_name(0, -1) })
		CHECK(!g.of_layout(n));
	Name junk = weights_name(1, 0);
	junk.request = r1;	// a shard's weights are no request's
	CHECK(!g.of_layout(junk));
	junk = token_name(r1, 0);
	junk.round = 2;
	CHECK(!g.of_layout(junk));
}
