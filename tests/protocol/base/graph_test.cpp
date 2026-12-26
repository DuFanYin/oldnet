// Tests of the value graph (protocol/base/graph.h): who may hold a value, who makes it, what a node holds by its record. Two
// stages of two shards, nine nodes (node n's home is n mod 4: shard 0 has three), as a local run has them.
#include <algorithm>
#include <format>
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

// a node on shard q, its KV cache after step `cache`, computing step `step` past all-reduce `round`
struct Says {
	Self self;
	LaneRecord lane;
};
Says on(int32_t q, int32_t cache, int32_t step = NONE)
{
	Says r;
	r.self.shard = q;
	r.self.loaded = true;
	r.lane.cache = cache;
	r.lane.step = step;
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
	CHECK(moved.said(6, 3, {}, {}) && moved.nodes_on(1) == g.nodes_on(1) && moved.nodes_on(3).back() == 6 && moved.said(6, 2, {}, {}));
	// on no shard: it is on its home's list still, and not on it
	const uint64_t changes = moved.changes();
	CHECK(moved.said(6, -1, {}, {}) && !moved.said(6, -1, {}, {}) && moved.changes() == changes + 1 && !moved.on(6, 2) && moved.nodes_on(2) == g.nodes_on(2));
	CHECK(moved.said(6, 2, {}, {}));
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
	// a shard's weights: the nodes whose storage holds it, then those on it
	CHECK(g.candidates(weights_name(1, 0)).list() == (std::vector<int32_t>{ 1, 5 }));
	// a stage's tables: the nodes whose storage holds them by the layout, as its rows'
	CHECK(g.candidates(tables_name(0, 0)).list() == g.candidates(rows_name(r1, 0, 3)).list() && !g.candidates(tables_name(0, 0)).list().empty());
	// ... none of them any asker's own
	CHECK(g.counterpart(weights_name(1, 0), 1, 6) == -1 && g.counterpart(tables_name(0, 0), 1, 6) == -1);
	CHECK(g.hands_off(0) && !g.hands_off(1) && g.adding_stage(0, handoff_round) == 1 && g.adding_stage(0, 3) == 0);
	// a node that holds what it made on a shard it is on no more: asked for what is made there after the nodes on it,
	// and on no list of the shard's; as it says itself, these shards and no other
	Graph held(layout, terms_on(layout));
	CHECK(held.said(6, 2, { 1 }, {}) && !held.said(6, 2, { 1 }, {}) && held.nodes_on(1) == g.nodes_on(1) && held.nodes_of_stage(0) == g.nodes_of_stage(0));
	CHECK(held.candidates(part_name(r1, 1, 3, 5)).list() == (std::vector<int32_t>{ 1, 5, 6 }));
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
	// other: asked for the weights after the layout's and those on the shard, and for nothing it made
	const auto weights = [&](int32_t q) { return held.candidates(weights_name(q, 0)).list(); };
	CHECK(held.said(6, 2, {}, { 1 }) && !held.said(6, 2, {}, { 1 }) && held.said(0, 0, {}, { 1 }) && weights(1) == (std::vector<int32_t>{ 1, 5, 0, 6 }));
	CHECK(held.candidates(part_name(r1, 1, 3, 5)).list() == (std::vector<int32_t>{ 1, 5 }));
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
	CHECK(g.made_on(request_name(r1)).stage < 0 && g.made_on(rows_name(r1, 0, 1)).stage < 0);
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

// What a node makes before what: of a step before another's; in a step, the sum of the stage before's handoff, then
// all-reduce by all-reduce its part and the sum, then what it hands on with its part of the handoff; on the last stage
// the head's input, its part of the head's all-reduce, the sum, the token. Not what is made together, nor what is made
// when asked for, nor the values of two stages or two requests
TEST(graph_made_before)
{
	const Layout three = block_layout(3, 3, 22, 3);
	const Graph g(three, terms_on(three));
	const auto in_order = [&](const std::vector<Name> &names) {
		for (size_t i = 0; i < names.size(); i++)
			for (size_t j = 0; j < names.size(); j++)
				if (g.made_before(names[i], names[j]) != (i < j))
					return false;
		return true;
	};
	// a node of stage 1, shard 4: of step 3, then of step 4
	CHECK(in_order({ slice_name(sum_name(r1, 0, handoff_round, 3), 1), slice_name(part_name(r1, 4, 0, 3), 0), slice_name(sum_name(r1, 1, 0, 3), 1),
			 part_name(r1, 4, 1, 3), sum_name(r1, 1, 1, 3), handed_name(r1, 1, 3), slice_name(sum_name(r1, 0, handoff_round, 4), 1), handed_name(r1, 1, 4) }));
	CHECK(!g.made_before(handed_name(r1, 1, 3), part_name(r1, 4, handoff_round, 3)) && !g.made_before(part_name(r1, 4, handoff_round, 3), handed_name(r1, 1, 3)));
	CHECK(!g.made_before(part_name(r1, 3, 0, 3), part_name(r1, 4, 0, 3)));	// (made together)
	// the last stage: what it hands on is the head's input
	CHECK(in_order({ sum_name(r1, 2, 1, 3), handed_name(r1, 2, 3), part_name(r1, 7, head_round, 3), sum_name(r1, 2, head_round, 3), token_name(r1, 3), handed_name(r1, 2, 4) }));
	// made when asked for: at no point of a step
	CHECK(!g.made_before(part_name(r1, 3, head_round, 3), handed_name(r1, 1, 4)) && !g.made_before(handed_name(r1, 1, 2), part_name(r1, 3, head_round, 3)));
	CHECK(!g.made_before(rows_name(r1, 0, 3), handed_name(r1, 0, 4)) && !g.made_before(weights_name(1, 0), weights_name(1, 1)));
	// of two stages, of two requests
	CHECK(!g.made_before(handed_name(r1, 0, 3), handed_name(r1, 1, 4)) && !g.made_before(handed_name(r1, 1, 3), handed_name(RequestId{ 9, 2 }, 1, 4)));
}

// a value made soon: of a step no more than the steps asked ahead past the one its maker works from, or on demand
TEST(graph_makes_soon)
{
	const Graph g(layout, terms_on(layout));
	const Says near = on(0, 4), far = on(0, 1);
	CHECK(g.makes(0, near.self, near.lane, handed_name(r1, 0, 6)) && g.makes_soon(0, near.self, near.lane, handed_name(r1, 0, 6)));
	CHECK(g.makes(0, near.self, near.lane, handed_name(r1, 0, 7)) && !g.makes_soon(0, near.self, near.lane, handed_name(r1, 0, 7)));
	CHECK(g.makes(0, far.self, far.lane, handed_name(r1, 0, 6)) && !g.makes_soon(0, far.self, far.lane, handed_name(r1, 0, 6)));
	CHECK(g.makes_soon(0, far.self, far.lane, handed_name(r1, 0, 3)) && !g.makes_soon(0, far.self, far.lane, handed_name(r1, 1, 3)));
	// what is made on demand: the head's part of a stage before the last, whatever step its maker works from
	CHECK(g.makes_soon(0, far.self, far.lane, part_name(r1, 0, head_round, 9)));
}

// the node an asker takes a value of: the one at its own place on the shard that makes it for it, so that the askers
// of a value are one to a maker. Three stages of three shards, two nodes a shard and a third on shard 3 (node 21, as the
// scenarios' layout has)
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
	CHECK(g.counterpart(sum_name(r1, 1, 0, 5), 3, 3) == -1 && g.counterpart(token_name(r1, 5), 7, 7) == -1);
}

// What a node holds by its record besides its log (graph_holds_by_its_log): the tokens it says it has. Of the step it
// computes, however far it says it is, and of the steps before by its KV cache: nothing
TEST(graph_holds)
{
	const Graph g(layout, terms_on(layout));
	const Says r = on(1, 4, 5);	// shard 1, at step 5
	CHECK(!g.holds(r.self, r.lane, part_name(r1, 1, 3, 5)) && !g.holds(r.self, r.lane, sum_name(r1, 0, 2, 5)) && !g.holds(r.self, r.lane, handed_name(r1, 0, 5)));
	CHECK(!g.holds(r.self, r.lane, handed_name(r1, 0, 4)) && !g.holds(r.self, r.lane, sum_name(r1, 0, 9, 4)) && !g.holds(r.self, r.lane, part_name(r1, 1, handoff_round, 4)));
	// tokens: those it has
	Says tok = on(2, 4);
	tok.lane.tokens = 2;
	CHECK(g.holds(tok.self, tok.lane, token_name(r1, 1)) && !g.holds(tok.self, tok.lane, token_name(r1, 2)) && !g.holds(tok.self, tok.lane, token_name(r1, 4)));
	// weights: none (a range is read of a storage when asked for: makes)
	const Says st = on(0, 4);
	CHECK(!g.holds(st.self, st.lane, weights_name(0, 7)) && !g.holds(st.self, st.lane, weights_name(1, 7)));
	// on no shard: nothing of it
	Says none = on(-1, NONE);
	CHECK(!g.holds(none.self, none.lane, handed_name(r1, 1, 4)) && !g.holds(none.self, none.lane, part_name(r1, 3, 0, 5)));
}

// what a node makes, by its record: one that can go on by computing (it is on a shard, its weights loaded, however far
// behind the others it is) makes the values of the steps after the one it works from, of its shard or
// stage; a sum's slice only of its rank. On demand, whatever it works from: the head's part of a stage before the last,
// the tables' rows, a shard's weights
TEST(graph_makes)
{
	const Graph g(layout, terms_on(layout));
	auto makes = [&](int32_t x, const Says &s, const Name &n) { return g.makes(x, s.self, s.lane, n); };
	const Says r = on(1, 4), last = on(3, 4);
	CHECK(makes(1, r, part_name(r1, 1, 3, 5)) && !makes(1, r, part_name(r1, 1, 3, 4)) && !makes(1, r, part_name(r1, 0, 3, 5)));
	CHECK(makes(1, r, sum_name(r1, 0, 3, 5)) && makes(1, r, slice_name(sum_name(r1, 0, 3, 5), 1)) && !makes(1, r, slice_name(sum_name(r1, 0, 3, 5), 0)));
	CHECK(!makes(1, r, sum_name(r1, 0, handoff_round, 5)) && makes(2, on(2, 4), sum_name(r1, 0, handoff_round, 5)));
	CHECK(makes(1, r, handed_name(r1, 0, 5)) && !makes(1, r, handed_name(r1, 1, 5)) && !makes(1, r, token_name(r1, 5)));
	CHECK(makes(3, last, token_name(r1, 5)));
	// one that can go on: its weights loaded; one far behind as any other, for what its next
	// steps take is in the logs
	Says behind = on(1, 1), unloaded = r;
	unloaded.self.loaded = false;
	CHECK(g.can_progress(r.self) && g.can_progress(behind.self) && !g.can_progress(unloaded.self));
	CHECK(makes(1, behind, part_name(r1, 1, 3, 5)) && makes(1, behind, handed_name(r1, 0, 5)) && !makes(1, behind, handed_name(r1, 0, 1)));
	// ... one that cannot makes no step's value, though the step is after its KV cache: nothing is counted on from it
	CHECK(!makes(1, unloaded, part_name(r1, 1, 3, 5)));
	// one that has no KV cache works from the empty one
	const Says none_yet = on(1, NONE);
	CHECK(works_from(r.lane) == 4 && works_from(none_yet.lane) == EMPTY && makes(1, none_yet, part_name(r1, 1, 3, 0)) && makes(1, none_yet, part_name(r1, 1, 3, 5)));
	// the head's part of a stage before the last: of the head's input, with no KV cache, whatever the node works from
	CHECK(makes(1, r, part_name(r1, 1, head_round, 2)) && makes(1, behind, part_name(r1, 1, head_round, 2)) && !makes(1, unloaded, part_name(r1, 1, head_round, 2)));
	CHECK(!makes(3, last, part_name(r1, 3, head_round, 2)) && makes(3, last, part_name(r1, 3, head_round, 5)));	// the last stage's: its step's
	// weights: of its storage, as the node says of it: the layout's unless it says other (a shard it holds besides, the
	// one it was moved onto; one of the layout's it lacks, its storage emptied); rows: of a node whose storage holds the
	// stage's tables, unless it says they are gone
	// (each node's storage holds its home shard: node 5 shard 1's, node 6 shard 2's, node 0 shard 0's and stage 0's tables)
	Says moved = on(2, 4), emptied = on(2, 4);
	moved.self.storage = layout.off_layout(5, { 1, 2 }, layout.tables_held(5));
	emptied.self.storage = layout.off_layout(6, {}, {});
	CHECK(moved.self.storage.holds_besides(2) && !moved.self.storage.holds_besides(1) && moved.self.storage.lacks == 0 && emptied.self.storage.lacks == 1 && !emptied.self.storage.no_tables);
	CHECK(makes(5, on(2, 4), weights_name(1, 0)) && makes(6, on(2, 4), weights_name(2, 0)) && !makes(6, on(1, 4), weights_name(3, 0)));
	CHECK(!makes(5, on(2, 4), weights_name(2, 0)) && makes(5, moved, weights_name(2, 0)) && makes(5, moved, weights_name(1, 0)) &&
	      !makes(6, emptied, weights_name(2, 0)));
	Says no_tables = r;
	no_tables.self.storage = layout.off_layout(0, { 0 }, {});
	CHECK(no_tables.self.storage.no_tables && no_tables.self.storage.lacks == 0);
	CHECK(makes(0, r, rows_name(r1, 0, 5)) && !makes(2, r, rows_name(r1, 0, 5)) && !makes(0, r, rows_name(r1, 1, 5)) &&
	      !makes(0, no_tables, rows_name(r1, 0, 5)));
	CHECK(g.takes_rows(2, {}, 0) && !g.takes_rows(0, {}, 0) && !g.takes_rows(2, {}, 1) && g.takes_rows(0, no_tables.self.storage, 0));
	// a storage's shards, as said: the layout's less those lacked, and those besides
	CHECK(layout.stored(5, moved.self.storage) == (std::set<int>{ 1, 2 }) && layout.stored(6, emptied.self.storage).empty() &&
	      layout.stored(6, {}) == (std::set<int>{ 2 }));
}

// a step's value a node holds stays in its memory: a node on shard 1, its KV cache after step 5
TEST(graph_kept)
{
	const Graph g(layout, terms_on(layout));
	std::set<Name> has;
	auto kept = [&](const Name &n, int32_t cache = 5) { return g.kept(n, 1, cache, [&](const Name &s) { return has.count(s) > 0; }); };
	// of the step it computes and of the one after, what they take and make; of a step done, of one farther on, none
	for (int32_t i = 3; i < 10; i++)
		for (const Name &n : { handed_name(r1, 0, i), rows_name(r1, 0, i), sum_name(r1, 0, 3, i), part_name(r1, 0, 3, i), part_name(r1, 1, handoff_round, i) })
			CHECK(kept(n) == (i == 6 || i == 7), n.str());
	// its KV cache the empty one: of steps 0 and 1; none: of no step
	CHECK(kept(handed_name(r1, 0, 0), EMPTY) && kept(handed_name(r1, 0, 1), EMPTY) && !kept(handed_name(r1, 0, 2), EMPTY));
	CHECK(!kept(handed_name(r1, 0, 0), NONE) && !kept(handed_name(r1, 0, 1), NONE));
	// a sum's slice and another shard's part, until it holds the sum; its own part, until the step is done
	const Name sum = sum_name(r1, 0, 3, 6);
	CHECK(kept(slice_name(sum, 1)) && kept(part_name(r1, 0, 3, 6)) && kept(part_name(r1, 1, 3, 6)));
	has = { sum };
	CHECK(kept(sum) && !kept(slice_name(sum, 1)) && !kept(part_name(r1, 0, 3, 6)) && kept(part_name(r1, 0, 3, 7)));
	CHECK(kept(part_name(r1, 1, 3, 6)) && !kept(part_name(r1, 1, 3, 6), 6));
	// its own part of the handoff, whatever sum it holds (that one is the next stage's); another shard's of it is of no
	// step of its
	has.insert(sum_name(r1, 0, handoff_round, 6));
	CHECK(kept(part_name(r1, 1, handoff_round, 6)) && !kept(part_name(r1, 0, handoff_round, 6)));
	// Of a step, what its own stage takes and makes. Four stages of one shard, a node on shard 2: what its step begins
	// with and hands on, its sums; nothing of another stage's steps
	const Layout four = block_layout(4, 1, 9, 1);
	const Graph g4(four, terms_on(four));
	auto kept4 = [&](const Name &n) { return g4.kept(n, 2, 5, [](const Name &) { return false; }); };
	CHECK(kept4(handed_name(r1, 1, 6)) && kept4(handed_name(r1, 2, 6)) && !kept4(handed_name(r1, 0, 6)) && !kept4(handed_name(r1, 3, 6)));
	CHECK(kept4(sum_name(r1, 2, 0, 6)) && !kept4(sum_name(r1, 0, 0, 6)) && !kept4(rows_name(r1, 0, 6)) && !kept4(part_name(r1, 0, 0, 6)));
	CHECK(!g4.of_step(handed_name(r1, 3, 4), -1) && !g4.of_step(handed_name(r1, 3, 4), 2) && g4.of_step(handed_name(r1, 3, 4), 3) &&
	      g4.given_by_step(handed_name(r1, 0, 4), 0) && !g4.given_by_step(handed_name(r1, 0, 4), 1));
	// the request and its tokens are not this judgment's to let go
	CHECK(kept(token_name(r1, 1)) && kept(request_name(r1)));
}

// The pairing among the nodes that are there (Graph::counterpart, as its asker takes them to be): a maker gone, the
// askers are spread over the makers left, each maker one asker before any has two; an asker gone too, those left are one
// to one again. A node that says it is on another shard, or on none, has no place on its home's: the lists keep it,
// the pairing does not. Two guests of a shard come after those whose home it is, by their ids, and a guest's place is
// the same by its own tables, which do not list it where it is. A shard's weights: of the storages that are there
TEST(graph_counterpart_of_those_there)
{
	const Layout three = block_layout(3, 3, 22, 3);	// shard 3 (stage 1, rank 0): nodes 3, 12, 21; shard 0: 0, 9, 18
	Graph g(three, terms_on(three));
	const Name h = handed_name(r1, 0, 5);
	const auto gone = [&](const std::set<int32_t> &xs) {
		for (int32_t x = 0; x < three.N; x++)
			g.gone(x, xs.count(x) > 0);
	};
	const auto own = [&](int32_t asker) { return g.counterpart(h, 3, asker); };
	CHECK(own(3) == 0 && own(12) == 9 && own(21) == 18);
	gone({ 9 });
	CHECK(own(3) == 0 && own(12) == 18 && own(21) == 0 && g.counterpart(h, 3, 12, true) == 9);
	gone({ 9, 12 });
	CHECK(own(3) == 0 && own(21) == 18);
	gone({ 0, 9, 18 });
	CHECK(own(3) == -1);
	gone({});
	// node 9 on shard 4, node 18 on none
	CHECK(g.on(9, 0) && !g.on(9, 4));
	g.said(9, 4, {}, {});
	CHECK(g.on(9, 4) && !g.on(9, 0) && g.on(0, 0) && own(12) == 18 && g.counterpart(h, 3, 12, true) == 18);
	g.said(18, -1, {}, {});
	CHECK(!g.on(18, 0) && g.guest_on(18) == -1 && g.nodes_on(0) == (std::vector<int32_t>{ 0, 9, 18 }));
	CHECK(own(3) == 0 && own(12) == 0);
	g.said(18, 0, {}, {});
	g.said(9, 0, {}, {});
	CHECK(g.on(18, 0) && g.on(9, 0) && !g.on(9, 4) && own(12) == 9);
	// nodes 4 and 13, of shard 4, guests of shard 3: the fourth and the fifth on it
	g.said(4, 3, {}, {});
	g.said(13, 3, {}, {});
	CHECK(own(4) == 0 && own(13) == 9 && own(21) == 18);
	Graph of_13(three, terms_on(three));	// node 13's own: it has node 4 a guest of shard 3, and itself on no list but its home's
	of_13.said(4, 3, {}, {});
	CHECK(of_13.counterpart(h, 3, 13) == 9);
}

// Whatever the nodes say of where they are and what they hold, and whichever are gone: the candidates of a name are those
// on the lists it is asked of, each once, where it first comes (put together here list by list), the place of each by
// itself in that order; the pairing is of those there, counted off here; and so many of a stage's list come before a shard
TEST(graph_places_as_the_lists_have_them)
{
	const Layout l = block_layout(3, 2, 32, 2);
	Graph g(l, terms_on(l));
	struct Where {
		int32_t on;
		std::vector<int32_t> left, stored;
		bool gone = false;
	};
	std::vector<Where> at((size_t)l.N);
	for (int32_t x = 0; x < l.N; x++)
		at[(size_t)x].on = l.home(x);
	uint32_t draw = 7;
	const auto one_of = [&](int n) { return (int32_t)((draw = draw * 1103515245u + 12345u) / 65536u % (uint32_t)n); };
	const auto has = [](const std::vector<int32_t> &of, int32_t q) { return std::find(of.begin(), of.end(), q) != of.end(); };
	for (int k = 0; k < 3000; k++) {
		const int32_t x = one_of(l.N);
		Where &w = at[(size_t)x];
		if (one_of(4) == 0)
			g.gone(x, w.gone = !w.gone);
		else {
			w.on = one_of(3) ? l.home(x) : one_of(l.S + 1) - 1;
			w.left.clear(), w.stored.clear();
			for (int32_t q = 0; q < l.S; q++) {
				if (one_of(8) == 0)
					w.left.push_back(q);
				if (one_of(8) == 0)
					w.stored.push_back(q);
			}
			g.said(x, w.on, w.left, w.stored);
		}
		// those that `is` takes, by their ids
		std::vector<int32_t> out;
		const auto add = [&](auto &&is) {
			for (int32_t y = 0; y < l.N; y++)
				if (is(y, at[(size_t)y]) && !has(out, y))
					out.push_back(y);
		};
		const auto on = [&](int32_t q) {
			add([&](int32_t y, const Where &) { return l.home(y) == q; });
			add([&](int32_t y, const Where &v) { return l.home(y) != q && v.on == q; });
		};
		const auto left = [&](int32_t q) { add([&](int32_t, const Where &v) { return has(v.left, q); }); };
		const auto is = [&](const Name &n) {
			const std::vector<int32_t> got = g.candidates(n).list();
			std::vector<uint64_t> places;
			for (int32_t y : got)
				places.push_back(*g.candidates(n).place(y));
			bool others = true;
			for (int32_t y = 0; y < l.N; y++)
				others = others && (has(got, y) || !g.candidates(n).place(y));
			CHECK(got == out && std::is_sorted(places.begin(), places.end()) && others, std::format("{} after {}", n.str(), k));
			// gone through a place at a time they are the same, with no list made; and a turn from any place on comes to
			// each once
			const Candidates c = g.candidates(n);
			std::vector<uint64_t> one_by_one;
			for (std::optional<uint64_t> p = c.from(0); p && one_by_one.size() <= got.size(); p = c.from(*p + 1))
				one_by_one.push_back(*p);
			const uint64_t begin = one_of(2) ? c.spread((uint32_t)one_of(1000)) : places.empty() ? 0 : places[(size_t)one_of((int)places.size())] + (uint64_t)one_of(2);
			Candidates::Turn turn;
			std::vector<int32_t> round;
			for (std::optional<int32_t> y = c.next(turn, begin); y && round.size() <= got.size(); y = c.next(turn, begin))
				round.push_back(*y);
			const auto at_begin = std::find_if(got.begin(), got.end(), [&](int32_t y) { return *c.place(y) >= begin; });
			std::vector<int32_t> from_begin(at_begin, got.end());
			from_begin.insert(from_begin.end(), got.begin(), at_begin);
			CHECK(one_by_one == places && round == from_begin, std::format("{} after {}: one by one", n.str(), k));
			out.clear();
		};
		const int s = one_of(l.G);
		for (int p = 0; p < 2; p++)
			on(l.shard(s, p)), left(l.shard(s, p));
		is(sum_name(r1, s, 0, 5));
		for (int p = 0; p < 2; p++)
			on(l.shard(s, p)), left(l.shard(s, p));
		for (int p = 0; p < 2 && s + 1 < l.G; p++)
			on(l.shard(s + 1, p));
		is(handed_name(r1, s, 5));
		const int32_t q = one_of(l.S), to = (q + 1 + one_of(l.S - 1)) % l.S;
		on(q), left(q);
		is(part_name(r1, q, 0, 5));
		add([&](int32_t y, const Where &) { return l.stores[(size_t)y].count(q) > 0; });
		on(q);
		add([&](int32_t, const Where &v) { return has(v.stored, q); });
		is(weights_name(q, 0));
		// the askers on shard `to`, a guest of it not listed there by itself among them
		std::vector<int32_t> askers, makers;
		for (const auto &[of, shard] : { std::pair{ &askers, to }, std::pair{ &makers, q } })
			for (bool guests : { false, true })
				for (int32_t y = 0; y < l.N; y++)
					if (at[(size_t)y].on == shard && (l.home(y) != shard) == guests && !at[(size_t)y].gone)
						of->push_back(y);
		for (size_t i = 0; i < askers.size(); i++)
			CHECK(g.counterpart(part_name(r1, q, 0, 5), to, askers[i]) == (makers.empty() ? -1 : makers[i % makers.size()]), std::format("after {}", k));
		size_t before = 0;
		for (int p = 0; p < 2; before += g.nodes_on(l.shard(s, p++)).size())
			CHECK(g.listed_before(s, l.shard(s, p)) == before);
		CHECK(g.listed_before(s, l.shard(s, 1) + 1) == before && g.nodes_of_stage(s).size() == before);
	}
}

// What a node holds by its log, as its record says how far the log is put: each value the log of its stage holds of a
// step through there, whatever its KV cache, its shard's part of the handoff through the step it says of
// those (a log filled of its stage's has none yet), and each slice of one (cut of the whole when asked for);
// none of a later step, of another shard's part, of a part of another all-reduce, nor the tables' rows
TEST(graph_holds_by_its_log)
{
	const Graph g(layout, terms_on(layout, { 1, 1 }));
	Says r = on(1, NONE);
	r.lane.log_to = LogTo{ 3, 3 };
	const auto holds = [&](const Name &n) { return g.holds(r.self, r.lane, n); };
	const Name handed = handed_name(r1, 0, 3), sum = sum_name(r1, 0, 0, 3), part = part_name(r1, 1, handoff_round, 3);
	CHECK(holds(handed) && holds(sum) && holds(part) && holds(handed_name(r1, 0, 0)));
	CHECK(holds(slice_name(sum, 0)) && holds(slice_name(sum, 1)) && holds(slice_name(part, 0)) && holds(slice_name(part, 1)));
	CHECK(!holds(handed_name(r1, 0, 4)) && !holds(slice_name(sum_name(r1, 0, 0, 4), 0)) && !holds(slice_name(part_name(r1, 1, handoff_round, 4), 1)));
	CHECK(!holds(part_name(r1, 0, handoff_round, 3)) && !holds(slice_name(part_name(r1, 0, handoff_round, 3), 0)));
	CHECK(!holds(part_name(r1, 1, 0, 3)) && !holds(slice_name(part_name(r1, 1, 0, 3), 0)) && !holds(rows_name(r1, 0, 3)));
	r.lane.log_to = LogTo{ 3, 1 };
	CHECK(holds(handed) && holds(slice_name(sum, 1)) && !holds(part) && !holds(slice_name(part, 1)));
	CHECK(holds(part_name(r1, 1, handoff_round, 1)) && !holds(part_name(r1, 1, handoff_round, 2)));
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
			       sum_name(r1, 1, 5, 9), slice_name(sum_name(r1, 0, 5, 9), 1), slice_name(part_name(r1, 2, 5, 9), 0), weights_name(3, 40), rows_name(r1, 0, 0), tables_name(0, 40) })
		CHECK(g.of_layout(n));
	for (const Name &n : { token_name(r1, -1), handed_name(r1, 2, 0), handed_name(r1, 0, -7), part_name(r1, 4, 0, 0), part_name(r1, -1, 0, 0), sum_name(r1, 2, 0, 0),
			       slice_name(sum_name(r1, 0, 5, 9), 2), slice_name(part_name(r1, 0, 5, 9), -2), slice_name(handed_name(r1, 0, 0), 0),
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
