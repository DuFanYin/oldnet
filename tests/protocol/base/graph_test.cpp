// Tests of the value graph (protocol/base/graph.h): on which lists a value's candidates are, who makes it, what a node holds by its record. Two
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

// The lists a value's candidates are on, by the layout: the shards that make it and, with them, the nodes that left
// those; the shards that take it; a stored value's stage or shard; the requester
TEST(graph_candidates)
{
	const Graph g(layout, terms_on(layout));	// two stages of two shards
	using Shards = Candidates::Shards;
	// a part: its shard; a sum: the stage that adds it (the handoff's: the next), and so a sum's slice, cut of the sum
	CHECK(g.candidates(part_name(r1, 1, 3, 5)) == (Candidates{ .made = { 1, 2, true } }));
	CHECK(g.candidates(sum_name(r1, 0, 3, 5)) == (Candidates{ .made = { 0, 2, true } }) && g.candidates(sum_name(r1, 0, handoff_round, 5)) == (Candidates{ .made = { 2, 4, true } }));
	CHECK(g.candidates(slice_name(sum_name(r1, 0, 3, 5), 1)) == g.candidates(sum_name(r1, 0, 3, 5)));
	// what a stage hands on: its shards, which make it, then the next stage's, which take it; the last stage's: none take it
	CHECK(g.candidates(handed_name(r1, 0, 5)) == (Candidates{ .made = { 0, 2, true }, .taken = { 2, 4, false } }));
	const Candidates last = g.candidates(handed_name(r1, 1, 5));
	CHECK(last.made == (Shards{ 2, 4, true }) && last.taken.from >= last.taken.to);
	// a token: the last stage, which makes it; stage 0, which takes it; its requester. The request: every node, its requester
	CHECK(g.candidates(token_name(r1, 5)) == (Candidates{ .made = { 2, 4, true }, .taken = { 0, 2, false }, .also = 9 }));
	CHECK(g.candidates(request_name(r1)) == (Candidates{ .made = { 0, 4, false }, .also = 9 }));
	// a shard's weights; a stage's tables, as its rows
	CHECK(g.candidates(weights_name(1, 0)) == (Candidates{ .weights = 1 }) && g.candidates(tables_name(0, 0)) == (Candidates{ .tables = 0 }) &&
	      g.candidates(rows_name(r1, 0, 3)) == (Candidates{ .tables = 0 }));
	// a stage's log: its shards and those that left them; of no stage, none
	CHECK(g.asked_of_stage(1) == (Candidates{ .made = { 2, 4, true } }) && g.asked_of_stage(2) == (Candidates{}));
	// the shard that makes a value for an asker: a part's own; what a stage hands on, the one of the asker's rank; none of a stored value
	CHECK(g.made_for(part_name(r1, 1, 3, 5), 2) == 1 && g.made_for(handed_name(r1, 0, 5), 3) == 1 && g.made_for(weights_name(1, 0), 1) == -1);
	CHECK(g.hands_off(0) && !g.hands_off(1) && g.adding_stage(0, handoff_round) == 1 && g.adding_stage(0, 3) == 0);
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

// Whether an all-reduce goes in slices is in its step's recipe, worked out once: as the rule says of the bytes the
// step's tokens make it (Graph::in_slices), one all-reduce in slices and another whole; never the head's; and none
// where the group's terms have no slices
TEST(graph_recipe_says_which_all_reduces_go_in_slices)
{
	const Layout three = block_layout(3, 3, 22, 3);
	Terms t = terms_on(three, { 2, 1, 0 });
	t.model.stages[0].allreduces[0] = AllreduceBytes{ 4, 4 << 20 };	// (large: sooner in slices on a node's link up)
	t.model.stages[0].allreduces[1] = AllreduceBytes{ 4, 4 };
	t.model.stages[1].allreduces[0] = AllreduceBytes{ 0, 4 << 20 };
	const RequestSteps steps(20, 8, 4);
	int whole = 0;
	const auto count = [&](const Terms &terms, bool as_the_rule) {
		const Graph g(three, terms);
		int sliced = 0;
		for (int32_t q = 0; q < three.S; q++)
			for (int32_t i = 0; i < steps.L(); i++)
				for (const Round &a : g.recipe(r1, steps, q, q, {}, i).rounds) {
					const ModelShape::Stage &of = g.shape(a.stage);
					const AllreduceBytes b = a.round == handoff_round ? of.handoff : a.round == head_round ? AllreduceBytes{} : of.allreduces[a.round];
					const size_t T = (size_t)steps.T(i);
					CHECK(!a.sliced || a.round != head_round);
					CHECK(!as_the_rule || a.sliced == g.in_slices(terms.link, a.round, (b.own + b.added) * T, b.own * T));
					sliced += a.sliced;
					whole += !a.sliced && a.round != head_round;
				}
		return sliced;
	};
	CHECK(count(t, true) > 0 && whole > 0);
	t.allreduce_slices = false;
	CHECK(count(t, false) == 0);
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
	CHECK(g.made_when_asked(rows_name(r1, 0, 1)) && !g.made_when_asked(weights_name(1, 0)) && g.made_when_asked(part_name(r1, 3, head_round, 2)));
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

// What a node holds by its record besides its log (graph_holds_by_its_log): the tokens it says it has. Of the step it
// computes, however far it says it is, and of the steps before by its KV cache: nothing
TEST(graph_holds)
{
	const Graph g(layout, terms_on(layout));
	const Says r = on(1, 4, 5);	// shard 1, at step 5
	CHECK(!g.holds(0, r.self, r.lane, part_name(r1, 1, 3, 5)) && !g.holds(0, r.self, r.lane, sum_name(r1, 0, 2, 5)) && !g.holds(0, r.self, r.lane, handed_name(r1, 0, 5)));
	CHECK(!g.holds(0, r.self, r.lane, handed_name(r1, 0, 4)) && !g.holds(0, r.self, r.lane, sum_name(r1, 0, 9, 4)) && !g.holds(0, r.self, r.lane, part_name(r1, 1, handoff_round, 4)));
	// tokens: those it has
	Says tok = on(2, 4);
	tok.lane.tokens = 2;
	CHECK(g.holds(0, tok.self, tok.lane, token_name(r1, 1)) && !g.holds(0, tok.self, tok.lane, token_name(r1, 2)) && !g.holds(0, tok.self, tok.lane, token_name(r1, 4)));
	// weights: those of the shard its storage holds, by what it says of it (holds_what_its_storage_has)
	const Says st = on(0, 4);
	CHECK(g.holds(0, st.self, st.lane, weights_name(0, 7)) && !g.holds(0, st.self, st.lane, weights_name(1, 7)));
	// on no shard: nothing of it
	Says none = on(-1, NONE);
	CHECK(!g.holds(0, none.self, none.lane, handed_name(r1, 1, 4)) && !g.holds(0, none.self, none.lane, part_name(r1, 3, 0, 5)));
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
	// (held, a fact of its storage; no node makes them)
	const auto stores = [&](int32_t x, const Says &of, const Name &n) { return g.holds(x, of.self, of.lane, n) && !makes(x, of, n); };
	CHECK(stores(5, on(2, 4), weights_name(1, 0)) && stores(6, on(2, 4), weights_name(2, 0)) && !stores(6, on(1, 4), weights_name(3, 0)));
	CHECK(!stores(5, on(2, 4), weights_name(2, 0)) && stores(5, moved, weights_name(2, 0)) && stores(5, moved, weights_name(1, 0)) &&
	      !stores(6, emptied, weights_name(2, 0)) && !makes(6, emptied, weights_name(2, 0)));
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

// What a node holds by its log, as its record says how far the log is put: each value the log of its stage holds of a
// step through there, whatever its KV cache, its shard's part of the handoff through the step it says of
// those (a log filled of its stage's has none yet), and each slice of one (cut of the whole when asked for);
// none of a later step, of another shard's part, of a part of another all-reduce, nor the tables' rows
TEST(graph_holds_by_its_log)
{
	const Graph g(layout, terms_on(layout, { 1, 1 }));
	Says r = on(1, NONE);
	r.lane.log_to = LogTo{ 3, 3 };
	const auto holds = [&](const Name &n) { return g.holds(0, r.self, r.lane, n); };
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

// Where a value is, by its name: the request and its tokens in the header, weights and tables in the storages, the rest
// a step's; which are cut in slices; which is the head's input; and which every node of a stage logs alike, with the
// stage that makes it and the one that takes it. On three stages of two shards, every name of a step and every stored one
TEST(graph_says_where_a_value_is)
{
	const Layout l = block_layout(3, 2, 12, 1);
	const Graph g(l, terms_on(l, { 2, 1, 1 }));
	std::vector<Name> all{ request_name(r1), token_name(r1, 4), weights_name(3, 0), tables_name(0, 0) };
	for (int s = 0; s < l.G; s++) {
		all.push_back(handed_name(r1, s, 4));
		all.push_back(rows_name(r1, s, 4));
		for (uint8_t j : { (uint8_t)0, (uint8_t)1, handoff_round, head_round })
			for (int slice : { -1, 0, 1 }) {
				all.push_back(slice_name(sum_name(r1, s, j, 4), slice));
				for (int32_t q : g.shards_of(s))
					all.push_back(slice_name(part_name(r1, q, j, 4), slice));
			}
	}
	for (const Name &n : all) {
		const bool step = n.kind == Kind::handed || n.kind == Kind::rows || n.kind == Kind::sum || n.kind == Kind::part;
		CHECK(in_header(n) + in_storage(n) + step == 1 && in_header(n) == (n.kind == Kind::request || n.kind == Kind::token));
		CHECK(has_slices(n) == ((n.kind == Kind::sum || n.kind == Kind::part) && n.slice == -1));
		CHECK(g.head_input(n) == (n == handed_name(r1, 2, 4)));
		const std::optional<Graph::Alike> alike = g.logged_alike(n);
		CHECK(alike.has_value() == (n.kind == Kind::handed || n.kind == Kind::sum));
		if (n.kind == Kind::handed)
			CHECK(alike->made == n.at && alike->taken == (n.at < 2 ? n.at + 1 : -1));
		if (n.kind == Kind::sum)	// the handoff's is added by the next stage
			CHECK(alike->made == (n.round == handoff_round ? n.at + 1 : n.at) && alike->taken == -1);
		// a node that says its log is whole through the step holds what its stage logs alike, and no other stage's node does
		if (alike && g.of_layout(n))
			for (int32_t q = 0; q < l.S; q++) {
				Says x = on(q, 4);
				x.lane.log_to = { 4, EMPTY };
				CHECK(g.holds(q, x.self, x.lane, n) == (l.stage(q) == alike->made || l.stage(q) == alike->taken));
			}
		for (int s = 0; s < l.G; s++)
			CHECK(Graph::taken_alike(n, s) == (n.kind == Kind::sum || n == handed_name(r1, s - 1, 4)));
	}
}
