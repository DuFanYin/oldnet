// Tests of the placement tables (protocol/evidence/placement.h): a shard's list as the nodes say where they are, a
// value's candidates in the order they are tried, and each asker's counterpart among the nodes present. Two stages of
// two shards, nine nodes (node n's home is n mod 4: shard 0 has three), as a local run has them.
#include <algorithm>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/evidence/placement.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = block_layout(2, 2, 9, 1);
const RequestId r1{ 9, 1 };

// the group's terms with a model's shape of layout l
Terms terms_on(const Layout &l)
{
	Terms t;
	t.model = ModelShape(l.G);
	for (int g = 0; g < l.G; g++) {
		t.model.stages[(size_t)g].shard_bytes = t.range_bytes;
		t.model.stages[(size_t)g].tables_bytes = l.reads_tables(g) ? t.range_bytes : 0;
	}
	return t;
}

}	// namespace

// Who is on which list, as each node said; and a value's candidates, listed: those on the lists the graph names, in order
TEST(placement_candidates)
{
	const Graph graph(layout, terms_on(layout));
	const Placement g(graph);
	CHECK(g.nodes_on(0) == (std::vector<int32_t>{ 0, 4, 8 }) && g.nodes_on(1) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.nodes_of_stage(0) == (std::vector<int32_t>{ 0, 4, 8, 1, 5 }));
	// a node off its home, as it said: on the shard's list after its own, and on its home's all the same; the tables
	// change when where it is does, and only then
	Placement moved(graph);
	CHECK(moved.said(6, 1, {}, {}) && !moved.said(6, 1, {}, {}) && moved.nodes_on(1) == (std::vector<int32_t>{ 1, 5, 6 }) && moved.nodes_on(2) == g.nodes_on(2));
	CHECK(moved.nodes_of_stage(0) == (std::vector<int32_t>{ 0, 4, 8, 1, 5, 6 }) && moved.list(graph.candidates(weights_name(1, 0))) == (std::vector<int32_t>{ 1, 5, 6 }));
	CHECK(moved.guest_on(6) == 1 && moved.listed_on(6, 1) && moved.listed_on(6, 2) && !moved.listed_on(6, 3));
	CHECK(moved.said(6, 3, {}, {}) && moved.nodes_on(1) == g.nodes_on(1) && moved.nodes_on(3).back() == 6 && moved.said(6, 2, {}, {}));
	// on no shard: it is on its home's list still, and not on it
	const uint64_t changes = moved.changes();
	CHECK(moved.said(6, -1, {}, {}) && !moved.said(6, -1, {}, {}) && moved.changes() == changes + 1 && !moved.on(6, 2) && moved.nodes_on(2) == g.nodes_on(2));
	CHECK(moved.said(6, 2, {}, {}));
	CHECK(moved.guest_on(6) == -1 && moved.nodes_on(3) == g.nodes_on(3) && moved.nodes_of_stage(1) == g.nodes_of_stage(1) && !moved.said(layout.N, 0, {}, {}));
	CHECK(g.list(graph.candidates(part_name(r1, 1, 3, 5))) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(g.list(graph.candidates(sum_name(r1, 0, 3, 5))) == g.nodes_of_stage(0));
	CHECK(g.list(graph.candidates(sum_name(r1, 0, handoff_round, 5))) == g.nodes_of_stage(1));	// added by the next stage
	// what a stage hands on: its nodes, which make it, then the next stage's, which take it
	std::vector<int32_t> handed = g.nodes_of_stage(0);
	for (int32_t x : g.nodes_of_stage(1))
		handed.push_back(x);
	CHECK(g.list(graph.candidates(handed_name(r1, 0, 5))) == handed && g.list(graph.candidates(handed_name(r1, 1, 5))) == g.nodes_of_stage(1));
	// a token: the nodes of the last stage, which make it; those of stage 0, which take it and hold it as long as the run;
	// its requester
	std::vector<int32_t> tokens = g.nodes_of_stage(1);
	for (int32_t x : g.nodes_of_stage(0))
		tokens.push_back(x);
	tokens.push_back(9);
	// the request itself: every node, stage by stage, then its requester
	std::vector<int32_t> every = handed;
	every.push_back(9);
	CHECK(g.list(graph.candidates(token_name(r1, 5))) == tokens && g.list(graph.candidates(request_name(r1))) == every);
	// a shard's weights: the nodes whose storage holds it, then those on it
	CHECK(g.list(graph.candidates(weights_name(1, 0))) == (std::vector<int32_t>{ 1, 5 }));
	// a stage's tables: the nodes whose storage holds them by the layout, as its rows'
	CHECK(g.list(graph.candidates(tables_name(0, 0))) == g.list(graph.candidates(rows_name(r1, 0, 3))) && !g.list(graph.candidates(tables_name(0, 0))).empty());
	// ... none of them any asker's own
	CHECK(g.counterpart(weights_name(1, 0), 1, 6) == -1 && g.counterpart(tables_name(0, 0), 1, 6) == -1);
	// a node that holds what it made on a shard it is on no more: asked for what is made there after the nodes on it,
	// and on no list of the shard's; as it says itself, these shards and no other
	Placement held(graph);
	CHECK(held.said(6, 2, { 1 }, {}) && !held.said(6, 2, { 1 }, {}) && held.nodes_on(1) == g.nodes_on(1) && held.nodes_of_stage(0) == g.nodes_of_stage(0));
	CHECK(held.list(graph.candidates(part_name(r1, 1, 3, 5))) == (std::vector<int32_t>{ 1, 5, 6 }));
	// (what stage 0 hands on: its nodes and that one, then stage 1's others, which take it)
	std::vector<int32_t> handed_held{ 0, 4, 8, 1, 5, 6 };
	for (int32_t x : g.nodes_of_stage(1))
		if (x != 6)
			handed_held.push_back(x);
	CHECK(held.list(graph.candidates(handed_name(r1, 0, 5))) == handed_held && held.list(graph.candidates(weights_name(1, 0))) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(held.said(6, 2, { 0 }, {}) && !held.said(6, 2, { 0, 0 }, {}) && held.list(graph.candidates(part_name(r1, 1, 3, 5))) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(held.list(graph.candidates(part_name(r1, 0, 3, 5))) == (std::vector<int32_t>{ 0, 4, 8, 6 }));
	CHECK(held.said(6, 2, {}, {}) && held.list(graph.candidates(handed_name(r1, 0, 5))) == handed && !held.said(layout.N, 0, { 1 }, {}));
	CHECK(held.said(5, 1, { 1 }, {}) && held.list(graph.candidates(part_name(r1, 1, 3, 5))) == (std::vector<int32_t>{ 1, 5 }));	// one on the shard: there already
	// the nodes whose storage holds a shard's weights besides the layout's, as each says itself, these shards' and no
	// other: asked for the weights after the layout's and those on the shard, and for nothing it made
	const auto weights = [&](int32_t q) { return held.list(graph.candidates(weights_name(q, 0))); };
	CHECK(held.said(6, 2, {}, { 1 }) && !held.said(6, 2, {}, { 1 }) && held.said(0, 0, {}, { 1 }) && weights(1) == (std::vector<int32_t>{ 1, 5, 0, 6 }));
	CHECK(held.list(graph.candidates(part_name(r1, 1, 3, 5))) == (std::vector<int32_t>{ 1, 5 }));
	CHECK(held.said(6, 2, {}, { 3, 0 }) && weights(1) == (std::vector<int32_t>{ 1, 5, 0 }) && weights(0) == (std::vector<int32_t>{ 0, 4, 8, 6 }) &&
	      weights(3) == (std::vector<int32_t>{ 3, 7, 6 }) && weights(2) == g.list(graph.candidates(weights_name(2, 0))));
	CHECK(!held.said(6, 2, {}, { 0, 3, 3 }) && held.said(6, 2, {}, {}) && weights(0) == g.list(graph.candidates(weights_name(0, 0))) && !held.said(layout.N, 0, {}, { 0 }));
	// every list a node's saying changes, and no other: the stage's of the shard, and what the stage before hands on
	const Layout three = block_layout(3, 3, 22, 3);
	const Graph graph3(three, terms_on(three));
	Placement far(graph3);
	const Placement plain(graph3);
	CHECK(far.said(20, 7, { 0 }, { 3 }) && far.said(20, three.home(20), {}, {}));
	for (int g2 = 0; g2 < three.G; g2++)
		CHECK(far.nodes_of_stage(g2) == plain.nodes_of_stage(g2) && far.list(graph3.candidates(handed_name(r1, g2, 5))) == plain.list(graph3.candidates(handed_name(r1, g2, 5))));
	CHECK(far.list(graph3.candidates(token_name(r1, 5))) == plain.list(graph3.candidates(token_name(r1, 5))));
}

// the node an asker takes a value of: the one at its own place on the shard that makes it for it, so that the askers
// of a value are one to a maker. Three stages of three shards, two nodes a shard and a third on shard 3 (node 21, as the
// scenarios' layout has)
TEST(placement_counterpart)
{
	const Layout three = block_layout(3, 3, 22, 3);
	const Graph graph(three, terms_on(three));
	const Placement g(graph);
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
	Placement with_guest(graph);
	with_guest.said(20, 7, {}, {});
	CHECK(with_guest.counterpart(handed_name(r1, 1, 5), 7, 20) == 4 && with_guest.counterpart(handed_name(r1, 1, 5), 7, 16) == 13);
	CHECK(g.counterpart(part_name(r1, 4, 0, 5), 4, 4) == -1 && g.counterpart(slice_name(sum_name(r1, 1, 0, 5), 1), 4, 13) == -1);
	CHECK(g.counterpart(sum_name(r1, 1, 0, 5), 3, 3) == -1 && g.counterpart(token_name(r1, 5), 7, 7) == -1);
}

// The pairing among the nodes that are there (Placement::counterpart, as its asker takes them to be): a maker gone, the
// askers are spread over the makers left, each maker one asker before any has two; an asker gone too, those left are one
// to one again. A node that says it is on another shard, or on none, has no place on its home's: the lists keep it,
// the pairing does not. Two guests of a shard come after those whose home it is, by their ids, and a guest's place is
// the same by its own tables, which do not list it where it is. A shard's weights: of the storages that are there
TEST(placement_counterpart_of_those_there)
{
	const Layout three = block_layout(3, 3, 22, 3);	// shard 3 (stage 1, rank 0): nodes 3, 12, 21; shard 0: 0, 9, 18
	const Graph graph(three, terms_on(three));
	Placement g(graph);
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
	Placement of_13(graph);	// node 13's own: it has node 4 a guest of shard 3, and itself on no list but its home's
	of_13.said(4, 3, {}, {});
	CHECK(of_13.counterpart(h, 3, 13) == 9);
}

// Whatever the nodes say of where they are and what they hold, and whichever are gone: the candidates of a name are those
// on the lists it is asked of, each once, where it first comes (put together here list by list), the place of each by
// itself in that order; the pairing is of those there, counted off here; and so many of a stage's list come before a shard
TEST(placement_places_as_the_lists_have_them)
{
	const Layout l = block_layout(3, 2, 32, 2);
	const Graph graph(l, terms_on(l));
	Placement g(graph);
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
			const std::vector<int32_t> got = g.list(graph.candidates(n));
			std::vector<uint64_t> places;
			for (int32_t y : got)
				places.push_back(*g.place(graph.candidates(n), y));
			bool others = true;
			for (int32_t y = 0; y < l.N; y++)
				others = others && (has(got, y) || !g.place(graph.candidates(n), y));
			CHECK(got == out && std::is_sorted(places.begin(), places.end()) && others, std::format("{} after {}", n.str(), k));
			// gone through a place at a time they are the same, with no list made; and a turn from any place on comes to
			// each once
			const Candidates c = graph.candidates(n);
			std::vector<uint64_t> one_by_one;
			for (std::optional<uint64_t> p = g.from(c, 0); p && one_by_one.size() <= got.size(); p = g.from(c, *p + 1))
				one_by_one.push_back(*p);
			const uint64_t begin = one_of(2) ? g.spread(c, (uint32_t)one_of(1000)) : places.empty() ? 0 : places[(size_t)one_of((int)places.size())] + (uint64_t)one_of(2);
			Placement::Turn turn;
			std::vector<int32_t> round;
			for (std::optional<int32_t> y = g.next(c, turn, begin); y && round.size() <= got.size(); y = g.next(c, turn, begin))
				round.push_back(*y);
			const auto at_begin = std::find_if(got.begin(), got.end(), [&](int32_t y) { return *g.place(c, y) >= begin; });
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
