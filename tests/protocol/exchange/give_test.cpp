// Tests of the asks kept for others (protocol/exchange/give.h): so many at most; an ask said again; which end as they are
// looked at, and how; those of an asker that computes the request no more.
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/exchange/give.h"
#include "tests/check.h"
#include "tests/protocol/exchange/giver_fixture.h"

using namespace protocol;
using namespace giver_fixture;

namespace {

// how each ask that is looked at ends, one after another
using Ends = std::vector<std::tuple<Name, int32_t, Give::Fate>>;
Ends ends(const std::vector<Give::Gone> &gone)
{
	Ends out;
	for (const Give::Gone &g : gone)
		out.emplace_back(g.name, g.from, g.fate);
	return out;
}

}	// namespace

// Of five asks it keeps three, and one of those said again is kept as it was. One goes: there is room for one more
TEST(give_keeps_so_many)
{
	OneGiver a;
	a.runs();
	Give g(a.env, a.verify, a.holdings, Holding::run, 3);
	const Name n = handed_name(a.r, 0, 3);
	const auto keeps = [&](int32_t x) { return g.keep(Ask{ n }, x, 100); };
	CHECK(keeps(1) && keeps(2) && keeps(3) && !keeps(4) && !keeps(5) && g.most() == 3);
	CHECK(keeps(2) && g.kept() == 3);
	g.forget(n, 1);
	g.forget(n, 5);	// (it was not kept)
	CHECK(g.kept() == 2 && !g.find(n, 1) && keeps(4) && !keeps(5) && g.kept() == 3);
}

// The runs of pieces an asker asks for in one datagram stand beside each other; said again later, they take the place
// of those before, and the ask is of the class said last
TEST(give_keeps_what_was_said_last)
{
	OneGiver a;
	Give g(a.env, a.verify, a.holdings, Holding::run, 1);
	const Name n = handed_name(r1, 0, 1);
	CHECK(g.keep(Ask{ n, 0, 10, false, Class::step }, 1, 300) && g.keep(Ask{ n, 20, 5, false, Class::step }, 1, 300));
	const Awaited *w = g.find(n, 1);
	CHECK(w && w->runs.size() == 2 && w->runs[1].off == 20 && w->at == 300 && w->of == Class::step);
	CHECK(g.keep(Ask{ n, 0, 4, false, Class::bulk }, 1, 400) && g.find(n, 1) == w && g.kept() == 1);
	CHECK(w->runs.size() == 1 && w->runs[0].len == 4 && w->at == 400 && w->of == Class::bulk);
}

// The asks kept end name by name, asker by asker: those whose value is here are given; those last said longer ago than an ask
// is kept are dropped; and once the value is to be had no more, so said. An ask that ended is kept no more, and as long as
// nothing it goes by changes the others wait
TEST(give_looks_at_the_asks_it_keeps)
{
	OneGiver a;
	a.runs();
	Give g(a.env, a.verify, a.holdings, Holding::run, 10);
	const Name one = handed_name(a.r, 0, 3), two = handed_name(a.r, 0, 4), three = handed_name(a.r, 0, 5);
	const uint64_t t = a.now, kept_for = a.times.asks_kept_for();
	for (const auto &[n, x, at] : { std::tuple(three, 3, t + 2), std::tuple(one, 2, t), std::tuple(two, 1, t + 1), std::tuple(one, 1, t), std::tuple(two, 4, t) })
		g.keep(Ask{ n, 0, 8 }, x, at);
	CHECK(g.look(a.held_changed(), a.self, t + kept_for).empty() && g.kept() == 5);
	a.lane.put(two, encode_handed({ 7 }, std::vector<char>(P, 'p')));
	const std::vector<Give::Gone> given = g.look(a.held_changed(), a.self, t + kept_for);
	CHECK(ends(given) == (Ends{ { two, 1, Give::Fate::given }, { two, 4, Give::Fate::given } }) && given[0].ask.at == t + 1 && given[0].ask.runs.size() == 1);
	CHECK(g.kept() == 3 && !g.find(two, 1) && !g.find(two, 4));
	CHECK(ends(g.look({}, a.self, t + kept_for + 1)) == (Ends{ { one, 1, Give::Fate::dropped }, { one, 2, Give::Fate::dropped } }));
	CHECK(g.look({}, a.self, t + kept_for + 2).empty() && g.kept() == 1);
	a.self.loaded = false;
	CHECK(ends(g.look({}, a.self, t + kept_for + 2)) == (Ends{ { three, 3, Give::Fate::no_more } }) && g.kept() == 0);
}

// What an asker that computes the request no more asked of its steps goes: not what it asked of its header, of another
// request, or what another asks. All of it goes at once when what the asks were for is over
TEST(give_lets_go_of_an_asker)
{
	OneGiver a;
	Give g(a.env, a.verify, a.holdings, Holding::logs, 10);
	const Name step = handed_name(a.r, 0, 3), token = token_name(a.r, 2), other = handed_name(r1, 0, 3);
	for (const auto &[n, x] : { std::pair(step, 1), std::pair(token, 1), std::pair(other, 1), std::pair(step, 2) })
		g.keep(Ask{ n }, x, 100);
	CHECK(g.let_go(1, a.r) == std::vector<Name>{ step } && g.let_go(1, a.r).empty() && g.kept() == 3 && g.find(step, 2) && g.find(token, 1));
	CHECK(g.clear().size() == 3 && g.kept() == 0 && !g.find(step, 2));
}
