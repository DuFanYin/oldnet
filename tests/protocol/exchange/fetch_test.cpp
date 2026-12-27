// Tests of how a node's asks go on (protocol/exchange/fetch.h): a node that does not give is passed; what a value is
// wanted for; an ask that stands; wants by place; asked again whatever it is wanted for; the copies going from a node cost.
#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/exchange/fetch.h"
#include "tests/check.h"

using namespace protocol;

// What a node asked for a value answers decides whether it is asked on (Fetch::answered), whatever the class of the value:
// a step's, one a log is filled with, a shard's weights. One that holds it not is passed, the value to be asked for now; an answer of
// another node, or of one the ask is left with, which is to make the value, passes none (but of what is in a storage,
// which no node is to make). One that holds it is stayed with while, from one word to the next, fewer bytes are to leave
// before the value or a piece of it came, be it one that came before of another; else it is passed when the value is next
// asked for, unless a piece of it came by then. Two words too close to each other are not compared, nor two of different
// lines, nor of different lives; nor one that it reads, and the word after that is the first again
TEST(fetch_passes_a_node_that_does_not_give)
{
	const RequestId r{ 9, 1 };
	const uint64_t apart = 50;
	for (const auto &[n, in] : std::vector<std::pair<Name, Class>>{ { handed_name(r, 0, 3), Class::step }, { sum_name(r, 1, 0, 3), Class::bulk }, { weights_name(1, 0), Class::spare } }) {
		Fetch f;
		f.say({ Want{ n } });
		Asked &a = f.asked.at(n);
		const auto asks = [&](int32_t x, uint64_t at, bool taken = true) {
			f.asks(a, x, in);
			a.taken = taken;
			a.left = !taken;
			f.asked_at(a, at);
		};
		a.of = in;
		const std::array<uint64_t, classes> apart_by{ in == Class::step ? apart : 1, in == Class::bulk ? apart : 1, in == Class::spare ? apart : 1 };
		const auto says = [&](int32_t x, uint64_t t, bool held, uint32_t ahead = 0, uint32_t life = 1, std::optional<Class> of = std::nullopt) {
			a.of = of.value_or(in);
			f.answered(Answer{ n, held, ahead }, x, Stamp{ Life{ life, (uint32_t)x }, t }, t, apart_by);
			a.of = in;
		};
		// not held
		asks(4, 100);
		says(5, 10, false);
		CHECK(a.passed.empty() && a.at() == 100);
		says(4, 10, false);
		CHECK(a.passed == (std::vector<int32_t>{ 4 }) && a.at() == 0, n.str());
		asks(3, 150, false);	// (left with it, to be made)
		says(3, 10, false);
		CHECK(a.is_passed(3) == in_storage(n) && (a.at() == 0) == in_storage(n), n.str());
		a.passed = { 4 };
		// held: fewer bytes before it, then no fewer
		asks(6, 200);
		says(6, 1000, true, 3000);
		says(6, 1000 + apart, true, 2000);
		CHECK(!a.still && a.from == 6);
		says(6, 1000 + 2 * apart - 1, true, 2000);
		CHECK(!a.still);
		says(6, 1000 + 2 * apart, true, 2000);
		CHECK(a.still && a.at() == 200 && !a.is_passed(6), n.str());
		// a piece of it, come behind that word
		std::optional<std::vector<char>> whole;
		bool began = false;
		CHECK(f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), 0), 6, Life{ 1, 6 }, 550, whole, ms_ns(4), began) && !whole && !a.still);
		says(6, 1000 + 3 * apart, true, 2000);
		CHECK(!a.still);
		says(6, 1000 + 4 * apart, true, 2000, 1, in == Class::step ? Class::bulk : Class::step);
		CHECK(!a.still);
		says(6, 1000 + 5 * apart, true, 2000);
		CHECK(!a.still);
		says(6, 10, true, 2000, 2);
		CHECK(!a.still);
		says(6, 10 + apart, true, 2000, 2);
		CHECK(a.still);
		// it reads: it is stayed with, and the word after is compared with none before
		f.answered(Answer{ n, true, 0, true }, 6, Stamp{ Life{ 2, 6 }, 10 + 2 * apart }, 1, apart_by);
		CHECK(!a.still && a.from == 6);
		says(6, 10 + 3 * apart, true, 2000, 2);
		CHECK(!a.still);
		// next to leave, and nothing came: no reason to stay
		says(6, 10 + 4 * apart, true, 0, 2);
		CHECK(!a.still);
		says(6, 10 + 5 * apart, true, 0, 2);
		CHECK(a.still);
		// a piece that another brought first: it gives all the same
		CHECK(!f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), 0), 6, Life{ 2, 6 }, 555, whole, ms_ns(4), began) && !a.still);
		says(6, 10 + 6 * apart, true, 0, 2);
		CHECK(!a.still);
		says(6, 10 + 7 * apart, true, 0, 2);
		CHECK(a.still);
		// one passed that gives again is in the turn again; another node's piece does not take the ask from the one asked
		a.still = false;
		a.passed = { 4 };
		CHECK(f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), piece_bytes), 4, Life{ 1, 4 }, 560, whole, ms_ns(4), began) && a.passed.empty() && a.from == 6);
	}
}

// What a value is wanted for is by where it is wanted: one a log is filled with, asked for so, that a step waits for since
// is to be asked for now, as that; and one a step waits for no more, wanted for the log still, stays as it was asked
TEST(fetch_asks_at_once_as_of_a_class_before)
{
	const RequestId r{ 9, 1 };
	const Name n = sum_name(r, 1, 0, 3), m = sum_name(r, 1, 1, 3);
	const auto log = [](const Name &x) {
		Want w{ x };
		w.peer = true;
		w.of = Class::bulk;
		return w;
	};
	Fetch f;
	f.groups_are(2);
	f.places_are(0, 1);
	f.want(1, { log(n), log(m) });
	f.said();
	for (const Name &x : { n, m }) {
		f.asks(f.asked.at(x), 3, Class::bulk);
		f.asked_at(f.asked.at(x), 100);
	}
	CHECK(f.due(110, 50).empty() && f.asks_as(Class::bulk) && !f.asks_as(Class::spare));
	f.want(0, 0, Want{ n });
	f.said();
	const std::vector<Asked *> due = f.due(110, 50);
	CHECK(due.size() == 1 && due[0] == &f.asked.at(n) && f.want(*due[0]).of == Class::step && !f.want(*due[0]).peer);
	f.asks(*due[0], 3, Class::step);
	f.asked_at(*due[0], 110);
	f.want(0, 0, std::nullopt);
	f.said();
	CHECK(f.want(f.asked.at(n)).of == Class::bulk && f.due(120, 50).empty() && f.due(150, 50) == (std::vector<Asked *>{ &f.asked.at(m) }) &&
	      f.due(160, 50).size() == 2);
}

// An ask that stands (Fetch::stands) is not among those to ask, however long ago it was asked, until the time it stands
// to, the earliest it was given. Sooner only as something of it is other: what is heard of the node it stands at, what
// it is wanted as, or that it is asked or a piece of it came. One asked for no more stands nowhere
TEST(fetch_looks_at_an_ask_that_stands_when_it_is_to_be_said_again)
{
	const RequestId r{ 9, 1 };
	const Name n = sum_name(r, 1, 0, 3), m = sum_name(r, 1, 1, 3), k = sum_name(r, 1, 2, 3);
	Fetch f;
	f.groups_are(1);
	f.want(0, { Want{ n }, Want{ m }, Want{ k } });
	f.said();
	Asked &an = f.asked.at(n), &am = f.asked.at(m), &ak = f.asked.at(k);
	f.asks(an, 3, Class::step);
	f.asks(am, 4, Class::step);
	f.asks(ak, 3, Class::step);
	for (Asked *a : { &an, &am, &ak })
		f.asked_at(*a, 100);
	f.stands(an, 1000);
	f.stands(am, 1000);
	CHECK(f.due(150, 50) == std::vector<Asked *>{ &ak } && an.until() == 1000);
	// what is heard of node 3 is other: of those that stand, the one at it
	f.heard(3);
	CHECK(f.due(151, 50) == (std::vector<Asked *>{ &an, &ak }) && an.until() == 0 && am.until() == 1000);
	f.asked_at(an, 151);
	f.asked_at(ak, 151);
	// the earliest time stands
	f.stands(an, 900);
	f.stands(an, 950);
	f.looked_by(an, 500);
	f.looked_by(am, 2000);
	f.looked_by(ak, 300);
	CHECK(an.until() == 500 && am.until() == 1000 && ak.until() == 0);
	CHECK(f.due(499, 1000).empty() && f.due(500, 1000) == std::vector<Asked *>{ &an });
	f.asked_at(an, 500);
	// wanted as it was: it stands; wanted otherwise (a step waits for it now): looked at now
	f.want(0, { Want{ n }, Want{ m }, Want{ k } });
	f.said();
	CHECK(f.due(501, 1000).empty() && f.stand_now() == 1);
	Want now{ m };
	now.holds_up = HoldsUp::stopped;
	f.want(0, 1, now);
	f.said();
	CHECK(f.due(501, 1000) == std::vector<Asked *>{ &am } && f.stand_now() == 0);
	// asked for no more
	f.asked_at(am, 501);
	f.stands(am, 3000);
	f.want(0, 1, std::nullopt);
	f.said();
	CHECK(!f.asked.count(m) && f.stand_now() == 0 && f.due(3000, 5000).empty());
}

// What is wanted, a place at a time: a name wanted at two places is asked for once, as the first has it, and keeps its ask
// as it goes from one place to another; wanted at none, it and what came of it go; its value come whole, it is asked anew
// where it is wanted still
TEST(fetch_wants_by_place)
{
	const RequestId r{ 9, 1 };
	const Name a = token_name(r, 1), b = token_name(r, 2), c = token_name(r, 3);
	std::vector<Name> noted;
	Fetch f(&noted);
	f.groups_are(2);
	f.want(0, { Want{ a }, Want{ b } });
	f.want(1, { Want{ b, 7 }, Want{ c } });
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ a }, Want{ b }, Want{ c } }) && f.asked.size() == 3 && f.want(f.asked.at(b)).hint == -1);
	f.asked.at(b).to = 5;
	f.want(0, 1, std::nullopt);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ a }, Want{ b, 7 }, Want{ c } }) && f.asked.at(b).to == 5);	// (as the second place has it)
	f.want(0, 0, Want{ c });
	f.want(1, 1, Want{ a });
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ b, 7 }, Want{ a } }) && f.asked.at(b).to == 5);
	std::optional<std::vector<char>> whole;
	bool began = false;
	f.take(piece_at(b, std::vector<char>(2 * piece_bytes, 'x'), 0), 5, Life{ 1, 5 }, 10, whole, ms_ns(4), began);
	CHECK(!whole && f.coming.count(b) == 1);
	f.want(1, 0, std::nullopt);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }) && f.coming.empty() && !f.asked.count(b) &&
	      noted == (std::vector<Name>{ b, b }));
	f.take(piece_at(a, std::vector<char>(4, 'y'), 0), 5, Life{ 1, 5 }, 20, whole, ms_ns(4), began);
	CHECK(whole && !f.asked.count(a));
	f.said();
	CHECK(f.asked.count(a) == 1 && f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }));
	f.groups_are(1);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c } }) && f.asked.size() == 1);
}

// A value is asked for again an answer's time after, whatever it is wanted for: it is asked again for a piece lost. In the
// order they are wanted, whichever came to be due first
TEST(fetch_asks_again_whatever_it_is_wanted_for)
{
	const RequestId r{ 9, 1 };
	Want log{ sum_name(r, 1, 0, 3) }, copy{ weights_name(1, 0) };
	log.of = Class::bulk;
	copy.of = Class::spare;
	const Name a = handed_name(r, 0, 3);
	Fetch f;
	f.say({ log, Want{ a }, copy });
	const auto due = [&](uint64_t now) {
		std::vector<Name> out;
		for (const Asked *x : f.due(now, 70))
			out.push_back(f.want(*x).name);
		return out;
	};
	CHECK(due(100) == (std::vector<Name>{ log.name, a, copy.name }));
	f.asked_at(f.asked.at(copy.name), 100);
	f.asked_at(f.asked.at(a), 110);
	f.asked_at(f.asked.at(log.name), 110);
	CHECK(due(169).empty() && due(170) == (std::vector<Name>{ copy.name }) && due(180) == (std::vector<Name>{ log.name, a, copy.name }));
}

// A value lacked is asked for as long after its last ask whether pieces of it arrive meanwhile or not: its giver gives
// while it is asked, and takes an asker that says nothing for one that has it. Half of the window there, it is due at once
TEST(fetch_asks_again_while_pieces_arrive)
{
	const Name n = weights_name(1, 0);
	const uint32_t P = piece_bytes;
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = f.asked.at(n);
	f.asks(a, 7, Class::bulk);
	Fetch::window_is(a, 0, 8 * P);
	f.asked_at(a, 100);
	std::optional<std::vector<char>> whole;
	bool began = false;
	const auto comes = [&](uint32_t at, uint64_t now) { return f.take(Piece{ n, at * P, 16 * P, std::vector<char>(P, 'x') }, 7, Life{ 1, 7 }, now, whole, 0, began); };
	CHECK(comes(0, 140) && began && !whole && a.at() == 100);
	CHECK(f.due(149, 50).empty() && f.due(150, 50) == std::vector<Asked *>{ &a });
	f.asked_at(a, 150);
	CHECK(comes(1, 160) && comes(2, 170) && a.at() == 150 && f.due(199, 50).empty());
	CHECK(comes(3, 180) && a.at() == 0 && f.due(181, 50) == std::vector<Asked *>{ &a });
}

// An ask that stands where it is kept, said up to a poll period ago, stands no more once a piece of its value comes:
// the value is there, and what is missing of it is asked for an ask's time after that piece
TEST(fetch_a_piece_ends_its_asks_standing)
{
	const Name n = sum_name(RequestId{ 9, 1 }, 1, 0, 3);
	const uint32_t P = piece_bytes;
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = f.asked.at(n);
	f.asks(a, 3, Class::step);
	Fetch::window_is(a, 0, 64 * 1024);
	f.asked_at(a, 100);
	f.stands(a, 1100);
	CHECK(f.due(139, 50).empty() && a.until() == 1100);
	std::optional<std::vector<char>> whole;
	bool began = false;
	CHECK(f.take(Piece{ n, 0, 4 * P, std::vector<char>(P, 'x') }, 3, Life{ 1, 7 }, 140, whole, 0, began));
	CHECK(a.until() == 0 && a.at() == 140 && f.due(189, 50).empty() && f.due(190, 50) == std::vector<Asked *>{ &a });
}

// What is asked of no one only for want of a slot presses as what is asked does, as the class it is wanted as
TEST(fetch_what_waits_for_a_slot_presses)
{
	Want w{ weights_name(1, 0) };
	w.of = Class::bulk;
	Fetch f;
	f.say({ w });
	Asked &a = f.asked.at(w.name);
	CHECK(!f.asks_as(Class::bulk));
	Fetch::waits_for_slot(a, true);
	CHECK(f.asks_as(Class::bulk) && !f.asks_as(Class::spare) && !f.asks_as(Class::step));
	Fetch::waits_for_slot(a, false);
	CHECK(!f.asks_as(Class::bulk));
	f.asks(a, 7, Class::bulk);
	CHECK(f.asks_as(Class::bulk));
}

// What becomes of an ask as it is gone about, each a step the fetch takes of it: looked at, it lacks the value from
// then, the node that stood still is passed and a counterpart that did not answer is silent; the turn's end; late once;
// asked of another node it waits no more where its ask was kept, and what the other said says nothing; the asks kept at
// a node said again with one; and what a node made before a value that came was lost
TEST(fetch_an_ask_as_it_is_gone_about)
{
	const RequestId r{ 9, 1 };
	const Name n = handed_name(r, 0, 3), m = handed_name(r, 0, 4);
	Fetch f;
	f.say({ Want{ n }, Want{ m } });
	Asked &a = f.asked.at(n), &b = f.asked.at(m);
	a.word.of = 3;
	a.still = true;
	Fetch::looked_at(a, 100, true);
	CHECK(a.lacked_since == 100 && a.is_passed(3) && a.own_silent && !a.still);
	Fetch::looked_at(a, 200, false);
	CHECK(a.lacked_since == 100 && a.own_silent);
	Fetch::turn_came(a, Placement::Turn{ true, false, 2, 4 });
	CHECK(a.named.begun);
	Fetch::turn_over(a);
	CHECK(a.passed.empty() && !a.named.begun && !a.own_silent);
	// left with node 3, which is to make it and keeps the ask
	f.asks(a, 3, Class::step);
	Fetch::asked_as(a, false, Maker::soon, 600);
	CHECK(!a.taken && a.left && a.maker == Maker::soon && a.last == 600 && a.on_its_way());
	a.kept = Asked::Kept{ Life{ 1, 3 }, 550 };
	Fetch::goes_to(a, 3, true);
	CHECK(a.kept.at == 550 && a.word.of == 3);
	Fetch::goes_to(a, 3, false);	// (asked of it as one that holds it: it waits there no more)
	CHECK(a.kept.at == 0 && a.word.of == 3);
	a.kept = Asked::Kept{ Life{ 1, 3 }, 550 };
	Fetch::goes_to(a, 4, true);
	CHECK(a.kept.at == 0 && a.word.of == -1);
	Fetch::asked_as(a, true, Maker::no, 650);
	Fetch::window_is(a, 16, 8);
	CHECK(a.taken && !a.left && a.off == 16 && a.len == 8);
	// said again at node 3: the other kept there with it, unless pieces of it come
	f.asks(a, 3, Class::step);
	f.asks(b, 3, Class::step);
	a.kept = Asked::Kept{ Life{ 1, 3 }, 550 };
	b.kept = Asked::Kept{ Life{ 1, 3 }, 560 };
	std::vector<Name> said;
	const auto say = [&](const Name &other, const Asked &) { said.push_back(other); };
	f.said_again_at(a, 3, 700, say);
	CHECK(said == std::vector<Name>{ m } && b.kept.at == 700 && a.kept.at == 550);
	f.said_again_at(a, 4, 800, say);
	CHECK(said.size() == 1 && b.kept.at == 700);
	// the first piece of a value node 3 made after m came: m, kept there, was lost on its way if missing still by then
	bool all = false;
	int32_t of = -1;
	f.lost_behind(3, Class::step, 900, [&](const Name &x) { return x == m; });
	CHECK(!f.lost_due(899) && f.lost_due(900) && !f.lost_now(a, 900, all, of) && f.lost_now(b, 900, all, of) && all && of == 3);
	f.comes(m);
	f.said_again_at(a, 3, 950, say);	// (pieces of it come: it is asked by them)
	CHECK(said.size() == 1);
}

// What going from one node to another cost is counted (Fetch::Copies): each time the ask goes from a node that may still
// give of the window asked of it, with that window's pieces; and each piece that had come and comes once more, from such
// a node or from another, never from the one asked now. A window counts for no more pieces than the value has from its
// start on; gone from before any piece came, for what the value turns out to have. A node that said it neither holds
// the value nor keeps the ask gives nothing: going from it counts for nothing. Nor does a parity count, nor a piece of
// a value asked no more
TEST(fetch_counts_the_copies_going_from_a_node_cost)
{
	const Name n = weights_name(1, 0), m = weights_name(1, 1);
	const uint32_t total = 4 * piece_bytes;
	const std::array<uint64_t, classes> apart{ 1, 1, 1 };
	Fetch f;
	f.say({ Want{ n }, Want{ m } });
	Asked &a = f.asked.at(n);
	const auto piece = [&](uint32_t k, uint8_t parity = 0, const Name &of = weights_name(1, 0)) {
		Piece p;
		p.name = of;
		p.off = k * piece_bytes;
		p.total = total;
		p.parity = parity;
		p.bytes.assign(piece_bytes, (char)k);
		return p;
	};
	const auto comes = [&](int32_t of, uint32_t k, uint8_t parity = 0, const Name &name = weights_name(1, 0)) {
		std::optional<std::vector<char>> whole;
		bool began = false;
		return f.take(piece(k, parity, name), of, Life{ 1, (uint32_t)of }, 100, whole, 0, began);
	};
	const auto counted = [&](uint64_t moved, uint64_t owed, uint64_t again, uint64_t other) {
		return f.copies.moved == moved && f.copies.owed == owed && f.copies.again == again && f.copies.again_other == other;
	};
	// asked of node 3 for a window of three pieces: it may give
	f.asks(a, 3, Class::bulk);
	CHECK(!a.may_give && counted(0, 0, 0, 0));
	Fetch::window_is(a, 0, 3 * piece_bytes);
	CHECK(a.may_give && comes(3, 0) && !comes(3, 0) && counted(0, 0, 0, 0));	// (twice from the one asked: no copy of another's)
	// asked of it again: nothing is gone from
	f.asks(a, 3, Class::bulk);
	CHECK(a.may_give && a.gone_from.empty() && counted(0, 0, 0, 0));
	// it goes to node 4: node 3 may still give its window
	f.asks(a, 4, Class::bulk);
	Fetch::window_is(a, piece_bytes, 2 * piece_bytes);
	CHECK(a.gone_from == std::vector<int32_t>{ 3 } && counted(1, 3, 0, 0));
	CHECK(comes(4, 1) && !comes(3, 1) && counted(1, 3, 1, 0));	// node 3 brings again what node 4 brought
	CHECK(!comes(5, 1) && counted(1, 3, 1, 1));	// and so does a node it never went from
	CHECK(!comes(4, 1) && counted(1, 3, 1, 1));
	CHECK(!comes(3, 0, 2) && counted(1, 3, 1, 1));	// (a parity with nothing of its run missing)
	// node 4 says it has it not, and keeps no ask: going from it costs nothing; back at node 3, that one is gone from no more
	f.answered(Answer{ n }, 4, Stamp{ Life{ 1, 4 }, 150 }, 100, apart);
	CHECK(!a.may_give);
	f.asks(a, 3, Class::bulk);
	Fetch::window_is(a, 2 * piece_bytes, 2 * piece_bytes);
	CHECK(a.gone_from.empty() && counted(1, 3, 1, 1));
	// node 3 says it has it not but keeps the ask: it gives once it has it
	f.answered(Answer{ n, false, 0, false, true }, 3, Stamp{ Life{ 1, 3 }, 200 }, 150, apart);
	CHECK(a.may_give);
	f.asks(a, 6, Class::bulk);
	CHECK(a.gone_from == std::vector<int32_t>{ 3 } && counted(2, 5, 1, 1));
	// whole: what comes after counts no more
	CHECK(comes(6, 2) && comes(6, 3) && !f.asked.count(n) && !comes(3, 2) && counted(2, 5, 1, 1));
	// gone from before any piece came, twice: the windows asked then were of eight pieces, the value has four
	Asked &b = f.asked.at(m);
	for (int32_t x : { 3, 4, 5 }) {
		f.asks(b, x, Class::bulk);
		Fetch::window_is(b, 0, 8 * piece_bytes);
	}
	CHECK(b.gone_from == (std::vector<int32_t>{ 3, 4 }) && b.gone_unsized == 2 && counted(4, 5, 1, 1));
	CHECK(comes(5, 0, 0, m) && b.gone_unsized == 0 && counted(4, 13, 1, 1));
}
