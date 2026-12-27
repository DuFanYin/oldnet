// Tests of how a node's asks go on (protocol/exchange/fetch.h): a node that does not give is passed; what a value is
// wanted for; an ask that stands; wants by place; asked again whatever it is wanted for; what is asked for of what is
// missing; the copies going from a node cost.
#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/exchange/fetch.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetch_fixture.h"

using namespace protocol;
using namespace fetch_fixture;

// What a node asked for a value answers decides whether it is asked on (Fetch::answered), whatever the class of the value:
// a step's, one a log is filled with, a shard's weights. One that holds it not is passed, the value to be asked for now; an answer of
// another node, or of one the ask is left with, passes none. One that holds it is stayed with while, from one word to the next, fewer bytes are to leave
// before the value or a piece of it came, be it one that came before of another; else it is passed when the value is next
// asked for, unless a piece of it came by then. Two words too close to each other are not compared, nor two of different
// lines, nor of different lives; nor one that it reads, and the word after that is the first again
TEST(fetch_passes_a_node_that_does_not_give)
{
	const RequestId r{ 9, 1 };
	const uint64_t apart = 50;
	for (const auto &[n, in] : std::vector<std::pair<Name, Class>>{ { handed_name(r, 0, 3), Class::step }, { sum_name(r, 1, 0, 3), Class::bulk }, { weights_name(1, 0), Class::spare } }) {
		Fetch f;
		f.say({ as(in, n) });
		Asked &a = *f.find(n);
		const std::array<uint64_t, classes> apart_by{ in == Class::step ? apart : 1, in == Class::bulk ? apart : 1, in == Class::spare ? apart : 1 };
		const auto says = [&](int32_t x, uint64_t t, bool held, uint32_t ahead = 0, uint32_t life = 1) {
			f.answered(Answer{ n, held, ahead }, x, Stamp{ Life{ life, (uint32_t)x }, t }, apart_by);
		};
		const auto comes = [&](int32_t x, uint32_t k, uint32_t life, uint64_t now) {
			return f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), k * piece_bytes), x, Life{ life, (uint32_t)x }, now, ms_ns(4));
		};
		// not held
		ask(f, a, 4, 100);
		says(5, 10, false);
		CHECK(a.passed().empty() && a.at() == 100);
		says(4, 10, false);
		CHECK(a.passed() == (std::vector<int32_t>{ 4 }) && a.at() == 0, n.str());
		ask(f, a, 3, 150, As::left_soon);
		says(3, 10, false);
		CHECK(a.passed() == (std::vector<int32_t>{ 4 }) && a.at() == 150, n.str());
		// held: fewer bytes before it, then no fewer
		ask(f, a, 6, 200);
		says(6, 1000, true, 3000);
		says(6, 1000 + apart, true, 2000);
		CHECK(!a.still() && a.from() == 6);
		says(6, 1000 + 2 * apart - 1, true, 2000);
		CHECK(!a.still());
		says(6, 1000 + 2 * apart, true, 2000);
		CHECK(a.still() && a.at() == 200 && !a.is_passed(6), n.str());
		// a piece of it, come behind that word
		const Fetch::Took first = comes(6, 0, 1, 550);
		CHECK(first.taken && first.began && !first.whole && !a.still());
		says(6, 1000 + 3 * apart, true, 2000);
		CHECK(!a.still());
		// asked as another class, and as this one again
		const Class other = in == Class::step ? Class::bulk : Class::step;
		f.say({ as(other, n) });
		ask(f, a, 6, 551);
		says(6, 1000 + 4 * apart, true, 2000);
		CHECK(a.of() == other && !a.still());
		f.say({ as(in, n) });
		ask(f, a, 6, 552);
		says(6, 1000 + 5 * apart, true, 2000);
		CHECK(a.of() == in && !a.still());
		says(6, 10, true, 2000, 2);
		CHECK(!a.still());
		says(6, 10 + apart, true, 2000, 2);
		CHECK(a.still());
		// it reads: it is stayed with, and the word after is compared with none before
		f.answered(Answer{ n, true, 0, true }, 6, Stamp{ Life{ 2, 6 }, 10 + 2 * apart }, apart_by);
		CHECK(!a.still() && a.from() == 6);
		says(6, 10 + 3 * apart, true, 2000, 2);
		CHECK(!a.still());
		// next to leave, and nothing came: no reason to stay
		says(6, 10 + 4 * apart, true, 0, 2);
		CHECK(!a.still());
		says(6, 10 + 5 * apart, true, 0, 2);
		CHECK(a.still());
		// a piece that another brought first: it gives all the same
		CHECK(!comes(6, 0, 2, 555).taken && !a.still());
		says(6, 10 + 6 * apart, true, 0, 2);
		CHECK(!a.still());
		says(6, 10 + 7 * apart, true, 0, 2);
		CHECK(a.still());
		// one passed that gives again is in the turn again; another node's piece does not take the ask from the one asked
		CHECK(a.passed() == (std::vector<int32_t>{ 4 }));
		CHECK(comes(4, 1, 1, 560).taken && a.passed().empty() && a.from() == 6);
	}
}

// What a value is wanted for is by where it is wanted: one a log is filled with, asked for so, that a step waits for since
// is to be asked for now, as that; and one a step waits for no more, wanted for the log still, stays as it was asked
TEST(fetch_asks_at_once_as_of_a_class_before)
{
	const RequestId r{ 9, 1 };
	const Name n = sum_name(r, 1, 0, 3), m = sum_name(r, 1, 1, 3);
	const auto log = [](const Name &x) {
		Want w = as(Class::bulk, x);
		w.peer = true;
		return w;
	};
	Fetch f;
	f.groups_are(2);
	f.places_are(0, 1);
	f.want(1, { log(n), log(m) });
	f.said();
	for (const Name &x : { n, m })
		ask(f, *f.find(x), 3, 100);
	CHECK(f.due({}, 110, 50).empty() && f.asks_as(Class::bulk) && !f.asks_as(Class::spare));
	f.want(0, 0, Want{ n });
	f.said();
	const std::vector<Asked *> due = f.due({}, 110, 50);
	CHECK(due.size() == 1 && due[0] == f.find(n) && f.want(*due[0]).of == Class::step && !f.want(*due[0]).peer);
	ask(f, *due[0], 3, 110);
	f.want(0, 0, std::nullopt);
	f.said();
	CHECK(f.want(*f.find(n)).of == Class::bulk && f.due({}, 120, 50).empty() && f.due({}, 150, 50) == (std::vector<Asked *>{ f.find(m) }) &&
	      f.due({}, 160, 50).size() == 2);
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
	Asked &an = *f.find(n), &am = *f.find(m), &ak = *f.find(k);
	ask(f, an, 3, 100);
	ask(f, am, 4, 100);
	ask(f, ak, 3, 100);
	f.stands(an, 1000);
	f.stands(am, 1000);
	CHECK(f.due({}, 150, 50) == std::vector<Asked *>{ &ak } && an.until() == 1000);
	CHECK(f.is_due({ &ak }, 150, 50) && !f.is_due({ &an, &ak }, 150, 50) && !f.is_due({}, 150, 50) && !f.is_due({ &ak }, 1000, 50));
	// what is heard of node 3 is other: of those that stand, the one at it
	CHECK(f.due({ 3 }, 151, 50) == (std::vector<Asked *>{ &an, &ak }) && an.until() == 0 && am.until() == 1000);
	f.asked_at(an, 151);
	f.asked_at(ak, 151);
	// the earliest time stands
	f.stands(an, 900);
	f.stands(an, 950);
	f.looked_by(an, 500);
	f.looked_by(am, 2000);
	f.looked_by(ak, 300);
	CHECK(an.until() == 500 && am.until() == 1000 && ak.until() == 0);
	CHECK(f.due({}, 499, 1000).empty() && f.due({}, 500, 1000) == std::vector<Asked *>{ &an });
	f.asked_at(an, 500);
	// wanted as it was: it stands; wanted otherwise (a step waits for it now): looked at now
	f.want(0, { Want{ n }, Want{ m }, Want{ k } });
	f.said();
	CHECK(f.due({}, 501, 1000).empty() && f.stand_now() == 1);
	Want now{ m };
	now.holds_up = HoldsUp::stopped;
	f.want(0, 1, now);
	f.said();
	CHECK(f.due({}, 501, 1000) == std::vector<Asked *>{ &am } && f.stand_now() == 0);
	// asked for no more
	f.asked_at(am, 501);
	f.stands(am, 3000);
	f.want(0, 1, std::nullopt);
	f.said();
	CHECK(!f.find(m) && f.stand_now() == 0 && f.due({}, 3000, 5000).empty());
}

// What is wanted, a place at a time: a name wanted at two places is asked for once, as the first has it, and keeps its ask
// as it goes from one place to another; wanted at none, it and what came of it go; its value come whole, it is asked anew
// where it is wanted still
TEST(fetch_wants_by_place)
{
	const RequestId r{ 9, 1 };
	const Name a = token_name(r, 1), b = token_name(r, 2), c = token_name(r, 3);
	std::vector<Name> noted;
	Fetch f(nullptr, &noted);
	f.groups_are(2);
	f.want(0, { Want{ a }, Want{ b } });
	f.want(1, { Want{ b, 7 }, Want{ c } });
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ a }, Want{ b }, Want{ c } }) && f.size() == 3 && f.want(*f.find(b)).hint == -1);
	ask(f, *f.find(b), 5, 5);
	f.want(0, 1, std::nullopt);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ a }, Want{ b, 7 }, Want{ c } }) && f.find(b)->to() == 5);	// (as the second place has it)
	f.want(0, 0, Want{ c });
	f.want(1, 1, Want{ a });
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ b, 7 }, Want{ a } }) && f.find(b)->to() == 5);
	CHECK(!f.take(piece_at(b, std::vector<char>(2 * piece_bytes, 'x'), 0), 5, Life{ 1, 5 }, 10, ms_ns(4)).whole && f.coming(b));
	f.want(1, 0, std::nullopt);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }) && f.held_bytes() == 0 && !f.coming(b) && !f.find(b) &&
	      noted == (std::vector<Name>{ b, b }));
	CHECK(f.take(piece_at(a, std::vector<char>(4, 'y'), 0), 5, Life{ 1, 5 }, 20, ms_ns(4)).whole && !f.find(a));
	f.said();
	CHECK(f.find(a) && f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }));
	f.groups_are(1);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c } }) && f.size() == 1);
}

// A value is asked for again an answer's time after, whatever it is wanted for: it is asked again for a piece lost. In the
// order they are wanted, whichever came to be due first
TEST(fetch_asks_again_whatever_it_is_wanted_for)
{
	const RequestId r{ 9, 1 };
	const Want log = as(Class::bulk, sum_name(r, 1, 0, 3)), copy = as(Class::spare, weights_name(1, 0));
	const Name a = handed_name(r, 0, 3);
	Fetch f;
	f.say({ log, Want{ a }, copy });
	const auto due = [&](uint64_t now) {
		std::vector<Name> out;
		for (const Asked *x : f.due({}, now, 70))
			out.push_back(f.want(*x).name);
		return out;
	};
	CHECK(due(100) == (std::vector<Name>{ log.name, a, copy.name }));
	f.asked_at(*f.find(copy.name), 100);
	f.asked_at(*f.find(a), 110);
	f.asked_at(*f.find(log.name), 110);
	CHECK(due(169).empty() && due(170) == (std::vector<Name>{ copy.name }) && due(180) == (std::vector<Name>{ log.name, a, copy.name }));
}

// A value lacked is asked for as long after its last ask whether pieces of it arrive meanwhile or not: its giver gives
// while it is asked, and takes an asker that says nothing for one that has it. Half of the window there, it is due at once
TEST(fetch_asks_again_while_pieces_arrive)
{
	const Name n = weights_name(1, 0);
	const uint32_t P = piece_bytes;
	Fetch f;
	f.say({ as(Class::bulk, n) });
	Asked &a = *f.find(n);
	ask(f, a, 7, 100, As::holder, 8 * P);
	const auto comes = [&](uint32_t at, uint64_t now) { return f.take(Piece{ n, at * P, 16 * P, std::vector<char>(P, 'x') }, 7, Life{ 1, 7 }, now, 0); };
	const Fetch::Took first = comes(0, 140);
	CHECK(first.taken && first.began && first.placed && first.of == Class::bulk && !first.whole && a.at() == 100);
	CHECK(f.due({}, 149, 50).empty() && f.due({}, 150, 50) == std::vector<Asked *>{ &a });
	f.asked_at(a, 150);
	CHECK(comes(1, 160).taken && comes(2, 170).taken && a.at() == 150 && f.due({}, 199, 50).empty());
	CHECK(comes(3, 180).taken && a.at() == 0 && f.due({}, 181, 50) == std::vector<Asked *>{ &a });
}

// An ask that stands where it is kept, said up to a poll period ago, stands no more once a piece of its value comes:
// the value is there, and what is missing of it is asked for an ask's time after that piece
TEST(fetch_a_piece_ends_its_asks_standing)
{
	const Name n = sum_name(RequestId{ 9, 1 }, 1, 0, 3);
	const uint32_t P = piece_bytes;
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = *f.find(n);
	ask(f, a, 3, 100, As::left_soon);
	f.stands(a, 1100);
	CHECK(f.due({}, 139, 50).empty() && a.until() == 1100);
	CHECK(f.take(Piece{ n, 0, 4 * P, std::vector<char>(P, 'x') }, 3, Life{ 1, 7 }, 140, 0).taken);
	CHECK(a.until() == 0 && a.at() == 140 && f.due({}, 189, 50).empty() && f.due({}, 190, 50) == std::vector<Asked *>{ &a });
}

// What is asked of no one only for want of a slot presses as what is asked does, as the class it is wanted as
TEST(fetch_what_waits_for_a_slot_presses)
{
	const Want w = as(Class::bulk, weights_name(1, 0));
	Fetch f;
	f.say({ w });
	Asked &a = *f.find(w.name);
	CHECK(!f.asks_as(Class::bulk));
	a.waits_for_slot(true);
	CHECK(f.asks_as(Class::bulk) && !f.asks_as(Class::spare) && !f.asks_as(Class::step));
	a.waits_for_slot(false);
	CHECK(!f.asks_as(Class::bulk));
	ask(f, a, 7, 100);
	CHECK(f.asks_as(Class::bulk));
}

// Looked at, to be asked: it lacks the value from then; the node that stood still is passed; a counterpart that did not
// answer an ask left with it is silent, until another is the counterpart or the turn is over
TEST(fetch_an_ask_as_it_is_looked_at)
{
	const Name n = handed_name(RequestId{ 9, 1 }, 0, 3);
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = *f.find(n);
	ask(f, a, 3, 50);
	for (uint64_t t : { 10, 20 })
		f.answered(Answer{ n, true, 5 }, 3, Stamp{ Life{ 1, 3 }, t }, { 1, 1, 1 });
	CHECK(a.still());
	CHECK(a.looked_at(5, false, 100).of == -1 && a.lacked_since() == 100 && a.is_passed(3) && !a.still() && a.own() == 5 && !a.own_silent());
	a.looked_at(5, true, 200);
	CHECK(a.lacked_since() == 100 && a.own_silent());
	a.looked_at(5, false, 300);
	CHECK(a.own_silent());
	a.looked_at(6, true, 400);	// (it was the one before that did not answer)
	CHECK(!a.own_silent() && a.own() == 6);
	a.looked_at(6, true, 500);
	a.turn_came(Placement::Turn{ true, false, 2, 4 });
	CHECK(a.own_silent() && a.named().begun);
	a.turn_over();
	CHECK(a.passed().empty() && !a.named().begun && !a.own_silent());
}

// No more nodes are kept as passed than passed_most, the last passed: one passed before those counts as not passed. So
// what an ask keeps does not grow with the nodes it may be asked of; and of the nodes it went from, the same
TEST(fetch_keeps_the_last_nodes_passed)
{
	const Name n = handed_name(RequestId{ 9, 1 }, 0, 3);
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = *f.find(n);
	const int most = (int)Asked::passed_most;
	for (int x = 0; x < most; x++) {	// each taken to hold it, and says it does not
		ask(f, a, 100 + x, 10 + (uint64_t)x, As::holder, 100);
		f.answered(Answer{ n, false }, 100 + x, Stamp{ Life{ 1, 3 }, 500 }, { 1, 1, 1 });
	}
	CHECK(a.passed().size() == (size_t)most && a.is_passed(100) && a.is_passed(100 + most - 1));
	ask(f, a, 7, 90, As::holder, 100);
	f.answered(Answer{ n, false }, 7, Stamp{ Life{ 1, 3 }, 500 }, { 1, 1, 1 });
	CHECK(a.passed().size() == (size_t)most && !a.is_passed(100) && a.is_passed(101) && a.is_passed(7));
	f.answered(Answer{ n, false }, 7, Stamp{ Life{ 1, 3 }, 600 }, { 1, 1, 1 });	// (passed already: nothing goes for it)
	CHECK(a.is_passed(101));
	CHECK(a.gone_from().size() <= Asked::passed_most);
}

// A node is asked for a value as one that holds it, as one the ask is left with, or as the next by name: a value is on its
// way of the first, and of the second if it is to have it soon. An ask left with a node stands there while it says that it
// gives the value once it has it, and is due at once when it says otherwise. What a node said is compared with what it says
// next as long as no other was asked between
TEST(fetch_an_ask_goes_to_a_node)
{
	const Name n = handed_name(RequestId{ 9, 1 }, 0, 3);
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = *f.find(n);
	const auto says = [&](bool kept) { f.answered(Answer{ n, false, 0, false, kept }, 3, Stamp{ Life{ 1, 3 }, 500 }, { 1, 1, 1 }); };
	const auto holds = [&](uint64_t t) { f.answered(Answer{ n, true, 5 }, 3, Stamp{ Life{ 1, 3 }, t }, { 1, 1, 1 }); };
	CHECK(ask(f, a, 3, 600, As::left_soon, 100) == (std::vector<Ask>{ Ask{ n, 0, 100 } }));
	CHECK(a.to() == 3 && !a.taken() && a.left() && a.last() == 600 && a.at() == 600 && a.len() == 100 && a.on_its_way());
	f.stands(a, 2000);
	says(true);
	CHECK(a.until() == 2000);
	says(false);
	CHECK(a.until() == 0 && a.at() == 0 && a.to() == 3 && a.passed().empty());
	ask(f, a, 3, 610, As::left);
	CHECK(a.left() && !a.on_its_way());
	ask(f, a, 3, 620);
	CHECK(a.taken() && !a.left() && a.on_its_way());
	ask(f, a, 4, 640, As::next);
	CHECK(a.to() == 4 && !a.taken() && !a.left() && !a.on_its_way());
	f.goes_to(a, -1, As::next, 650);	// of no one: looked at again as long after, and what it was asked last stands
	CHECK(a.at() == 650 && a.last() == 640 && a.to() == 4);
	// what node 3 says
	ask(f, a, 3, 660);
	holds(1000);
	ask(f, a, 3, 670);
	holds(1001);
	CHECK(a.still());
	ask(f, a, 4, 680);
	ask(f, a, 3, 690);
	holds(1002);
	CHECK(!a.still());
}

// What is missing of a value by a time was lost on its way from a node (Fetch::lost_by): it is to be looked at then, and is
// found lost once. Of a name asked for no more nothing is; and which are asked for no more is told, once
TEST(fetch_what_is_missing_by_a_time_was_lost)
{
	const RequestId r{ 9, 1 };
	const Name n = handed_name(r, 0, 3), m = handed_name(r, 0, 4), other = handed_name(r, 0, 5);
	Fetch f;
	f.say({ Want{ n }, Want{ m } });
	Asked &a = *f.find(n), &b = *f.find(m);
	f.lost_by(other, 800, 3);
	f.lost_by(m, 900, 3);
	CHECK(!f.lost_due(899) && f.lost_due(900) && a.looked_at(-1, false, 900).of == -1 && b.looked_at(-1, false, 899).of == -1);
	const Asked::Lost lost = b.looked_at(-1, false, 900);
	CHECK(lost.of == 3 && lost.all && b.looked_at(-1, false, 901).of == -1);
	CHECK(f.gone().empty());
	f.say({ Want{ n } });
	CHECK(f.gone() == std::vector<Name>{ m } && f.gone().empty());
	CHECK(f.take(piece_at(n, std::vector<char>(4, 'y'), 0), 3, Life{ 1, 3 }, 910, 0).whole && f.gone() == std::vector<Name>{ n });
}

// What is asked for of a value (Fetch::asks): the window from the first piece missing, of it the pieces missing only; as
// lost, of the node it was on its way from: all of that, or the missing pieces of the kept parity's run and nothing else.
// What takes a slot is asked for only if it is held
TEST(fetch_asks_for_what_is_missing)
{
	const uint32_t P = piece_bytes;
	const Name n = weights_name(1, 0);
	for (const Class of : { Class::step, Class::bulk }) {
		const bool ready = of == Class::bulk;
		Fetch f;
		f.say({ as(of, n) });
		Asked &a = *f.find(n);
		const auto asks = [&](int32_t x, const Asked::Lost &lost = {}) {
			f.goes_to(a, x, As::holder, 100);
			return f.asks(a, 4 * P, lost);
		};
		const auto comes = [&](uint32_t k, uint8_t parity = 0) { f.take(Piece{ n, k * P, 8 * P, std::vector<char>(P, 'x'), parity }, 3, Life{ 1, 3 }, 200, 10); };
		const auto part = [&](uint32_t k, uint32_t pieces, bool lost = false) { return Ask{ n, k * P, pieces * P, ready, of, lost }; };
		CHECK(asks(3) == (std::vector<Ask>{ part(0, 4) }) && a.off() == 0 && a.len() == 4 * P && a.may_give());
		comes(0);
		comes(2);
		CHECK(asks(3) == (std::vector<Ask>{ part(1, 1), part(3, 2) }) && a.off() == P && a.len() == 4 * P);
		CHECK(asks(3, { 3, true }) == (std::vector<Ask>{ part(1, 1, true), part(3, 2, true) }));
		CHECK(asks(4, { 3, true }) == (std::vector<Ask>{ part(1, 1), part(3, 2) }));
		comes(3, 3);	// (a parity of pieces 3 to 5)
		CHECK(f.lost_due(210) && !f.lost_due(209));
		const Asked::Lost lost = a.looked_at(-1, false, 210);
		CHECK(lost.of == 3 && !lost.all);
		CHECK(asks(3, lost) == (std::vector<Ask>{ part(3, 3, true) }) && a.off() == P && a.len() == 4 * P);
		CHECK(asks(4, lost) == (std::vector<Ask>{ part(1, 1), part(3, 2) }));
	}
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
	const uint32_t P = piece_bytes;
	const std::array<uint64_t, classes> apart{ 1, 1, 1 };
	Fetch f;
	f.say({ as(Class::bulk, n), as(Class::bulk, m) });
	Asked &a = *f.find(n);
	const auto comes = [&](int32_t of, uint32_t k, uint8_t parity = 0, const Name &name = weights_name(1, 0)) {
		return f.take(Piece{ name, k * P, 4 * P, std::vector<char>(P, (char)k), parity }, of, Life{ 1, (uint32_t)of }, 100, 0).taken;
	};
	const auto counted = [&](uint64_t moved, uint64_t owed, uint64_t again, uint64_t other) {
		const Fetch::Copies &c = f.copies();
		return c.moved == moved && c.owed == owed && c.again == again && c.again_other == other;
	};
	// asked of node 3 for a window of three pieces: it may give
	CHECK(!a.may_give());
	ask(f, a, 3, 10, As::holder, 3 * P);
	CHECK(a.may_give() && comes(3, 0) && !comes(3, 0) && counted(0, 0, 0, 0));	// (twice from the one asked: no copy of another's)
	// asked of it again: nothing is gone from
	ask(f, a, 3, 20, As::holder, 3 * P);
	CHECK(a.may_give() && a.gone_from().empty() && counted(0, 0, 0, 0));
	// it goes to node 4: node 3 may still give its window
	ask(f, a, 4, 30, As::holder, 2 * P);
	CHECK(a.gone_from() == std::vector<int32_t>{ 3 } && counted(1, 3, 0, 0));
	CHECK(comes(4, 1) && !comes(3, 1) && counted(1, 3, 1, 0));	// node 3 brings again what node 4 brought
	CHECK(!comes(5, 1) && counted(1, 3, 1, 1));	// and so does a node it never went from
	CHECK(!comes(4, 1) && counted(1, 3, 1, 1));
	CHECK(!comes(3, 0, 2) && counted(1, 3, 1, 1));	// (a parity with nothing of its run missing)
	// node 4 says it has it not, and keeps no ask: going from it costs nothing; back at node 3, that one is gone from no more
	f.answered(Answer{ n }, 4, Stamp{ Life{ 1, 4 }, 150 }, apart);
	CHECK(!a.may_give());
	ask(f, a, 3, 40, As::left_soon, 2 * P);
	CHECK(a.off() == 2 * P && a.gone_from().empty() && counted(1, 3, 1, 1));
	// node 3 says it has it not but keeps the ask: it gives once it has it
	f.answered(Answer{ n, false, 0, false, true }, 3, Stamp{ Life{ 1, 3 }, 200 }, apart);
	CHECK(a.may_give());
	ask(f, a, 6, 50);
	CHECK(a.gone_from() == std::vector<int32_t>{ 3 } && counted(2, 5, 1, 1));
	// whole: what comes after counts no more
	CHECK(comes(6, 2) && comes(6, 3) && !f.find(n) && !comes(3, 2) && counted(2, 5, 1, 1));
	// gone from before any piece came, twice: the windows asked then were of eight pieces, the value has four
	Asked &b = *f.find(m);
	for (int32_t x : { 3, 4, 5 })
		ask(f, b, x, 60, As::holder, 8 * P);
	CHECK(b.gone_from() == (std::vector<int32_t>{ 3, 4 }) && counted(4, 5, 1, 1));
	CHECK(comes(5, 0, 0, m) && counted(4, 13, 1, 1));
}
