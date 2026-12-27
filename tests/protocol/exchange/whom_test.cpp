// Tests of whom a value a node lacks is asked of (protocol/exchange/whom.h): the node that gave a piece while it is in
// that life; the next once one does not give; one that stands in once it answers; who says it holds it, wherever its
// log is; and ranges spread over those that hold them, as many at once as the link down takes.
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/exchange/asking.h"
#include "protocol/exchange/whom.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetch_fixture.h"
#include "tests/protocol/exchange/peers_fixture.h"

using namespace protocol;
using namespace peers_fixture;
using namespace fetch_fixture;

// a piece of a shard's weights came of node 5, so the rest is asked of it though node 3 stores them too: as long as it is
// in the life it gave the piece in. Started again, its storage emptied, it is asked no more, however soon it is back
TEST(whom_who_gave_a_piece_and_started_again)
{
	World w(6);
	const Name n = weights_name(1, 0);
	w.says(3, 1, 2, 150, 200);
	w.says(5, 1, 2, 150, 200);
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = *f.find(n);
	ask(f, a, 5, 205);
	f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), 0), 5, Life{ 1, 10 }, 206, 0);
	auto whom = [&](uint64_t now) {
		return At(w, now).whom(Want{ n }, a).x;
	};
	CHECK(whom(210) == 5 && whom(220) == 5);
	Datagram d;
	d.from = 5;
	d.stamp = Stamp{ Life{ 2, 3 }, 7 };
	d.echo = Stamp{ w.peers.ev.life, 215 };
	d.self.shard = 1;
	d.self.storage = w.layout.off_layout(5, {}, {});
	w.hear(d, 230);
	CHECK(w.peers.ev.answering_entry(5, 240) && whom(240) == 3);
}

// Of whom a value is asked that no node is known to hold: its counterpart, though it was never heard and another answers.
// Once that one is taken as absent, the one that stands in for it, never heard either, is there by the roster alone: one
// that answers and is to make the value is asked before it, be it later. Once it answers it is one of those that are to
// make it, by what it says as any other, and of two that are to alike the one asked. Node 1 asks for what stage 0 hands on
// of step 3, of node 0 by the layout
TEST(whom_one_that_stands_in_is_asked_once_it_answers)
{
	for (int32_t cache : { 2, -1 }) {	// (node 4 is to make step 3 next, or in four steps)
		World w(8);
		const Name n = handed_name(w.request, 0, 3);
		Asked a;
		const auto whom = [&](uint64_t now) {
			w.peers.take_changed(now);
			return At(w, now).whom(Want{ n }, a);
		};
		CHECK(whom(210) == (Whom{ 0, false, Maker::soon }));
		w.says(4, 0, cache, 160, 215);
		CHECK(whom(220) == (Whom{ 0, false, Maker::soon }));	// (the layout's own)
		// node 0 is gone, no word of it for a timeout: node 2, which node 4 tells was alive, stands in for it
		const uint64_t gone = 220 + T + 100;
		for (uint64_t t = 215 + T / 8; t < gone - 60; t += T / 8)
			w.says(4, 0, cache, t - 50, t, -1, 2);
		w.peers.ev.asking(4, gone - 60);
		w.says(4, 0, cache, gone - 50, gone, -1, 2);
		CHECK(w.peers.hearsay.gone(0, gone) && whom(gone) == (Whom{ 4, false, cache == 2 ? Maker::soon : Maker::later }) && a.own() == 2 && a.stands_in());
		Datagram d;	// (it computes none yet: it is to begin)
		d.from = 2;
		d.stamp = Stamp{ Life{ 1, 5 }, gone + 10 };
		d.echo = Stamp{ w.peers.ev.life, gone };
		d.self.shard = 0;
		d.self.loaded = true;
		w.hear(d, gone + 10);
		CHECK(whom(gone + 20) == (cache == 2 ? Whom{ 4, false, Maker::soon } : Whom{ 2, false, Maker::later }) && !a.stands_in());
		w.says(2, 0, -1, gone + 25, gone + 30);	// it says where it is: far behind
		CHECK(whom(gone + 40) == (cache == 2 ? Whom{ 4, false, Maker::soon } : Whom{ 2, false, Maker::later }));
	}
}

// A node this turn is through with is asked no more in it (whom): the next that holds the value is; then one of
// its word alone; none once each was passed. Shard 0's nodes 0, 2 and 4 made step 3; node 1 takes what the stage hands on
// of it, of node 0 first, its counterpart; node 5's record does not say it holds it, its word does
TEST(whom_asks_the_next_once_a_node_is_passed)
{
	World w(6);
	const Name n = handed_name(w.request, 0, 3);
	for (int32_t x : { 0, 2, 4 }) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 5 }, 200 };
		d.echo = Stamp{ w.peers.ev.life, 150 };
		d.self.shard = 0;
		d.self.loaded = true;
		Section &s = d.section;
		s.request = w.request;
		s.rec.cache = 3;
		s.rec.log_to = LogTo{ 3, EMPTY };
		w.peers.ev.own_echo(d);
		w.hear(d, 200);
	}
	w.says(5, 1, 2, 150, 200);
	w.says(3, 1, 2, 150, 200);
	Fetch f;
	f.say({ Want{ n } });
	Asked &a = *f.find(n);
	uint64_t t = 210;
	const auto says = [&](int32_t x, bool held) { f.answered(Answer{ n, held }, x, Stamp{ Life{ 1, (uint32_t)x + 5 }, t }, t, { 1, 1, 1 }); };
	const auto asked_says = [&](int32_t x, bool held) {	// x, asked as one that holds it, says whether it does
		ask(f, a, x, ++t);
		says(x, held);
	};
	At at(w, 210, 1, verify_on);
	const auto whom = [&] { return at.whom(Want{ n }, a); };
	CHECK(whom() == (Whom{ 0, true }));
	asked_says(0, false);
	const Whom next = whom();
	CHECK(next.taken && (next.x == 2 || next.x == 4));
	ask(f, a, next.x, ++t);
	CHECK(whom() == next);	// it stays with the node it asks
	says(next.x, false);
	CHECK(whom() == (Whom{ 6 - next.x, true }));
	says(5, true);
	CHECK(whom() == (Whom{ 6 - next.x, true }));
	asked_says(6 - next.x, false);
	CHECK(a.passed() == (std::vector<int32_t>{ 0, 2, 4 }) && whom() == (Whom{ 5, true }));
	asked_says(5, false);
	const Whom by_name = whom();	// (the last of its candidates: it may hold it and its record not say so)
	CHECK(by_name.x == 3 && !by_name.taken && by_name.named && !by_name.over);
	a.turn_came(*by_name.named);	// asked by name, it is asked so no more in this turn: the turn is over
	CHECK(whom().x == -1 && whom().over);
	a.turn_came({});
	asked_says(3, false);
	CHECK(a.passed() == (std::vector<int32_t>{ 0, 2, 3, 4, 5 }) && whom().x == -1 && whom().over);
	// the one asked holds it, by its word: it is stayed with, whatever another's record says
	a.turn_over();
	asked_says(5, true);
	CHECK(whom() == (Whom{ 5, true }));
}

// Who says it holds a value is found, whatever else it says of itself and wherever its log is (giver): with
// Settings::verify a node that finds none, while one of its candidates says it does, stops. Node 1, on stage 1, lacks what
// stage 0 hands on of step 3. Node 2 has no weights loaded and says its log of stage 0, its home's, is put through
// the step: it is the one asked. To fill its log node 1 takes the value of its own stage's node 3 first, whose log holds it
// as taken; that one passed, or asked for another of its log's values already while fewer give than may, of node 2
TEST(whom_who_says_it_holds_is_found)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	const auto says = [&](int32_t x, int32_t q, bool loaded) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 5 }, 200 };
		d.echo = Stamp{ w.peers.ev.life, 150 };
		d.self.shard = q;
		d.self.loaded = loaded;
		d.section.request = w.request;
		d.section.rec.log_to = LogTo{ 3, EMPTY };
		w.peers.ev.own_echo(d);
		w.hear(d, 200);
	};
	says(2, 0, false);
	Asked a;
	At at(w, 210, 1, verify_on);
	Fetch others(&at.slots);
	const auto whom = [&](const Want &want) { return at.whom(want, a); };
	CHECK(whom(Want{ n }) == (Whom{ 2, true }));
	says(3, 1, true);
	Want fill{ n };
	fill.peer = true;
	fill.of = Class::bulk;
	CHECK(whom(fill) == (Whom{ 3, true }));
	Fetch f;
	f.say({ fill });
	Asked &passed = *f.find(n);
	ask(f, passed, 3, 211);
	f.answered(Answer{ n }, 3, Stamp{ Life{ 1, 8 }, 211 }, 211, { 1, 1, 1 });
	CHECK(passed.is_passed(3) && at.whom(fill, passed) == (Whom{ 2, true }));
	Want other{ sum_name(w.request, 1, 0, 3) };
	other.of = Class::bulk;
	others.say({ other });
	ask(others, *others.find(other.name), 3, 211);
	CHECK(whom(fill) == (Whom{ 2, true }));
	ask(others, *others.find(other.name), 2, 212);
	CHECK(whom(fill) == (Whom{ 3, true }));
}

// The ranges a node pulls at once are each asked of another of the nodes that hold them: of 25 nodes the layout has hold
// a shard's weights four answer and say they do, and eight ranges one after another are two of each. The others were
// never heard, or say their storage holds none of it
TEST(whom_ranges_are_spread_over_those_that_hold_them)
{
	World w(50);	// shard 1: the odd nodes
	const std::vector<int32_t> there{ 7, 23, 25, 41 };
	for (int32_t x : there)
		w.says(x, 1, 2, 150, 200);
	Datagram emptied;
	emptied.from = 9;
	emptied.stamp = Stamp{ Life{ 1, 14 }, 200 };
	emptied.echo = Stamp{ w.peers.ev.life, 150 };
	emptied.self.shard = 1;
	emptied.self.storage = w.layout.off_layout(9, {}, {});
	w.peers.ev.own_echo(emptied);
	w.hear(emptied, 200);
	At at(w, 210);
	std::map<int32_t, int> of;
	for (int32_t r = 3; r < 11; r++) {
		Asked a;
		const Want range{ weights_name(1, r) };
		CHECK(d.maker == Maker::soon && at.candidates(range).size() == 24);
		const Whom d = at.whom(range, a);
		CHECK(d.taken && d.maker == Maker::no && at.holders.all(range).size() == 24);
		of[d.x]++;
	}
	CHECK(of == (std::map<int32_t, int>{ { 7, 2 }, { 23, 2 }, { 25, 2 }, { 41, 2 } }));
}

// The slots of the link down are hard (Slots): with each taken by a node that may still give, a range is asked of no
// node without one, though nodes say they hold it; a node with a slot that holds the range is asked, for every range;
// and once the slots are free, by time, another that holds it. What a step waits for takes no slot
TEST(whom_asks_no_node_without_a_slot_for_what_takes_one)
{
	World w(50);	// shard 1: the odd nodes
	const std::vector<int32_t> there{ 7, 23, 25, 41 };
	for (int32_t x : there)
		w.says(x, 1, 2, 150, 200);
	const int most = w.env.terms.link.givers_at_once();
	const auto range = [](int32_t r) {
		Want n{ weights_name(1, r) };
		n.of = Class::bulk;
		return n;
	};
	const auto whom = [&](At &at, const Want &n) {
		Asked a;
		return at.whom(n, a);
	};
	At full(w, 210);
	for (int k = 0; k < most; k++)	// (nodes of another shard, asked for its weights a moment ago)
		full.slots.asked(2 + 2 * k, 205, 500);
	CHECK(takes_slot(range(3)) && full.slots.taken(210) == most && whom(full, range(3)).x == -1);
	Want waited = range(3);
	waited.of = Class::step;
	CHECK(!takes_slot(waited) && whom(full, waited).taken);
	// one of the slots is a node's that holds the shard: every range is asked of it, and of none of the others that do
	At one(w, 210);
	for (int k = 0; k + 1 < most; k++)
		one.slots.asked(2 + 2 * k, 205, 500);
	one.slots.asked(25, 205, 500);
	for (int32_t r = 3; r < 8; r++)
		CHECK(whom(one, range(r)) == (Whom{ 25, true }));
	// by time, and no sooner
	for (int32_t x : there)
		w.says(x, 1, 2, 450, 495);
	At sooner(w, 499), later(w, 500);
	for (int k = 0; k < most; k++) {
		sooner.slots.asked(2 + 2 * k, 205, 500);
		later.slots.asked(2 + 2 * k, 205, 500);
	}
	const Whom d = whom(later, range(9));
	CHECK(whom(sooner, range(9)).x == -1 && d.taken && std::count(there.begin(), there.end(), d.x) == 1);
	// Not the node it was asked of last, nor the one a piece of it came from, without a slot. With none to ask it
	// waits for a slot, the turn by name no farther than the node that lacks one: no node is passed over
	Fetch f;
	f.say({ range(3) });
	Asked &last = *f.find(range(3).name);
	ask(f, last, 23, 205);
	CHECK(full.whom(range(3), last).x == -1);
	f.answered(Answer{ range(3).name, true }, 23, Stamp{ w.peers.ev.life_heard(23), 206 }, 206, { 1, 1, 1 });
	CHECK(last.from() == 23 && full.whom(range(3), last).x == -1 && one.whom(range(3), last).x == 25);
	const Whom waits = whom(full, range(3));
	CHECK(waits.waits && !waits.over && waits.named && waits.named->begun && waits.named->next == waits.named->from);
	CHECK(!whom(one, range(3)).waits && !whom(later, range(9)).waits);
	// What fills a log takes a slot as a range does
	Want fill{ handed_name(w.request, 0, 3) };
	fill.of = Class::bulk, fill.peer = true;
	CHECK(takes_slot(fill) && full.whom(fill, last).x == -1);
}

// Of several that hold what no step waits for, a value wanted anew is asked of the one that is asked for the least of
// those now, whichever of the asker's holdings asks: node 1 pulls five ranges of four nodes, one of them two; the first that
// gave a range whole is asked for the next, be it by its number another's turn, and so is one that gives nothing where
// another holding of the asker's has the rest give for its log. One asked for already is stayed with
TEST(whom_the_next_range_is_of_who_gives_the_least)
{
	World w(50);	// shard 1: the odd nodes
	const std::vector<int32_t> there{ 7, 23, 25, 41 };
	for (int32_t x : there)
		w.says(x, 1, 2, 150, 200);
	At at(w, 210);
	Fetch weights(&at.slots), log(&at.slots);
	const auto range = [&](int32_t r) {
		Want n{ weights_name(1, r) };
		n.of = Class::bulk;
		return n;
	};
	const auto pulls = [&](const std::vector<int32_t> &ranges) {	// whom each is asked of
		std::vector<Want> ws;
		for (int32_t r : ranges)
			ws.push_back(range(r));
		weights.say(ws);
		std::vector<int32_t> of;
		for (const Want &n : ws) {
			Asked &a = *weights.find(n.name);
			ask(weights, a, at.whom(n, a).x, 211);
			of.push_back(a.to());
		}
		return of;
	};
	const std::vector<int32_t> first = pulls({ 0, 1, 2, 3, 4 });
	CHECK(std::set<int32_t>(first.begin(), first.begin() + 4) == std::set<int32_t>(there.begin(), there.end()) && first[4] == first[0]);
	CHECK(at.slots.in_bulk().at(first[0]) == 2 && at.slots.in_bulk().at(first[3]) == 1 && at.slots.in_bulk().size() == 4);
	// the third came whole
	std::vector<int32_t> next = pulls({ 0, 1, 3, 4, 5 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[3], first[4], first[2] }));
	// all but one give another holding of the asker's
	const Name of_log = handed_name(w.request, 0, 3), and_next = handed_name(w.request, 0, 4);
	log.say({ as(Class::bulk, of_log), Want{ and_next } });
	pulls({ 0, 1 });
	ask(log, *log.find(of_log), first[2], 211);
	next = pulls({ 0, 1, 6 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[3] }));
	log.say({ Want{ of_log }, as(Class::bulk, and_next) });	// (what a step waits for says nothing of it)
	ask(log, *log.find(of_log), first[2], 211);
	ask(log, *log.find(and_next), first[3], 211);
	pulls({ 0, 1 });
	next = pulls({ 0, 1, 8 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[2] }));
}

// ... and of no more nodes at once than the link down takes links up: of the nine that hold a shard five are asked, each
// for two ranges; one that gave a range whole is asked for the next, and not a sixth. Five that hold it not do not keep it
// from those that do
TEST(whom_ranges_are_asked_of_as_many_as_the_link_down_takes)
{
	World w(50);
	for (int32_t x = 3; x < 21; x += 2)
		w.says(x, 1, 2, 150, 200);
	At at(w, 210);
	Fetch weights(&at.slots), log(&at.slots);
	const auto pulls = [&](int32_t from) {
		std::vector<Want> ws;
		for (int32_t r = from; r < from + 10; r++) {
			ws.push_back(Want{ weights_name(1, r) });
			ws.back().of = Class::bulk;
		}
		weights.say(ws);
		for (const Want &n : ws) {
			Asked &a = *weights.find(n.name);
			ask(weights, a, at.whom(n, a).x, 211);
		}
		return at.slots.in_bulk();
	};
	const std::map<int32_t, int> of = pulls(0);
	CHECK(w.terms.link.givers_at_once() == 5 && of.size() == 5 && std::all_of(of.begin(), of.end(), [](const auto &kv) { return kv.second == 2; }));
	for (int32_t from = 1; from < 8; from++)
		CHECK(pulls(from) == of);
	std::vector<Want> values;
	for (int32_t k = 0; k < 5; k++)
		values.push_back(as(Class::bulk, handed_name(w.request, 0, k)));
	log.say(values);
	int32_t x = 31;
	for (const Want &v : values)
		ask(log, *log.find(v.name), x += 2, 211);
	weights.say(std::vector<Want>{});
	Want first{ weights_name(1, 0) };
	first.of = Class::bulk;
	weights.say({ first });
	const int32_t giver = at.whom(first, *weights.find(first.name)).x;
	CHECK(giver >= 3 && giver < 21);
}
