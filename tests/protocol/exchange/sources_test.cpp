// Tests of when a value a node lacks is gone (protocol/exchange/sources.h, Sources::gone): once every node it believes
// that could give it has answered, after it began to ask and in the attempt it follows, that it holds the value not and
// is not yet to make it. An answer older than the ask, one of another attempt, a node not heard, or one that is yet to
// make the value each keeps it from gone; a node taken as absent is not waited for; and a value whose shard has no
// believed node on it is not gone while the attempt starts before its step: a node sent there makes it. And of whom a
// shard's weights and its checkpoints are asked (Sources::candidates): of a node whose storage holds them besides the
// layout's, too, wherever it is, as its entry in the roster says, told by itself or by another of one this node never heard.
#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/evidence/peers.h"
#include "protocol/exchange/asking.h"
#include "protocol/exchange/sources.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Net : NodeNetwork {
	void send(int, std::vector<char> &&) override {}
	void log(const std::string &) override {}
};

const uint64_t T = 4000, P = 1000;	// the timeout, the poll period

// Two stages of one shard, two nodes each (or as many as are asked for, in turn on the one and the other): nodes 0 and 2
// on shard 0, 1 and 3 on shard 1. Node 1 is the one that asks: it lacks what stage 0 hands on of step 3
struct World {
	const Layout layout;
	Terms terms;
	const Switches switches;
	const Timing times{ 0, P, T };
	Graph graph;
	Peers peers;
	Net net;
	Told told;
	LaneRecord own;
	const RequestId request;
	int32_t log_to = EMPTY;	// what a node says of its stage's log (says)
	explicit World(int N = 4, int P = 1) : layout(block_layout(2, P, N, 1)), terms(terms_of_layout()), graph(layout, terms), peers(1, layout, terms, times, graph), request{ N, 1 }
	{
		told.admission = Admission{ 1, request };
		told.attempt = Attempt{ 1, EMPTY };
		told.watermark = 2;
		told.collected = 2;
		own.attempt = told.attempt;
		own.cache = 2;
		peers.lanes.push_back(Peers::Lane{ &told, &own });
	}
	Terms terms_of_layout() const
	{
		Terms t;
		t.model = ModelShape(layout.G);
		return t;
	}
	// node x says, in a datagram that echoes this node's stamp `echo`: it is on shard q, its KV cache after step
	// `cache`, taken after that step (it made none of the steps before), in attempt `attempt`
	void says(int32_t x, int32_t q, int32_t cache, uint64_t echo, uint64_t now, uint32_t attempt = 1, int32_t pulled = -1,
		  const std::vector<std::pair<int32_t, int32_t>> &stored = {})
	{
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 5 }, now };
		d.echo = Stamp{ peers.ev.life, echo };
		d.self.shard = q;
		d.self.loaded = true;
		if (pulled >= 0)
			d.self.storage.hold_besides(pulled);
		Section s;
		s.lane = 0;
		s.told = told;
		s.rec.attempt = Attempt{ attempt, EMPTY };
		s.rec.cache = cache;
		s.rec.since = cache;
		s.rec.log_to.shared = log_to;
		s.rec.stored = stored;
		d.sections = { s };
		// its entry in the roster, as its node writes it of that: where it is, what its storage holds, the shards it
		// holds a checkpoint of off the layout
		Listing e{ x, d.stamp.life, (uint32_t)now, q, d.self.storage, {} };
		for (const auto &[p, c] : stored)
			if (!layout.stores_weights(x, OffLayout{}, p))
				e.left.push_back(p);
		d.entries = { e };
		peers.ev.own_echo(d);
		hear(d, now);
	}
	void hear(const Datagram &d, uint64_t now)
	{
		bool back = false;
		peers.hear(d, now, back, 1);
	}
	bool gone(const Name &n, uint64_t since, uint64_t now) const
	{
		const Sources src{ 1, layout, terms, switches, times, false, graph, peers, const_cast<Net &>(net), Here{ now, 1, false }, now };
		return src.gone(Want{ n }, Reading{ 0, &told }, since);
	}
	std::vector<int32_t> candidates(const Name &n, uint64_t now) const
	{
		const Sources src{ 1, layout, terms, switches, times, false, graph, peers, const_cast<Net &>(net), Here{ now, 1, false }, now };
		return src.candidates(Want{ n }, Reading{ -1, &told });
	}
};

}	// namespace

TEST(sources_gone_by_answers)
{
	const uint64_t asked = 100;	// this node's stamp as it began to lack the value
	World w;
	const Name n = handed_name(w.request, 0, 3);
	// no node heard: nothing is known, it is not gone
	CHECK(!w.gone(n, asked, 200));
	// every other node answers after the ask: stage 0's two are past step 3 and made none of it, its own shard's other
	// holds nothing: gone
	w.says(0, 0, 3, 150, 200);
	w.says(2, 0, 3, 150, 200);
	w.says(3, 1, 2, 150, 200);
	CHECK(w.gone(n, asked, 300));
	// ... but not by what they said before it asked
	CHECK(!w.gone(n, 150, 300) && w.gone(n, 149, 300));
}

TEST(sources_gone_waits_for_each)
{
	const uint64_t asked = 100;
	const Name n = handed_name(RequestId{ 4, 1 }, 0, 3);
	{	// one of stage 0's nodes has not answered since
		World w;
		w.says(0, 0, 3, 150, 200);
		w.says(2, 0, 3, 90, 200);
		w.says(3, 1, 2, 150, 200);
		CHECK(!w.gone(n, asked, 300));
	}
	{	// one says of another attempt: it says nothing of this one
		World w;
		w.says(0, 0, 3, 150, 200);
		w.says(2, 0, 3, 150, 200, 0);
		w.says(3, 1, 2, 150, 200);
		CHECK(!w.gone(n, asked, 300));
	}
	{	// one is before the step: yet to make it, whether or not it can go on
		World w;
		w.says(0, 0, 3, 150, 200);
		w.says(2, 0, 0, 150, 200);
		w.says(3, 1, 2, 150, 200);
		CHECK(!w.gone(n, asked, 300));
	}
}

// An answer stands however long ago it came: with many nodes to ask, one after the other, no two of them need have
// answered within a timeout. It stands no more once the node is heard to have started again: what it said was of the life
// before
TEST(sources_gone_by_answers_farther_apart_than_a_timeout)
{
	const uint64_t asked = 100;
	World w(18);
	const Name n = handed_name(w.request, 0, 3);
	uint64_t now = asked;
	auto answers = [&](int32_t x) {
		now += T / 4;
		w.says(x, x % 2, x % 2 ? 2 : 3, now - 50, now);
	};
	for (int32_t x = 0; x < 18; x++)
		if (x != 1) {
			CHECK(!w.gone(n, asked, now));
			answers(x);
		}
	CHECK(now > asked + 4 * T && w.gone(n, asked, now));
	Datagram d;	// node 4 has started again: it says nothing of the request yet
	d.from = 4;
	d.stamp = Stamp{ Life{ 2, 3 }, 7 };
	d.self.shard = 0;
	w.hear(d, now + 1);
	CHECK(!w.gone(n, asked, now + 1));
	d.stamp.t = 8;
	d.echo = Stamp{ w.peers.ev.life, now };
	Section s;
	s.lane = 0;
	s.told = w.told;
	s.rec.attempt = w.told.attempt;
	s.rec.cache = s.rec.since = 3;
	d.sections = { s };
	w.hear(d, now + 2);
	CHECK(w.gone(n, asked, now + 2));
}

TEST(sources_gone_and_the_absent)
{
	const uint64_t asked = 100;
	const Name n = handed_name(RequestId{ 4, 1 }, 0, 3);
	{	// node 2 asked and silent for a timeout: absent, not waited for; node 0's answer and node 3's are all there is
		World w;
		w.peers.ev.asking(2, 120);
		w.says(0, 0, 3, 150, 200);
		w.says(3, 1, 2, 150, 200);
		CHECK(!w.gone(n, asked, 300));	// (not absent yet: it may answer)
		w.says(0, 0, 3, T, T + 200);
		w.says(3, 1, 2, T, T + 200);
		CHECK(w.peers.ev.absent(2, T + 300) && w.gone(n, asked, T + 300));
	}
	{	// both of stage 0's absent: its shard has no believed node, and the attempt starts before step 3. Not gone: a
		// node sent there makes it from the start
		World w;
		w.peers.ev.asking(0, 120);
		w.peers.ev.asking(2, 120);
		w.says(3, 1, 2, T, T + 200);
		CHECK(w.peers.ev.absent(0, T + 300) && w.peers.ev.absent(2, T + 300) && !w.gone(n, asked, T + 300));
	}
}

// node 2 pulled shard 1's weights and is on shard 0 again: node 1, whose storage was emptied, asks it for them, as it says
// so itself
TEST(sources_weights_of_who_holds_them)
{
	World w;
	const Name n = weights_name(1, 0);
	CHECK(w.candidates(n, 10000) == (std::vector<int32_t>{ 3 }));
	w.says(2, 0, 2, 9000, 10000, 1, 1);
	CHECK(w.candidates(n, 10000) == (std::vector<int32_t>{ 3, 2 }));
	w.says(2, 0, 2, 9500, 10500);	// it holds them no more
	CHECK(w.candidates(n, 10500) == (std::vector<int32_t>{ 3 }));
}

// ... and as another node, node 0, tells of it by its entry in the roster, this node never having heard it: for the
// weights, and for the checkpoints of the shard, which are not gone until it has answered, or is taken as absent
TEST(sources_who_stores_a_shard_is_told)
{
	const uint64_t asked = 100;
	const Name weights = weights_name(1, 0), start = snapshot_name(RequestId{ 4, 1 }, 1, 1);
	auto tells = [](World &w, uint64_t now) {
		Datagram d;
		d.from = 0;
		d.stamp = Stamp{ Life{ 1, 5 }, now };
		d.echo = Stamp{ w.peers.ev.life, now - 50 };
		d.self.role = true;
		Listing e{ 2, Life{ 1, 7 }, 1, 0, {}, {} };
		e.storage.hold_besides(1);
		d.entries = { e };
		w.hear(d, now);
	};
	World w;
	w.says(3, 1, 2, 150, 200);
	CHECK(w.candidates(weights, 300) == (std::vector<int32_t>{ 3 }) && w.candidates(start, 300) == (std::vector<int32_t>{ 3 }) && w.gone(start, asked, 300));
	const uint64_t changes = w.peers.roster.changes();
	tells(w, 300);
	CHECK(w.candidates(weights, 300) == (std::vector<int32_t>{ 3, 2 }) && w.candidates(start, 300) == (std::vector<int32_t>{ 3, 2 }) && w.peers.roster.changes() > changes);
	CHECK(!w.gone(start, asked, 300));	// node 2 has not answered
	w.says(2, 0, 2, 350, 400);	// it holds them no more
	CHECK(w.candidates(weights, 400) == (std::vector<int32_t>{ 3 }) && w.gone(start, asked, 400));
	tells(w, 450);			// (its entry before, told again: the later one stands)
	CHECK(w.candidates(weights, 450) == (std::vector<int32_t>{ 3 }) && w.gone(start, asked, 450));
}

// a node sent to a shard may have its checkpoint before its weights: gone from there again, it is asked for the one all
// the same, by what its record says
TEST(sources_a_checkpoint_without_the_weights)
{
	World w;
	const Name start = snapshot_name(w.request, 1, 1);
	w.says(2, 0, 2, 150, 200, 1, -1, { { 1, 1 } });
	CHECK(w.candidates(start, 300) == (std::vector<int32_t>{ 3, 2 }) && !w.gone(start, 100, 300));
	w.says(2, 0, 2, 160, 210);
	w.says(3, 1, 2, 160, 210);
	CHECK(w.candidates(start, 300) == (std::vector<int32_t>{ 3 }) && w.gone(start, 100, 300));
}

// a piece of a shard's weights came of node 5, so the rest is asked of it though node 3 stores them too: as long as it is
// in the life it gave the piece in. Started again, its storage emptied, it is asked no more, however soon it is back
TEST(sources_who_gave_a_piece_and_started_again)
{
	World w(6);
	const Name n = weights_name(1, 0);
	w.says(3, 1, 2, 150, 200);
	w.says(5, 1, 2, 150, 200);
	Asked a;
	a.from = 5;
	a.from_life = Life{ 1, 10 };
	auto whom = [&](uint64_t now) {
		const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1, false }, now };
		return src.whom(Want{ n }, a, Reading{}, 0, 0).x;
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

// A value wanted to fill its stage's log (Want::peer) is asked of the stage's nodes alone: node 1, on stage 1, takes what
// stage 0 hands on of stage 0's nodes and of its own stage's for a step of its own, and of its own stage's alone for its
// log. And how far its stage's nodes say their logs are put (Sources::log_heard): none while none of them says anything of the
// lane; then the most of those that answer, whatever a node of another stage says
TEST(sources_a_logs_value_is_of_the_stages_nodes)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	const Reading rd{ 0, &w.told };
	const auto src = [&](uint64_t now) {
		return Sources{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1, false }, now };
	};
	Want fill{ n };
	fill.peer = true;
	CHECK(src(100).candidates(Want{ n }, rd) == (std::vector<int32_t>{ 0, 2, 4, 6, 3, 5, 7 }));
	CHECK(src(100).candidates(fill, rd) == (std::vector<int32_t>{ 3, 5, 7 }));
	CHECK(src(100).log_heard(rd) == NONE);
	w.log_to = 5;
	w.says(3, 1, 5, 150, 200);
	CHECK(src(210).log_heard(rd) == 5);
	w.log_to = 9;
	w.says(5, 1, 9, 250, 300);
	w.log_to = 12;
	w.says(2, 0, 12, 350, 400);	// (of stage 0)
	CHECK(src(410).log_heard(rd) == 9);
	// on no shard, it fills none
	const Sources off{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ 410, 1, true }, 410 };
	CHECK(off.log_heard(rd) == NONE);
}

// What a node asked for a value answers decides whether it is asked on (Fetch::answered), whatever the class of the value:
// a step's, a snapshot, a shard's weights. One that holds it not is passed, the value to be asked for now; an answer of
// another node, or of one the ask is left with, which is to make the value, passes none (but of what is in a storage,
// which no node is to make). One that holds it is stayed with while, from one word to the next, fewer bytes are to leave
// before the value or a piece of it came, be it one that came before of another; else it is passed when the value is next
// asked for, unless a piece of it came by then. Two words too close to each other are not compared, nor two of different
// lines, nor of different lives; nor one that it reads, and the word after that is the first again
TEST(fetch_passes_a_node_that_does_not_give)
{
	const RequestId r{ 9, 1 };
	const uint64_t apart = 50;
	for (const auto &[n, in] : std::vector<std::pair<Name, Class>>{ { handed_name(r, 0, 3), Class::step }, { snapshot_name(r, 1, 3), Class::bulk }, { weights_name(1, 0), Class::spare } }) {
		Fetch f;
		f.say({ Want{ n } });
		Asked &a = f.asked.at(n);
		const auto asks = [&](int32_t x, uint64_t at, bool taken = true) {
			a.to = x;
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
		CHECK(f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), 0), 6, Life{ 1, 6 }, 550, whole, false) && !whole && !a.still);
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
		CHECK(!f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), 0), 6, Life{ 2, 6 }, 555, whole, false) && !a.still);
		says(6, 10 + 6 * apart, true, 0, 2);
		CHECK(!a.still);
		says(6, 10 + 7 * apart, true, 0, 2);
		CHECK(a.still);
		// one passed that gives again is in the turn again; another node's piece does not take the ask from the one asked
		a.still = false;
		a.passed = { 4 };
		CHECK(f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), piece_bytes), 4, Life{ 1, 4 }, 560, whole, false) && a.passed.empty() && a.from == 6);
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
		f.asked.at(x).to = 3;
		f.asked.at(x).of = Class::bulk;
		f.asked_at(f.asked.at(x), 100);
	}
	CHECK(f.due(110, 50).empty() && f.asks_as(Class::bulk) && !f.asks_as(Class::spare));
	f.want(0, 0, Want{ n });
	f.said();
	const std::vector<Asked *> due = f.due(110, 50);
	CHECK(due.size() == 1 && due[0] == &f.asked.at(n) && f.want(*due[0]).of == Class::step && !f.want(*due[0]).peer);
	due[0]->of = Class::step;
	f.asked_at(*due[0], 110);
	f.want(0, 0, std::nullopt);
	f.said();
	CHECK(f.want(f.asked.at(n)).of == Class::bulk && f.due(120, 50).empty() && f.due(150, 50) == (std::vector<Asked *>{ &f.asked.at(m) }) &&
	      f.due(160, 50).size() == 2);
}

// Of whom a value is asked that no node is known to hold: its counterpart, though it was never heard and another answers.
// Once that one is taken as absent, the one that stands in for it, never heard either, is there by the roster alone: one
// that answers and is to make the value is asked before it, be it later. Once it answers it is asked before the others:
// it is about to make the value by the layout until it says otherwise. Node 1 asks for what stage 0 hands on of step 3, of
// node 0 by the layout
TEST(sources_one_that_stands_in_is_asked_once_it_answers)
{
	for (int32_t cache : { 2, -1 }) {	// (node 4 is to make step 3 next, or in four steps)
		World w(8);
		const Name n = handed_name(w.request, 0, 3);
		Asked a;
		a.lacked_since = 150;
		const auto whom = [&](uint64_t now) {
			w.peers.take_changed(now);
			const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1, false }, now };
			return src.whom(Want{ n }, a, Reading{ 0, &w.told }, 0, 1);
		};
		CHECK(whom(210) == (Whom{ 0, false, true }));
		w.says(4, 0, cache, 160, 215);
		CHECK(whom(220) == (Whom{ 0, false, true }));	// (the layout's own)
		w.peers.ev.asking(0, 220);
		const uint64_t gone = 220 + T + 100;	// (node 0 is: node 2 stands in for it)
		w.peers.ev.asking(4, gone - 60);
		w.says(4, 0, cache, gone - 50, gone);
		CHECK(w.peers.ev.absent(0, gone) && whom(gone) == (Whom{ 4, false, true }) && a.own == 2 && a.stands_in);
		Datagram d;	// (it says nothing of the lane yet)
		d.from = 2;
		d.stamp = Stamp{ Life{ 1, 5 }, gone + 10 };
		d.echo = Stamp{ w.peers.ev.life, gone };
		d.self.shard = 0;
		d.self.loaded = true;
		w.hear(d, gone + 10);
		CHECK(whom(gone + 20) == (Whom{ 2, false, true }) && !a.stands_in);
		a.lacked_since = gone;
		w.says(2, 0, -1, gone + 25, gone + 30);	// it answered since the value was lacked: it is far behind
		CHECK(whom(gone + 40).x == (cache == 2 ? 4 : 2) && whom(gone + 40).with_maker);
	}
}

// What is wanted, a place at a time: a name wanted at two places is asked for once, as the first has it, and keeps its ask
// as it goes from one place to another; wanted at none, it and what came of it go; its value come whole, it is asked anew
// where it is wanted still
TEST(fetch_wants_by_place)
{
	const RequestId r{ 9, 1 };
	const Name a = token_name(r, 1), b = token_name(r, 2), c = token_name(r, 3);
	Fetch f(true);
	f.groups_are(2);
	f.want(0, { Want{ a }, Want{ b } });
	f.want(1, { Want{ b, 7 }, Want{ c } });
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ a }, Want{ b }, Want{ c } }) && f.asked.size() == 3 && f.want(f.asked.at(b)).hint == -1);
	f.asked.at(b).to = 5;
	CHECK(!f.want(0, 1, Want{ b }) && f.want(0, 1, std::nullopt));
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ a }, Want{ b, 7 }, Want{ c } }) && f.asked.at(b).to == 5);	// (as the second place has it)
	f.want(0, 0, Want{ c });
	f.want(1, 1, Want{ a });
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ b, 7 }, Want{ a } }) && f.lacked.empty() && f.asked.at(b).to == 5);
	std::optional<std::vector<char>> whole;
	f.take(piece_at(b, std::vector<char>(2 * piece_bytes, 'x'), 0), 5, Life{ 1, 5 }, 10, whole, false);
	CHECK(!whole && f.coming.count(b) == 1);
	f.want(1, 0, std::nullopt);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }) && f.coming.empty() && !f.asked.count(b) && f.lacked == (std::vector<Name>{ b }) &&
	      f.noted == (std::vector<Name>{ b, b }));
	f.take(piece_at(a, std::vector<char>(4, 'y'), 0), 5, Life{ 1, 5 }, 20, whole, false);
	CHECK(whole && !f.asked.count(a));
	f.said();
	CHECK(f.asked.count(a) == 1 && f.asked.at(a).lacked_since == 0 && f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }));
	f.groups_are(1);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c } }) && f.asked.size() == 1);
}

// An all-reduce asked for is kept value by value: whatever comes to be held or is let go of, begins to come, or is heard
// of a node, one after another in any order, what is wanted of it is what it would be laid out anew; the head's, which
// gathers parts of other stages, and one in slices as well
TEST(sources_an_all_reduce_is_kept_as_it_would_be_laid_out)
{
	struct Run : Owner {
		const Told &told;
		std::vector<Need> need;
		std::set<Name> have;
		bool slices;
		Run(const Told &told, bool slices) : Owner({}, true), told(told), slices(slices) {}
		void say_wants(const Sources &, const std::vector<Peers::Changed> &, const std::vector<int32_t> &) override {}
		bool takes(const Name &) const override { return true; }
		void put(const Name &, std::vector<char> &&) override {}
		Reading reading() const override { return Reading{ 0, &told }; }
		bool holds(const Name &n) const override { return have.count(n) > 0 || (n.slice >= 0 && have.count(unsliced(n)) > 0); }
		std::vector<Need> needs(const Here &) const override { return need; }
		bool sliced(int, uint8_t j, int32_t) const override { return slices && j != head_round; }
	};
	uint32_t draw = 12345;
	const auto one_of = [&](uint32_t n) { return (draw = draw * 1103515245u + 12345u) / 65536u % n; };
	std::map<Reduce::Way, int> seen;	// by what an all-reduce was asked for, how often
	for (const bool slices : { false, true }) {
		World w(16, 4);		// two stages of four shards, two nodes each; node 1 on shard 1
		Run o(w.told, slices);
		const RequestId r = w.request;
		const auto round = [&](uint8_t j, bool head) {
			Need n;
			n.of = Need::Of::round;
			n.step = 3;
			n.round = Round{ 0, j, sum_name(r, 0, j, 3), {}, {} };
			for (int32_t p = 0; p < 4; p++)
				n.round.parts.push_back(part_name(r, p, j, 3));
			if (head)
				n.round.gathered = { part_name(r, 5, j, 3), part_name(r, 6, j, 3) };
			return n;
		};
		o.need = { round(0, false), round(1, false), round(head_round, true) };
		Wanted kept;
		uint64_t now = 1000;
		for (int k = 0; k < 6000; k++) {
			now += 1 + one_of(400);
			std::vector<Name> held, coming;
			const bool anew = k == 0 || one_of(40) == 0;
			const Round &a = o.need[one_of(3)].round;
			std::vector<Name> of{ a.sum, a.parts[one_of(4)], part_name(r, 1, a.round, 3) };
			if (!a.gathered.empty())
				of.push_back(a.gathered[one_of(2)]);
			const Name n = of[one_of((uint32_t)of.size())];
			switch (one_of(4)) {
			case 0: {	// a value comes to be held, or goes
				const Name m = slices && a.round != head_round && one_of(3) ? slice_name(n, (int)one_of(4)) : n;
				if (!o.have.erase(m))
					o.have.insert(m);
				held = { m };
				break;
			}
			case 1:	// pieces of one asked for begin to come, or go
				if (!o.in.asked.empty()) {
					auto it = o.in.asked.begin();
					std::advance(it, one_of((uint32_t)o.in.asked.size()));
					if (!o.in.coming.erase(it->first))
						o.in.coming[it->first];
					coming = { it->first };
				}
				break;
			default: {	// a node says where it is in its step, or, asked, says nothing
				const int32_t x = (int32_t)one_of(16);
				if (x == 1)
					break;
				if (one_of(8) == 0) {
					w.peers.ev.asking(x, now);
					break;
				}
				Datagram d;
				d.from = x;
				d.stamp = Stamp{ Life{ 1, (uint32_t)x + 5 }, now };
				d.echo = Stamp{ w.peers.ev.life, now - 1 };
				d.self.shard = x % 8;
				d.self.loaded = true;
				Section s;
				s.lane = 0;
				s.told = w.told;
				s.rec.attempt = w.told.attempt;
				s.rec.cache = (int32_t)one_of(4);
				s.rec.since = EMPTY;
				s.rec.log_to = LogTo{ s.rec.cache, s.rec.cache };
				if (one_of(4)) {
					s.rec.step = s.rec.cache + 1;
					s.rec.round = (int)one_of(3) - 1;
				}
				d.sections = { s };
				w.peers.ev.own_echo(d);
				w.hear(d, now);
			}
			}
			for (Need &g : o.need)
				g.holds_up = anew && one_of(2) ? HoldsUp::stopped : g.holds_up;
			const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1, false }, now };
			src.say_wants(o, kept, anew, held, coming, w.peers.take_changed(now));
			if (o.in.wants() != src.wants(o)) {
				CHECK(false, std::format("after {} changes, in slices {}", k, slices));
				return;
			}
			for (const Wanted::Routed &g : kept.needs)
				seen[g.reduce->way]++;
			// (its own part of the head's made, those it gathers are of no use to it; none of what it holds is)
			for (const Want &x : o.in.wants())
				CHECK(!o.holds(x.name) && !(o.holds(part_name(r, 1, head_round, 3)) && (x.name.at == 5 || x.name.at == 6) && x.name.kind == Kind::part));
		}
	}
	CHECK(seen.size() == 5 && std::all_of(seen.begin(), seen.end(), [](const auto &kv) { return kv.second > 100; }));
}

// A value is asked for again an answer's time after, whatever it is wanted for: it is asked again for a piece lost. In the
// order they are wanted, whichever came to be due first
TEST(fetch_asks_again_whatever_it_is_wanted_for)
{
	const RequestId r{ 9, 1 };
	Want snap{ snapshot_name(r, 1, 3) }, copy{ weights_name(1, 0) };
	snap.of = Class::bulk;
	copy.of = Class::spare;
	const Name a = handed_name(r, 0, 3);
	Fetch f;
	f.say({ snap, Want{ a }, copy });
	const auto due = [&](uint64_t now) {
		std::vector<Name> out;
		for (const Asked *x : f.due(now, 70))
			out.push_back(f.want(*x).name);
		return out;
	};
	CHECK(due(100) == (std::vector<Name>{ snap.name, a, copy.name }));
	f.asked_at(f.asked.at(copy.name), 100);
	f.asked_at(f.asked.at(a), 110);
	f.asked_at(f.asked.at(snap.name), 110);
	CHECK(due(169).empty() && due(170) == (std::vector<Name>{ copy.name }) && due(180) == (std::vector<Name>{ snap.name, a, copy.name }));
}

// A node this turn is through with is asked no more in it (Sources::pick): the next that holds the value is; then one of
// its word alone; none once each was passed. Shard 0's nodes 0, 2 and 4 made step 3; node 1 takes what the stage hands on
// of it, of node 0 first, its counterpart; node 5's record does not say it holds it, its word does
TEST(sources_asks_the_next_once_a_node_is_passed)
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
		Section s;
		s.lane = 0;
		s.told = w.told;
		s.rec.attempt = w.told.attempt;
		s.rec.cache = 3;
		s.rec.since = EMPTY;
		d.sections = { s };
		w.peers.ev.own_echo(d);
		w.hear(d, 200);
	}
	w.says(5, 1, 2, 150, 200);
	w.says(3, 1, 2, 150, 200);
	Asked a;
	const auto whom = [&] {
		const Sources src{ 1, w.layout, w.terms, w.switches, w.times, true, w.graph, w.peers, w.net, Here{ 210, 1, false }, 210 };
		return src.whom(Want{ n }, a, Reading{ 0, &w.told }, 0, 1);
	};
	CHECK(whom() == (Whom{ 0, true, false }));
	a.to = 0;
	a.passed = { 0 };
	const Whom next = whom();
	CHECK(next.taken && (next.x == 2 || next.x == 4));
	a.to = next.x;
	CHECK(whom() == next);	// it stays with the node it asks
	a.passed = { 0, next.x };
	CHECK(whom() == (Whom{ 6 - next.x, true, false }));
	a.from = 5;
	a.from_life = Life{ 1, 10 };
	CHECK(whom() == (Whom{ 6 - next.x, true, false }));
	a.passed = { 0, 2, 4 };
	CHECK(whom() == (Whom{ 5, true, false }));
	a.passed = { 0, 2, 4, 5 };
	CHECK(whom() == (Whom{ 3, false, false }));	// (the last of its candidates: it may hold it and its record not say so)
	a.passed = { 0, 2, 3, 4, 5 };
	CHECK(whom() == Whom{});
	// the one asked holds it, by its word: it is stayed with, whatever another's record says
	a.passed = {};
	a.to = 5;
	CHECK(whom() == (Whom{ 5, true, false }));
}

// The ranges a node pulls at once are each asked of another of the nodes that hold them: of 25 nodes the layout has hold
// a shard's weights four answer and say they do, and eight ranges one after another are two of each. The others were
// never heard, or say their storage holds none of it
TEST(sources_ranges_are_spread_over_those_that_hold_them)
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
	const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ 210, 1, false }, 210 };
	std::map<int32_t, int> of;
	for (int32_t r = 3; r < 11; r++) {
		Asked a;
		const Want range{ weights_name(1, r) };
		const Whom d = src.whom(range, a, Reading{}, Asking::turn_of(range, src.place()), 0);
		CHECK(d.with_maker && a.xs.size() == 24);
		of[d.x]++;
	}
	CHECK(of == (std::map<int32_t, int>{ { 7, 2 }, { 23, 2 }, { 25, 2 }, { 41, 2 } }));
}
