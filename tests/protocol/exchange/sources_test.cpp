// Tests of whom a value a node lacks is asked of (protocol/exchange/sources.h) and of how its asks go on
// (protocol/exchange/fetch.h): a shard's weights of a node whose storage holds them besides the layout's, too, wherever it
// is, as its entry in the roster says, told by itself or by another of one this node never heard; a step's value of the
// nodes that are there; the next once one does not give; and what is wanted, kept as it would be laid out anew.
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
	LaneRecord own;
	const RequestId request;	// the one its lane computes
	int32_t log_to = EMPTY;	// what a node says of its stage's log (says)
	explicit World(int N = 4, int P = 1) : layout(block_layout(2, P, N, 1)), terms(terms_of_layout()), graph(layout, terms), peers(1, layout, terms, times, graph, request), request{ N, 1 }
	{
		own.cache = 2;
	}
	Terms terms_of_layout() const
	{
		Terms t;
		t.model = ModelShape(layout.G);
		return t;
	}
	// node x says, in a datagram that echoes this node's stamp `echo`: it is on shard q, its KV cache after step
	// `cache`; and its storage holds the weights of shard `pulled` besides the layout's; and node `alive` was alive just
	// before the stamp it echoes
	void says(int32_t x, int32_t q, int32_t cache, uint64_t echo, uint64_t now, int32_t pulled = -1, int32_t alive = -1)
	{
		Datagram d;
		d.from = x;
		if (alive >= 0) {
			d.ago_from = alive;
			d.ago = { 0 };
		}
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 5 }, now };
		d.echo = Stamp{ peers.ev.life, echo };
		d.self.shard = q;
		d.self.loaded = true;
		if (pulled >= 0)
			d.self.storage.hold_besides(pulled);
		Section &s = d.section;
		s.request = request;
		s.rec.cache = cache;
		s.rec.log_to.shared = log_to;
		// its entry in the roster, as its node writes it of that: where it is, what its storage holds
		d.entries = { Listing{ x, d.stamp.life, (uint32_t)now, q, d.self.storage, {} } };
		peers.ev.own_echo(d);
		hear(d, now);
	}
	void hear(const Datagram &d, uint64_t now)
	{
		bool back = false;
		peers.hear(d, now, back);
	}
	// how far each node's log is of the lane's request, as they say now (Sources::log_says, as a run keeps it)
	Far far(uint64_t now) const
	{
		const Sources src{ 1, layout, terms, switches, times, false, graph, peers, const_cast<Net &>(net), Here{ now, 1 }, now };
		Far f(layout.G, layout.N);
		for (const auto &[x, e] : peers.ev.seen)
			src.log_says(f, x, Reading{ &request });
		return f;
	}
	std::vector<int32_t> candidates(const Name &n, uint64_t now) const
	{
		const Sources src{ 1, layout, terms, switches, times, false, graph, peers, const_cast<Net &>(net), Here{ now, 1 }, now };
		return src.candidates(Want{ n }, Reading{});
	}
};

}	// namespace

// node 2 pulled shard 1's weights and is on shard 0 again: node 1, whose storage was emptied, asks it for them, as it says
// so itself
TEST(sources_weights_of_who_holds_them)
{
	World w;
	const Name n = weights_name(1, 0);
	CHECK(w.candidates(n, 10000) == (std::vector<int32_t>{ 3 }));
	w.says(2, 0, 2, 9000, 10000, 1);
	CHECK(w.candidates(n, 10000) == (std::vector<int32_t>{ 3, 2 }));
	w.says(2, 0, 2, 9500, 10500);	// it holds them no more
	CHECK(w.candidates(n, 10500) == (std::vector<int32_t>{ 3 }));
}

// ... and as another node, node 0, tells of it by its entry in the roster, this node never having heard it
TEST(sources_who_stores_a_shard_is_told)
{
	const Name weights = weights_name(1, 0);
	auto tells = [](World &w, uint64_t now) {
		Datagram d;
		d.from = 0;
		d.stamp = Stamp{ Life{ 1, 5 }, now };
		d.echo = Stamp{ w.peers.ev.life, now - 50 };
		Listing e{ 2, Life{ 1, 7 }, 1, 0, {}, {} };
		e.storage.hold_besides(1);
		d.entries = { e };
		w.hear(d, now);
	};
	World w;
	w.says(3, 1, 2, 150, 200);
	CHECK(w.candidates(weights, 300) == (std::vector<int32_t>{ 3 }));
	const uint64_t changes = w.peers.roster.changes();
	tells(w, 300);
	CHECK(w.candidates(weights, 300) == (std::vector<int32_t>{ 3, 2 }) && w.peers.roster.changes() > changes);
	w.says(2, 0, 2, 350, 400);	// it holds them no more
	CHECK(w.candidates(weights, 400) == (std::vector<int32_t>{ 3 }));
	tells(w, 450);			// (its entry before, told again: the later one stands)
	CHECK(w.candidates(weights, 450) == (std::vector<int32_t>{ 3 }));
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
		const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1 }, now };
		return src.whom(Want{ n }, a, Reading{}, 0, nullptr).x;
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

// A node's counterpart is of the nodes that are there (Sources::counterpart): node 1, the first of shard 1's, takes what
// stage 0 hands on of the first of shard 0's that it does not take as gone and whose entry in the roster has it on
// that shard. Node 0 not known alive for a timeout, while node 1 hears others: of node 2. Node 2 says it is on shard 1
// since: of node 4, which answers
TEST(sources_counterpart_of_those_there)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	const auto own = [&](uint64_t now) {
		w.peers.take_changed(now);	// (who is gone is brought up as a node settles: Node::ask)
		const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1 }, now };
		return src.counterpart(n);
	};
	CHECK(own(100) == 0);
	w.says(2, 0, 3, 150, 200);
	CHECK(own(300) == 0);	// (not gone yet)
	for (uint64_t t = 200 + T / 8; t <= T + 200; t += T / 8)
		w.says(2, 0, 3, t - 50, t);
	CHECK(w.peers.ev.gone(0, T + 300) && !w.peers.ev.gone(2, T + 300) && own(T + 300) == 2);
	w.says(4, 0, 3, T + 240, T + 290);
	w.says(2, 1, 3, T + 250, T + 300);
	CHECK(w.graph.on(2, 1) && own(T + 400) == 4);
	// on no shard, it has none
	const Sources off{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ T + 400, -1 }, T + 400 };
	CHECK(off.counterpart(n) == -1);
}

// A value wanted to fill its stage's log (Want::peer) is asked of the stage's nodes alone: node 1, on stage 1, takes what
// stage 0 hands on of stage 0's nodes and of its own stage's for a step of its own, and of its own stage's alone for its
// log. And how far its stage's nodes say their logs are put (Far::most): none while none of them says anything of the lane;
// then the most of those that answer, whatever a node of another stage says
TEST(sources_a_logs_value_is_of_the_stages_nodes)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	const Reading rd{ &w.request };
	const auto src = [&](uint64_t now) {
		return Sources{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1 }, now };
	};
	Want fill{ n };
	fill.peer = true;
	CHECK(src(100).candidates(Want{ n }, rd) == (std::vector<int32_t>{ 0, 2, 4, 6, 3, 5, 7 }));
	CHECK(src(100).candidates(fill, rd) == (std::vector<int32_t>{ 3, 5, 7 }));
	CHECK(w.far(100).most(1) == NONE);
	w.log_to = 5;
	w.says(3, 1, 5, 150, 200);
	CHECK(w.far(210).most(1) == 5);
	w.log_to = 9;
	w.says(5, 1, 9, 250, 300);
	w.log_to = 12;
	w.says(2, 0, 12, 350, 400);	// (of stage 0)
	CHECK(w.far(410).most(1) == 9 && w.far(410).most(0) == 12);
}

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
		CHECK(f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), 0), 6, Life{ 1, 6 }, 550, whole, false, ms_ns(4), began) && !whole && !a.still);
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
		CHECK(!f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), 0), 6, Life{ 2, 6 }, 555, whole, false, ms_ns(4), began) && !a.still);
		says(6, 10 + 6 * apart, true, 0, 2);
		CHECK(!a.still);
		says(6, 10 + 7 * apart, true, 0, 2);
		CHECK(a.still);
		// one passed that gives again is in the turn again; another node's piece does not take the ask from the one asked
		a.still = false;
		a.passed = { 4 };
		CHECK(f.take(piece_at(n, std::vector<char>(3 * piece_bytes, 'x'), piece_bytes), 4, Life{ 1, 4 }, 560, whole, false, ms_ns(4), began) && a.passed.empty() && a.from == 6);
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

// Of whom a value is asked that no node is known to hold: its counterpart, though it was never heard and another answers.
// Once that one is taken as absent, the one that stands in for it, never heard either, is there by the roster alone: one
// that answers and is to make the value is asked before it, be it later. Once it answers it is one of those that are to
// make it, by what it says as any other, and of two that are to alike the one asked. Node 1 asks for what stage 0 hands on
// of step 3, of node 0 by the layout
TEST(sources_one_that_stands_in_is_asked_once_it_answers)
{
	for (int32_t cache : { 2, -1 }) {	// (node 4 is to make step 3 next, or in four steps)
		World w(8);
		const Name n = handed_name(w.request, 0, 3);
		Asked a;
		const auto whom = [&](uint64_t now) {
			w.peers.take_changed(now);
			const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1 }, now };
			const Far far = w.far(now);
			return src.whom(Want{ n }, a, Reading{ &w.request }, 0, &far);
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
		CHECK(w.peers.ev.gone(0, gone) && whom(gone) == (Whom{ 4, false, cache == 2 ? Maker::soon : Maker::later }) && a.own == 2 && a.stands_in);
		Datagram d;	// (it computes none yet: it is to begin)
		d.from = 2;
		d.stamp = Stamp{ Life{ 1, 5 }, gone + 10 };
		d.echo = Stamp{ w.peers.ev.life, gone };
		d.self.shard = 0;
		d.self.loaded = true;
		w.hear(d, gone + 10);
		CHECK(whom(gone + 20) == (cache == 2 ? Whom{ 4, false, Maker::soon } : Whom{ 2, false, Maker::later }) && !a.stands_in);
		w.says(2, 0, -1, gone + 25, gone + 30);	// it says where it is: far behind
		CHECK(whom(gone + 40) == (cache == 2 ? Whom{ 4, false, Maker::soon } : Whom{ 2, false, Maker::later }));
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
	f.want(0, 1, std::nullopt);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ a }, Want{ b, 7 }, Want{ c } }) && f.asked.at(b).to == 5);	// (as the second place has it)
	f.want(0, 0, Want{ c });
	f.want(1, 1, Want{ a });
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ b, 7 }, Want{ a } }) && f.asked.at(b).to == 5);
	std::optional<std::vector<char>> whole;
	bool began = false;
	f.take(piece_at(b, std::vector<char>(2 * piece_bytes, 'x'), 0), 5, Life{ 1, 5 }, 10, whole, false, ms_ns(4), began);
	CHECK(!whole && f.coming.count(b) == 1);
	f.want(1, 0, std::nullopt);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }) && f.coming.empty() && !f.asked.count(b) &&
	      f.noted == (std::vector<Name>{ b, b }));
	f.take(piece_at(a, std::vector<char>(4, 'y'), 0), 5, Life{ 1, 5 }, 20, whole, false, ms_ns(4), began);
	CHECK(whole && !f.asked.count(a));
	f.said();
	CHECK(f.asked.count(a) == 1 && f.wants() == (std::vector<Want>{ Want{ c }, Want{ a } }));
	f.groups_are(1);
	f.said();
	CHECK(f.wants() == (std::vector<Want>{ Want{ c } }) && f.asked.size() == 1);
}

// An all-reduce asked for is kept value by value: whatever comes to be held or is let go of, one after another in any order,
// what is wanted of it is what it would be laid out anew; the head's, which gathers parts of other stages, and one in
// slices as well. The sum as long as it is lacked, lazily, and each part it lacks
TEST(sources_an_all_reduce_is_kept_as_it_would_be_laid_out)
{
	struct Run : Owner {
		const RequestId &request;
		std::vector<Need> need;
		std::set<Name> have;
		bool slices;
		Run(const RequestId &request, bool slices) : Owner({}, true), request(request), slices(slices) {}
		void say_wants(const Sources &, const std::vector<int32_t> &) override {}
		bool takes(const Name &) const override { return true; }
		void put(const Name &, std::vector<char> &&) override {}
		Reading reading() const override { return Reading{ &request }; }
		bool holds(const Name &n) const override { return have.count(n) > 0 || (n.slice >= 0 && have.count(unsliced(n)) > 0); }
		std::vector<Need> needs(const Here &) const override { return need; }
		bool sliced(int, uint8_t j, int32_t) const override { return slices && j != head_round; }
	};
	uint32_t draw = 12345;
	const auto one_of = [&](uint32_t n) { return (draw = draw * 1103515245u + 12345u) / 65536u % n; };
	int over = 0, sums = 0;	// how often an all-reduce was over; and its sum wanted
	for (const bool slices : { false, true }) {
		World w(16, 4);		// two stages of four shards, two nodes each; node 1 on shard 1
		Run o(w.request, slices);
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
			const bool anew = k == 0 || one_of(40) == 0;
			const Round &a = o.need[one_of(3)].round;
			std::vector<Name> of{ a.sum, a.parts[one_of(4)], part_name(r, 1, a.round, 3) };
			if (!a.gathered.empty())
				of.push_back(a.gathered[one_of(2)]);
			const Name n = of[one_of((uint32_t)of.size())];
			// a value comes to be held, or goes
			const Name m = slices && a.round != head_round && one_of(3) ? slice_name(n, (int)one_of(4)) : n;
			if (!o.have.erase(m))
				o.have.insert(m);
			for (Need &g : o.need)
				g.holds_up = anew && one_of(2) ? HoldsUp::stopped : g.holds_up;
			const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ now, 1 }, now };
			src.say_wants(o, kept, anew, { m }, {});
			if (o.in.wants() != src.wants(o)) {
				CHECK(false, std::format("after {} changes, in slices {}", k, slices));
				return;
			}
			for (const Wanted::Routed &g : kept.needs)
				over += g.reduce->over;
			// (its own part of the head's made, those it gathers are of no use to it; none of what it holds is)
			for (const Want &x : o.in.wants())
				sums += x.lazy;
			for (const Want &x : o.in.wants())
				CHECK(!o.holds(x.name) && !(o.holds(part_name(r, 1, head_round, 3)) && (x.name.at == 5 || x.name.at == 6) && x.name.kind == Kind::part));
		}
	}
	CHECK(over > 1000 && sums > 1000);
}

// How far the logs are, brought up to what a node at a time says, is asked as by going through them all: the farthest of a
// stage; the first of those that hold a step, from a place on, those whose log has just come to it before those farther;
// the farthest of those that do not hold it yet
TEST(sources_how_far_the_logs_are)
{
	uint32_t draw = 4321;
	const auto one_of = [&](uint32_t n) { return (draw = draw * 1103515245u + 12345u) / 65536u % n; };
	const int stages = 3, nodes = 40;
	Far far(stages, nodes);
	std::vector<std::pair<int, int32_t>> at((size_t)nodes, { -1, NONE });
	for (int k = 0; k < 4000; k++) {
		const int32_t x = (int32_t)one_of(nodes);
		at[(size_t)x] = { (int)one_of(stages + 1) - 1, (int32_t)one_of(9) - 1 };
		far.says(x, at[(size_t)x].first, at[(size_t)x].second);
		const int g = (int)one_of(stages);
		const int32_t step = (int32_t)one_of(9), turn = (int32_t)one_of(nodes), but = (int32_t)one_of(nodes);
		const auto will_do = [&](int32_t y) { return y % 3 != but % 3; };
		int32_t most = NONE;
		std::pair<std::tuple<int, int32_t, int32_t>, int32_t> holder{ { 2, 0, 0 }, -1 };
		std::pair<std::pair<int32_t, int32_t>, int32_t> nearest{ { INT32_MIN, 0 }, -1 };
		for (int32_t y = 0; y < nodes; y++) {
			const auto &[of, to] = at[(size_t)y];
			if (of != g)
				continue;
			most = std::max(most, to);
			if (will_do(y) && to >= step)	// (round: those before the turn, of as far as the step, are last)
				holder = std::min(holder, { { to == step && y < turn, to, y }, y });
			if (will_do(y) && to < step)
				nearest = std::max(nearest, { { to, y }, y });
		}
		CHECK(far.most(g) == most && far.holder(g, step, turn, will_do) == holder.second && far.nearest(g, step, will_do) == nearest.second,
		      std::format("after {} changes", k));
	}
	CHECK(far.most(-1) == NONE && far.nearest(-1, 3, [](int32_t) { return true; }) == -1);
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

// A node this turn is through with is asked no more in it (Sources::whom): the next that holds the value is; then one of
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
		Section &s = d.section;
		s.request = w.request;
		s.rec.cache = 3;
		s.rec.log_to = LogTo{ 3, EMPTY };
		w.peers.ev.own_echo(d);
		w.hear(d, 200);
	}
	w.says(5, 1, 2, 150, 200);
	w.says(3, 1, 2, 150, 200);
	Asked a;
	const auto whom = [&] {
		const Sources src{ 1, w.layout, w.terms, w.switches, w.times, true, w.graph, w.peers, w.net, Here{ 210, 1 }, 210 };
		const Far far = w.far(210);
		return src.whom(Want{ n }, a, Reading{ &w.request }, 0, &far);
	};
	CHECK(whom() == (Whom{ 0, true }));
	a.to = 0;
	a.passed = { 0 };
	const Whom next = whom();
	CHECK(next.taken && (next.x == 2 || next.x == 4));
	a.to = next.x;
	CHECK(whom() == next);	// it stays with the node it asks
	a.passed = { 0, next.x };
	CHECK(whom() == (Whom{ 6 - next.x, true }));
	a.from = 5;
	a.from_life = Life{ 1, 10 };
	CHECK(whom() == (Whom{ 6 - next.x, true }));
	a.passed = { 0, 2, 4 };
	CHECK(whom() == (Whom{ 5, true }));
	a.passed = { 0, 2, 4, 5 };
	const Whom by_name = whom();	// (the last of its candidates: it may hold it and its record not say so)
	CHECK(by_name.x == 3 && !by_name.taken && by_name.named && !by_name.over);
	a.named = *by_name.named;	// asked by name, it is asked so no more in this turn: the turn is over
	CHECK(whom().x == -1 && whom().over);
	a.named = {};
	a.passed = { 0, 2, 3, 4, 5 };
	CHECK(whom().x == -1 && whom().over);
	// the one asked holds it, by its word: it is stayed with, whatever another's record says
	a.passed = {};
	a.to = 5;
	CHECK(whom() == (Whom{ 5, true }));
}

// Who says it holds a value is found, whatever else it says of itself and wherever its log is (Sources::giver): with
// Settings::verify a node that finds none, while one of its candidates says it does, stops. Node 1, on stage 1, lacks what
// stage 0 hands on of step 3. Node 2 has no weights loaded and says its log of stage 0, its home's, is put through
// the step: it is the one asked. To fill its log node 1 takes the value of its own stage's node 3 first, whose log holds it
// as taken; that one passed, or asked for another of its log's values already while fewer give than may, of node 2
TEST(sources_who_says_it_holds_is_found)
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
	Fetch others;
	const auto whom = [&](const Want &want) {
		const Sources src{ 1, w.layout, w.terms, w.switches, w.times, true, w.graph, w.peers, w.net, Here{ 210, 1 }, 210, { &others } };
		const Far far = w.far(210);
		return src.whom(want, a, Reading{ &w.request }, 0, &far);
	};
	CHECK(whom(Want{ n }) == (Whom{ 2, true }));
	says(3, 1, true);
	Want fill{ n };
	fill.peer = true;
	fill.of = Class::bulk;
	CHECK(whom(fill) == (Whom{ 3, true }));
	a.passed = { 3 };
	CHECK(whom(fill) == (Whom{ 2, true }));
	a.passed = {};
	Want other{ sum_name(w.request, 1, 0, 3) };
	other.of = Class::bulk;
	others.say({ other });
	others.asks(others.asked.at(other.name), 3, Class::bulk);
	CHECK(whom(fill) == (Whom{ 2, true }));
	others.asks(others.asked.at(other.name), 2, Class::bulk);
	CHECK(whom(fill) == (Whom{ 3, true }));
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
	const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ 210, 1 }, 210 };
	std::map<int32_t, int> of;
	for (int32_t r = 3; r < 11; r++) {
		Asked a;
		const Want range{ weights_name(1, r) };
		const Whom d = src.whom(range, a, Reading{}, Asking::turn_of(range, src.place()), nullptr);
		CHECK(d.maker == Maker::soon && src.candidates(range, Reading{}).size() == 24);
		of[d.x]++;
	}
	CHECK(of == (std::map<int32_t, int>{ { 7, 2 }, { 23, 2 }, { 25, 2 }, { 41, 2 } }));
}

// Of several that hold what no step waits for, a value wanted anew is asked of the one that is asked for the least of
// those now, whichever of the asker's owners asks: node 1 pulls five ranges of four nodes, one of them two; the first that
// gave a range whole is asked for the next, be it by its number another's turn, and so is one that gives nothing where
// another owner of the asker's has the rest give for its log. One asked for already is stayed with
TEST(sources_the_next_range_is_of_who_gives_the_least)
{
	World w(50);	// shard 1: the odd nodes
	const std::vector<int32_t> there{ 7, 23, 25, 41 };
	for (int32_t x : there)
		w.says(x, 1, 2, 150, 200);
	Fetch weights, log;
	const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ 210, 1 }, 210, { &weights, &log } };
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
			Asked &a = weights.asked.at(n.name);
			weights.asks(a, src.whom(n, a, Reading{}, Asking::turn_of(n, src.place()), nullptr).x, n.of);
			of.push_back(a.to);
		}
		return of;
	};
	const std::vector<int32_t> first = pulls({ 0, 1, 2, 3, 4 });
	CHECK(std::set<int32_t>(first.begin(), first.begin() + 4) == std::set<int32_t>(there.begin(), there.end()) && first[4] == first[0]);
	CHECK(weights.in_bulk().at(first[0]) == 2 && weights.in_bulk().at(first[3]) == 1 && weights.in_bulk().size() == 4);
	// the third came whole
	std::vector<int32_t> next = pulls({ 0, 1, 3, 4, 5 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[3], first[4], first[2] }));
	// all but one give another owner of the asker's
	const Want of_log{ handed_name(w.request, 0, 3) };
	log.say({ of_log, Want{ handed_name(w.request, 0, 4) } });
	pulls({ 0, 1 });
	log.asks(log.asked.begin()->second, first[2], Class::bulk);
	next = pulls({ 0, 1, 6 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[3] }));
	log.asks(log.asked.begin()->second, first[2], Class::step);	// (what a step waits for says nothing of it)
	log.asks(log.asked.rbegin()->second, first[3], Class::bulk);
	pulls({ 0, 1 });
	next = pulls({ 0, 1, 8 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[2] }));
}

// ... and of no more nodes at once than the link down takes links up: of the nine that hold a shard five are asked, each
// for two ranges; one that gave a range whole is asked for the next, and not a sixth. Five that hold it not do not keep it
// from those that do
TEST(sources_ranges_are_asked_of_as_many_as_the_link_down_takes)
{
	World w(50);
	for (int32_t x = 3; x < 21; x += 2)
		w.says(x, 1, 2, 150, 200);
	Fetch weights, log;
	const Sources src{ 1, w.layout, w.terms, w.switches, w.times, false, w.graph, w.peers, w.net, Here{ 210, 1 }, 210, { &weights, &log } };
	const auto pulls = [&](int32_t from) {
		std::vector<Want> ws;
		for (int32_t r = from; r < from + 10; r++) {
			ws.push_back(Want{ weights_name(1, r) });
			ws.back().of = Class::bulk;
		}
		weights.say(ws);
		for (const Want &n : ws) {
			Asked &a = weights.asked.at(n.name);
			weights.asks(a, src.whom(n, a, Reading{}, Asking::turn_of(n, src.place()), nullptr).x, n.of);
		}
		return weights.in_bulk();
	};
	const std::map<int32_t, int> of = pulls(0);
	CHECK(w.terms.link.givers_at_once() == 5 && of.size() == 5 && std::all_of(of.begin(), of.end(), [](const auto &kv) { return kv.second == 2; }));
	for (int32_t from = 1; from < 8; from++)
		CHECK(pulls(from) == of);
	std::vector<Want> values;
	for (int32_t k = 0; k < 5; k++)
		values.push_back(Want{ handed_name(w.request, 0, k) });
	log.say(values);
	int32_t x = 31;
	for (auto &[n, a] : log.asked)
		log.asks(a, x += 2, Class::bulk);
	weights.say(std::vector<Want>{});
	Want first{ weights_name(1, 0) };
	first.of = Class::bulk;
	weights.say({ first });
	const int32_t giver = src.whom(first, weights.asked.at(first.name), Reading{}, 0, nullptr).x;
	CHECK(giver >= 3 && giver < 21);
}
