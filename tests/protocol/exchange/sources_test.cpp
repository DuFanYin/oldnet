// Tests of when a value a node lacks is gone (protocol/exchange/sources.h, Sources::gone): once every node it believes
// that could give it has answered, after it began to ask and in the attempt it follows, that it holds the value not and
// is not yet to make it. An answer older than the ask, one of another attempt, a node not heard, or one that is yet to
// make the value each keeps it from gone; a node taken as absent is not waited for; and a value whose shard has no
// believed node on it is not gone while the attempt starts before its step: a node sent there makes it. And of whom a
// shard's weights and its checkpoints are asked (Sources::candidates): of a node whose storage holds them besides the
// layout's, too, wherever it is, as its entry in the roster says, told by itself or by another of one this node never heard.
#include "protocol/evidence/peers.h"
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
	explicit World(int N = 4) : layout(block_layout(2, 1, N, 1)), terms(terms_of_layout()), graph(layout, terms), peers(1, layout, terms, times, graph), request{ N, 1 }
	{
		told.admission = Admission{ 1, request };
		told.attempt = Attempt{ 1, EMPTY };
		told.watermark = 2;
		told.collected = 2;
		own.attempt = told.attempt;
		own.cache = 2;
		peers.lanes.push_back(Peers::Lane{ &told, &own, &terms.request });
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
		return src.gone(Want{ n }, Reading{ 0, &told, 1 }, since);
	}
	std::vector<int32_t> candidates(const Name &n, uint64_t now) const
	{
		const Sources src{ 1, layout, terms, switches, times, false, graph, peers, const_cast<Net &>(net), Here{ now, 1, false }, now };
		return src.candidates(Want{ n }, Reading{ -1, &told, 1 });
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
	const Reading rd{ 0, &w.told, 1 };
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
