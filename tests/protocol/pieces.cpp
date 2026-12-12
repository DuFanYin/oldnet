// The protocol's tests (main.cpp): values in pieces, pulled by what came of them (R4), rule L by its evidence's
// reach, a shard's pushing shared by kind, a node made ready asking for its neighbours' records, and partial sums
// across access switches.
#include "tests/protocol/harness.h"

namespace {

// the K_PULLs a node sent, to whom
std::vector<std::pair<int, std::vector<Want>>> pulls_of(const FakeIo &io)
{
	std::vector<std::pair<int, std::vector<Want>>> v;
	for (const auto &[x, m] : io.out)
		if (m.h.type == K_PULL) {
			std::vector<Want> w;
			CHECK(unpack_wants(m.data, w));
			v.push_back({ x, w });
		}
	return v;
}

// the names of the REC_NO records a node sent to x
std::vector<Name> said_to(const FakeIo &io, int x)
{
	std::vector<Name> all;
	for (const auto &[y, m] : io.out)
		if (y == x && m.h.type == K_RECORD && why_of(m) == REC_NO) {
			Record r;
			std::vector<Name> names;
			CHECK(unpack_record(m.data, r, names));
			all.insert(all.end(), names.begin(), names.end());
		}
	return all;
}

// a value or one of its pieces as node src sends it, of request 1 in attempt 1
Msg value_from(const Name &n, std::vector<char> data, int src)
{
	Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(v.h, n);
	v.h.attempt = make_attempt(1, -1);
	v.h.src = src;
	v.data = std::move(data);
	return v;
}

// a pull by node src of request 1, its node having waited `waited` ms (-1: not said)
Msg pull_from(const std::vector<Want> &w, int src, int waited)
{
	Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	m.h.attempt = make_attempt(1, -1);
	m.h.src = src;
	m.h.aux = waited + 1;
	m.data = pack_wants(w);
	return m;
}

Want want(const Name &n, uint16_t how)
{
	Want w;
	w.name = n;
	w.how = how;
	return w;
}

// 2 stages of P shards (2 unless said), 4P nodes (node x on shard x mod 2P), the node under test node 4 (shard 0,
// stage 0, when P is 2), values in pieces of 2 bytes; request 1 begun (node 4 computes its step 0), then nodes 0, 1
// and 5 told ready, with request 1 usable at step -1
struct Bed {
	Layout lay;
	FakeIo io;
	std::unique_ptr<NodeProtocol> n;
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	explicit Bed(int self = 4, std::vector<int> leaf = {}, int P = 2)
	{
		lay = layout_of(2, P, 4 * P, 2, 0);
		lay.set.guard = false;
		lay.set.datagram_max = 2;
		if (!leaf.empty())
			lay.leaf = leaf;
		n = std::make_unique<NodeProtocol>(lay, self, io);
		n->start(1 * S, 1, lay.stores[self]);
		n->loaded(1 * S + 1, n->load_epoch, true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.have = { 70 };
		n->message(++t, request_msg(q, make_attempt(1, -1), 8));
		for (int x : { 0, 1, 5 })
			if (x != self)
				told(x, x % lay.S, true);
	}
	void told(int x, int shard, bool usable, int32_t done = -1)
	{
		Record r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests.push_back(Said{ 1, make_attempt(1, -1), done, usable });
		n->message(++t, record_msg(r, x));
	}
	// node x's answer to a question: of each of the names, that it has it (NAME_HAVE) or that it is on its way
	// (NAME_COMING, for aux - 1 ms more at most)
	void said(int x, const std::vector<Name> &names, uint8_t bits, int aux)
	{
		Record r;
		r.shard = x % lay.S;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests.push_back(Said{ 1, make_attempt(1, -1), -1, true });
		std::vector<Name> ns = names;
		for (Name &nm : ns)
			nm.kind |= bits;
		Msg m = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
		m.h.flags = REC_NO;
		m.h.src = x;
		m.h.attempt = make_attempt(1, -1);
		m.h.aux = aux;
		m.data = pack_record(r, ns);
		n->message(++t, std::move(m));
	}
	RequestState &c() { return n->requests.at(1); }
};

} // namespace

// A value larger than a datagram goes in pieces of datagram_max, put together whatever order they come in and
// from whichever nodes; pieces that do not fit are not taken; the missing ones are wanted by a bitmap
void test_pieces()
{
	Msg m = make_msg((uint16_t)K_VALUE, 7, 3, 0, 8);
	m.h.src = 2;
	m.h.to = 5;
	m.h.attempt = 9;
	m.data.resize(250);
	for (size_t i = 0; i < m.data.size(); i++)
		m.data[i] = (char)i;
	CHECK(pieces_of(Msg(m), 250).size() == 1 && pieces_of(Msg(m), 250)[0].h.part == 0);
	const std::vector<Msg> ps = pieces_of(Msg(m), 100);
	CHECK(ps.size() == 3 && ps[0].h.part == (3u << 16) && ps[2].h.part == (3u << 16 | 2) && ps[2].data.size() == 50);
	CHECK(ps[1].h.req_id == 7 && ps[1].h.src == 2 && ps[1].data[0] == 100);
	CHECK(pieces_in(250, 100) == 3 && pieces_in(100, 100) == 1 && pieces_in(101, 100) == 2);
	{	// out of order, from two nodes, one twice
		Coming k;
		CHECK(k.add(10, 2, ps[2], 100) == Coming::NEW && k.add(11, 3, ps[0], 100) == Coming::NEW);
		CHECK(k.add(12, 3, ps[0], 100) == Coming::AGAIN && k.missing == 1 && k.bytes == 150 && k.last == 12);
		CHECK(k.from == (std::map<int, int>{ { 2, 2 }, { 3, 0 } }));
		const Want w = k.want(Name{ V_PARTIAL, 1, 4, 3 });
		CHECK(w.how == WANT_THESE && w.count == 3 && w.pieces == std::vector<uint8_t>{ 2 } && !w.wants(0) && w.wants(1) && !w.wants(2));
		const std::vector<Msg> only = pieces_of(Msg(m), 100, &w);	// the ones wanted alone
		CHECK(only.size() == 1 && only[0].h.part == (3u << 16 | 1));
		CHECK(k.add(13, 2, only[0], 100) == Coming::WHOLE && k.missing == 0 && k.whole() == m.data);
	}
	{	// lost: missing before a piece that came after it from each node it came from; else maybe on its way
		Coming k;
		CHECK(k.add(1, 2, ps[0], 100) == Coming::NEW && k.lost() == 0 && !k.lost(1) && !k.lost(2));
		CHECK(k.add(2, 3, ps[2], 100) == Coming::NEW && k.lost() == 0 && !k.lost(1));	// node 2 has not passed it
		CHECK(k.add(3, 2, ps[2], 100) == Coming::AGAIN && k.lost() == 1 && k.lost(1) && !k.lost(0) && !k.lost(2));
		Coming k2;
		CHECK(k2.add(1, 2, ps[1], 100) == Coming::NEW && k2.lost() == 1 && k2.lost(0) && !k2.lost(1) && !k2.lost(2));
		const Name n{ V_PARTIAL, 1, 4, 3 };
		CHECK(k2.want(n, true).wants(0) && !k2.want(n, true).wants(2) && k2.want(n).wants(0) && k2.want(n).wants(2));
	}
	{	// pieces that do not fit: of another count, beyond it, a middle piece short, one more than max, a count of 1
		Coming k;
		CHECK(k.add(1, 2, ps[0], 100) == Coming::NEW);
		Msg other = ps[1], beyond = ps[1], alone = ps[1];
		other.h.part = 4u << 16 | 1;
		beyond.h.part = 3u << 16 | 3;
		alone.h.part = 1u << 16;
		CHECK(k.add(2, 2, other, 100) == Coming::WRONG && k.add(3, 2, beyond, 100) == Coming::WRONG);
		CHECK(k.add(4, 2, alone, 100) == Coming::WRONG);
		Msg shorter = ps[1];
		shorter.data.resize(90);
		CHECK(k.add(5, 2, shorter, 100) == Coming::WRONG && k.add(6, 2, ps[1], 99) == Coming::WRONG && k.missing == 2);
	}
	{	// the wants on the wire; names alone are questions
		Want a = want(Name{ V_HIDDEN, 0, 1, 7 }, WANT_ALL), b;
		b.name = Name{ V_PARTIAL, 2, 3, 7 };
		b.how = WANT_THESE;
		b.count = 11;
		b.pieces = { 0x81, 0x04 };
		std::vector<Want> got;
		CHECK(unpack_wants(pack_wants({ a, b }), got) && got.size() == 2 && got[0].how == WANT_ALL && got[0].name == a.name);
		CHECK(got[1].how == WANT_THESE && got[1].count == 11 && got[1].pieces == b.pieces && got[1].wants(0) && got[1].wants(7) &&
		      got[1].wants(10) && !got[1].wants(1) && !got[1].wants(11));
		CHECK(unpack_wants(pack_names({ a.name }), got) && got.size() == 1 && got[0].how == WANT_ASK && got[0].name == a.name);
		std::vector<char> bad = pack_wants({ a });
		bad[6] = 3;	// no such how
		CHECK(!unpack_wants(bad, got));
	}
	{	// a node: its partial sum multicast in pieces of datagram_max; the other shard's put together
		Bed b;
		RequestState &c = b.c();
		CHECK(c.computing.on && c.computing.step == 0);
		b.n->partial_out(++b.t, b.n->load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		// node 0 pushes shard 0's partial sums (the lowest-numbered usable): node 4 does not
		CHECK(b.io.mc.empty() && b.n->counts.pushed == 0);
		const Name a1{ V_PARTIAL, 0, 1, 0 };
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1 }, 5), 2);
		b.n->message(++b.t, Msg(vs[1]));
		CHECK(b.io.adds.empty() && c.kept.coming.count(a1) && b.n->t_link == b.t);
		b.n->message(++b.t, Msg(vs[1]));
		CHECK(b.n->counts.pieces_again == 1);
		b.n->message(++b.t, Msg(vs[0]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials == (std::vector<std::vector<char>>{ { 3, 1, 1 }, { 4, 1, 1 } }));
		CHECK(b.n->counts.pieces_whole == 1 && c.kept.coming.empty());
	}
	{	// node 0, the pusher: its partial sum multicast, in pieces
		Bed b(0);
		b.told(4, 0, true);
		RequestState &c = b.c();
		b.n->partial_out(++b.t, b.n->load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		CHECK(b.io.mc.size() == 2 && b.io.mc[0].data == (std::vector<char>{ 3, 1 }) && b.io.mc[1].data == std::vector<char>{ 1 });
		CHECK(b.io.mc[1].h.part == (2u << 16 | 1) && b.n->counts.pushed == 1 && b.n->counts.pushed_bytes == 3);
	}
}

// R4 by what came: a missing piece that a later one came after is lost, and pulled at once, it alone; the missing
// pieces after every one that came are pulled once the link has been quiet for quiet_ms (until then they may be on
// their way), by a bitmap, from one node (the one its pieces came from first), and from the next when that one
// gave none; a value of which nothing came is asked about, and its pieces pulled from one node that said it has
// it, not before one that said it is on its way could have sent it; none of it came after quiet_ms and as long as
// that node's answer took, from that node once more, and from the next once none came for as long as a value not
// begun to come is waited for (wait_in_ms) and as its answer took. A value coming ahead of being waited for is
// pulled the same way: a piece of it known lost, at once.
void test_pulls_by_piece()
{
	const Name a1{ V_PARTIAL, 0, 1, 0 };
	const uint64_t q = 20 * MS;
	{
		Bed b;
		RequestState &c = b.c();
		b.n->partial_out(++b.t, b.n->load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1 }, 5), 2);
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[0]));
		CHECK(pulls_of(b.io).empty());
		b.io.out.clear();
		b.n->tick(t1 + q - 1);		// pieces came lately: the rest may be on their way
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + q);
		auto p = pulls_of(b.io);	// the missing piece, from node 5 (it sent pieces of it), it alone
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_THESE);
		CHECK(p[0].second[0].name == a1 && p[0].second[0].wants(1) && !p[0].second[0].wants(0));
		CHECK(b.n->counts.pulled_pieces == 1 && b.n->counts.asked == 0);
		b.io.out.clear();
		b.n->tick(t1 + q + q - 1);	// pulled lately
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + q + q);		// none came from node 5: from node 1
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second[0].how == WANT_THESE && p[0].second[0].wants(1));
		b.n->message(t1 + q + q + 1, Msg(vs[1]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials[1] == (std::vector<char>{ 4, 1, 1 }));
	}
	{	// a piece came after one missing: that one is lost, pulled at once; the one after may be on its way
		Bed b;
		RequestState &c = b.c();
		b.n->partial_out(++b.t, b.n->load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1, 1, 1 });
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1, 1, 1 }, 5), 2);
		CHECK(vs.size() == 3);
		b.io.out.clear();
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[1]));
		auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_THESE);
		CHECK(p[0].second[0].wants(0) && !p[0].second[0].wants(1) && !p[0].second[0].wants(2));
		CHECK(b.n->counts.pulled_pieces == 1 && b.n->counts.asked == 0);
		b.io.out.clear();
		b.n->message(t1 + 1, Msg(vs[2]));	// none lost but piece 0, pulled lately
		b.n->tick(t1 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->message(t1 + q, Msg(vs[0]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials[1] == (std::vector<char>{ 4, 1, 1, 1, 1 }));
	}
	{	// nothing came: asked about once the link is quiet; one says it has it, one that it is on its way
		Bed b;
		b.told(1, 1, true);
		RequestState &c = b.c();
		b.io.out.clear();
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		b.n->tick(t0 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t0 + q);
		auto p = pulls_of(b.io);	// a question, to the nodes near by that can have it: shard 1's (and 0's, its own)
		CHECK(p.size() >= 2 && b.n->counts.asked == p.size());
		for (const auto &[x, w] : p)
			CHECK(w.size() == 1 && w[0].how == WANT_ASK && w[0].name == a1);
		b.t = t0 + q + 30 * MS - 1;	// the answers 30 ms after the questions
		b.said(5, { a1 }, NAME_HAVE, 1);
		b.said(1, { a1 }, NAME_COMING, 51);	// node 1 (it pushes shard 1's partial sums): on its way, for 50 ms more at most
		CHECK(c.wait.no.at(a1).at(1) == COMING && c.wait.no.at(a1).at(5) == HAS);
		b.io.out.clear();
		const uint64_t t2 = b.t;
		b.t = t2 + 40 * MS;
		b.said(5, { a1 }, NAME_HAVE, 1);	// a record of node 5's not pulled for: no answer's time
		CHECK(c.wait.answered_in.at(5) == 30 * MS);
		b.n->tick(t2 + 50 * MS + q - 10);	// node 1's may still come
		CHECK(pulls_of(b.io).empty());
		const uint64_t t3 = t2 + 50 * MS + q + 1;
		b.n->tick(t3);	// all of it, from node 5: it has it, and does not push shard 1's
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
		// none of it came after quiet_ms and as long as node 5's answer took: the pull may have been lost, from
		// node 5 once more
		b.io.out.clear();
		const uint64_t t4 = t3 + q + 30 * MS;
		b.n->tick(t4 - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t4);
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
		// none after that either: node 5 gone, or busy with what it sends before; from node 1 once it is as late
		// as a value not begun to come
		b.io.out.clear();
		const uint64_t in = b.lay.ns(b.lay.set.wait_in_ms) + 30 * MS;
		b.n->tick(t4 + q + 30 * MS);
		b.n->tick(t4 + in - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t4 + in);
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
	}
	{	// node 6 (stage 1) waits for H(0, 0); H(0, 1) comes ahead, its first piece lost
		Bed b(6);
		RequestState &c = b.c();
		const Name h0{ V_HIDDEN, 0, 0, 0 }, h1{ V_HIDDEN, 0, 0, 1 };
		CHECK(std::count(c.wait.block.begin(), c.wait.block.end(), h0) == 1 && !std::count(c.wait.block.begin(), c.wait.block.end(), h1));
		const std::vector<Msg> vs = pieces_of(value_from(h1, { 1, 2, 3, 4, 5, 6 }, 4), 2);
		b.io.out.clear();
		b.n->message(++b.t, Msg(vs[1]));
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 4 && p[0].second.size() == 1 && p[0].second[0].name == h1 && p[0].second[0].wants(0) && !p[0].second[0].wants(2));
	}
}

// What a stage hands on, pushed in pieces to two nodes of the next stage: the first piece to each first, saying when
// the rest to it will have left this node's link up (to the second, later); then the rest to each in turn. A node
// that has such a piece takes the rest as on its way until then: it is not pulled before that time and quiet_ms
// more, though the link is quiet, and is after.
void test_push_in_turn()
{
	const uint64_t q = 20 * MS;
	{
		Bed b;	// node 4 pushes what shard 0 hands on (the highest-numbered of nodes 0 and 4)
		b.lay.set.link_mbit = 1;	// a piece's time on the link: about half a millisecond
		b.told(2, 2, true);
		b.told(6, 2, true);
		RequestState &c = b.c();
		b.io.out.clear();
		Done d;
		d.hidden = { 1, 2, 3 };
		b.n->done(++b.t, b.n->load_epoch, 1, c.state.version, 0, std::move(d));
		std::vector<std::pair<int, Msg>> v;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == K_VALUE)
				v.push_back({ x, m });
		const uint32_t k = (uint32_t)v.size() / 2;	// its pieces
		CHECK(k >= 3 && v.size() == 2 * k && b.n->counts.pushed == 2);
		CHECK(v[0].first == 2 && v[1].first == 6 && v[0].second.h.part == k << 16 && v[1].second.h.part == k << 16);
		CHECK(v[0].second.h.aux > 1 && v[1].second.h.aux > v[0].second.h.aux);
		for (uint32_t i = 1; i < k; i++)
			CHECK(v[1 + i].first == 2 && v[1 + i].second.h.part == (k << 16 | i) && v[k + i].first == 6 && v[k + i].second.h.part == (k << 16 | i));
	}
	{	// node 6 (shard 2, stage 1) waits for stage 0's step 0: its first piece, the rest on its way for 50 ms more
		Bed b(6);
		RequestState &c = b.c();
		const Name h{ V_HIDDEN, 0, 0, 0 };
		CHECK(!c.computing.on && std::count(c.wait.block.begin(), c.wait.block.end(), h) == 1);
		std::vector<Msg> vs = pieces_of(value_from(h, { 1, 2, 3, 4, 5, 6 }, 4), 2);
		vs[0].h.aux = 51;
		b.io.out.clear();
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[0]));
		b.n->tick(t1 + q + 1);		// the link quiet: the rest not taken for lost
		b.n->tick(t1 + 50 * MS + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + 50 * MS + q);
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 4 && p[0].second.size() == 1 && p[0].second[0].how == WANT_THESE && p[0].second[0].name == h);
		CHECK(!p[0].second[0].wants(0) && p[0].second[0].wants(1) && p[0].second[0].wants(2));
	}
}

// Partial sums of one all-reduce pulled whole go to one node in one pull when a node known to have one of them has
// another (it gives their sum once for all of them, when it has it): 2 stages of 3 shards; node 6 (shard 0) waits
// for shard 1's and shard 2's partial sums; node 8 says it has both, node 7 shard 2's alone
void test_pull_grouped()
{
	const uint64_t q = 20 * MS;
	Bed b(6, {}, 3);
	for (int x : { 2, 7, 8 })
		b.told(x, x % 6, true);
	RequestState &c = b.c();
	CHECK(c.computing.on && c.computing.step == 0);
	const Name a1{ V_PARTIAL, 0, 1, 0 }, a2{ V_PARTIAL, 0, 2, 0 };
	const uint64_t t0 = b.t + 1;
	b.n->partial_out(t0, b.n->load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
	b.n->tick(t0 + q);	// asked about
	b.t = t0 + q + 1 * MS;
	b.said(8, { a1, a2 }, NAME_HAVE, 1);
	b.said(7, { a2 }, NAME_HAVE, 1);
	b.io.out.clear();
	b.n->tick(b.t + q);
	const auto p = pulls_of(b.io);
	CHECK(p.size() == 1 && p[0].first == 8 && p[0].second.size() == 2);
	for (const Want &w : p.empty() ? std::vector<Want>{} : p[0].second)
		CHECK(w.how == WANT_ALL && (w.name == a1 || w.name == a2));
}

// The node pulled from: a value larger than a datagram asked about is said to be here, not given; one wanted all,
// or by piece, is given, the pieces wanted alone; one on its way (not yet off this node's link up) is said to be
// coming, not sent again
void test_give_by_piece()
{
	Bed b(5);
	RequestState &c = b.c();
	b.n->partial_out(++b.t, b.n->load_epoch, 1, c.state.version, 0, 0, { 4, 1, 1 });	// node 5: shard 1's, not pushed
	const Name a1{ V_PARTIAL, 0, 1, 0 };
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ASK) }, 4, 0));
	const Name have{ (uint8_t)(V_PARTIAL | NAME_HAVE), 0, 1, 0 }, coming{ (uint8_t)(V_PARTIAL | NAME_COMING), 0, 1, 0 };
	CHECK(b.io.out.size() == 1 && said_to(b.io, 4) == std::vector<Name>(1, have));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));
	CHECK(b.io.out.size() == 2 && b.io.out[0].first == 4 && b.io.out[0].second.h.part == (2u << 16) &&
	      b.io.out[1].second.data == std::vector<char>{ 1 } && b.n->counts.answered == 1 && b.n->counts.answered_bytes == 3);
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));	// what it sent has not left its link yet
	CHECK(said_to(b.io, 4) == std::vector<Name>(1, coming));
	Want these = want(a1, WANT_THESE);
	these.count = 2;
	these.pieces = { 2 };
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && b.io.out[0].first == 0 && b.io.out[0].second.h.part == (2u << 16 | 1));
	CHECK(b.n->counts.repaired == 1 && b.n->counts.repaired_bytes == 1);
	// shard 0's partial sum in, the sum made: node 5's own partial sum is kept with it; the pieces of it wanted
	// are given as pieces of it, not the sum whole; wanted whole, the sum (it stands for both)
	for (Msg &p : pieces_of(value_from(Name{ V_PARTIAL, 0, 0, 0 }, { 3, 1, 1 }, 4), 2))
		b.n->message(++b.t, std::move(p));
	b.io.give_sums(*b.n, ++b.t);
	const Name s{ V_SUM, 0, 0, 0 };
	CHECK(c.kept.vals.count(s) && c.kept.vals.count(a1) && c.computing.allreduces_done == 1);
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && value_name(b.io.out[0].second.h) == a1 && b.io.out[0].second.h.part == (2u << 16 | 1));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 1, 0));
	CHECK(!b.io.out.empty() && value_name(b.io.out[0].second.h) == s);
}

// Rule L by its evidence's reach: a node that does not push shard 0's partial sums (node 4: node 0 does), pulled
// whole a partial sum it made long before by node 1 that waited since before then, pushes to node 1 alone for two
// poll periods; to every node that takes them (a multicast) once most of them did so. A pull by a node that began to
// wait after the value should have come, by piece, or a question about a value larger than a datagram, is no
// evidence.
void test_rule_l_reach()
{
	Bed b;
	b.told(0, 0, true);
	RequestState &c = b.c();
	const Name a0{ V_PARTIAL, 0, 0, 0 };
	b.n->partial_out(++b.t, b.n->load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
	const uint64_t born = b.t;
	CHECK(b.io.mc.empty() && !b.n->pushes_by_record(c));
	const uint64_t due = born + b.lay.ns(b.lay.set.trip_ms) + 1 * MS;
	b.n->message(due, pull_from({ want(a0, WANT_ALL) }, 1, 0));		// began to wait later
	b.n->message(due + 1, pull_from({ want(a0, WANT_ASK) }, 1, 100));	// a question: answered, no evidence
	Want these = want(a0, WANT_THESE);
	these.count = 2;
	these.pieces = { 1 };
	b.n->message(due + 2, pull_from({ these }, 1, 100));			// it had pieces of it
	CHECK(b.n->counts.rule_l_times == 0 && c.kept.push_to.empty());
	b.n->message(due + 3, pull_from({ want(a0, WANT_ALL) }, 1, 100));	// waited since before it was made
	CHECK(b.n->counts.rule_l_times == 1 && c.kept.push_to.size() == 1 && c.kept.push_to.at(1) == due + 3 + 2 * S);
	// the next all-reduce: node 4 pushes its partial sum to node 1 alone
	b.io.give_sums(*b.n, due + 4);
	b.io.out.clear();
	b.n->message(due + 5, value_from(Name{ V_PARTIAL, 0, 1, 0 }, { 4, 1 }, 1));
	b.io.give_sums(*b.n, due + 6);
	b.io.out.clear();
	b.n->partial_out(due + 7, b.n->load_epoch, 1, c.state.version, 0, 1, { 5, 1, 1 });
	CHECK(b.io.mc.empty() && b.n->counts.pushed_rule_l == 1 && b.n->counts.pushed_rule_l_all == 0);
	CHECK(b.io.out.size() == 2 && b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[0].second.h.type == K_VALUE);
	// node 5 too: most of those that take it (nodes 1 and 5): multicast, as the pusher's
	const Name a01{ V_PARTIAL, 1, 0, 0 };
	b.n->message(due + 8 + 2 * b.lay.ns(b.lay.set.trip_ms), pull_from({ want(a01, WANT_ALL) }, 5, 1000));
	CHECK(b.n->counts.rule_l_times == 2);
	b.io.give_sums(*b.n, due + 9 * S / 1000);
	b.n->message(due + 10 * S / 1000, value_from(Name{ V_PARTIAL, 1, 1, 0 }, { 6, 1 }, 1));
	b.io.give_sums(*b.n, due + 11 * S / 1000);
	b.n->partial_out(due + 12 * S / 1000, b.n->load_epoch, 1, c.state.version, 0, 2, { 7, 1, 1 });
	CHECK(b.io.mc.size() == 2 && b.n->counts.pushed_rule_l_all == 1);
}

// A shard's pushing shared by kind: of its usable nodes by the records, the lowest-numbered pushes its partial sums
// and tokens, the highest-numbered what its stage hands on and its checkpoints; one alone, everything; one more than
// a step short of the farthest does not count
void test_push_by_kind()
{
	Bed b;	// nodes 0, 1 and 5 told usable
	RequestState &c = b.c();
	NodeProtocol &n = *b.n;
	CHECK(!n.pushes_by_record(c, 4, false) && n.pushes_by_record(c, 4, true) && n.pushes_by_record(c, 0, false) && !n.pushes_by_record(c, 0, true));
	CHECK(n.pushes_by_record(c, 1, false) && !n.pushes_by_record(c, 1, true) && n.pushes_by_record(c, 5, true) && !n.pushes_by_record(c, 5, false));
	CHECK(!n.pushes_by_record(c));
	b.told(5, 1, true, 3);
	b.told(1, 1, true, 1);	// node 1, told after node 5, more than a step short of it (catching up): node 5 pushes
				// everything of shard 1
	CHECK(!n.pushes_by_record(c, 1, false) && !n.pushes_by_record(c, 1, true) && n.pushes_by_record(c, 5, false) && n.pushes_by_record(c, 5, true));
	b.told(5, 1, true, 6);	// node 5 told later: node 1 may have gone on since its record, which is not taken as behind
	CHECK(n.pushes_by_record(c, 1, false) && !n.pushes_by_record(c, 1, true) && n.pushes_by_record(c, 5, true) && !n.pushes_by_record(c, 5, false));
	b.told(1, 1, true, 5);	// a step short, as records are when the nodes go together: the kinds shared still
	CHECK(n.pushes_by_record(c, 1, false) && !n.pushes_by_record(c, 1, true) && n.pushes_by_record(c, 5, true) && !n.pushes_by_record(c, 5, false));
	// of this node's shard: node 0 told the step this node had then; this node three steps farther since, node 0
	// counts all the same (the records of nodes that go together are short of what they have done since)
	c.state.done = 5;
	b.told(0, 0, true, 5);
	c.state.done = 8;
	CHECK(!n.pushes_by_record(c) && n.pushes_by_record(c, 4, true) && n.pushes_by_record(c, 0, false) && !n.pushes_by_record(c, 0, true));
	b.told(0, 0, true, 6);	// told when this node was two farther: node 0 behind, node 4 pushes everything of shard 0
	CHECK(n.pushes_by_record(c) && n.pushes_by_record(c, 4, true) && !n.pushes_by_record(c, 0, false));
	b.told(0, 0, true, 10);	// told two farther than this node: node 4 behind, node 0 pushes everything
	CHECK(!n.pushes_by_record(c) && !n.pushes_by_record(c, 4, true) && n.pushes_by_record(c, 0, false) && n.pushes_by_record(c, 0, true));
	c.state.done = 9;	// a step short now: the kinds shared again
	CHECK(!n.pushes_by_record(c) && n.pushes_by_record(c, 4, true));
	b.told(0, 0, false);	// node 0's state not usable: node 4 pushes everything of shard 0
	CHECK(n.pushes_by_record(c, 4, false) && n.pushes_by_record(c, 4, true) && n.pushes_by_record(c));
	b.told(5, 1, false);	// shard 1: node 1 alone
	CHECK(n.pushes_by_record(c, 1, false) && n.pushes_by_record(c, 1, true));
}

// A node made ready tells its neighbours that it is (REC_READY); each answers at once with its record and the
// records it has of the nodes on the ready node's neighbouring shards (REC_OF, step 1); the ready node tells its
// record to those it did not have
void test_ready_asks()
{
	Bed b(1);	// node 1, shard 1: told nodes 0 and 5
	b.lay.set.datagram_max = 1200;
	b.io.out.clear();
	Record r;
	r.shard = 3;
	r.ready = true;
	r.version = 2u << 20;
	r.counter = 1;
	b.n->message(++b.t, record_msg(r, 7, REC_READY));	// node 7 ready on shard 3 (the same rank's, next stage)
	bool record = false, of = false;
	for (const auto &[x, m] : b.io.out) {
		CHECK(x == 7);
		record = record || (m.h.type == K_RECORD && why_of(m) == REC_PERIODIC);
		if (m.h.type == K_RECORD && why_of(m) == REC_OF) {
			of = m.h.step == 1;
			Reader rd(m.data);
			const int32_t k = rd.get<int32_t>();
			std::set<int> who;
			for (int i = 0; i < k; i++) {
				who.insert(rd.get<int32_t>());
				rd.get<int32_t>();
				rd.get<uint32_t>();
				rd.get<uint64_t>();
			}
			CHECK(who == std::set<int>{ 5 });	// on shard 3's neighbours: stage 1's shards, rank 1's of stage 0
		}
	}
	CHECK(record && of);
	// node 1 itself, told that way of node 3 (on shard 3, a neighbour of shard 1) it did not have: tells it its record
	b.io.out.clear();
	Msg a = passed_on_msg({ { 3, 3, true, 3u << 20 } }, 5);
	a.h.step = 1;
	b.n->message(++b.t, std::move(a));
	CHECK(b.io.out.size() == 1 && b.io.out[0].first == 3 && why_of(b.io.out[0].second) == REC_PERIODIC);
	b.io.out.clear();
	Msg again = passed_on_msg({ { 3, 3, true, 3u << 20 } }, 5);	// had it: nothing
	again.h.step = 1;
	b.n->message(++b.t, std::move(again));
	CHECK(b.io.out.empty());
	// loaded: REC_READY to its neighbours
	FakeIo io;
	NodeProtocol n(b.lay, 2, io);
	n.start(1 * S, 1, b.lay.stores[2]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	CHECK(!io.out.empty() && why_of(io.out[0].second) == REC_READY);
}

// The access switches do not route multicast (push.cpp): a partial sum is multicast only when a node of the
// stage is under the sender's switch, and the same pieces go to each node of the stage under another; a
// multicast still on its way is said to be coming only to the nodes under the sender's switch. 2 stages of 2
// shards, 8 nodes: node 4 (shard 0, stage 0) under switch 1 with stage 1's nodes, stage 0's others under
// switch 0; node 0 told not usable, so that node 4 pushes shard 0's partial sums.
void test_push_across_switches()
{
	for (const bool three : { false, true }) {	// node 3 (switch 1) on shard 1 too
		Bed b(4, { 0, 0, 1, 1, 1, 0, 1, 1 });
		NodeProtocol &n = *b.n;
		CHECK(n.switches);
		b.told(0, 0, false);
		if (three)
			b.told(3, 1, true);
		RequestState &c = b.c();
		CHECK(c.computing.on && c.computing.step == 0);
		b.io.out.clear();
		n.partial_out(++b.t, n.load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		// without node 3 no node of the stage is under this node's switch: not multicast
		CHECK(b.io.mc.size() == (three ? 2u : 0u));
		CHECK(b.io.out.size() == 4 && b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[2].first == 5 && b.io.out[3].first == 5);
		CHECK(b.io.out[0].second.data == (std::vector<char>{ 3, 1 }) && b.io.out[1].second.data == std::vector<char>{ 1 });
		CHECK(b.io.out[1].second.h.part == (2u << 16 | 1) && b.io.out[3].second.h.src == 4);
		CHECK(n.counts.pushed == (three ? 3u : 2u) && n.counts.pushed_bytes == (three ? 9u : 6u));
		CHECK(n.counts.pushed_away == 2 && n.counts.pushed_away_bytes == 6);
		const Name a0{ V_PARTIAL, 0, 0, 0 };
		auto coming = [&](int x) {
			b.io.out.clear();
			n.message(++b.t, pull_from({ want(a0, WANT_ALL) }, x, 0));
			const std::vector<Name> s = said_to(b.io, x);
			return s.size() == 1 && s[0].kind == (V_PARTIAL | NAME_COMING);
		};
		CHECK(coming(5));		// its copy is on its way
		CHECK(!coming(0));		// switch 0: neither a copy nor the multicast: given
		CHECK(b.io.out.size() == 2 && b.io.out[0].first == 0 && b.io.out[0].second.h.type == K_VALUE);
		CHECK(coming(7) == three);	// switch 1: the multicast (when there was one) on its way
	}
}
