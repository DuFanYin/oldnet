// The protocol's tests (main.cpp): values in pieces, pulled by what came of them (Pull), pushing to the late by its
// evidence's reach, a shard's pushing shared by kind, a node made ready asking for its neighbours' records, partial
// sums across domains, and the head over every shard.
#include <cstring>

#include "protocol/order.h"
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

namespace {

// the K_PULLs a node sent, to whom
std::vector<std::pair<int, std::vector<PullItem>>> pulls_of(const FakeIo &io)
{
	std::vector<std::pair<int, std::vector<PullItem>>> v;
	for (const auto &[x, m] : io.out)
		if (m.h.type == K_PULL) {
			std::vector<PullItem> w;
			CHECK(unpack_wants(m.data, w));
			v.push_back({ x, w });
		}
	return v;
}

// the names of the REC_NO records a node sent to x
std::vector<ValueName> said_to(const FakeIo &io, int x)
{
	std::vector<ValueName> all;
	for (const auto &[y, m] : io.out)
		if (y == x && m.h.type == K_RECORD && why_of(m) == REC_NO) {
			NodeRecord r;
			std::vector<ValueName> names;
			CHECK(unpack_record(m.data, r, names));
			all.insert(all.end(), names.begin(), names.end());
		}
	return all;
}

// a value or one of its pieces as node src sends it, of request 1 in attempt 1
Msg value_from(const ValueName &n, std::vector<char> data, int src)
{
	Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(v.h, n);
	v.h.attempt = make_attempt(1, -1);
	v.h.src = src;
	v.data = std::move(data);
	return v;
}

// a pull by node src of request 1, its node having waited `waited` ms (-1: not said)
Msg pull_from(const std::vector<PullItem> &w, int src, int waited)
{
	Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	m.h.attempt = make_attempt(1, -1);
	m.h.src = src;
	m.h.aux = waited + 1;
	m.data = pack_wants(w);
	return m;
}

PullItem want(const ValueName &n, uint16_t how)
{
	PullItem w;
	w.name = n;
	w.how = how;
	return w;
}

// 2 stages of P shards (2 unless said), 4P nodes (node x on shard x mod 2P), the node under test node 4 (shard 0,
// stage 0, when P is 2), values in pieces of 2 bytes; request 1 begun (node 4 computes its step 0), then nodes 0, 1
// and 5 told ready, with request 1 usable at step -1
struct TestBed {
	Layout lay;
	Link link;
	Settings set;
	FakeIo io;
	std::unique_ptr<Node> n;
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	explicit TestBed(int self = 4, std::vector<int> domains = {}, int P = 2)
	{
		lay = ring_layout(2, P, 4 * P, 2, 0);
		set = settings_for_tests();
		set.assign_guard = false;
		link.datagram_max = 2;
		if (!domains.empty())
			lay.set_domains(domains);
		n = std::make_unique<Node>(lay, link, set, self, io, io);
		n->start(1 * S, 1, lay.stores[self]);
		n->loaded(1 * S + 1, n->membership().load_epoch(), true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.tokens = { 70 };
		n->message(++t, request_msg(q, make_attempt(1, -1), 8));
		for (int x : { 0, 1, 5 })
			if (x != self)
				told(x, x % lay.S, true);
	}
	void told(int x, int shard, bool usable, int32_t done = -1, bool catching = false)
	{
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		RequestStatus said{ 1, make_attempt(1, -1), done, usable };
		said.catching = catching;
		r.requests.push_back(said);
		n->message(++t, record_msg(r, x));
	}
	// node x's answer to a question: of each of the names, that it has it (NAME_HAVE) or that it is on its way
	// (NAME_COMING, for aux - 1 ms more at most), or (no bits) that it has not
	void said(int x, const std::vector<ValueName> &names, uint8_t bits, int aux) { n->message(++t, said_msg(x, names, bits, aux)); }
	Msg said_msg(int x, const std::vector<ValueName> &names, uint8_t bits, int aux)
	{
		NodeRecord r;
		r.shard = x % lay.S;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests.push_back(RequestStatus{ 1, make_attempt(1, -1), -1, true });
		std::vector<ValueName> ns = names;
		for (ValueName &nm : ns)
			nm.kind |= bits;
		Msg m = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
		m.h.flags = REC_NO;
		m.h.src = x;
		m.h.attempt = make_attempt(1, -1);
		m.h.aux = aux;
		m.data = pack_record(r, ns);
		return m;
	}
	const NodeRequest &c() { return n->requests().at(1); }
};

} // namespace

// A value larger than a datagram goes in pieces of datagram_max, put together whatever order they come in and
// from whichever nodes; pieces that do not fit are not taken; the missing ones are wanted by a bitmap, but for one,
// which their parity puts together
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
		IncomingValue k;
		CHECK(k.add(10, 2, ps[2], 100) == IncomingValue::NEW && k.add(11, 3, ps[0], 100) == IncomingValue::NEW);
		CHECK(k.add(12, 3, ps[0], 100) == IncomingValue::AGAIN && k.missing == 1 && k.bytes == 150 && k.last == 12);
		CHECK(k.from == (std::vector<std::pair<int, int>>{ { 2, 2 }, { 3, 0 } }));
		const PullItem w = k.want(ValueName{ V_PARTIAL, 1, 4, 3 });
		CHECK(w.how == WANT_THESE && w.count == 3 && w.pieces == std::vector<uint8_t>{ 2 } && !w.wants(0) && w.wants(1) && !w.wants(2));
		const std::vector<Msg> only = pieces_of(Msg(m), 100, &w);	// the ones wanted alone
		CHECK(only.size() == 1 && only[0].h.part == (3u << 16 | 1));
		CHECK(k.add(13, 2, only[0], 100) == IncomingValue::WHOLE && k.missing == 0 && k.whole() == m.data);
	}
	{	// lost: missing before a piece that came after it from each node it came from; else maybe on its way
		IncomingValue k;
		CHECK(k.add(1, 2, ps[0], 100) == IncomingValue::NEW && k.lost() == 0 && !k.lost(1) && !k.lost(2));
		CHECK(k.add(2, 3, ps[2], 100) == IncomingValue::NEW && k.lost() == 0 && !k.lost(1));	// node 2 has not passed it
		CHECK(k.add(3, 2, ps[2], 100) == IncomingValue::AGAIN && k.lost() == 1 && k.lost(1) && !k.lost(0) && !k.lost(2));
		IncomingValue k2;
		CHECK(k2.add(1, 2, ps[1], 100) == IncomingValue::NEW && k2.lost() == 1 && k2.lost(0) && !k2.lost(1) && !k2.lost(2));
		const ValueName n{ V_PARTIAL, 1, 4, 3 };
		CHECK(k2.want(n, true).wants(0) && !k2.want(n, true).wants(2) && k2.want(n).wants(0) && k2.want(n).wants(2));
	}
	{	// pieces that do not fit: of another count, beyond it, a middle piece short, one more than max, a count of 1
		IncomingValue k;
		CHECK(k.add(1, 2, ps[0], 100) == IncomingValue::NEW);
		Msg other = ps[1], beyond = ps[1], alone = ps[1];
		other.h.part = 4u << 16 | 1;
		beyond.h.part = 3u << 16 | 3;
		alone.h.part = 1u << 16;
		CHECK(k.add(2, 2, other, 100) == IncomingValue::WRONG && k.add(3, 2, beyond, 100) == IncomingValue::WRONG);
		CHECK(k.add(4, 2, alone, 100) == IncomingValue::WRONG);
		Msg shorter = ps[1];
		shorter.data.resize(90);
		CHECK(k.add(5, 2, shorter, 100) == IncomingValue::WRONG && k.add(6, 2, ps[1], 99) == IncomingValue::WRONG && k.missing == 2);
	}
	{	// the parity (parity_of): the pieces' bytes XORed, then the last one's size. With every piece but one it puts
		// that one together, the last at its size; it comes after them all (its sender passed every one), so the
		// pieces missing then are lost. A value of one datagram has none; one of another size does not fit
		const Msg p = parity_of(ps, 100);
		CHECK(p.h.part == (3u << 16 | PARITY) && p.h.req_id == 7 && p.data.size() == 102 && p.data[100] == 50 && p.data[101] == 0);
		CHECK(p.data[0] == (char)(0 ^ 100 ^ 200) && p.data[60] == (char)(60 ^ 160));
		for (int lost = 0; lost < 3; lost++) {
			IncomingValue k;
			for (int i = 0; i < 3; i++)
				if (i != lost)
					CHECK(k.add(1 + (uint64_t)i, 2, ps[i], 100) == IncomingValue::NEW);
			CHECK(k.add(5, 2, p, 100) == IncomingValue::WHOLE && k.missing == 0 && k.bytes == 250 && k.whole() == m.data);
		}
		IncomingValue k;
		CHECK(k.add(1, 2, p, 100) == IncomingValue::NEW && k.lost() == 3 && k.from == (std::vector<std::pair<int, int>>{ { 2, 3 } }));
		CHECK(k.add(2, 2, p, 100) == IncomingValue::AGAIN && k.add(3, 3, ps[2], 100) == IncomingValue::NEW && k.lost() == 2);
		CHECK(k.add(4, 3, ps[0], 100) == IncomingValue::WHOLE && k.whole() == m.data);
		Msg wrong = p;
		wrong.data.resize(101);
		IncomingValue k2;
		CHECK(k2.add(1, 2, wrong, 100) == IncomingValue::WRONG && k2.missing == 0 && k2.count == 0);
		const std::vector<Msg> one = pieces_of(Msg(m), 250);
		CHECK(one.size() == 1 && parity_of(one, 250).data.empty());
	}
	{	// a value's datagrams described (PieceRun), as a NodeNetwork sends them in place: made, they are pieces_of's and
		// parity_of's, header and bytes; a range of them, those a PullItem wants, the first saying IN_TURN
		auto same = [](const std::vector<Msg> &a, const std::vector<Msg> &b) {
			if (a.size() != b.size())
				return false;
			for (size_t i = 0; i < a.size(); i++)
				if (memcmp(&a[i].h, &b[i].h, sizeof(MsgHeader)) != 0 || a[i].data != b[i].data)
					return false;
			return true;
		};
		PieceRun r = PieceRun::of(m.h, m.data, 100);
		CHECK(r.count() == 3 && same(r.msgs(), ps));
		const std::vector<char> par = parity_bytes(m.data, 100);
		CHECK(par == parity_of(ps, 100).data);
		r.with_parity = true;
		r.parity = &par;
		std::vector<Msg> all = ps;
		all.push_back(parity_of(ps, 100));
		CHECK(same(r.msgs(), all));
		r.first = 1;
		r.with_parity = false;
		CHECK(same(r.msgs(), std::vector<Msg>(ps.begin() + 1, ps.end())));
		PieceRun f = PieceRun::of(m.h, m.data, 100);
		f.last = 1;
		f.in_turn = true;
		f.in_turn_ms = 5;
		const std::vector<Msg> first = f.msgs();
		CHECK(first.size() == 1 && first[0].h.part == ps[0].h.part && in_turn_ms(first[0].h) == 5 && first[0].data == ps[0].data);
		PullItem w;
		w.how = WANT_THESE;
		w.count = 3;
		w.first = 1;
		w.pieces = { 2 };	// piece 2 alone
		PieceRun only = PieceRun::of(m.h, m.data, 100);
		only.w = &w;
		CHECK(same(only.msgs(), pieces_of(Msg(m), 100, &w)) && only.msgs().size() == 1);
		PieceRun whole = PieceRun::of(m.h, m.data, 250);	// of one datagram: it alone, with no parity
		whole.with_parity = true;
		const std::vector<Msg> one = pieces_of(Msg(m), 250);
		CHECK(whole.count() == 1 && same(whole.msgs(), one));
		std::vector<char> odd(1001);	// a parity of several words and a tail
		for (size_t i = 0; i < odd.size(); i++)
			odd[i] = (char)(i * 7 + 3);
		CHECK(parity_bytes(odd, 96) == parity_of(pieces_of(m.h, odd, 96), 96).data);
	}
	{	// the wants on the wire; names alone are questions
		PullItem a = want(ValueName{ V_HIDDEN, 0, 1, 7 }, WANT_ALL), b;
		b.name = ValueName{ V_PARTIAL, 2, 3, 7 };
		b.how = WANT_THESE;
		b.count = 11;
		b.pieces = { 0x81, 0x04 };
		std::vector<PullItem> got;
		CHECK(unpack_wants(pack_wants({ a, b }), got) && got.size() == 2 && got[0].how == WANT_ALL && got[0].name == a.name);
		CHECK(got[1].how == WANT_THESE && got[1].count == 11 && got[1].pieces == b.pieces && got[1].wants(0) && got[1].wants(7) &&
		      got[1].wants(10) && !got[1].wants(1) && !got[1].wants(11));
		CHECK(unpack_wants(pack_names({ a.name }), got) && got.size() == 1 && got[0].how == WANT_ASK && got[0].name == a.name);
		b.name = ValueName{ V_STATE, 0, 3, 7, 0, 5 };	// a whole state's copy
		CHECK(unpack_wants(pack_wants({ b }), got) && got.size() == 1 && got[0].name == b.name);
		std::vector<char> bad = pack_wants({ a });
		bad[6] = WANT_SAY;
		CHECK(unpack_wants(bad, got) && got.size() == 1 && got[0].how == WANT_SAY && got[0].name == a.name);
		bad[6] = WANT_SAY + 1;	// no such how
		CHECK(!unpack_wants(bad, got));
		// a window of a large one: its bitmap from its first piece, a few bytes
		PullItem w;
		w.name = ValueName{ V_CHECKPOINT, 0, 3, 7 };
		w.how = WANT_THESE;
		w.count = 20000;
		w.first = 12000;
		w.pieces = { 0x05, 0x80 };
		const std::vector<char> packed = pack_wants({ w });
		CHECK(packed.size() < 30 && unpack_wants(packed, got) && got.size() == 1 && got[0].count == 20000 && got[0].first == 12000 &&
		      got[0].wants(12000) && !got[0].wants(12001) && got[0].wants(12002) && got[0].wants(12015) && !got[0].wants(12016) &&
		      !got[0].wants(11999) && !got[0].wants(0));
		w.first = 19999;	// a bitmap past its count: not on the wire
		CHECK(unpack_wants(pack_wants({ w }), got) && got[0].pieces.size() == 1 && got[0].wants(19999));
		// the pieces a window wants, of a header and bytes not copied whole: those of the message's own
		Msg big = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		big.data.resize(10 * 1200 + 7);
		for (size_t i = 0; i < big.data.size(); i++)
			big.data[i] = (char)(i * 7);
		PullItem win;
		win.name = w.name;
		win.how = WANT_THESE;
		win.count = 11;
		win.first = 3;
		win.pieces = { 0x05, 0x01 };	// 3, 5, 11 (past its count: none)
		const std::vector<Msg> of_bytes = pieces_of(big.h, big.data, 1200, &win), of_msg = pieces_of(Msg(big), 1200, &win);
		CHECK(of_bytes.size() == 2 && of_msg.size() == 2 && pieces_of(big.h, big.data, 1200).size() == 11 &&
		      pieces_of(big.h, std::vector<char>(1200), 1200).empty());
		for (size_t i = 0; i < of_bytes.size(); i++)
			CHECK(of_bytes[i].h.part == of_msg[i].h.part && of_bytes[i].data == of_msg[i].data);
		CHECK((of_bytes[0].h.part & 0xffff) == 3 && (of_bytes[1].h.part & 0xffff) == 5 && of_bytes[1].data.size() == 1200 &&
		      of_bytes[0].data[0] == (char)(3 * 1200 * 7));
	}
	{	// a checkpoint's pieces at its taker's pace: the burst waited for as asked; one asked before a piece that
		// came, not come, lost and asked again first; the next asked in order; nothing come: all asked lost
		IncomingValue k;
		Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		auto piece = [&](int i) {
			Msg p = m;
			p.h.part = (uint32_t)(40u << 16 | (uint32_t)i);
			p.data.assign(100, (char)i);
			return p;
		};
		const ValueName n{ V_CHECKPOINT, 0, 0, 0 };
		k.burst(40, 8, 10);
		CHECK(k.asked.waiting == 8 && k.asked.next == 8 && k.to_ask() == 32);
		CHECK(k.add(11, 4, piece(0), 100) == IncomingValue::NEW && k.came(0, 11) == 0 && k.asked.waiting == 7);
		int lost = 0;
		PullItem w = k.ask(n, 6, 12, lost);
		CHECK(w.count == 40 && w.first == 8 && lost == 0 && k.asked.waiting == 13 && k.asked.next == 14);
		for (int i = 8; i < 14; i++)
			CHECK(w.wants(i));
		CHECK(!w.wants(7) && !w.wants(14));
		CHECK(k.add(13, 4, piece(2), 100) == IncomingValue::NEW && k.came(2, 13) == 0 && k.asked.waiting == 11 && k.asked.again == std::vector<int>{ 1 });
		CHECK(k.add(20, 4, piece(8), 100) == IncomingValue::NEW && k.came(8, 20) == 8 && k.asked.waiting == 5);	// the ask's first: a trip of 8 ns
		// 3 to 7, of the burst, passed too: lost
		w = k.ask(n, 3, 21, lost);
		CHECK(lost == 3 && w.first == 1 && w.wants(1) && !w.wants(2) && w.wants(3) && w.wants(4) && !w.wants(5) && k.asked.waiting == 8 &&
		      k.asked.next == 14);
		k.all_lost();
		CHECK(k.asked.waiting == 0 && k.asked.lost_all && k.asked.since == 20 && k.to_ask() == 37);
		w = k.ask(n, 100, 30, lost);
		CHECK(lost == 11 && k.asked.since == 20 && w.first == 1 && k.asked.next == 40 && k.asked.waiting == 37 && k.to_ask() == 0);
	}
	{	// a node: its partial sum multicast in pieces of datagram_max; the other shard's put together
		TestBed b;
		const NodeRequest &c = b.c();
		CHECK(c.computing.on() && c.computing.step() == 0);
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		// node 0 pushes shard 0's partial sums (the lowest-numbered usable): node 4 does not
		CHECK(b.io.mc.empty() && b.n->counts().pushed == 0);
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1 }, 5), 2);
		b.n->message(++b.t, Msg(vs[1]));
		CHECK(b.io.adds.empty() && c.incoming.has(a1) && b.n->down().quiet_at() == b.t + ms_ns(b.set.quiet_ms));
		b.n->message(++b.t, Msg(vs[1]));
		CHECK(b.n->counts().pieces_again == 1);
		b.n->message(++b.t, Msg(vs[0]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials == (std::vector<std::vector<char>>{ { 3, 1, 1 }, { 4, 1, 1 } }));
		CHECK(b.n->counts().pieces_whole == 1 && c.incoming.empty());
		// a piece of it, or its parity, come late, after the partial sums went to the compute side to
		// be added: not taken (taken, it would begin the value anew, its other pieces lost and pulled again)
		b.io.out.clear();
		b.n->message(++b.t, Msg(vs[1]));
		b.n->message(++b.t, parity_of(vs, 2));
		b.n->tick(b.t + ms_ns(b.set.quiet_ms) + ms_ns(b.set.tick_ms));
		CHECK(c.computing.adding() == 0 && c.incoming.empty() && b.n->counts().pieces_not_taken == 2 &&
		      std::none_of(b.io.out.begin(), b.io.out.end(), [](const auto &o) { return o.second.h.type == K_PULL; }));
	}
	{	// node 0, the pusher: its partial sum multicast, in pieces, their parity after them: nothing
		// after the last would show it lost; the parity is their bytes XORed, then the last one's size
		TestBed b(0);
		b.told(4, 0, true);
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		CHECK(b.io.mc.size() == 3 && b.io.mc[0].data == (std::vector<char>{ 3, 1 }) && b.io.mc[1].data == std::vector<char>{ 1 } &&
		      b.io.mc[2].data == (std::vector<char>{ 2, 1, 1, 0 }) && b.io.mc[2].h.part == (2u << 16 | PARITY));
		CHECK(b.io.mc[1].h.part == (2u << 16 | 1) && b.n->counts().pushed == 1 && b.n->counts().pushed_bytes == 3);
	}
}

// Pull by what came: a missing piece that a later one came after is lost, and pulled at once, it alone; the missing
// pieces after every one that came are pulled once the link has been quiet for quiet_ms (until then they may be on
// their way), by a bitmap, from one node (the one its pieces came from first), and from the next when that one
// gave none; a value of which nothing came is asked about, and its pieces pulled from one node that said it has
// it, not before one that said it is on its way could have sent it; none of it came after quiet_ms and as long as
// that node's answer took, from that node once more, and from the next once none came for as long as a value not
// begun to come is waited for (ask_after_ms) and as its answer took. A value coming ahead of being waited for is
// pulled the same way: a piece of it known lost, at once, or, of a value that comes with its parity, once the parity
// came (with_parity).
void test_pulls_by_piece()
{
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	const uint64_t q = 20 * MS;
	{
		TestBed b;
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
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
		CHECK(b.n->counts().pulled_pieces == 1 && b.n->counts().asked == 0);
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
		TestBed b;
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1, 1, 1 });
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1, 1, 1 }, 5), 2);
		CHECK(vs.size() == 3);
		b.io.out.clear();
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[1]));
		auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_THESE);
		CHECK(p[0].second[0].wants(0) && !p[0].second[0].wants(1) && !p[0].second[0].wants(2));
		CHECK(b.n->counts().pulled_pieces == 1 && b.n->counts().asked == 0);
		b.io.out.clear();
		b.n->message(t1 + 1, Msg(vs[2]));	// none lost but piece 0, pulled lately
		b.n->tick(t1 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->message(t1 + q, Msg(vs[0]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials[1] == (std::vector<char>{ 4, 1, 1, 1, 1 }));
	}
	{	// nothing came: asked about once the link is quiet; one says it has it, one that it is on its way
		TestBed b;
		b.told(1, 1, true);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.n->tick(t0 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t0 + q);
		auto p = pulls_of(b.io);	// a question, to the nodes asked first that can have it: shard 1's (and 0's, its own)
		CHECK(p.size() >= 2 && b.n->counts().asked == p.size() && b.n->counts().asked_say == p.size() - 1);
		for (const auto &[x, w] : p)	// one asked for it (the first of ask_order), the others only to say
			CHECK(w.size() == 1 && w[0].how == (x == ProtocolTest::value_from(c.wait, b.n->membership().roles().group(a1)) ? WANT_ASK : WANT_SAY) && w[0].name == a1);
		b.t = t0 + q + 30 * MS - 1;	// the answers 30 ms after the questions
		b.said(5, { a1 }, NAME_HAVE, 1);
		b.said(1, { a1 }, NAME_COMING, 51);	// node 1 (it pushes shard 1's partial sums): on its way, for 50 ms more at most
		CHECK(c.wait.reply(a1, 1) == COMING && c.wait.reply(a1, 5) == HAS);
		b.io.out.clear();
		const uint64_t t2 = b.t;
		b.t = t2 + 40 * MS;
		b.said(5, { a1 }, NAME_HAVE, 1);	// a record of node 5's not pulled for: no answer's time
		CHECK(c.asked.answer_time(5) == 30 * MS);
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
		// none after that either, in as long again: node 5 is gone, or busier than its last answer showed: from
		// node 1, not after a fixed time
		b.io.out.clear();
		b.n->tick(t4 + q + 30 * MS - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t4 + q + 30 * MS);
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
		// node 1's pieces: how long its answer took, kept for the next wait
		Msg v = value_from(a1, { 4, 1, 1 }, 1);
		b.n->message(t4 + q + 30 * MS + 12 * MS, std::move(v));
		CHECK(c.asked.answer_time(1) == 12 * MS && !c.asked.pulled(1));
	}
	for (int lost : { 1, 2 }) {	// node 6 (stage 1) waits for H(0, 0); H(0, 1) comes ahead, from node 4 alone, with
					// its parity: its first piece lost, the parity puts it together; its first two, they
					// are pulled when the parity came
		TestBed b(6);
		const NodeRequest &c = b.c();
		const ValueName h0{ V_HIDDEN, 0, 0, 0 }, h1{ V_HIDDEN, 0, 0, 1 };
		CHECK(std::count(c.wait.values().begin(), c.wait.values().end(), h0) == 1 && !std::count(c.wait.values().begin(), c.wait.values().end(), h1));
		const std::vector<Msg> vs = pieces_of(value_from(h1, { 1, 2, 3, 4, 5, 6 }, 4), 2);
		b.io.out.clear();
		for (int i = lost; i < 3; i++)
			b.n->message(++b.t, Msg(vs[i]));
		CHECK(pulls_of(b.io).empty() && c.incoming.has(h1));
		b.n->message(++b.t, parity_of(vs, 2));
		const auto p = pulls_of(b.io);
		if (lost == 1)
			CHECK(p.empty() && !c.incoming.has(h1));
		else
			CHECK(p.size() == 1 && p[0].first == 4 && p[0].second.size() == 1 && p[0].second[0].name == h1 && p[0].second[0].wants(0) &&
			      p[0].second[0].wants(1) && !p[0].second[0].wants(2));
	}
}

// A value partly in that no node can give the rest of: its pieces are pulled from every node that can have it, none
// of them coming; then it is asked about as a value of which nothing came, of everyone, and their answers show it at
// a dead end (shard 1's nodes both beyond it, node 0 without it): the state cannot go on. Pulled by piece round and
// round alone, never asked about, it would be waited for for ever (a node stopped in the middle of an all-reduce, run
// again once its stage has gone on).
void test_dead_end_partly_in()
{
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	TestBed b;
	const NodeRequest &c = b.c();
	b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
	const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1 }, 5), 2);
	b.n->message(++b.t, Msg(vs[0]));	// its first piece, from node 5; the second lost
	CHECK(c.incoming.has(a1));
	b.io.out.clear();
	bool asked = false;
	const uint64_t t0 = b.t;
	for (uint64_t t = t0 + MS; t < t0 + 3 * S && !c.wait.stuck(); t += 5 * MS) {
		b.n->tick(t);
		const auto p = pulls_of(b.io);
		b.io.out.clear();
		b.t = t;
		for (const auto &[x, w] : p) {
			asked = asked || std::any_of(w.begin(), w.end(), [&](const PullItem &o) { return o.name == a1 && o.how != WANT_THESE; });
			b.said(x, { a1 }, x % b.lay.S == 1 ? NAME_BEYOND : 0, 1);	// the makers beyond it, the others without it
		}
	}
	CHECK(asked);			// asked about, not only pulled by piece
	CHECK(c.wait.stuck());		// at a dead end
	CHECK(c.incoming.has(a1));
}

// What a stage hands on, pushed in pieces to two nodes of the next stage: the first piece to each first, saying when
// all of it to that node will have left this node's link up (its parity after both nodes' rest: to the second,
// later); then the rest to each in turn; then their parity to each. A node that has such a piece takes
// the rest as on its way until then: it is not pulled before that time and quiet_ms more, though the link is quiet,
// and is after.
void test_push_in_turn()
{
	const uint64_t q = 20 * MS;
	{
		TestBed b;	// node 4 pushes what shard 0 hands on (the highest-numbered of nodes 0 and 4)
		b.link.mbit = 1;	// a piece's time on the link: about half a millisecond
		b.told(2, 2, true);
		b.told(6, 2, true);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		StepResult d;
		d.hidden = { 1, 2, 3 };
		b.n->done(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, std::move(d));
		std::vector<std::pair<int, Msg>> v;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == K_VALUE)
				v.push_back({ x, m });
		const uint32_t k = ((uint32_t)v.size() - 2) / 2;	// its pieces, and their parity to each after all
		CHECK(k >= 3 && v.size() == 2 * k + 2 && b.n->counts().pushed == 2);
		CHECK(v[2 * k].first == 2 && v[2 * k].second.h.part == (k << 16 | PARITY) && v[2 * k + 1].first == 6 &&
		      v[2 * k + 1].second.h.part == (k << 16 | PARITY) && v[2 * k].second.data == v[2 * k + 1].second.data);
		CHECK(v[0].first == 2 && v[1].first == 6 && v[0].second.h.part == k << 16 && v[1].second.h.part == k << 16);
		CHECK(v[0].second.h.aux > 1 && v[1].second.h.aux > v[0].second.h.aux);
		uint64_t pieces = 0;	// the time of every piece but the parities on the link
		for (const auto &[x, m] : v)
			if ((m.h.part & 0xffff) != PARITY)
				pieces += b.link.ns(m.data.size());
		CHECK((uint64_t)(v[0].second.h.aux - 1) * MS >= pieces);
		CHECK((v[0].second.h.flags & IN_TURN) && (v[1].second.h.flags & IN_TURN) && !(v[2].second.h.flags & IN_TURN));
		for (uint32_t i = 1; i < k; i++)
			CHECK(v[1 + i].first == 2 && v[1 + i].second.h.part == (k << 16 | i) && v[k + i].first == 6 && v[k + i].second.h.part == (k << 16 | i));
	}
	{	// node 6 (shard 2, stage 1) waits for stage 0's step 0: its first piece, the rest on its way for 50 ms more
		TestBed b(6);
		const NodeRequest &c = b.c();
		const ValueName h{ V_HIDDEN, 0, 0, 0 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h) == 1);
		std::vector<Msg> vs = pieces_of(value_from(h, { 1, 2, 3, 4, 5, 6 }, 4), 2);
		vs[0].h.aux = 51;
		vs[0].h.flags |= IN_TURN;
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
	TestBed b(6, {}, 3);
	for (int x : { 2, 7, 8 })
		b.told(x, x % 6, true);
	const NodeRequest &c = b.c();
	CHECK(c.computing.on() && c.computing.step() == 0);
	const ValueName a1{ V_PARTIAL, 0, 1, 0 }, a2{ V_PARTIAL, 0, 2, 0 };
	const uint64_t t0 = b.t + 1;
	b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
	b.n->tick(t0 + q);	// asked about
	b.t = t0 + q + 1 * MS;
	b.said(8, { a1, a2 }, NAME_HAVE, 1);
	b.said(7, { a2 }, NAME_HAVE, 1);
	b.io.out.clear();
	b.n->tick(b.t + q);
	const auto p = pulls_of(b.io);
	CHECK(p.size() == 1 && p[0].first == 8 && p[0].second.size() == 2);
	for (const PullItem &w : p.empty() ? std::vector<PullItem>{} : p[0].second)
		CHECK(w.how == WANT_ALL && (w.name == a1 || w.name == a2));
}

// The node pulled from: a value larger than a datagram asked about is said to be here, not given; one wanted all,
// or by piece, is given, the pieces wanted alone; one on its way (not yet off this node's link up) is said to be
// coming, not sent again
void test_give_by_piece()
{
	TestBed b(5);
	const NodeRequest &c = b.c();
	b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 4, 1, 1 });	// node 5: shard 1's, not pushed
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ASK) }, 4, 0));
	const ValueName have{ (uint8_t)(V_PARTIAL | NAME_HAVE), 0, 1, 0 }, coming{ (uint8_t)(V_PARTIAL | NAME_COMING), 0, 1, 0 };
	CHECK(b.io.out.size() == 1 && said_to(b.io, 4) == std::vector<ValueName>(1, have));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));
	CHECK(b.io.out.size() == 2 && b.io.out[0].first == 4 && b.io.out[0].second.h.part == (2u << 16) &&
	      b.io.out[1].second.data == std::vector<char>{ 1 } && b.n->counts().answered == 1 && b.n->counts().answered_bytes == 3);
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));	// what it sent has not left its link yet
	CHECK(said_to(b.io, 4) == std::vector<ValueName>(1, coming));
	PullItem these = want(a1, WANT_THESE);
	these.count = 2;
	these.pieces = { 2 };
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && b.io.out[0].first == 0 && b.io.out[0].second.h.part == (2u << 16 | 1));
	CHECK(b.n->counts().repaired == 1 && b.n->counts().repaired_bytes == 1);
	// shard 0's partial sum in, the sum made: node 5's own partial sum is kept with it; the pieces of it wanted
	// are given as pieces of it, not the sum whole; wanted whole, the sum (it stands for both)
	for (Msg &p : pieces_of(value_from(ValueName{ V_PARTIAL, 0, 0, 0 }, { 3, 1, 1 }, 4), 2))
		b.n->message(++b.t, std::move(p));
	b.io.give_sums(*b.n, ++b.t);
	const ValueName s{ V_SUM, 0, 0, 0 };
	CHECK(c.kept.has(s) && c.kept.has(a1) && c.computing.allreduces_done() == 1);
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && value_name(b.io.out[0].second.h) == a1 && b.io.out[0].second.h.part == (2u << 16 | 1));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 1, 0));
	CHECK(!b.io.out.empty() && value_name(b.io.out[0].second.h) == s);
}

// Pushing to the late by its evidence's reach: a node that does not push shard 0's partial sums (node 4: node 0 does),
// pulled whole a partial sum it made long before by node 1 that waited since before then, pushes to node 1 alone for
// two poll periods; to every node that takes them (a multicast) once most of them did so. A pull by a node that began
// to wait after the value should have come, by piece, or a question about a value larger than a datagram, is no
// evidence.
void test_rule_l_reach()
{
	TestBed b;
	b.told(0, 0, true);
	NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
	const ValueName a0{ V_PARTIAL, 0, 0, 0 };
	b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
	const uint64_t born = b.t;
	CHECK(b.io.mc.empty() && !pushes_by_record(*b.n, c));
	const uint64_t due = born + ms_ns(b.set.trip_ms) + 1 * MS;
	b.n->message(due, pull_from({ want(a0, WANT_ALL) }, 1, 0));		// began to wait later
	b.n->message(due + 1, pull_from({ want(a0, WANT_ASK) }, 1, 100));	// a question: answered, no evidence
	PullItem these = want(a0, WANT_THESE);
	these.count = 2;
	these.pieces = { 1 };
	b.n->message(due + 2, pull_from({ these }, 1, 100));			// it had pieces of it
	CHECK(b.n->counts().shown_late == 0 && ProtocolTest::push_to(c.late).empty());
	b.n->message(due + 3, pull_from({ want(a0, WANT_ALL) }, 1, 100));	// waited since before it was made
	CHECK(b.n->counts().shown_late == 1 && ProtocolTest::push_to(c.late).size() == 1 && ProtocolTest::push_to(c.late).at(1) == due + 3 + 2 * S);
	// the next all-reduce: node 4 pushes its partial sum to node 1 alone
	b.io.give_sums(*b.n, due + 4);
	b.io.out.clear();
	b.n->message(due + 5, value_from(ValueName{ V_PARTIAL, 0, 1, 0 }, { 4, 1 }, 1));
	b.io.give_sums(*b.n, due + 6);
	b.io.out.clear();
	b.n->partial_out(due + 7, b.n->membership().load_epoch(), 1, c.state.version(), 0, 1, { 5, 1, 1 });
	CHECK(b.io.mc.empty() && b.n->counts().pushed_late == 1 && b.n->counts().pushed_late_all == 0);
	// its two pieces, no parity: node 0 pushes it to node 1 too (parity_to)
	CHECK(b.io.out.size() == 2 && b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[0].second.h.type == K_VALUE);
	// node 5 too: most of those that take it (nodes 1 and 5): multicast, as the pusher's
	const ValueName a01{ V_PARTIAL, 1, 0, 0 };
	b.n->message(due + 8 + 2 * ms_ns(b.set.trip_ms), pull_from({ want(a01, WANT_ALL) }, 5, 1000));
	CHECK(b.n->counts().shown_late == 2);
	b.io.give_sums(*b.n, due + 9 * S / 1000);
	b.n->message(due + 10 * S / 1000, value_from(ValueName{ V_PARTIAL, 1, 1, 0 }, { 6, 1 }, 1));
	b.io.give_sums(*b.n, due + 11 * S / 1000);
	b.n->partial_out(due + 12 * S / 1000, b.n->membership().load_epoch(), 1, c.state.version(), 0, 2, { 7, 1, 1 });
	CHECK(b.io.mc.size() == 2 && b.n->counts().pushed_late_all == 1);
}

// A shard's pushing shared by kind: of its usable nodes by the records, the lowest-numbered pushes its partial sums
// and tokens, the highest-numbered what its stage hands on and its checkpoints; one alone, everything; one more than
// a step short of the farthest does not count
void test_push_by_kind()
{
	TestBed b;	// nodes 0, 1 and 5 told usable
	NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
	Node &n = *b.n;
	CHECK(!pushes_by_record(n, c, 4, false) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && !pushes_by_record(n, c, 0, true));
	CHECK(pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, true) && !pushes_by_record(n, c, 5, false));
	CHECK(!pushes_by_record(n, c));
	b.told(5, 1, true, 3);
	b.told(1, 1, true, 1);	// node 1, told after node 5, more than a step short of it (catching up): node 5 pushes
				// everything of shard 1
	CHECK(!pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, false) && pushes_by_record(n, c, 5, true));
	b.told(5, 1, true, 6);	// node 5 told later: node 1 may have gone on since its record, which is not taken as behind
	CHECK(pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, true) && !pushes_by_record(n, c, 5, false));
	b.told(1, 1, true, 5);	// a step short, as records are when the nodes go together: the kinds shared still
	CHECK(pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, true) && !pushes_by_record(n, c, 5, false));
	// of this node's shard: node 0 told the step this node had then; this node three steps farther since, node 0
	// counts all the same (the records of nodes that go together are short of what they have done since)
	ProtocolTest::done(c.state) = 5;
	b.told(0, 0, true, 5);
	ProtocolTest::done(c.state) = 8;
	CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && !pushes_by_record(n, c, 0, true));
	b.told(0, 0, true, 6);	// told when this node was two farther: node 0 behind, node 4 pushes everything of shard 0
	CHECK(pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c, 0, false));
	b.told(0, 0, true, 10);	// told two farther than this node: node 4 behind, node 0 pushes everything
	CHECK(!pushes_by_record(n, c) && !pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && pushes_by_record(n, c, 0, true));
	ProtocolTest::done(c.state) = 9;	// a step short now: the kinds shared again
	CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true));
	b.told(0, 0, false);	// node 0's state not usable: node 4 pushes everything of shard 0
	CHECK(pushes_by_record(n, c, 4, false) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c));
	b.told(5, 1, false);	// shard 1: node 1 alone
	CHECK(pushes_by_record(n, c, 1, false) && pushes_by_record(n, c, 1, true));
}

// A node made ready tells its neighbours that it is (REC_READY); each answers at once with its record and the
// records it has of the nodes on the ready node's neighbouring shards (REC_OF, step 1); the ready node tells its
// record to those it did not have
void test_ready_asks()
{
	TestBed b(1);	// node 1, shard 1: told nodes 0 and 5
	b.link.datagram_max = 1200;
	b.io.out.clear();
	NodeRecord r;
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
			WireReader rd(m.data);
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
	Node n(b.lay, b.link, b.set, 2, io, io);
	n.start(1 * S, 1, b.lay.stores[2]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	CHECK(!io.out.empty() && why_of(io.out[0].second) == REC_READY);
}

// A multicast reaches one domain (pushing.cpp): a partial sum is multicast only when a node of the stage is in the
// sender's domain, and the same pieces go to each node of the stage in another that the shard has no pusher in; a
// multicast still on its way is said to be coming only to the nodes of the stage in the sender's domain. 2 stages of 2
// shards, 8 nodes: node 4 (shard 0, stage 0) in domain 1 with stage 1's nodes, stage 0's others in domain 0;
// node 0 told not usable, so that node 4 pushes shard 0's partial sums.
void test_push_across_domains()
{
	for (const bool three : { false, true }) {	// node 3 (domain 1) on shard 1 too
		TestBed b(4, { 0, 0, 1, 1, 1, 0, 1, 1 });
		Node &n = *b.n;
		CHECK(b.lay.several_domains());
		b.told(0, 0, false);
		if (three)
			b.told(3, 1, true);
		const NodeRequest &c = b.c();
		CHECK(c.computing.on() && c.computing.step() == 0);
		b.io.out.clear();
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		// without node 3 no node of the stage is in this node's domain: not multicast
		CHECK(b.io.mc.size() == (three ? 3u : 0u));	// its two pieces and their parity
		CHECK(b.io.out.size() == 6 && b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[2].first == 1 &&
		      b.io.out[3].first == 5 && b.io.out[4].first == 5 && b.io.out[5].first == 5);
		CHECK(b.io.out[0].second.data == (std::vector<char>{ 3, 1 }) && b.io.out[1].second.data == std::vector<char>{ 1 } &&
		      b.io.out[2].second.h.part == (2u << 16 | PARITY));
		CHECK(b.io.out[1].second.h.part == (2u << 16 | 1) && b.io.out[3].second.h.src == 4);
		CHECK(n.counts().pushed == (three ? 3u : 2u) && n.counts().pushed_bytes == (three ? 9u : 6u));
		CHECK(n.counts().pushed_away == 2 && n.counts().pushed_away_bytes == 6);
		const ValueName a0{ V_PARTIAL, 0, 0, 0 };
		auto coming = [&](int x) {
			b.io.out.clear();
			n.message(++b.t, pull_from({ want(a0, WANT_ALL) }, x, 0));
			const std::vector<ValueName> s = said_to(b.io, x);
			return s.size() == 1 && s[0].kind == (V_PARTIAL | NAME_COMING);
		};
		CHECK(coming(5));		// its copy is on its way
		CHECK(!coming(0));		// domain 0: neither a copy nor the multicast: given
		CHECK(b.io.out.size() == 2 && b.io.out[0].first == 0 && b.io.out[0].second.h.type == K_VALUE);
		CHECK(coming(3) == three);	// domain 1, on the stage: the multicast (when there was one) on its way
		CHECK(!coming(7));		// domain 1, of stage 1: the multicast to stage 0 does not reach it
	}
}

// Each domain its pusher (pushing.cpp, pushes_to): 2 stages of 2 shards, 8 nodes, a domain a replica (nodes 0-3,
// 4-7). Node 4 on shard 0, the lowest of its shard in domain 1 though not of the shard (node 0 is): it multicasts
// shard 0's partial sums in domain 1 and sends node 1 none (domain 0: node 0 pushes there). Node 0 told not
// usable: node 4 is the shard's pusher too, and node 1 gets a copy. The takers wait by the same rule: node 5
// (domain 1) for node 4's push while node 4 is usable, else for node 0's.
void test_push_by_domain()
{
	for (const bool zero : { true, false }) {	// node 0 usable
		TestBed b(4, { 0, 0, 0, 0, 1, 1, 1, 1 });
		Node &n = *b.n;
		if (!zero)
			b.told(0, 0, false);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		CHECK(b.io.mc.size() == 3);	// to node 5, in its domain (two pieces, the last twice)
		CHECK(b.io.out.size() == (zero ? 0u : 3u) &&
		      (zero || (b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[2].first == 1)));
		CHECK(n.counts().pushed_away == (zero ? 0u : 1u));
	}
	const ValueName a0{ V_PARTIAL, 0, 0, 0 };
	for (const bool four : { true, false }) {	// node 4 usable
		TestBed b(5, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, four);
		CHECK(b.c().pusher_of(4, a0, b.n->membership().facts()) == four && b.c().pusher_of(0, a0, b.n->membership().facts()) == !four);
	}
}

// What goes one by one has the shard's pushers whatever the domains (node_request.cpp, pushes_to): the same 8 nodes,
// a domain a replica. What stage 0's shard 0 hands on is pushed by its highest-numbered candidate, node 4 (domain 1),
// to shard 2's nodes in both domains (nodes 2 and 6), not by node 0 to domain 0's: else each domain would be a
// pipeline of its own. Node 2 (domain 0) waits for node 4's. Node 4 not usable: node 0 pushes to both. Which values go
// by multicast (ValueRoles::multicast), and so by each domain's pusher: the all-reduces', and the last stage's output.
void test_push_one_by_one_across_domains()
{
	const ValueName h0{ V_HIDDEN, 0, 0, 0 };
	const std::vector<int> takers{ 2, 6 };
	for (const bool four : { true, false }) {	// node 4 usable
		TestBed b(0, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, four);
		const NodeFacts &f = b.n->membership().facts();
		CHECK(b.c().pushed_by(0, h0, takers, f) == (four ? std::vector<int>{} : takers));
		CHECK(b.c().pushed_by(4, h0, takers, f) == (four ? takers : std::vector<int>{}));
	}
	{
		TestBed b(2, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, true);
		const NodeFacts &f = b.n->membership().facts();
		CHECK(b.c().pusher_of(4, h0, f) && !b.c().pusher_of(0, h0, f));
	}
	TestBed b(0, { 0, 0, 0, 0, 1, 1, 1, 1 });
	const ValueRoles r(b.lay, 0);
	CHECK(!r.multicast(h0) && r.multicast(ValueName{ V_HIDDEN, 0, 1, 0 }));	// stage 1 is the last
	CHECK(r.multicast(ValueName{ V_PARTIAL, 0, 0, 0 }) && !r.multicast(ValueName{ V_PARTIAL, 0, 0, 0, 1 }) &&
	      r.multicast(ValueName{ V_SUM, 0, 0, 0 }) && r.multicast(ValueName{ V_SUM, 0, 0, 0, 1 }));
	// shard 0's slice of rank 1 goes one by one, to shard 1's nodes 1 and 5: from both its nodes (Settings::
	// slice_pushers) to both, whatever the domains (each to its own domain's alone, before)
	b.told(4, 0, true);
	const NodeFacts &f = b.n->membership().facts();
	const ValueName s1{ V_PARTIAL, 0, 0, 0, 2 };
	CHECK(b.c().pushed_by(0, s1, { 1, 5 }, f) == (std::vector<int>{ 1, 5 }) &&
	      b.c().pushed_by(4, s1, { 1, 5 }, f) == (std::vector<int>{ 1, 5 }));
	CHECK(!r.multicast(ValueName{ V_PARTIAL, HEAD_ALLREDUCE, 0, 0 }) && r.multicast(ValueName{ V_PARTIAL, HEAD_ALLREDUCE, 2, 0 }));
	CHECK(!r.multicast(ValueName{ V_TOKEN, 0, 0, 0 }) && !r.multicast(ValueName{ V_CHECKPOINT, 0, 0, 0 }));
}

// Questions by progress. A question with nobody to ask is none: a client heard of after it is asked at once (a
// node of stage 0 that knows of a request by a value of it, before any client of it is heard). Nothing of a value
// came while pieces of its all-reduce still come: not asked about until nothing has come for quiet_ms.
void test_questions_by_progress()
{
	{
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		n.message(2 * S, value_from(ValueName{ V_PARTIAL, 0, 1, 0 }, { 4, 1, 1 }, 5));
		NodeRequest &c = ProtocolTest::requests(n).at(1);
		const ValueName req{ V_REQ, 0, 0, 0 };
		uint64_t t = 2 * S;
		for (; t < 2 * S + ms_ns(set.ask_after_ms) + S + 100 * MS; t += n.tick_ns())
			n.tick(t);
		CHECK(c.wait.values() == std::vector<ValueName>{ req } && ProtocolTest::asked(c.asked).empty() && n.counts().asked == 0);
		io.out.clear();
		Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);	// client 8 pulls a token: heard of
		q.h.src = 8;
		q.data = pack_names({ ValueName{ V_TOKEN, 0, 0, 0 } });
		n.message(t, std::move(q));
		n.tick(t + 1);
		CHECK(pulls_of(io).size() == 1 && pulls_of(io)[0].first == 8 && pulls_of(io)[0].second[0].name == req);
	}
	{
		TestBed b(6, {}, 3);	// stage 0: shards 0 (node 6), 1, 2
		b.told(2, 2, true);
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 }, a2{ V_PARTIAL, 0, 2, 0 };
		b.io.out.clear();
		const uint64_t t0 = b.t + 1, q = ms_ns(b.set.quiet_ms);
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 1), 2);
		CHECK(vs.size() == 5);
		uint64_t asked_at = 0;
		for (uint64_t t = t0 + MS; t < t0 + 200 * MS && !asked_at; t += MS) {
			if ((t - t0) % (10 * MS) == 5 * MS && (t - t0) / (10 * MS) < vs.size())
				b.n->message(t, Msg(vs[(t - t0) / (10 * MS)]));
			b.io.out.clear();
			b.n->tick(t);
			for (const auto &[x, w] : pulls_of(b.io))
				if (w[0].name == a2 && w[0].how == WANT_ASK)
					asked_at = t;
		}
		// a1's last piece came at 45 ms: a2 is asked about quiet_ms after it, not quiet_ms after the wait began
		CHECK(c.kept.has(a1) && asked_at == t0 + 45 * MS + q);
	}
}

// A value a node has is pulled from it, whatever the value's pusher says (Pull): a partial sum nothing of which came,
// that node 5 has, is pulled whole from node 5 at once though node 1 (it pushes shard 1's partial sums) says it has
// not made it yet, and node 1 is not asked about it again (its pieces are pulled, from node 5 and then from node 1
// if node 5 gives none). Its "not yet" shows that the value is not lost, not that it comes soon: waiting for it, a
// pusher slower than the other node of its shard would set the stage's pace.
void test_slow_pusher()
{
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	for (bool pusher_first : { true, false }) {
		TestBed b;
		const NodeRequest &c = b.c();
		const uint64_t q = ms_ns(b.set.quiet_ms);
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		b.n->tick(t0 + q);
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			if (w[0].name == a1)
				asked.insert(x);
		CHECK(asked.count(1) && asked.count(5));
		auto whole_from_5 = [&] {
			for (const auto &[x, w] : pulls_of(b.io))
				if (x == 5 && w[0].how == WANT_ALL && w[0].name == a1)
					return true;
			return false;
		};
		auto asked_1 = [&] {	// a question to node 1 (not a pull of the value's pieces)
			for (const auto &[x, w] : pulls_of(b.io))
				if (x == 1 && w[0].name == a1 && (w[0].how == WANT_ASK || w[0].how == WANT_SAY))
					return true;
			return false;
		};
		b.t = t0 + q + 10 * MS;
		if (pusher_first)
			b.said(1, { a1 }, 0, 1);	// not yet
		b.said(5, { a1 }, NAME_HAVE, 1);
		if (!pusher_first)
			b.said(1, { a1 }, 0, 1);
		CHECK(c.wait.reply(a1, 5) == HAS && c.wait.reply(a1, 1) == NOT_YET);
		b.io.out.clear();
		b.n->tick(b.t + 1);
		CHECK(whole_from_5() && !asked_1());
		bool again = false;
		for (uint64_t t = b.t + 2; t < b.t + 2 * q + 40 * MS; t += MS) {
			b.io.out.clear();
			b.n->tick(t);
			again = again || asked_1();
		}
		CHECK(!again);
	}
}

// Who pushes a step's value: of the shard's usable nodes, those not behind by the evidence. A node catching up (it took
// a state) is behind: of itself at once, of another by its state request and its record's bit, until a record of it
// taken later says otherwise. An input pulled whole neither begins catching up nor ends it. One that begins to catch
// up tells its record at once; one that caught up counts itself behind until its next record has said so. At an
// attempt's start a node ready on the shard counts before its record of the attempt has come, for two poll periods.
void test_pusher_by_evidence()
{
	auto told_catching = [](const FakeIo &io, int x) {	// the records this node told node x: catching up or not
		std::vector<bool> out;
		for (const RequestStatus &s : told_status(io, x))
			out.push_back(s.catching);
		return out;
	};
	{	// node 0, the lowest-numbered of shard 0, and node 4 (this node)
		TestBed b;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		Node &n = *b.n;
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false));
		Msg q = make_msg((uint16_t)K_STATE_REQ, 1, (uint32_t)NO_STATE, 0, 0);	// node 0 asks its shard for a state
		q.h.src = 0;
		q.h.from = 0;
		q.h.attempt = make_attempt(1, -1);
		n.message(++b.t, std::move(q));
		CHECK(catching_up(n, c, 0) && pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c, 0, false));
		b.told(0, 0, true, -1, true);	// its record says so
		CHECK(catching_up(n, c, 0) && pushes_by_record(n, c) && !pushes_by_record(n, c, 0, false));
		b.told(0, 0, true);		// caught up
		CHECK(!catching_up(n, c, 0) && !pushes_by_record(n, c) && pushes_by_record(n, c, 0, false) && !pushes_by_record(n, c, 0, true));
		b.io.out.clear();
		// this node takes node 0's state: its record told at once; node 0 pushes everything of shard 0
		n.message(++b.t, state_from(0, 0, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {}, {}, {} }));
		CHECK(c.state.done() == 0 && n.counts().catch_ups == 1);
		CHECK(told_catching(b.io, 0) == std::vector<bool>{ true });
		CHECK(!pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c) && pushes_by_record(n, c, 0, true) && pushes_by_record(n, c, 0, false));
		b.io.out.clear();
		n.message(++b.t, state_from(0, 0, make_attempt(1, -1), 1, Snapshot{ 1, 7, 2, {}, {}, {} }));	// catching up already: nothing told again
		CHECK(c.state.done() == 1 && n.counts().catch_ups == 1 && told_catching(b.io, 0).empty());
		b.told(0, 0, true, 1, true);	// both catching up, at one step: it counts for neither
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false));
	}
	{	// node 0's record not renewed for two and a half poll periods (it missed its periodic record twice: killed, cut,
		// stopped): no longer a candidate, for this node and for those that ask who pushes alike; renewed, it is again
		TestBed b;
		const NodeRequest &c = b.c();
		Node &n = *b.n;
		b.told(0, 0, true);
		const uint64_t t0 = b.t, p = ms_ns(b.set.poll_ms);
		n.tick(t0 + 5 * p / 2);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false) && n.contacts().there(0, n.clock().now()));
		n.tick(t0 + 5 * p / 2 + 1);
		CHECK(pushes_by_record(n, c) && !pushes_by_record(n, c, 0, false) && n.contacts().there(0, n.clock().now()));
		b.t = t0 + 5 * p / 2 + 2;
		b.told(0, 0, true);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false));
	}
	{	// node 6 (shard 2, stage 1) pulls step 0's input whole from node 2, the other node of its shard: not catching
		// up by that (its push did not come, which a cut from the pusher does to a node level with the others). Then
		// it takes a state: catching up; step 1's input pulled whole does not end it; step 2's input pushed does,
		// and it counts itself behind until its next record says so
		TestBed b(6);
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		Node &n = *b.n;
		b.told(2, 2, true);
		CHECK(pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
		auto hidden = [&](int32_t step, int32_t pos, int src) {
			std::vector<char> d(14, 1);
			const int32_t shape[2] = { c.shape.M(), c.shape.last() };
			memcpy(d.data(), shape, 8);
			Msg v = value_from(ValueName{ V_HIDDEN, 0, 0, step }, d, src);
			v.h.pos = pos;
			v.h.T = 1;
			return v;
		};
		const ValueName h0{ V_HIDDEN, 0, 0, 0 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h0) == 1);
		b.io.out.clear();
		b.said(2, { h0 }, NAME_HAVE, 1);	// pulled at once: no other answer is awaited
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == WANT_ALL && ProtocolTest::pulled(c.state) == 0 && !c.state.catching_up());
		b.io.out.clear();
		for (const Msg &v : pieces_of(hidden(0, 0, 2), 2))
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 0 && !c.state.catching_up() && n.counts().catch_ups == 0);
		CHECK(told_catching(b.io, 2).empty() && pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
		auto done = [&](int32_t step, int32_t token) {
			StepResult d;
			d.has_token = true;
			d.token = token;
			n.done(++b.t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
		};
		b.io.out.clear();
		n.message(++b.t, state_from(2, 2, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {}, {}, {} }));	// it takes node 2's state
		// after step 0, the one it computes: its record told at once
		CHECK(c.state.done() == 0 && !c.computing.on());
		CHECK(c.state.catching_up() && n.counts().catch_ups == 1 && told_catching(b.io, 2) == std::vector<bool>{ true });
		CHECK(!pushes_by_record(n, c, 6, true) && pushes_by_record(n, c, 2, true));
		const ValueName h1{ V_HIDDEN, 0, 0, 1 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h1) == 1);
		b.said(2, { h1 }, NAME_HAVE, 1);
		b.io.out.clear();
		b.t += ms_ns(b.set.quiet_ms);	// the link quiet since step 0's input came
		n.tick(b.t);
		const auto p1 = pulls_of(b.io);
		CHECK(p1.size() == 1 && p1[0].first == 2 && p1[0].second[0].how == WANT_ALL && ProtocolTest::pulled(c.state) == 1);
		for (const Msg &v : pieces_of(hidden(1, 1, 2), 2))	// step 1's input, pulled whole: still catching up
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 1 && c.state.catching_up() && !c.state.caught_up() && !pushes_by_record(n, c, 6, true));
		b.io.out.clear();
		n.tick(b.t + 2 * S);		// its next record: still catching up
		CHECK(told_catching(b.io, 2) == std::vector<bool>{ true } && c.state.catching_up());
		b.t += 2 * S;
		b.told(2, 2, true, 1);		// node 2's record renewed, level with this node
		for (const Msg &v : pieces_of(hidden(2, 2, 0), 2))	// step 2's input, pushed
			n.message(++b.t, Msg(v));
		done(1, 8);
		CHECK(c.computing.on() && c.computing.step() == 2 && c.state.catching_up() && c.state.caught_up() && !pushes_by_record(n, c, 6, true));
		b.io.out.clear();
		n.tick(b.t + 2 * S);		// its next record: caught up
		CHECK(told_catching(b.io, 2) == std::vector<bool>{ false } && !c.state.catching_up() && pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
	}
	{	// an attempt's start: node 0 ready on shard 0 (the load's record), none of its records of the attempt yet
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.assign_guard = false;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		n.message(2 * S, record_msg(r, 0, REC_READY));
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		n.message(2 * S + 1, request_msg(q, make_attempt(1, -1), 8));
		const NodeRequest &c = n.requests().at(1);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false));
		r.counter = 2;
		n.message(3 * S, record_msg(r, 0));	// still none of the attempt: node 0 still counts
		n.tick(4 * S);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false));
		n.tick(4 * S + 1);		// two poll periods: it does not take part
		CHECK(pushes_by_record(n, c) && !pushes_by_record(n, c, 0, false));
	}
}

// A value is asked for from one node (the first of ask_order), the others only to say; while that one has not answered
// and is not overdue, nothing of it is pulled from another that says it has it. A value pulled whole from a node, of
// which pieces came from it and from another node, is pulled the rest of from the same node.
void test_one_asked_for_it()
{
	const uint64_t q = 20 * MS;
	for (bool answers : { true, false }) {
		TestBed b;
		b.told(1, 1, true);
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		b.n->tick(t0 + q);
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			asked.insert(x);
		const int one = ProtocolTest::value_from(c.wait, b.n->membership().roles().group(a1));
		CHECK(asked.size() >= 2 && asked.count(one));
		const int other = *std::find_if(asked.begin(), asked.end(), [&](int x) { return x != one; });
		b.t = t0 + q + 1 * MS;
		b.said(other, { a1 }, NAME_HAVE, 1);
		b.io.out.clear();
		b.n->tick(t0 + 2 * q - 1);	// the one asked for it neither answered nor overdue: nothing pulled
		CHECK(pulls_of(b.io).empty());
		if (answers) {
			b.t = t0 + 2 * q - 1;
			b.said(one, { a1 }, 0, 1);	// it has not
		}
		b.n->tick(t0 + 2 * q);		// answered, or overdue: pulled whole from the other
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == other && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
	}
	{	// the one asked for it did not answer the question before (asked again, overdue): no evidence that its answer
		// comes, and what another node says it has is pulled from that one at once
		TestBed b;
		b.told(1, 1, true);
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.n->tick(t0 + q);
		b.io.out.clear();
		b.n->tick(t0 + 2 * q);		// no answers: asked again
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			asked.insert(x);
		const int one = ProtocolTest::value_from(c.wait, b.n->membership().roles().group(a1));
		CHECK(asked.size() >= 2 && asked.count(one) && c.asked.unanswered(one) == 1);
		const int other = *std::find_if(asked.begin(), asked.end(), [&](int x) { return x != one; });
		b.t = t0 + 2 * q + 1 * MS;
		b.said(other, { a1 }, NAME_HAVE, 1);
		b.io.out.clear();
		b.n->tick(t0 + 2 * q + 2 * MS);
		const auto p = pulls_of(b.io);
		CHECK(!c.asked.overdue(one, b.n->clock(), b.n->set) && p.size() == 1 && p[0].first == other && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
	}
	{	// node 6 (stage 1) pulls step 0's input whole from node 2; pieces come from node 2 and from node 0: the rest
		// from node 2, though node 0 comes first in ask_order
		TestBed b(6);
		const NodeRequest &c = b.c();
		b.told(2, 2, true);
		b.told(4, 0, true);	// node 4 pushes shard 0's output, not node 0: node 0 comes before node 2 in ask_order
		const ValueName h0{ V_HIDDEN, 0, 0, 0 };
		b.io.out.clear();
		b.said(2, { h0 }, NAME_HAVE, 1);	// pulled at once: no other answer is awaited
		const uint64_t t1 = b.t + 1;
		b.n->tick(t1);
		auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == WANT_ALL);
		const std::vector<Msg> vs = pieces_of(value_from(h0, { 1, 2, 3, 4, 5, 6 }, 2), 2);
		Msg late = vs[2];
		late.h.src = 0;
		b.io.out.clear();
		b.n->message(t1 + 1 * MS, Msg(vs[0]));		// node 2's answer took 1 ms
		b.n->message(t1 + 2 * MS, std::move(late));	// piece 1 missing (node 2 may send it still)
		CHECK(c.incoming.of(h0)->came_from(0) && c.incoming.of(h0)->came_from(2));
		b.n->tick(t1 + 2 * MS + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + 2 * MS + q);	// the link quiet: piece 1 from node 2 again
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == WANT_THESE && p[0].second[0].wants(1));
	}
}

void test_answer_one_relay()
{
	// the one order (protocol/order.h): those there first, then by evidence, then near, then not busy, then round
	// from where the asker starts for the thing
	std::vector<int> v = ask_order({ 9, 3, 5, 7, 11, 13 }, 16, 0, [](int x) { return x != 3; }, [](int x) { return x == 7 ? 2 : x == 5 ? 1 : 0; },
				       [](int x) { return x == 13; }, [](int x) { return x == 11; });
	CHECK(v == (std::vector<int>{ 7, 5, 13, 9, 11, 3 }));
	auto plain = [](std::vector<int> v, uint64_t start) {
		return ask_order(std::move(v), 10, start, [](int) { return true; }, [](int) { return 0; }, [](int) { return false; },
				 [](int) { return false; });
	};
	CHECK(plain({ 1, 4, 6, 9 }, 5) == (std::vector<int>{ 6, 9, 1, 4 }) && plain({ 1, 4, 6, 9 }, 15) == plain({ 1, 4, 6, 9 }, 5));
	{	// a thing's start is fixed by the asker and the thing; askers start apart
		std::set<int> firsts;
		for (int asker = 0; asker < 16; asker++) {
			CHECK(order_start(asker, 77) == order_start(asker, 77));
			firsts.insert(plain({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, order_start(asker, 77)).front());
		}
		CHECK(firsts.size() >= 5);
	}
	for (bool passed : { true, false }) {
		TestBed b(5);
		b.set.direct_both_ways = true;	// off in the tests' layouts (harness.h)
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 4, 1, 1 });
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		b.n->message(++b.t, pull_from({ want(a1, WANT_ASK) }, 4, 0));	// node 5 sends to node 4: not heard back
		b.t += 3 * S;
		for (int x : { 0, 1 })
			b.told(x, x, true);
		if (passed) {	// node 1 passes on to node 5 a record of node 4's
			NodeRecord r;
			r.shard = 0;
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++b.counter;
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = 1;
			w.h.pos = 5;
			w.data = pack_inner(record_msg(r, 4));
			b.n->message(++b.t, std::move(w));
		}
		b.io.out.clear();
		b.io.reliably = 0;
		b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));
		// in pieces, straight and through one node, each piece passed on as a datagram
		std::set<int> through;
		int straight = 0, relayed = 0;
		for (const auto &[x, m] : b.io.out) {
			Msg inner;
			if (m.h.type == K_RELAY && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == K_VALUE && inner.h.part &&
			    inner.h.src == 5) {
				through.insert(x);
				relayed++;
			}
			straight += x == 4 && m.h.type == K_VALUE && m.h.part;
		}
		CHECK(through.size() == 1 && (!passed || *through.begin() == 1) && straight >= 2 && relayed == straight && b.io.reliably == 0);
	}
	{	// a pull passed on by node 1: answered back through it, in pieces, nothing straight
		TestBed b(5);
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 4, 1, 1 });
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		b.io.out.clear();
		b.io.reliably = 0;
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = 5;
		w.data = pack_inner(pull_from({ want(a1, WANT_ALL) }, 4, 0));
		b.n->message(++b.t, std::move(w));
		int back = 0, other = 0;
		for (const auto &[x, m] : b.io.out) {
			Msg inner;
			if (x == 1 && m.h.type == K_RELAY && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == K_VALUE && inner.h.part)
				back++;
			else if (m.h.type == K_VALUE || m.h.type == K_RELAY)
				other++;
		}
		CHECK(back >= 2 && other == 0 && b.io.reliably == 0);
	}
}

// An all-reduce in slices, P of them (4 here, a slice a datagram; slices_save_ms negative: in slices whatever they save): node 1 (shard 1, rank 1,
// its shard's pusher) sends slice s of its partial sum to the nodes of shard s, waits for slice 1 of the other shards',
// has the compute side add them in rank order, keeps and multicasts the slice of the sum it gives back, then waits for
// the other slices of the sum; with all of them in, the compute side goes on with the sum, its slices one after
// another. Each slice of the sum is then given for that slice of a partial sum, its own slices stay, and a slice of a
// shard's partial sum is known to be made once the slice of the sum that shard's nodes make is in. One whose slices
// would not save time (more than slices_save_ms) goes whole.
void test_slices()
{
	TestBed b(1, {}, 4);
	b.link.datagram_max = 8;
	b.set.slices_save_ms = -1000;
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	Node &n = *b.n;
	NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	auto A = [](int q, int s, uint8_t j = 0) { return ValueName{ V_PARTIAL, j, q, 0, (uint8_t)(s + 1) }; };
	auto S = [](int s, uint8_t j = 0) { return ValueName{ V_SUM, j, 0, 0, (uint8_t)(s + 1) }; };
	std::vector<char> p(32);
	for (int i = 0; i < 32; i++)
		p[i] = (char)(i + 1);
	auto slice = [&](int s) { return std::vector<char>(p.begin() + 8 * s, p.begin() + 8 * s + 8); };
	b.io.out.clear();
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, std::vector<char>(p));
	CHECK(c.computing.sliced() && b.io.mc.empty());
	for (int s = 0; s < 4; s++)
		CHECK(c.kept.has(A(1, s)) && c.kept.at(A(1, s)).data == slice(s));
	// each slice once to each: node 9, of its shard, pushes them too (a slice from two: pushers_of), so no parity
	// (parity_to)
	std::multimap<int, ValueName> to;
	for (const auto &[x, m] : b.io.out)
		if (m.h.type == K_VALUE) {
			CHECK(m.h.part == 0 && value_name(m.h).slice >= 1 && m.data == slice(value_name(m.h).slice - 1));
			to.emplace(x, value_name(m.h));
		}
	CHECK(to == (std::multimap<int, ValueName>{ { 0, A(1, 0) }, { 2, A(1, 2) }, { 3, A(1, 3) }, { 8, A(1, 0) }, { 10, A(1, 2) }, { 11, A(1, 3) } }));
	CHECK(n.counts().pushed == 6 && n.counts().pushed_bytes == 48);
	// it waits for its rank's slices of the other shards' partial sums; one of another rank is not taken
	n.tick(++b.t);
	CHECK(c.wait.values() == (std::vector<ValueName>{ A(0, 1), A(2, 1), A(3, 1) }));
	std::vector<std::vector<char>> sl(4);
	for (int q = 0; q < 4; q++)
		sl[q] = std::vector<char>(8, (char)(10 * (q + 1)));
	n.message(++b.t, value_from(A(0, 2), sl[0], 0));
	CHECK(!c.kept.has(A(0, 2)));
	n.message(++b.t, value_from(A(0, 1), sl[0], 0));
	n.message(++b.t, value_from(A(3, 1), sl[3], 3));
	CHECK(b.io.slice_adds.empty() && c.wait.values() == (std::vector<ValueName>{ A(2, 1) }));
	n.message(++b.t, value_from(A(2, 1), sl[2], 2));
	CHECK(b.io.slice_adds.size() == 1 && b.io.slice_adds[0].slice == 1 && b.io.slice_adds[0].allreduce == 0);
	CHECK(b.io.slice_adds[0].slices == (std::vector<std::vector<char>>{ sl[0], slice(1), sl[2], sl[3] }));
	// while it is added, it waits for the other slices of the sum
	CHECK(c.computing.adding() == 0 && c.wait.values() == (std::vector<ValueName>{ S(0), S(2), S(3) }) && b.io.adds.empty());
	{	// a state that cannot go on there takes a checkpoint (Get, stuck_recovers): it waits for that and for the slices
		// still, so that it stays at its dead end (wait_for: what it waits for of its step is the same)
		const int32_t top = c.peers.top_told();
		ProtocolTest::top(c.peers) = 2;
		c.recovery.holders_told({ { 2, 9 } }, n.lay.N);
		ProtocolTest::stuck(c.wait) = true;
		CHECK(n.membership().fetching(c) && n.wanted(c) == (std::vector<ValueName>{ ValueName{ V_CHECKPOINT, 0, 1, 2 }, S(0), S(2), S(3) }));
		ProtocolTest::top(c.peers) = top;
		c.recovery.holders_told({}, n.lay.N);
		ProtocolTest::stuck(c.wait) = false;
	}
	b.io.out.clear();
	b.io.give_slices(n, ++b.t);
	const std::vector<char> s1 = b.io.slice_adds[0].sum;
	CHECK(c.kept.has(S(1)) && c.kept.at(S(1)).data == s1 && c.kept.at(S(1)).mine);
	CHECK(b.io.mc.size() == 1 && value_name(b.io.mc[0].h) == S(1) && b.io.mc[0].data == s1);
	CHECK(!c.kept.has(A(0, 1)) && !c.kept.has(A(2, 1)) && b.io.sums.empty());
	std::vector<std::vector<char>> ss(4);
	for (int s : { 0, 2, 3 })
		ss[s] = std::vector<char>(8, (char)(100 + s));
	ss[1] = s1;
	n.message(++b.t, value_from(S(3), ss[3], 3));
	n.message(++b.t, value_from(S(0), ss[0], 8));
	CHECK(b.io.sums.empty());
	n.message(++b.t, value_from(S(2), ss[2], 10));
	std::vector<char> whole;
	for (int s = 0; s < 4; s++)
		whole.insert(whole.end(), ss[s].begin(), ss[s].end());
	CHECK(b.io.sums.size() == 1 && b.io.sums[0] == whole && c.computing.allreduces_done() == 1 && c.computing.allreduce() == -1);
	for (int s = 0; s < 4; s++)
		CHECK(c.kept.has(A(1, s)) && c.kept.has(S(s)) && c.kept.at(S(s)).mine);
	// pulled: its slice for rank 0 and shard 2's, slice 0 of the sum once for both; slice 2 of the sum as it is
	b.io.out.clear();
	n.message(++b.t, pull_from({ want(A(1, 0), WANT_ALL), want(A(2, 0), WANT_ALL), want(S(2), WANT_ASK) }, 8, 0));
	std::vector<ValueName> given;
	for (const auto &[x, m] : b.io.out)
		if (m.h.type == K_VALUE && x == 8)
			given.push_back(value_name(m.h));
	CHECK(given == (std::vector<ValueName>{ S(0), S(2) }));
	// the next all-reduce: shard 2's slice of rank 1 is known made once slice 2 of its sum is in (shard 2's nodes
	// had their partial sum); shard 0's is not
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 1, std::vector<char>(p));
	CHECK(c.computing.sliced() && !n.pulling().made(c, A(2, 1, 1)) && !n.pulling().made(c, A(0, 1, 1)));
	n.message(++b.t, value_from(S(2, 1), ss[2], 10));
	CHECK(c.kept.has(S(2, 1)) && n.pulling().made(c, A(2, 1, 1)) && !n.pulling().made(c, A(0, 1, 1)));
	// the sum of all-reduce 0 gone with its own slices: those of all-reduce 1 stay
	n.message(++b.t, value_from(A(0, 1, 1), sl[0], 0));
	n.message(++b.t, value_from(A(2, 1, 1), sl[2], 2));
	n.message(++b.t, value_from(A(3, 1, 1), sl[3], 3));
	b.io.give_slices(n, ++b.t);
	n.message(++b.t, value_from(S(0, 1), ss[0], 8));
	n.message(++b.t, value_from(S(3, 1), ss[3], 3));
	CHECK(b.io.sums.size() == 2 && c.computing.allreduces_done() == 2 && !c.kept.has(A(1, 0)) && c.kept.has(A(1, 0, 1)));
	CHECK(!b.io.logged("WRONG"));
	// a partial sum of a datagram goes whole (16 bytes here, a word a slice: in slices their pieces' headers would take a
	// node's link longer, even with slices_save_ms 0), and one larger with a slices_save_ms no saving reaches
	for (const bool off : { false, true }) {
		TestBed w(1, {}, 4);
		w.link.datagram_max = 16;
		w.set.slices_save_ms = off ? 1e9 : 0;
		const NodeRequest &cw = w.c();
		w.n->partial_out(++w.t, w.n->membership().load_epoch(), 1, cw.state.version(), 0, 0, std::vector<char>(off ? 32 : 16, 1));
		CHECK(!cw.computing.sliced() && w.io.mc.size() == (off ? 3u : 1u));	// in pieces of 16 bytes, two with their parity
		for (const Msg &m : w.io.mc)
			CHECK(value_name(m.h) == (ValueName{ V_PARTIAL, 0, 1, 0 }));
	}
	// the head's (all its own: the best of them is taken) goes whole, whatever its slices would save
	TestBed h(1, {}, 4);
	h.set.slices_save_ms = -1000;
	const NodeRequest &ch = h.c();
	h.n->partial_out(++h.t, h.n->membership().load_epoch(), 1, ch.state.version(), 0, 0, std::vector<char>(32, 1), 32);
	CHECK(!ch.computing.sliced() && h.io.mc.size() == 17);	// its 16 pieces, the last twice	// in pieces of 2 bytes
}

// An all-reduce of partial sums with own bytes first (a node's share of a value put together: partial_out), in slices
// (slices_save_ms negative): only what is added is sliced. Node 1's own bytes go before its own rank's slice, which it adds
// with the other shards' slices of rank 1, and before the slice of the sum it makes; a slice of the sum without its
// own bytes is not of this all-reduce. With every slice of the sum in, the sum is their own bytes in rank order, then
// the rest of each. Partial sums of own bytes alone (an all-gather) go whole, whatever slices would save.
void test_slices_own()
{
	TestBed b(1, {}, 4);
	b.link.datagram_max = 16;
	b.set.slices_save_ms = -1000;
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	Node &n = *b.n;
	const NodeRequest &c = b.c();
	auto A = [](int q, int s) { return ValueName{ V_PARTIAL, 0, q, 0, (uint8_t)(s + 1) }; };
	auto S = [](int s) { return ValueName{ V_SUM, 0, 0, 0, (uint8_t)(s + 1) }; };
	std::vector<char> p(40);	// 8 bytes its own, then 32 to add: 4 slices of 8
	for (int i = 0; i < 40; i++)
		p[i] = (char)(i + 1);
	auto bytes = [](char v, size_t k) { return std::vector<char>(k, v); };
	auto cat = [](std::vector<char> a, const std::vector<char> &b) {
		a.insert(a.end(), b.begin(), b.end());
		return a;
	};
	const std::vector<char> own(p.begin(), p.begin() + 8);
	auto slice = [&](int s) { return std::vector<char>(p.begin() + 8 + 8 * s, p.begin() + 16 + 8 * s); };
	b.io.out.clear();
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, std::vector<char>(p), 8);
	CHECK(c.computing.sliced() && c.computing.own() == 8 && b.io.mc.empty());
	for (int s = 0; s < 4; s++)
		CHECK(c.kept.has(A(1, s)) && c.kept.at(A(1, s)).data == (s == 1 ? cat(own, slice(1)) : slice(s)));
	int pushed = 0;
	for (const auto &[x, m] : b.io.out)
		if (m.h.type == K_VALUE) {
			CHECK(value_name(m.h).slice != 2 && m.data == slice(value_name(m.h).slice - 1));
			pushed++;
		}
	CHECK(pushed == 6);
	// its rank's slices of the other shards' partial sums (what they add, without their own bytes)
	for (int q : { 0, 2, 3 })
		n.message(++b.t, value_from(A(q, 1), bytes((char)(10 * (q + 1)), 8), q));
	CHECK(b.io.slice_adds.size() == 1 && b.io.slice_adds[0].slice == 1);
	CHECK(b.io.slice_adds[0].slices == (std::vector<std::vector<char>>{ bytes(10, 8), cat(own, slice(1)), bytes(30, 8), bytes(40, 8) }));
	// the slice of the sum it makes, its own bytes before it: kept, multicast
	const std::vector<char> s1 = cat(own, bytes(51, 8));
	n.sum_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, std::vector<char>(s1));
	CHECK(c.kept.has(S(1)) && c.kept.at(S(1)).data == s1);
	CHECK(b.io.mc.size() == 1 && value_name(b.io.mc[0].h) == S(1) && b.io.mc[0].data == s1);
	// the other slices of the sum: one without its own bytes is not taken; with every one in, the sum
	std::vector<std::vector<char>> ss(4);
	for (int s : { 0, 2, 3 })
		ss[s] = cat(bytes((char)(100 + s), 8), bytes((char)(110 + s), 8));
	ss[1] = s1;
	n.message(++b.t, value_from(S(0), ss[0], 8));
	n.message(++b.t, value_from(S(2), ss[2], 2));
	CHECK(!b.io.logged("WRONG"));
	n.message(++b.t, value_from(S(3), bytes(43, 8), 3));
	CHECK(!c.kept.has(S(3)) && b.io.logged("WRONG") && b.io.sums.empty());
	n.message(++b.t, value_from(S(3), ss[3], 3));
	std::vector<char> whole;
	for (int s = 0; s < 4; s++)
		whole.insert(whole.end(), ss[s].begin(), ss[s].begin() + 8);
	for (int s = 0; s < 4; s++)
		whole.insert(whole.end(), ss[s].begin() + 8, ss[s].end());
	CHECK(b.io.sums.size() == 1 && b.io.sums[0] == whole && c.computing.allreduces_done() == 1);
	// an all-gather: whole, its 16 bytes (a datagram, with no parity) to the stage
	TestBed g(1, {}, 4);
	g.link.datagram_max = 16;
	g.set.slices_save_ms = -1000;
	const NodeRequest &cg = g.c();
	g.n->partial_out(++g.t, g.n->membership().load_epoch(), 1, cg.state.version(), 0, 0, bytes(7, 16), 16);
	CHECK(!cg.computing.sliced() && g.io.mc.size() == 1 && value_name(g.io.mc[0].h) == (ValueName{ V_PARTIAL, 0, 1, 0 }));
}

// A slice of the sum this node's shard makes, part of which came from the shard's other node, which is then gone
// (Keep): node 1 waits for its rank's slice of shard 2's partial sum, one piece short, and pulls what is missing of the
// slice of the sum instead, which stands for it, until it has pulled that from every node that can have it (node 9,
// gone) with none of it coming; then the slice of shard 2's partial sum itself, from node 2, which has it, and it makes
// the slice of the sum of its own inputs. Pulling the slice of the sum only (node 2 has it not), it would wait for what
// it makes, and its "not yet" would hold the stage.
void test_slice_maker_gone()
{
	TestBed b(1, {}, 4);
	b.link.datagram_max = 2;
	b.set.slices_save_ms = -1000;
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	Node &n = *b.n;
	const NodeRequest &c = b.c();
	auto A = [](int q, int s) { return ValueName{ V_PARTIAL, 0, q, 0, (uint8_t)(s + 1) }; };
	const ValueName s1{ V_SUM, 0, 0, 0, 2 };
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, std::vector<char>(32, 1));
	CHECK(c.computing.sliced());
	for (const Msg &m : pieces_of(value_from(A(0, 1), std::vector<char>(8, 10), 0), 2))
		n.message(++b.t, Msg(m));
	for (const Msg &m : pieces_of(value_from(A(3, 1), std::vector<char>(8, 40), 3), 2))
		n.message(++b.t, Msg(m));
	const std::vector<Msg> a2 = pieces_of(value_from(A(2, 1), std::vector<char>(8, 30), 2), 2);
	const std::vector<Msg> ss = pieces_of(value_from(s1, std::vector<char>(8, 77), 9), 2);
	CHECK(a2.size() == 4 && ss.size() == 4);
	for (int i : { 0, 1, 2 })
		n.message(++b.t, Msg(a2[i]));
	for (int i : { 0, 2 })
		n.message(++b.t, Msg(ss[i]));
	CHECK(c.wait.values() == (std::vector<ValueName>{ A(2, 1) }) && c.incoming.has(A(2, 1)) && c.incoming.has(s1));
	CHECK(c.wait.pulled_as(A(2, 1), c.incoming, n.membership().roles(), n.lay) == s1);
	// node 9 answers nothing; nodes 2 and 10 have shard 2's slice and give what is pulled of it, and have not the
	// slice of the sum; the rest have neither
	bool sum_pulled = false;
	const uint64_t t0 = b.t;
	for (uint64_t t = t0 + MS; t < t0 + 3 * S && b.io.slice_adds.empty(); t += MS) {
		b.io.out.clear();
		n.tick(t);
		b.t = t;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws) {
				if (x == 9)
					continue;
				sum_pulled = sum_pulled || w.name == s1;
				if ((x == 2 || x == 10) && w.name == A(2, 1)) {
					if (w.how == WANT_ASK || w.how == WANT_SAY)
						b.said(x, { w.name }, NAME_HAVE, 1);
					else
						for (const Msg &m : a2)
							n.message(++b.t, Msg(m));
				} else
					b.said(x, { w.name }, 0, 1);
			}
	}
	CHECK(sum_pulled && b.io.slice_adds.size() == 1 && b.io.slice_adds[0].slice == 1);
	CHECK(b.io.slice_adds[0].slices[2] == std::vector<char>(8, 30));
	b.io.give_slices(n, ++b.t);
	CHECK(c.kept.has(s1) && c.kept.at(s1).mine && !c.incoming.has(s1));
	CHECK(!b.io.logged("WRONG"));
}

// Where an all-reduce goes in slices (allreduce_in_slices): where they end it sooner on its busiest node, a pusher
// (allreduce_ms): the longer of its link's busier way (Link::mbit, 100; each piece with its header) and its core (the
// datagrams it takes in and sends, at the device's 60.256 and 26.432 µs), and a trip a round (Link::delay_ms, 0.4 ms),
// two in slices. A slice comes from two nodes of its shard (Settings::slice_pushers; as many as it has), a value in
// pieces from one node with its parity (parity_to; a value of one datagram has none). A decode step's partial sum is
// 8 KB (7 pieces, the last of 992 bytes), a chunk's of 64 tokens 512 KB, the head's best token 8 bytes.
void test_slices_when()
{
	auto layout = [](int G, int P, int N) {
		Layout l;
		l.G = G;
		l.P = P;
		l.S = G * P;
		l.N = N;
		return l;
	};
	auto near = [](double x, double y) { return std::abs(x - y) < 1e-6; };
	const size_t token = 8192, chunk = 64 * 8192;
	Link link;	// the device's
	link.core_in_us = 60.256;
	link.core_out_us = 26.432;
	const Settings set;
	auto load = [&](const Layout &l, size_t b, bool slices, size_t own = 0) { return allreduce_load(l, link, set, b, slices, own); };
	auto ms = [&](const Layout &l, size_t b, bool slices, size_t own = 0) { return allreduce_ms(l, link, set, b, slices, own); };
	auto sliced = [&](const Layout &l, size_t b, size_t own = 0) { return allreduce_in_slices(l, link, set, b, own); };
	// 14 x 16 shards, one node each: whole, a node takes in 15 partial sums of 7 pieces and their parity (120
	// datagrams, 11.9 ms of its link down, 7.2 of its core) in a trip; in slices, a slice of each of 15 partial sums and
	// each of 15 slices of the sum (30 datagrams), and sends its 15 slices and its slice of the sum, once: its core's
	// 2.23 ms, in two trips. Every partial sum in slices, not the head's
	Layout g = layout(14, 16, 224);
	const AllreduceLoad gw = load(g, token, false), gs = load(g, token, true);
	CHECK(gw.down == 15 * (8192 + 7 * 64.0 + 1202 + 64) && gw.in == 120 && gw.out == 8 && gw.rounds == 1);
	CHECK(gs.down == 30 * (512 + 64.0) && gs.up == 16 * (512 + 64.0) && gs.in == 30 && gs.out == 16 && gs.rounds == 2);
	CHECK(near(ms(g, token, false), gw.down * 8 / 1e5 + 0.4) && near(ms(g, token, true), (30 * 60.256 + 16 * 26.432) / 1e3 + 0.8));
	CHECK(sliced(g, token) && sliced(g, chunk) && !sliced(g, 8));
	// a mix's projection down (hc_lr + hc = 260 floats a token, all added): a decode step's 1040 bytes, a datagram whole
	// (15 taken in: 1.32 ms of the link down, more than the core's 0.93), against 15 slices of at most 17 floats and
	// 15 of the sum, 30 datagrams taken in and 16 sent: the core's 2.23 ms and a trip more. Whole; a chunk's of 8
	// tokens in slices. With the core not charged, the slices' bytes alone: in slices
	CHECK(near(ms(g, 1040, false), 15 * (1040 + 64.0) * 8 / 1e5 + 0.4) && !sliced(g, 1040) && sliced(g, 8 * 1040));
	CHECK(allreduce_in_slices(g, Link{}, set, 1040));
	// 14 x 16 shards, two nodes each and 64 spares (three on some shards): a slice from each of two nodes, a node takes
	// in 60 and a pusher sends a slice to each of 15 x 3 nodes: still far less than 15 partial sums whole. With five
	// nodes a shard (1120) and a slice from one of them, a node takes in half as many
	Layout a = layout(14, 16, 512);
	const AllreduceLoad as = load(a, token, true);
	CHECK(as.down == 60 * (512 + 64.0) && as.in == 60 && as.out == 46 && sliced(a, token) && sliced(a, chunk));
	Settings one;
	one.slice_pushers = 1;
	CHECK(allreduce_load(layout(14, 16, 1120), link, one, token, true).in == 30);
	CHECK(allreduce_load(layout(14, 16, 1120), link, set, token, true).in == 60);
	// 2 x 8, one node each: 14 slices of an eighth (a datagram each, from one node: no parity) against 7 partial sums
	Layout b = layout(2, 8, 16);
	CHECK(load(b, token, true).down == 14 * (1024 + 64.0) && sliced(b, token) && sliced(b, chunk) && !sliced(b, 1040));
	// 2 x 4 and 3 x 3, two nodes a shard or three: whole, the two copies of each slice taking the link (and the core)
	// about as much as the partial sums whole, or more, and a trip more; with one node a shard, 2 x 4's in slices (a
	// token's 6 slices of a quarter, 2 pieces and their parity: 2.45 ms against 2.78)
	Layout c = layout(2, 4, 12), d = layout(3, 3, 18), c1 = layout(2, 4, 8);
	CHECK(!sliced(c, token) && !sliced(d, token) && !sliced(c, chunk) && !sliced(d, chunk));
	CHECK(load(c1, token, true).down == 6 * (2048 + 2 * 64.0 + 1202 + 64) && sliced(c1, token) && sliced(c1, chunk));
	// 2 x 2: none, a node's links would carry as much and a trip more; with slices_save_ms negative, every one that can
	Layout e = layout(2, 2, 4);
	CHECK(!sliced(e, token) && !sliced(e, chunk));
	Settings any;
	any.slices_save_ms = -1000;
	CHECK(allreduce_in_slices(e, link, any, token) && allreduce_in_slices(e, link, any, chunk) && !allreduce_in_slices(e, link, any, 4));
	// with own bytes first (a node's share of a value put together: partial_out), only what is added goes in slices,
	// the own bytes once, before the slice of the sum. 14 x 16, one node a shard: a decode step's FFN input (a share of
	// 512 bytes and 1024 to add) takes in 15 slices of 64 bytes and 15 of the sum of 576, each a datagram (no parity),
	// against 15 partial sums of two pieces and their parity whole (45 datagrams, 3.5 ms of the link down): in slices,
	// as a chunk's of 8 tokens; the mixer's input, the share alone (an all-gather), goes whole, whatever slices would save
	CHECK(load(g, 1536, false, 512).down == 15 * (1536 + 2 * 64.0 + 1202 + 64) && load(g, 1536, false, 512).in == 45);
	CHECK(load(g, 1536, true, 512).down == 15 * ((64 + 64.0) + (576 + 64.0)));
	CHECK(sliced(g, 1536, 512) && sliced(g, 8 * 1536, 8 * 512));
	CHECK(!sliced(g, 512, 512) && !allreduce_in_slices(g, link, any, 8 * 512, 8 * 512) && !allreduce_in_slices(e, link, any, 8, 8));
	// a slower link: the bytes weigh more, 2 x 4 (two nodes each) a token's in slices at 10 Mbit; a longer trip, fewer:
	// at 2 ms one way, 14 x 16's FFN input whole; with a slices_save_ms no saving reaches, none
	Link slow = link, far = link;
	slow.mbit = 10;
	far.delay_ms = 2;
	CHECK(allreduce_in_slices(c, slow, set, token) && !allreduce_in_slices(g, far, set, 1536, 512));
	Settings whole;
	whole.slices_save_ms = 1e9;
	CHECK(!allreduce_in_slices(a, link, whole, token) && !allreduce_in_slices(a, link, whole, chunk));
}

// A node asked about a value it makes and has not made yet, on its way to it (its state usable, at the step before),
// tells the asker when it has made it (promise): the value when asked for it (WANT_ASK) and it fits a datagram (how 0),
// else that it has it (how 1: asked only to say; how 3: larger than a datagram); nothing when its push went to the asker
// (how 2: node 5 the pusher, node 1 not usable; the push its one datagram, once). Node 5 (shard 1) computes step 0;
// node 4 asks about shard 1's partial sum of all-reduce 0. A question about a value of a step beyond the next is no
// promise.
void test_promise()
{
	for (int how : { 0, 1, 2, 3 }) {
		TestBed b(5);
		if (how == 2)
			b.told(1, 1, false);
		const NodeRequest &c = b.c();
		Node &n = *b.n;
		const ValueName a{ V_PARTIAL, 0, 1, 0 }, far{ V_PARTIAL, 0, 1, 1 };
		n.message(++b.t, pull_from({ want(a, how == 1 ? WANT_SAY : WANT_ASK), want(far, WANT_ASK) }, 4, 0));
		CHECK(c.promises.all().count(a) && c.promises.all().at(a).count(4) && !c.promises.all().count(far));
		CHECK(pushes_by_record(n, c) == (how == 2));
		b.io.out.clear();
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, how == 3 ? std::vector<char>{ 4, 1, 1 } : std::vector<char>{ 4, 1 });
		int values = 0;
		for (const auto &[x, m] : b.io.out)
			values += x == 4 && m.h.type == K_VALUE && value_name(m.h) == a;
		for (const Msg &m : b.io.mc)
			values += m.h.type == K_VALUE && value_name(m.h) == a;
		const std::vector<ValueName> said = said_to(b.io, 4);
		const bool have = std::count(said.begin(), said.end(), ValueName{ (uint8_t)(V_PARTIAL | NAME_HAVE), 0, 1, 0 }) == 1;
		CHECK(!c.promises.all().count(a) && n.counts().promises_kept == (how == 2 ? 0u : 1u));
		CHECK(values == (how == 0 || how == 2 ? 1 : 0) && have == (how == 1 || how == 3));
	}
}

// A slice of an all-reduce goes from two nodes of its shard (pushers_of): node 9, the second of shard 1, pushes its
// slices to the nodes of each other shard and multicasts its slice of the sum, as node 1 does, each one datagram once
// (the other's is its copy); its partial sum whole it does not push. A slice of which nothing came is lost once both
// have passed it: node 0 (shard 0) waits for shard 1's slice of rank 0; shard 1's slice of the sum from node 1 shows
// node 1 sent it, not node 9 (no pull), then node 9's shows that both did (pulled at once). With node 9's record not
// usable, node 1 alone pushes it: pulled after node 1's.
void test_slices_two_pushers()
{
	auto A = [](int q, int s) { return ValueName{ V_PARTIAL, 0, q, 0, (uint8_t)(s + 1) }; };
	auto Sl = [](int s) { return ValueName{ V_SUM, 0, 0, 0, (uint8_t)(s + 1) }; };
	std::vector<char> p(32);
	for (int i = 0; i < 32; i++)
		p[i] = (char)(i + 1);
	{
		TestBed b(9, {}, 4);
		b.link.datagram_max = 8;
		b.set.slices_save_ms = -1000;
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		CHECK(NodeRequest::pushers_of(A(1, 0), n.set) == 2 && NodeRequest::pushers_of(Sl(1), n.set) == 2 && NodeRequest::pushers_of(ValueName{ V_PARTIAL, 0, 1, 0 }, n.set) == 1);
		b.io.out.clear();
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, std::vector<char>(p));
		CHECK(c.computing.sliced());
		std::multimap<int, ValueName> to;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == K_VALUE)
				to.emplace(x, value_name(m.h));
		CHECK(to == (std::multimap<int, ValueName>{ { 0, A(1, 0) }, { 2, A(1, 2) }, { 3, A(1, 3) }, { 8, A(1, 0) }, { 10, A(1, 2) }, { 11, A(1, 3) } }));
		for (int q : { 0, 2, 3 })
			n.message(++b.t, value_from(A(q, 1), std::vector<char>(8, (char)q), q));
		b.io.give_slices(n, ++b.t);
		CHECK(b.io.mc.size() == 1 && value_name(b.io.mc[0].h) == Sl(1));
	}
	{	// its partial sum whole: node 1 pushes it, node 9 does not
		TestBed b(9, {}, 4);
		b.link.datagram_max = 8;
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		CHECK(!c.computing.sliced() && b.io.mc.empty() && std::none_of(b.io.out.begin(), b.io.out.end(), [](const auto &o) { return o.second.h.type == K_VALUE; }));
	}
	for (bool nine : { true, false }) {
		TestBed b(0, {}, 4);
		b.link.datagram_max = 8;
		b.set.slices_save_ms = -1000;
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		b.told(9, 1, nine);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		uint64_t t = b.t + 1;
		n.partial_out(t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, std::vector<char>(p));
		n.message(t += MS, value_from(A(2, 0), std::vector<char>(8, 2), 2));
		n.message(t += MS, value_from(A(3, 0), std::vector<char>(8, 3), 3));
		n.tick(t += MS);
		CHECK(c.computing.sliced() && c.wait.values() == (std::vector<ValueName>{ A(1, 0) }));
		auto asked = [&] {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == A(1, 0))
						return true;
			return false;
		};
		b.io.out.clear();
		n.message(t += MS, value_from(Sl(1), std::vector<char>(8, 1), 1));
		CHECK(asked() == !nine && n.counts().lost_by_order == (nine ? 0u : 1u));
		if (!nine)
			continue;
		n.message(t += MS, value_from(Sl(1), std::vector<char>(8, 1), 9));
		CHECK(t - b.t < (uint64_t)ms_ns(b.set.quiet_ms) && asked() && n.counts().lost_by_order == 1);
	}
}

// Of a value that comes with its parity (with_parity: node 2 alone pushes shard 2's partial sums to node 6), a piece
// lost by what came after it is not pulled before the parity came, which puts one piece together (how 0: none
// pulled); two lost, they are pulled when it came (how 1); the parity lost too, quiet_ms after the value's last piece
// came, the node woken then (reached): the link quiet (how 2), or not, another value's pieces coming (how 3)
void test_parity_awaited()
{
	const ValueName a2{ V_PARTIAL, 0, 2, 0 };
	for (int how : { 0, 1, 2, 3 }) {
		TestBed b(6, {}, 3);
		b.told(2, 2, true);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		uint64_t t = b.t + 1;
		n.partial_out(t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> twos = pieces_of(value_from(a2, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 2), 2);
		CHECK(twos.size() == 5 && n.pushing().with_parity(c, a2, 2, 6));
		auto pulled = [&](PullItem &got) {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == a2 && x == 2) {
						got = w;
						return true;
					}
			return false;
		};
		b.io.out.clear();
		PullItem w;
		n.message(t += MS, Msg(twos[0]));
		n.message(t += MS, Msg(twos[2]));	// piece 1 lost
		n.message(t += MS, Msg(twos[3]));
		if (how != 1)
			n.message(t += MS, Msg(twos[4]));
		CHECK(!pulled(w) && c.incoming.has(a2) && c.incoming.of(a2)->lost() == (how == 1 ? 1 : 1));
		if (how >= 2) {
			const uint64_t due = t + ms_ns(b.set.quiet_ms);
			const std::vector<Msg> other = pieces_of(value_from(ValueName{ V_PARTIAL, 1, 1, 0 }, std::vector<char>(40, 1), 1), 2);
			for (size_t i = 0; how == 3 && i < 6; i++)	// the link not quiet
				n.message(t + (i + 1) * 3 * MS, Msg(other[i]));
			b.io.wakes.clear();
			n.tick(due - 1);
			CHECK(!pulled(w) && std::find(b.io.wakes.begin(), b.io.wakes.end(), due) != b.io.wakes.end());
			n.woken(due);
			CHECK(pulled(w) && w.how == WANT_THESE && w.wants(1) && !w.wants(0) && !w.wants(4));
			CHECK((how == 3) == (n.down().quiet_at() > due));
			continue;
		}
		n.message(t += MS, parity_of(twos, 2));
		if (how == 0)
			CHECK(!pulled(w) && !c.incoming.has(a2));
		else
			CHECK(pulled(w) && w.how == WANT_THESE && w.wants(1) && w.wants(4) && !w.wants(0) && !w.wants(2) && !w.wants(3));
	}
}

// A value lost is found by what comes after it from the node that sends it (the making order): node 6 (shard 0) waits at
// all-reduce 0 for shard 1's and shard 2's partial sums; shard 2's come piece by piece (the link is not quiet), shard 1's
// does not (how 0: nothing of it; how 1: its first piece of two). A partial sum of all-reduce 1 from node 7 (shard 1, not
// its pusher) shows shard 1's of all-reduce 0 made, nothing more: none is pulled. The same from node 1, shard 1's pusher,
// shows that node 1 sent it before: it is lost, and pulled from node 1 at once, whole or its missing piece. Passed on by
// another node (how 2), it shows nothing: another path, in no order with node 1's own.
void test_lost_by_order()
{
	for (int how : { 0, 1, 2 }) {
		TestBed b(6, {}, 3);
		b.told(2, 2, true);
		b.told(7, 1, true);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 }, a2{ V_PARTIAL, 0, 2, 0 }, later{ V_PARTIAL, 1, 1, 0 };
		uint64_t t = b.t + 1;
		n.partial_out(t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> twos = pieces_of(value_from(a2, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 2), 2);
		const std::vector<Msg> ones = pieces_of(value_from(a1, { 4, 1, 1, 1 }, 1), 2);
		CHECK(twos.size() == 5 && ones.size() == 2);
		if (how == 1)
			n.message(t += MS, Msg(ones[0]));
		auto pulled = [&](PullItem &got) {	// a1 pulled from node 1
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == a1 && x == 1) {
						got = w;
						return true;
					}
			return false;
		};
		auto asked = [&] {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == a1)
						return true;
			return false;
		};
		n.message(t += MS, Msg(twos[0]));
		b.io.out.clear();
		n.message(t += MS, value_from(later, { 5, 1 }, 7));
		n.tick(t += MS);
		CHECK(n.pulling().made(c, a1) && !asked() && c.wait.values() == (std::vector<ValueName>{ a1, a2 }));
		n.message(t += MS, Msg(twos[1]));
		if (how == 2) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = 9;
			w.h.pos = 6;
			w.data = pack_inner(value_from(later, { 5, 1 }, 1));
			n.message(t += MS, std::move(w));
		} else
			n.message(t += MS, value_from(later, { 5, 1 }, 1));
		CHECK(t - b.t < (uint64_t)ms_ns(b.set.quiet_ms) && t < n.down().quiet_at());
		if (how == 2) {
			CHECK(!asked() && n.counts().lost_by_order == 0);
			continue;
		}
		PullItem w;
		CHECK(pulled(w) && n.counts().lost_by_order == 1);
		if (how == 0)
			CHECK(w.how == WANT_ALL);
		else
			CHECK(w.how == WANT_THESE && w.count == 2 && !w.wants(0) && w.wants(1));
	}
}

// A value of which nothing came is lost once its pusher says straight that it has it, none of it on its way (its push to
// this node, if any, left before its answer, and one node's datagrams to another keep their order): node 4 (shard 0)
// waits at all-reduce 0 for shard 1's partial sum, which node 1 pushes. Node 5's of all-reduce 1 (shard 1, not its
// pusher) shows it made, and keeps the link from being quiet: node 4 asks nodes 0, 1 and 5, node 5 for it (heard
// lately). Node 1 says it has it (how 0), then node 5: pulled whole at once, though node 0 has not answered and the
// link is not quiet. Passed on by another node (how 1), node 1's answer shows nothing (another path); nor does node 5's
// alone (how 2: it does not push it): pulled once the link is quiet, as before.
void test_lost_by_answer()
{
	for (int how : { 0, 1, 2 }) {
		TestBed b;
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 }, later{ V_PARTIAL, 1, 1, 0 };
		CHECK(c.pusher_of(1, a1, n.membership().facts()) && !c.pusher_of(5, a1, n.membership().facts()));
		uint64_t t = b.t + 1;
		n.partial_out(t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		n.message(t += MS, value_from(later, { 5, 1 }, 5));
		std::set<int> asked;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws)
				if (w.name == a1)
					asked.insert(x);
		CHECK(n.pulling().made(c, a1) && c.wait.values() == std::vector<ValueName>{ a1 } && asked == (std::set<int>{ 0, 1, 5 }));
		CHECK(ProtocolTest::value_from(c.wait, n.membership().roles().group(a1)) == 5);
		b.io.out.clear();
		b.t = t + MS;
		if (how == 0)
			b.said(1, { a1 }, NAME_HAVE, 1);
		else if (how == 1) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = 2;
			w.h.pos = 4;
			w.data = pack_inner(b.said_msg(1, { a1 }, NAME_HAVE, 1));
			n.message(++b.t, std::move(w));
		}
		CHECK(pulls_of(b.io).empty() && n.pulling().sender_passed(c, a1) == (how == 0 ? 1 : -1));	// node 5's answer awaited
		b.said(5, { a1 }, NAME_HAVE, 1);
		CHECK(c.wait.reply(a1, 5) == HAS && c.asked.pulled(0) && b.t < n.down().quiet_at());
		auto pulled = [&] {
			const auto p = pulls_of(b.io);
			return p.size() == 1 && p[0].second.size() == 1 && p[0].second[0].name == a1 && p[0].second[0].how == WANT_ALL;
		};
		if (how == 0) {
			CHECK(pulled());
			continue;
		}
		CHECK(pulls_of(b.io).empty());
		n.tick(n.down().quiet_at() - 1);
		CHECK(pulls_of(b.io).empty());
		n.tick(n.down().quiet_at());
		CHECK(pulled());
	}
}

// What shows a value lost may be in hand as a wait begins: the value is pulled then, not at the next tick. Node 6
// (shard 0) waits at all-reduce 0 for shard 1's and shard 2's partial sums. Node 1, shard 1's pusher, sends its partial
// sum of all-reduce 1 before node 6 has made its own: node 1 passed shard 1's of all-reduce 0, which did not come. As
// node 6 begins to wait, that is pulled whole from node 1 at once; shard 2's, which nothing shows lost, is not pulled
// by piece; the link is not quiet.
void test_lost_before_the_wait()
{
	TestBed b(6, {}, 3);
	b.told(2, 2, true);
	b.told(7, 1, true);
	Node &n = *b.n;
	const NodeRequest &c = b.c();
	const ValueName a1{ V_PARTIAL, 0, 1, 0 }, later{ V_PARTIAL, 1, 1, 0 };
	n.message(++b.t, value_from(later, { 5, 1 }, 1));
	CHECK(c.computing.on() && c.wait.values().empty() && n.pulling().sender_passed(c, a1) == 1);
	b.io.out.clear();
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
	CHECK(c.wait.values() == (std::vector<ValueName>{ a1, ValueName{ V_PARTIAL, 0, 2, 0 } }));
	std::vector<std::tuple<int, ValueName, uint16_t>> by_piece;	// the pulls by piece sent (not the asks)
	for (const auto &[x, ws] : pulls_of(b.io))
		for (const PullItem &w : ws)
			if (w.how == WANT_ALL || w.how == WANT_THESE)
				by_piece.push_back({ x, w.name, w.how });
	CHECK(by_piece == (std::vector<std::tuple<int, ValueName, uint16_t>>{ { 1, a1, WANT_ALL } }) && b.t < n.down().quiet_at());
}

// The head over every shard (HEAD_ALLREDUCE), at the last stage: its input, made before the head's all-reduce
// (hidden_out), is kept and multicast to each stage whose partner this shard is (Layout::head_from: stage 0's, rank
// 0); its partial sum of the head waits for those stages' shards' bests: its rows' best, then theirs in shard order,
// pushed to its stage once they are here. The head's all-reduce adds the last stage's shards' partial sums.
void test_head_last_stage()
{
	TestBed b(6);	// shard 2: stage 1's rank 0
	Node &n = *b.n;
	NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
	ProtocolTest::tokens(c.kept).clear();	// the step's token not had (test_head_token)
	CHECK(n.lay.head_from(0) == 2);
	std::vector<char> d(14, 1);
	const int32_t shape[2] = { c.shape.M(), c.shape.last() };
	memcpy(d.data(), shape, 8);
	Msg h0 = value_from(ValueName{ V_HIDDEN, 0, 0, 0 }, d, 4);
	h0.h.T = 1;
	for (const Msg &v : pieces_of(std::move(h0), 2))
		n.message(++b.t, Msg(v));
	CHECK(c.computing.on() && c.computing.step() == 0);
	b.io.mc.clear();
	b.io.mc_to.clear();
	n.hidden_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, { 9, 8 });
	const ValueName e0{ V_HIDDEN, 0, 1, 0 };
	CHECK(c.kept.has(e0) && c.kept.at(e0).data.size() == 14 && c.kept.at(e0).data[12] == 9 &&
	      c.kept.at(e0).data[13] == 8 && c.kept.at(e0).T == 1);
	CHECK(!b.io.mc_to.empty() && std::count(b.io.mc_to.begin(), b.io.mc_to.end(), 0) == (long)b.io.mc_to.size());
	// its rows' best: its partial sum of the head waits for stage 0's shards' (it is their partner)
	b.io.mc_to.clear();
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, HEAD_ALLREDUCE, { 12, 0, 0, 0, 0, 0, 0, 0 });
	auto head_of = [](int32_t q) { return ValueName{ V_PARTIAL, HEAD_ALLREDUCE, q, 0 }; };
	CHECK(b.io.mc_to.empty() && !c.kept.has(head_of(2)));
	const std::vector<ValueName> w = n.wanted(c);
	CHECK(std::count(w.begin(), w.end(), head_of(0)) && std::count(w.begin(), w.end(), head_of(1)) &&
	      std::count(w.begin(), w.end(), head_of(3)) && !std::count(w.begin(), w.end(), head_of(2)));
	// the others' come: shard 3's (its rows' best: the partner of none) from node 7, stage 0's shards' from their nodes
	for (const auto &[q, x] : std::vector<std::pair<int32_t, int>>{ { 3, 7 }, { 1, 5 }, { 0, 4 } }) {
		CHECK(b.io.adds.empty() && b.io.mc_to.empty());
		for (const Msg &v : pieces_of(value_from(head_of(q), { (char)(10 + q), 0, 0, 0, 0, 0, 0, 0 }, x), 2))
			n.message(++b.t, Msg(v));
	}
	CHECK(!b.io.mc_to.empty() && std::count(b.io.mc_to.begin(), b.io.mc_to.end(), 1) == (long)b.io.mc_to.size());
	CHECK(c.kept.has(head_of(2)) && c.kept.at(head_of(2)).data.size() == 24 && c.kept.at(head_of(2)).mine);
	CHECK(b.io.adds.size() == 1 && b.io.adds[0].allreduce == HEAD_ALLREDUCE && b.io.adds[0].partials.size() == 2);
	const std::vector<char> &own = b.io.adds[0].partials[0];
	CHECK(own.size() == 24 && own[0] == 12 && own[8] == 10 && own[16] == 11);
	CHECK(b.io.adds[0].partials[1].size() == 8 && b.io.adds[0].partials[1][0] == 13);
	b.io.give_sums(n, ++b.t);
	for (int q : { 0, 1, 3 })
		CHECK(!c.kept.has(head_of(q)));
	StepResult dn;
	dn.has_token = true;
	dn.token = 7;
	n.done(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, std::move(dn));
	CHECK(c.state.done() == 0 && c.kept.has(e0));
}

// The head's all-reduce at the last stage, the step's token not had: the node waits for every shard's partial sum of
// the head, or the step's token, which stands for their sum (a node of the last stage that has it runs the step
// without the head, and makes no partial sum of it); none of them is at a dead end. The token comes from a node that
// did the step: the compute side goes on with it, no partial sums added. A step whose token the node has when it
// begins runs without the head.
void test_head_token()
{
	for (const bool had : { false, true }) {
		TestBed b(6);	// shard 2: stage 1's rank 0
		Node &n = *b.n;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		if (!had)
			ProtocolTest::tokens(c.kept).clear();
		std::vector<char> d(14, 1);
		const int32_t shape[2] = { c.shape.M(), c.shape.last() };
		memcpy(d.data(), shape, 8);
		Msg h0 = value_from(ValueName{ V_HIDDEN, 0, 0, 0 }, d, 4);
		h0.h.T = 1;
		h0.h.flags |= FINAL;
		for (const Msg &v : pieces_of(std::move(h0), 2))
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 0 && b.io.finals.size() == 1 && b.io.finals[0] == !had);
		if (had)
			continue;
		n.hidden_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, { 9, 8 });
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, HEAD_ALLREDUCE, { 12, 0, 0, 0, 0, 0, 0, 0 });
		const ValueName tok{ V_TOKEN, 0, 0, 0 }, h3{ V_PARTIAL, HEAD_ALLREDUCE, 3, 0 }, h0n{ V_PARTIAL, HEAD_ALLREDUCE, 0, 0 };
		const std::vector<ValueName> w = n.wanted(c);
		CHECK(std::count(w.begin(), w.end(), tok) && std::count(w.begin(), w.end(), h3) && std::count(w.begin(), w.end(), h0n));
		CHECK(!n.pulling().dead_end(c, h3) && !n.pulling().dead_end(c, h0n));
		b.io.sums.clear();
		n.message(++b.t, value_from(tok, { 70, 0, 0, 0 }, 7));
		CHECK(b.io.adds.empty() && b.io.sums.size() == 1 && b.io.sums[0].size() == 8 && b.io.sums[0][0] == 70);
		CHECK(n.wanted(c).empty() && c.computing.allreduce() < 0);
		StepResult dn;
		dn.has_token = true;
		dn.token = 70;
		b.io.out.clear();
		n.done(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, std::move(dn));
		CHECK(c.state.done() == 0 && c.kept.token_of(0) == 70);
		// the step's token pushed to stage 0's nodes of this rank (node 0) and to the client, each once (one datagram:
		// no parity, though this node, the only one of its shard, pushes it alone)
		std::multiset<int> to;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == K_VALUE && value_name(m.h) == tok)
				to.insert(x);
		CHECK((to == std::multiset<int>{ 0, 8 }));
	}
}

// The head over every shard, at a stage before the last, of no state: the last stage's input to the head comes
// (taken while its partial sum of the head is to be made); the compute side computes the shard's rows of it, one step
// at a time; the best of them is kept as this node's partial sum of the head and pushed to the nodes of its stage's
// partner (not the stage), and the input goes. Once the last stage has done a step (it has the token), the step's
// input is not taken.
void test_head_other_stage()
{
	// this node holds a state of the request (computing its step 0); a prompt's chunk's values kept `kept` steps
	for (const auto &[held, kept] : { std::pair{ true, 1 }, std::pair{ false, 1 }, std::pair{ false, 16 } }) {
		TestBed b(4);	// shard 0, stage 0
		b.set.chunks_kept = kept;
		Node &n = *b.n;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		b.told(0, 0, false);	// node 0 not usable: node 4 pushes shard 0's values
		b.told(2, 2, true);	// stage 0's partner, shard 2
		b.told(6, 2, true);
		if (!held)
			ProtocolTest::drop_state(n, c);
		CHECK(c.state.held() == held);
		auto input = [&](int32_t step, char x, int src, uint32_t top) {
			std::vector<char> d(14, x);
			const int32_t M = 1, last = 8;
			memcpy(d.data(), &M, 4);
			memcpy(d.data() + 4, &last, 4);
			Msg v = value_from(ValueName{ V_HIDDEN, 0, 1, step }, d, src);
			v.h.T = 1;
			v.h.aux2 = top;
			for (const Msg &p : pieces_of(std::move(v), 2))
				n.message(++b.t, Msg(p));
		};
		const ValueName e0{ V_HIDDEN, 0, 1, 0 }, e1{ V_HIDDEN, 0, 1, 1 }, h0{ V_PARTIAL, HEAD_ALLREDUCE, 0, 0 };
		input(0, 9, 2, 0);
		CHECK(b.io.heads.size() == 1 && b.io.heads[0] == std::make_pair(1u, 0) &&
		      b.io.head_inputs[0] == (std::vector<char>{ 9, 9 }) && c.head.step() == 0);
		input(1, 7, 6, 0);	// taken, its rows computed after step 0's
		CHECK(b.io.heads.size() == 1 && c.kept.has(e1));
		b.io.mc.clear();
		b.io.mc_to.clear();
		b.io.out.clear();
		n.head_made(++b.t, n.membership().load_epoch(), 1, 0, { 3, 0, 0, 0, 5, 0, 0, 0 });
		CHECK(c.kept.has(h0) && c.kept.at(h0).mine && !c.kept.has(e0) && n.counts().head_rows_computed == 1);
		std::set<int> to;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == K_VALUE)
				to.insert(x);
		CHECK(b.io.mc_to.empty() && (to == std::set<int>{ 2, 6 }));
		CHECK(b.io.heads.size() == 2 && b.io.heads[1] == std::make_pair(1u, 1) && b.io.head_inputs[1] == (std::vector<char>{ 7, 7 }));
		input(0, 9, 2, 0);	// made: not taken again
		CHECK(!c.kept.has(e0) && b.io.heads.size() == 2);
		// the last stage has done step 1: step 2's input taken, step 1's rows computed still but not given again
		input(2, 4, 2, 2);
		CHECK(c.peers.top_told() == 1 && c.kept.has(ValueName{ V_HIDDEN, 0, 1, 2 }) && !n.takes_head_input(c, 1));
		n.head_made(++b.t, n.membership().load_epoch(), 1, 1, { 3, 0, 0, 0, 5, 0, 0, 0 });
		CHECK(b.io.heads.size() == 3 && b.io.heads[2] == std::make_pair(1u, 2));
		// a tick: of no state, the node takes the empty state (an attempt from -1) where the kept line is not past it;
		// the head's values stay, its rows being computed given again. One chunk kept, the last stage at step 1: step
		// 0's values are gone, and it takes nothing (Get)
		n.tick(b.t += S);
		const bool takes = !held && kept > 1;
		CHECK(!c.kept.has(e1) && c.kept.has(ValueName{ V_HIDDEN, 0, 1, 2 }) && c.head.step() == 2 && c.state.held() == (held || takes));
		CHECK(b.io.heads.size() == (takes ? 4u : 3u) && b.io.heads.back() == std::make_pair(1u, 2));
		CHECK(!n.pulling().dead_end(c, ValueName{ V_HIDDEN, 0, 1, 3 }) && !n.pulling().dead_end(c, ValueName{ V_PARTIAL, HEAD_ALLREDUCE, 1, 3 }));
	}
}

// The head's partial sum of a stage before the last, pulled from a node of its shard before it has it (by a node of
// its stage's partner): promised, of no state, and the last stage's input to the head of that step wanted, pulled at
// once (the node that pulled made it) from the partner's nodes. Of no state and none to take too (one value kept, the
// last stage at step 2: the empty state behind the kept line), as a lost shard's new node: the tick still pulls it
void test_head_promised()
{
	for (const auto &[held, behind] : { std::pair{ true, false }, std::pair{ false, false }, std::pair{ false, true } }) {
		TestBed b(4);	// shard 0, stage 0
		Node &n = *b.n;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		if (!held)
			ProtocolTest::drop_state(n, c);
		if (behind) {
			b.set.chunks_kept = b.set.steps_kept = 1;
			c.peers.heard_top(2);
		}
		b.told(2, 2, true);
		b.told(6, 2, true);
		const ValueName h3{ V_PARTIAL, HEAD_ALLREDUCE, 0, 3 }, e3{ V_HIDDEN, 0, 1, 3 };
		b.io.out.clear();
		n.message(++b.t, pull_from({ want(h3, WANT_ALL) }, 6, 0));
		CHECK(c.promises.all().count(h3));
		const std::vector<ValueName> w = n.wanted(c);
		CHECK(std::count(w.begin(), w.end(), e3) == 1 && n.pulling().made(c, e3));
		b.io.out.clear();
		n.tick(++b.t);
		bool pulled = false;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &x_w : ws)
				if (x_w.name == e3)
					pulled = pulled || x == 2 || x == 6;
		CHECK(pulled && c.state.held() == !behind);
		// its input comes: its rows computed, node 6 told of the partial sum (larger than a datagram: that this node
		// has it), unless the push to the partner went to it
		std::vector<char> d(14, 9);
		const int32_t M = 1, last = 8;
		memcpy(d.data(), &M, 4);
		memcpy(d.data() + 4, &last, 4);
		Msg v = value_from(e3, d, 2);
		v.h.T = 1;
		for (const Msg &p : pieces_of(std::move(v), 2))
			n.message(++b.t, Msg(p));
		CHECK(!b.io.heads.empty() && b.io.heads.back() == std::make_pair(1u, 3));
		b.io.out.clear();
		b.io.mc_to.clear();
		n.head_made(++b.t, n.membership().load_epoch(), 1, 3, { 3, 0, 0, 0, 5, 0, 0, 0 });
		bool told = false;
		for (const auto &[x, m] : b.io.out)
			told = told || (x == 6 && m.h.type == K_VALUE);
		for (const auto &[x, m] : b.io.out)
			if (x == 6 && m.h.type == K_RECORD && why_of(m) == REC_NO) {
				NodeRecord r;
				std::vector<ValueName> names;
				CHECK(unpack_record(m.data, r, names));
				for (const ValueName &s : names)
					told = told || (s.kind == (V_PARTIAL | NAME_HAVE) && s.at == 0 && s.step == 3 && s.allreduce == HEAD_ALLREDUCE);
			}
		CHECK(told && !c.promises.all().count(h3) && n.counts().promises_kept == 1);
	}
}
