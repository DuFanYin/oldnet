// Tests of a value in pieces, put together (protocol/pieces.h).
#include <cstring>
#include <utility>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// A value larger than a piece goes in pieces of piece_max, put together whatever order they come in and
// from whichever nodes; pieces that do not fit are not taken; the missing ones are wanted by a bitmap, but for one,
// which their parity puts together
TEST(pieces)
{
	Msg m = make_msg(MsgKind::value, 7, 3, 0, 8);
	m.h.src = 2;
	m.h.to = 5;
	m.h.attempt = 9;
	m.data.resize(250);
	for (size_t i = 0; i < m.data.size(); i++)
		m.data[i] = (char)i;
	CHECK(pieces_of(m.h, m.data, 250).empty() && datagrams(m, 250).size() == 1 && datagrams(m, 250)[0].h.part == 0);
	const std::vector<Msg> ps = pieces_of(m.h, m.data, 100);
	CHECK(ps.size() == 3 && ps[0].h.part == (3u << 16) && ps[2].h.part == (3u << 16 | 2) && ps[2].data.size() == 50);
	CHECK(ps[1].h.request_id == 7 && ps[1].h.src == 2 && ps[1].data[0] == 100);
	CHECK(pieces_in(250, 100) == 3 && pieces_in(100, 100) == 1 && pieces_in(101, 100) == 2);
	{	// out of order, from two nodes, one twice
		IncomingValue k;
		CHECK(k.add(10, 2, ps[2], 100) == IncomingValue::PieceOutcome::added && k.add(11, 3, ps[0], 100) == IncomingValue::PieceOutcome::added);
		CHECK(k.add(12, 3, ps[0], 100) == IncomingValue::PieceOutcome::again && k.remaining == 1 && k.bytes == 150 && k.last == 12);
		CHECK(k.from == (std::vector<std::pair<int, int>>{ { 2, 2 }, { 3, 0 } }));
		const PullItem w = k.want(ValueName{ v_partial, 1, 4, 3 }, false, these_span_most(1000));	// its bitmap from piece 1
		CHECK(w.how == PullMode::these && w.count == 3 && w.first == 1 && w.pieces == std::vector<uint8_t>{ 1 } && !w.wants(0) && w.wants(1) &&
		      !w.wants(2));
		const std::vector<Msg> only = pieces_of(m.h, m.data, 100, &w);	// the ones wanted alone
		CHECK(only.size() == 1 && only[0].h.part == (3u << 16 | 1));
		CHECK(k.add(13, 2, only[0], 100) == IncomingValue::PieceOutcome::whole && k.remaining == 0 && k.whole() == m.data);
	}
	{	// lost: missing before a piece that came after it from each node it came from; else maybe in flight
		IncomingValue k;
		CHECK(k.add(1, 2, ps[0], 100) == IncomingValue::PieceOutcome::added && k.n_missing() == 0 && !k.missing(1) && !k.missing(2));
		CHECK(k.add(2, 3, ps[2], 100) == IncomingValue::PieceOutcome::added && k.n_missing() == 0 && !k.missing(1));	// node 2 has not passed it
		CHECK(k.add(3, 2, ps[2], 100) == IncomingValue::PieceOutcome::again && k.n_missing() == 1 && k.missing(1) && !k.missing(0) && !k.missing(2));
		IncomingValue k2;
		CHECK(k2.add(1, 2, ps[1], 100) == IncomingValue::PieceOutcome::added && k2.n_missing() == 1 && k2.missing(0) && !k2.missing(1) && !k2.missing(2));
		const ValueName n{ v_partial, 1, 4, 3 };
		const size_t all = these_span_most(1000);
		CHECK(k2.want(n, true, all).wants(0) && !k2.want(n, true, all).wants(2) && k2.want(n, false, all).wants(0) && k2.want(n, false, all).wants(2));
		// of a value of 40 pieces, one come: those wanted span 10 pieces at most from the first (these_span_most), the
		// rest at a later pull
		IncomingValue k3;
		const std::vector<Msg> qs = pieces_of(m.h, std::vector<char>(4000, 1), 100);
		CHECK(qs.size() == 40 && k3.add(1, 2, qs[5], 100) == IncomingValue::PieceOutcome::added);
		const PullItem v = k3.want(n, false, 10);
		CHECK(v.first == 0 && v.wants(0) && !v.wants(5) && v.wants(9) && !v.wants(10) && !v.wants(39));
	}
	{	// pieces that do not fit: of another count, beyond it, a middle piece short, one more than max, a count of 1
		IncomingValue k;
		CHECK(k.add(1, 2, ps[0], 100) == IncomingValue::PieceOutcome::added);
		Msg other = ps[1], beyond = ps[1], alone = ps[1];
		other.h.part = 4u << 16 | 1;
		beyond.h.part = 3u << 16 | 3;
		alone.h.part = 1u << 16;
		CHECK(k.add(2, 2, other, 100) == IncomingValue::PieceOutcome::wrong && k.add(3, 2, beyond, 100) == IncomingValue::PieceOutcome::wrong);
		CHECK(k.add(4, 2, alone, 100) == IncomingValue::PieceOutcome::wrong);
		Msg shorter = ps[1];
		shorter.data.resize(90);
		CHECK(k.add(5, 2, shorter, 100) == IncomingValue::PieceOutcome::wrong && k.add(6, 2, ps[1], 99) == IncomingValue::PieceOutcome::wrong && k.remaining == 2);
	}
	{	// the parity (parity_bytes): the pieces' bytes XORed, then the last one's size. With every piece but one it puts
		// that one together, the last at its size; it comes after them all (its sender passed every one), so the
		// pieces missing then are lost. A value of one datagram has none (PieceRun, below); one of another size does
		// not fit
		const Msg p = parity_piece(m, 100);
		CHECK(p.h.part == (3u << 16 | parity_index) && p.h.request_id == 7 && p.data.size() == 102 && p.data[100] == 50 && p.data[101] == 0);
		CHECK(p.data[0] == (char)(0 ^ 100 ^ 200) && p.data[60] == (char)(60 ^ 160));
		for (int lost = 0; lost < 3; lost++) {
			IncomingValue k;
			for (int i = 0; i < 3; i++)
				if (i != lost)
					CHECK(k.add(1 + (uint64_t)i, 2, ps[i], 100) == IncomingValue::PieceOutcome::added);
			CHECK(k.add(5, 2, p, 100) == IncomingValue::PieceOutcome::whole && k.remaining == 0 && k.bytes == 250 && k.whole() == m.data);
		}
		IncomingValue k;
		CHECK(k.add(1, 2, p, 100) == IncomingValue::PieceOutcome::added && k.n_missing() == 3 && k.from == (std::vector<std::pair<int, int>>{ { 2, 3 } }));
		CHECK(k.add(2, 2, p, 100) == IncomingValue::PieceOutcome::again && k.add(3, 3, ps[2], 100) == IncomingValue::PieceOutcome::added && k.n_missing() == 2);
		CHECK(k.add(4, 3, ps[0], 100) == IncomingValue::PieceOutcome::whole && k.whole() == m.data);
		Msg wrong = p;
		wrong.data.resize(101);
		IncomingValue k2;
		CHECK(k2.add(1, 2, wrong, 100) == IncomingValue::PieceOutcome::wrong && k2.remaining == 0 && k2.count == 0);
	}
	{	// a value's datagrams described (PieceRun), as a NodeNetwork sends them in place: made, they are pieces_of's and
		// the parity (parity_bytes, after the last piece's header), header and bytes; a range of them, those a PullItem
		// wants, the first saying in_turn_flag
		auto same = [](const std::vector<Msg> &a, const std::vector<Msg> &b) {
			if (a.size() != b.size())
				return false;
			for (size_t i = 0; i < a.size(); i++)
				if (memcmp(&a[i].h, &b[i].h, sizeof(MsgHeader)) != 0 || a[i].data != b[i].data)
					return false;
			return true;
		};
		PieceRun r = PieceRun::of(m.h, bytes_of(std::vector<char>(m.data)), 100);
		CHECK(r.count() == 3 && same(r.msgs(), ps));
		const std::vector<char> par = parity_bytes(m.data, 100);
		r.with_parity = true;
		r.parity = bytes_of(std::vector<char>(par));
		std::vector<Msg> all = ps;
		all.push_back(ps.back());
		all.back().h.part = 3u << 16 | parity_index;
		all.back().data = par;
		CHECK(same(r.msgs(), all));
		r.first = 1;
		r.with_parity = false;
		CHECK(same(r.msgs(), std::vector<Msg>(ps.begin() + 1, ps.end())));
		PieceRun f = PieceRun::of(m.h, bytes_of(std::vector<char>(m.data)), 100);
		f.last = 1;
		f.in_turn = true;
		f.in_turn_ms = 5;
		const std::vector<Msg> first = f.msgs();
		CHECK(first.size() == 1 && first[0].h.part == ps[0].h.part && value_header(first[0].h).in_turn_ms == 5 && first[0].data == ps[0].data);
		PullItem w;
		w.how = PullMode::these;
		w.count = 3;
		w.first = 1;
		w.pieces = { 2 };	// piece 2 alone
		PieceRun only = PieceRun::of(m.h, bytes_of(std::vector<char>(m.data)), 100);
		only.w = &w;
		CHECK(same(only.msgs(), pieces_of(m.h, m.data, 100, &w)) && only.msgs().size() == 1);
		PieceRun whole = PieceRun::of(m.h, bytes_of(std::vector<char>(m.data)), 250);	// of one datagram: it alone, with no parity
		whole.with_parity = true;
		Msg one = m;
		one.h.part = 0;
		CHECK(whole.count() == 1 && same(whole.msgs(), { one }));
		std::vector<char> odd(1001);	// a parity of several words and a tail: each byte XORed into its place in a piece
		for (size_t i = 0; i < odd.size(); i++)
			odd[i] = (char)(i * 7 + 3);
		std::vector<char> xored(98, 0);
		for (size_t i = 0; i < odd.size(); i++)
			xored[i % 96] ^= odd[i];
		xored[96] = 1001 - 10 * 96;	// the last piece's size, 41
		CHECK(parity_bytes(odd, 96) == xored);
	}
	{	// the wants on the wire; names alone are questions
		PullItem a = want(ValueName{ v_hidden, 0, 1, 7 }, PullMode::all), b;
		b.name = ValueName{ v_partial, 2, 3, 7 };
		b.how = PullMode::these;
		b.count = 11;
		b.pieces = { 0x81, 0x04 };
		std::vector<PullItem> got;
		auto back = [&](const std::vector<char> &d) {
			Msg k = make_msg(MsgKind::pull, 1, 0, 0, 0);
			k.data = d;
			return read_pull(k, got);
		};
		CHECK(back(pull_data({ a, b })) && got.size() == 2 && got[0].how == PullMode::all && got[0].name == a.name);
		CHECK(got[1].how == PullMode::these && got[1].count == 11 && got[1].pieces == b.pieces && got[1].wants(0) && got[1].wants(7) &&
		      got[1].wants(10) && !got[1].wants(1) && !got[1].wants(11));
		CHECK(back(ask_data({ a.name })) && got.size() == 1 && got[0].how == PullMode::ask && got[0].name == a.name);
		b.name = ValueName{ v_kv_cache, 0, 3, 7 };	// a KV cache
		CHECK(back(pull_data({ b })) && got.size() == 1 && got[0].name == b.name);
		std::vector<char> bad = pull_data({ a });
		bad[6] = (char)std::to_underlying(PullMode::say);
		CHECK(back(bad) && got.size() == 1 && got[0].how == PullMode::say && got[0].name == a.name);
		bad[6] = (char)(std::to_underlying(PullMode::say) + 1);	// no such how
		CHECK(!back(bad));
		// a window of a large one: its bitmap from its first piece, a few bytes
		PullItem w;
		w.name = ValueName{ v_checkpoint, 0, 3, 7 };
		w.how = PullMode::these;
		w.count = 20000;
		w.first = 12000;
		w.pieces = { 0x05, 0x80 };
		const std::vector<char> packed = pull_data({ w });
		CHECK(packed.size() < 30 && back(packed) && got.size() == 1 && got[0].count == 20000 && got[0].first == 12000 &&
		      got[0].wants(12000) && !got[0].wants(12001) && got[0].wants(12002) && got[0].wants(12015) && !got[0].wants(12016) &&
		      !got[0].wants(11999) && !got[0].wants(0));
		w.first = 19999;	// a bitmap past its count: not on the wire
		CHECK(back(pull_data({ w })) && got[0].pieces.size() == 1 && got[0].wants(19999));
		// the pieces a window wants, of a header and bytes not copied whole: those of the message's own
		Msg big = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		big.data.resize(10 * 1200 + 7);
		for (size_t i = 0; i < big.data.size(); i++)
			big.data[i] = (char)(i * 7);
		PullItem win;
		win.name = w.name;
		win.how = PullMode::these;
		win.count = 11;
		win.first = 3;
		win.pieces = { 0x05, 0x01 };	// 3, 5, 11 (past its count: none)
		const std::vector<Msg> of_bytes = pieces_of(big.h, big.data, 1200, &win);
		CHECK(of_bytes.size() == 2 && pieces_of(big.h, big.data, 1200).size() == 11 &&
		      pieces_of(big.h, std::vector<char>(1200), 1200).empty());
		CHECK((of_bytes[0].h.part & 0xffff) == 3 && (of_bytes[1].h.part & 0xffff) == 5 && of_bytes[1].data.size() == 1200 &&
		      of_bytes[0].data[0] == (char)(3 * 1200 * 7));
	}
	{	// a checkpoint's pieces at its taker's pace: the burst waited for as asked; one asked before a piece that
		// came, not come, missing and asked again first; the next asked in order; nothing come: all asked missing
		IncomingValue k;
		Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		auto piece = [&](int i) {
			Msg p = m;
			p.h.part = (uint32_t)(40u << 16 | (uint32_t)i);
			p.data.assign(100, (char)i);
			return p;
		};
		const ValueName n{ v_checkpoint, 0, 0, 0 };
		k.burst(40, 8, 10);
		CHECK(k.asked.waiting == 8 && k.asked.next == 8 && k.to_ask() == 32);
		CHECK(k.add(11, 4, piece(0), 100) == IncomingValue::PieceOutcome::added && k.came(0, 11) == 0 && k.asked.waiting == 7);
		int asked_again = 0;
		const size_t span = these_span_most(1000);
		PullItem w = k.ask(n, 6, 12, asked_again, span);
		CHECK(w.count == 40 && w.first == 8 && asked_again == 0 && k.asked.waiting == 13 && k.asked.next == 14);
		for (int i = 8; i < 14; i++)
			CHECK(w.wants(i));
		CHECK(!w.wants(7) && !w.wants(14));
		CHECK(k.add(13, 4, piece(2), 100) == IncomingValue::PieceOutcome::added && k.came(2, 13) == 0 && k.asked.waiting == 11 && k.asked.again == std::vector<int>{ 1 });
		CHECK(k.add(20, 4, piece(8), 100) == IncomingValue::PieceOutcome::added && k.came(8, 20) == 8 && k.asked.waiting == 5);	// the ask's first: a trip of 8 ns
		// 3 to 7, of the burst, passed too: missing
		w = k.ask(n, 3, 21, asked_again, span);
		CHECK(asked_again == 3 && w.first == 1 && w.wants(1) && !w.wants(2) && w.wants(3) && w.wants(4) && !w.wants(5) && k.asked.waiting == 8 &&
		      k.asked.next == 14);
		k.all_missing();
		CHECK(k.asked.waiting == 0 && k.asked.all_missing && k.asked.since == 20 && k.to_ask() == 37);
		w = k.ask(n, 100, 30, asked_again, span);
		CHECK(asked_again == 11 && k.asked.since == 20 && w.first == 1 && k.asked.next == 40 && k.asked.waiting == 37 && k.to_ask() == 0);
		// an ask spans 4 pieces at most from its first (these_span_most): the rest neither wanted nor taken as asked
		IncomingValue j;
		j.burst(40, 8, 10);
		j.all_missing();
		w = j.ask(n, 100, 11, asked_again, 4);
		CHECK(asked_again == 4 && w.first == 0 && w.wants(3) && !w.wants(4) && j.asked.waiting == 4 && j.asked.next == 8 && j.to_ask() == 36);
	}
	{	// a node: its partial sum pushed in pieces of piece_max; the other shard's put together
		TestBed b;
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		CHECK(c.computing().on() && c.computing().step() == 0);
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		// node 4, in group 1 with node 5 (node 0 in group 0 with node 1), pushes it to node 5: two pieces, their parity
		const auto out = b.io.of_value(ValueName{ v_partial, 0, 0, 0 });
		CHECK(out.size() == 3 && out[0].first == 5 && out[2].first == 5 && b.n->counts().pushed == 1);
		const ValueName a1{ v_partial, 0, 1, 0 };
		const Msg v = value_from(a1, { 4, 1, 1 }, 5);
		const std::vector<Msg> vs = datagrams(v, 2);
		b.n->message(++b.t, Msg(vs[1]));
		CHECK(b.io.adds.empty() && d.receiving.incoming(a1));
		b.n->message(++b.t, Msg(vs[1]));
		CHECK(b.n->counts().pieces_again == 1);
		b.n->message(++b.t, Msg(vs[0]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials == (std::vector<std::vector<char>>{ { 3, 1, 1 }, { 4, 1, 1 } }));
		CHECK(b.n->counts().pieces_whole == 1 && d.receiving.none_incoming());
		// a piece of it, or its parity, come late, after the partial sums went to the compute side to
		// be added: not taken (taken, it would begin the value anew, its other pieces taken for missing and pulled again)
		b.fresh();
		b.n->message(++b.t, Msg(vs[1]));
		b.n->message(++b.t, parity_piece(v, 2));
		b.n->tick(b.t + ms_ns(b.set.missing_timeout_ms) + ms_ns(b.set.tick_ms));
		CHECK(c.computing().adding() == 0 && d.receiving.none_incoming() && b.n->counts().pieces_not_taken == 2 &&
		      std::none_of(b.io.sent().begin(), b.io.sent().end(), [](const auto &o) { return o.second.h.type == MsgKind::pull; }));
	}
	{	// node 0: its partial sum pushed to its group's node of the stage's other shard (node 1), in pieces, their parity
		// after them: nothing after the last would show it missing; the parity is their bytes XORed, then the last
		// one's size
		TestBed b(0);
		b.told(4, 0, true);
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		const auto sent = b.io.of_value(ValueName{ v_partial, 0, 0, 0 });
		CHECK(sent.size() == 3);
		for (size_t i = 0; i < sent.size(); i++) {
			const Msg &m = *sent[i].second;
			CHECK(sent[i].first == 1);
			CHECK(i % 3 != 0 || m.data == (std::vector<char>{ 3, 1 }));
			CHECK(i % 3 != 1 || (m.data == std::vector<char>{ 1 } && m.h.part == (2u << 16 | 1)));
			CHECK(i % 3 != 2 || (m.data == (std::vector<char>{ 2, 1, 1, 0 }) && m.h.part == (2u << 16 | parity_index)));
		}
		CHECK(b.n->counts().pushed == 1 && b.n->counts().pushed_bytes == 3);
	}
}
