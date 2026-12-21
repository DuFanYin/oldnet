// Tests of an all-reduce in slices (protocol/node/step/step_computation.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// An all-reduce in slices, P of them (4 here, a slice a datagram; slices_save_ms negative: in slices whatever they save): node 1 (shard 1, rank 1,
// in group 0 of two: nodes 0 to 3, nodes 8 to 11) sends slice s of its partial sum to the nodes of shard s, waits for slice 1 of the other shards',
// has the compute side add them in rank order, keeps the slice of the sum it gives back and pushes it to the nodes of the
// other shards, then waits for the other slices of the sum; with all of them in, the compute side goes on with the sum,
// its slices one after another. Each slice of the sum is then given for that slice of a partial sum, its own slices stay, and a slice of a
// shard's partial sum is known to be made once the slice of the sum that shard's nodes make is in. One whose slices
// would not save time (more than slices_save_ms) goes whole.
TEST(slices)
{
	TestBed b(1, 4);
	b.link.piece_bytes = 8;
	b.set.slices_save_ms = -1000;
	b.io.allreduce_sizes = { { 0, 32 }, { 0, 32 } };	// all-reduces 0 and 1: 32 bytes a token to add (a step of one)
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	TestNode &n = *b.n;
	const NodeRequest &c = b.c();
	CHECK(c.computing().on() && c.computing().step() == 0);
	auto A = [](int q, int s, uint8_t j = 0) { return ValueName{ v_partial, j, q, 0, (uint8_t)(s + 1) }; };
	auto S = [](int s, uint8_t j = 0) { return ValueName{ v_sum, j, 0, 0, (uint8_t)(s + 1) }; };
	std::vector<char> p(32);
	for (int i = 0; i < 32; i++)
		p[i] = (char)(i + 1);
	auto slice = [&](int s) { return std::vector<char>(p.begin() + 8 * s, p.begin() + 8 * s + 8); };
	b.fresh();
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, std::vector<char>(p));
	CHECK(c.computing().sliced() && b.io.of_value(ValueName{ v_partial, 0, 1, 0 }).empty());
	for (int s = 0; s < 4; s++)
		CHECK(c.values().has(A(1, s)) && (*c.values().at(A(1, s)).data) == slice(s));
	// each slice once to its group's node of each other rank and to the other group's (a datagram from two nodes:
	// datagram_copies, node 9 the other)
	std::multimap<int, ValueName> to;
	for (const auto &[x, m] : b.io.sent())
		if (m.h.type == MsgKind::value) {
			CHECK(m.h.part == 0 && name_of(m.h).slice >= 1 && m.data == slice(name_of(m.h).slice - 1));
			to.emplace(x, name_of(m.h));
		}
	CHECK(to == (std::multimap<int, ValueName>{ { 0, A(1, 0) }, { 2, A(1, 2) }, { 3, A(1, 3) }, { 8, A(1, 0) }, { 10, A(1, 2) }, { 11, A(1, 3) } }));
	CHECK(n.counts().pushed == 6 && n.counts().pushed_bytes == 48);
	// it waits for its rank's slices of the other shards' partial sums; one of another rank is not taken
	n.tick(++b.t);
	CHECK(c.wait().values() == (std::vector<ValueName>{ A(0, 1), A(2, 1), A(3, 1) }));
	std::vector<std::vector<char>> sl(4);
	for (int q = 0; q < 4; q++)
		sl[q] = std::vector<char>(8, (char)(10 * (q + 1)));
	n.message(++b.t, value_from(A(0, 2), sl[0], 0));
	CHECK(!c.values().has(A(0, 2)));
	n.message(++b.t, value_from(A(0, 1), sl[0], 0));
	n.message(++b.t, value_from(A(3, 1), sl[3], 3));
	CHECK(b.io.slice_adds.empty() && c.wait().values() == (std::vector<ValueName>{ A(2, 1) }));
	n.message(++b.t, value_from(A(2, 1), sl[2], 2));
	CHECK(b.io.slice_adds.size() == 1 && b.io.slice_adds[0].slice == 1 && b.io.slice_adds[0].allreduce == 0);
	CHECK(b.io.slice_adds[0].slices == (std::vector<std::vector<char>>{ sl[0], slice(1), sl[2], sl[3] }));
	// while it is added, it waits for the other slices of the sum
	CHECK(c.computing().adding() == 0 && c.wait().values() == (std::vector<ValueName>{ S(0), S(2), S(3) }) && b.io.adds.empty());
	b.fresh();
	b.io.give_slices(n, ++b.t);
	b.settle();
	const std::vector<char> s1 = b.io.slice_adds[0].sum;
	CHECK(c.values().has(S(1)) && (*c.values().at(S(1)).data) == s1 && c.values().at(S(1)).mine);
	std::set<int> to_s1;	// to each node of the other shards (the groups' nodes, and the copy)
	for (const auto &[x, m] : b.io.of_value(S(1)))
		if (m->data == s1)
			to_s1.insert(x);
	CHECK(b.io.of_value(S(1)).size() == 6 && to_s1 == (std::set<int>{ 0, 2, 3, 8, 10, 11 }));
	CHECK(!c.values().has(A(0, 1)) && !c.values().has(A(2, 1)) && b.io.sums.empty());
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
	CHECK(b.io.sums.size() == 1 && b.io.sums[0] == whole && c.computing().has_sum(0) && !c.computing().has_sum(1) && c.computing().allreduce() == -1);
	for (int s = 0; s < 4; s++)
		CHECK(c.values().has(A(1, s)) && c.values().has(S(s)) && c.values().at(S(s)).mine);
	// pulled: its slice for rank 0 and shard 2's, slice 0 of the sum once for both; slice 2 of the sum as it is
	b.fresh();
	n.message(++b.t, pull_from({ want(A(1, 0), PullMode::all), want(A(2, 0), PullMode::all), want(S(2), PullMode::ask) }, 8, 0));
	std::vector<ValueName> given;
	for (const auto &[x, m] : b.io.sent())
		if (m.h.type == MsgKind::value && x == 8)
			given.push_back(name_of(m.h));
	CHECK(given == (std::vector<ValueName>{ S(0), S(2) }));
	// the next all-reduce: shard 2's slice of rank 1 is known made once slice 2 of its sum is in (shard 2's nodes
	// had their partial sum), and pulled at once; shard 0's is not
	b.fresh();
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 1, std::vector<char>(p));
	b.settle();
	CHECK(c.computing().sliced() && !pulled_value(b.io, A(2, 1, 1)) && !pulled_value(b.io, A(0, 1, 1)));
	n.message(++b.t, value_from(S(2, 1), ss[2], 10));
	n.tick(++b.t);
	b.settle();
	CHECK(c.values().has(S(2, 1)) && pulled_value(b.io, A(2, 1, 1)) && !pulled_value(b.io, A(0, 1, 1)));
	// the sum of all-reduce 0 gone with its own slices: those of all-reduce 1 stay
	n.message(++b.t, value_from(A(0, 1, 1), sl[0], 0));
	n.message(++b.t, value_from(A(2, 1, 1), sl[2], 2));
	n.message(++b.t, value_from(A(3, 1, 1), sl[3], 3));
	b.io.give_slices(n, ++b.t);
	n.message(++b.t, value_from(S(0, 1), ss[0], 8));
	n.message(++b.t, value_from(S(3, 1), ss[3], 3));
	CHECK(b.io.sums.size() == 2 && c.computing().has_sum(1) && !c.computing().has_sum(2) && !c.values().has(A(1, 0)) && c.values().has(A(1, 0, 1)));
	CHECK(!b.io.logged("WRONG"));
	// a partial sum of a datagram goes whole (16 bytes here, a word a slice: in slices their pieces' headers would take a
	// node's link longer, even with slices_save_ms 0), and one larger with a slices_save_ms no saving reaches
	for (const bool off : { false, true }) {
		TestBed w(1, 4);
		w.link.piece_bytes = 16;
		w.set.slices_save_ms = off ? 1e9 : 0;
		w.io.allreduce_sizes = { { 0, off ? 32u : 16u } };
		for (int x : { 2, 3 })
			w.told(x, x, true);
		const NodeRequest &cw = w.c();
		w.n->partial_out(++w.t, w.n->assignment().load_epoch(), 1, cw.kv_cache().version(), 0, 0, std::vector<char>(off ? 32 : 16, 1));
		// to nodes 0, 2 and 3, its group (one: nodes 8 to 11 not known): in pieces of 16 bytes, two with their parity; one,
		// a datagram, twice (its shard has no other node in groups)
		w.settle();
		const auto whole = w.io.of_value(ValueName{ v_partial, 0, 1, 0 });
		CHECK(!cw.computing().sliced() && whole.size() == (off ? 9u : 6u));
		for (const auto &[x, m] : whole)
			CHECK(x == 0 || x == 2 || x == 3);
	}
	// the head's (all its own: the best of them is taken) goes whole, whatever its slices would save
	TestBed h(1, 4);
	h.set.slices_save_ms = -1000;
	h.io.allreduce_sizes = { { 32, 0 } };
	for (int x : { 2, 3 })
		h.told(x, x, true);
	const NodeRequest &ch = h.c();
	h.n->partial_out(++h.t, h.n->assignment().load_epoch(), 1, ch.kv_cache().version(), 0, 0, std::vector<char>(32, 1), 32);
	// its 16 pieces of 2 bytes and their parity, to nodes 0, 2 and 3
	h.settle();
	CHECK(!ch.computing().sliced() && h.io.of_value(ValueName{ v_partial, 0, 1, 0 }).size() == 3 * 17);
}

// An all-reduce of partial sums with own bytes first (a node's share of a value put together: partial_out), in slices
// (slices_save_ms negative): only what is added is sliced. Node 1's own bytes go before its own rank's slice, which it adds
// with the other shards' slices of rank 1, and before the slice of the sum it makes; a slice of the sum without its
// own bytes is not of this all-reduce. With every slice of the sum in, the sum is their own bytes in rank order, then
// the rest of each. Partial sums of own bytes alone (an all-gather) go whole, whatever slices would save.
TEST(slices_own)
{
	TestBed b(1, 4);
	b.link.piece_bytes = 16;
	b.set.slices_save_ms = -1000;
	b.io.allreduce_sizes = { { 8, 32 } };
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	TestNode &n = *b.n;
	const NodeRequest &c = b.c();
	auto A = [](int q, int s) { return ValueName{ v_partial, 0, q, 0, (uint8_t)(s + 1) }; };
	auto S = [](int s) { return ValueName{ v_sum, 0, 0, 0, (uint8_t)(s + 1) }; };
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
	b.fresh();
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, std::vector<char>(p), 8);
	CHECK(c.computing().sliced() && c.computing().own() == 8 && b.io.of_value(ValueName{ v_partial, 0, 1, 0 }).empty());
	for (int s = 0; s < 4; s++)
		CHECK(c.values().has(A(1, s)) && (*c.values().at(A(1, s)).data) == (s == 1 ? cat(own, slice(1)) : slice(s)));
	int pushed = 0;
	for (const auto &[x, m] : b.io.sent())
		if (m.h.type == MsgKind::value) {
			CHECK(name_of(m.h).slice != 2 && m.data == slice(name_of(m.h).slice - 1));
			pushed++;
		}
	CHECK(pushed == 6);
	// its rank's slices of the other shards' partial sums (what they add, without their own bytes)
	for (int q : { 0, 2, 3 })
		n.message(++b.t, value_from(A(q, 1), bytes((char)(10 * (q + 1)), 8), q));
	CHECK(b.io.slice_adds.size() == 1 && b.io.slice_adds[0].slice == 1);
	CHECK(b.io.slice_adds[0].slices == (std::vector<std::vector<char>>{ bytes(10, 8), cat(own, slice(1)), bytes(30, 8), bytes(40, 8) }));
	// the slice of the sum it makes, its own bytes before it: kept, pushed to each node of the other shards
	const std::vector<char> s1 = cat(own, bytes(51, 8));
	n.sum_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, std::vector<char>(s1));
	CHECK(c.values().has(S(1)) && (*c.values().at(S(1)).data) == s1);
	CHECK(b.io.of_value(S(1)).size() == 6);
	for (const auto &[x, m] : b.io.of_value(S(1)))
		CHECK(m->data == s1);
	// the other slices of the sum: one without its own bytes is not taken; with every one in, the sum
	std::vector<std::vector<char>> ss(4);
	for (int s : { 0, 2, 3 })
		ss[s] = cat(bytes((char)(100 + s), 8), bytes((char)(110 + s), 8));
	ss[1] = s1;
	n.message(++b.t, value_from(S(0), ss[0], 8));
	n.message(++b.t, value_from(S(2), ss[2], 2));
	CHECK(!b.io.logged("WRONG"));
	n.message(++b.t, value_from(S(3), bytes(43, 8), 3));
	CHECK(!c.values().has(S(3)) && b.io.logged("WRONG") && b.io.sums.empty());
	n.message(++b.t, value_from(S(3), ss[3], 3));
	std::vector<char> whole;
	for (int s = 0; s < 4; s++)
		whole.insert(whole.end(), ss[s].begin(), ss[s].begin() + 8);
	for (int s = 0; s < 4; s++)
		whole.insert(whole.end(), ss[s].begin() + 8, ss[s].end());
	CHECK(b.io.sums.size() == 1 && b.io.sums[0] == whole && c.computing().has_sum(0) && !c.computing().has_sum(1));
	// an all-gather: whole, its 16 bytes (a datagram, with no parity) to its group's nodes of the stage, twice (its shard
	// has no other node in groups)
	TestBed g(1, 4);
	g.link.piece_bytes = 16;
	g.set.slices_save_ms = -1000;
	g.io.allreduce_sizes = { { 16, 0 } };
	for (int x : { 2, 3 })
		g.told(x, x, true);
	const NodeRequest &cg = g.c();
	g.n->partial_out(++g.t, g.n->assignment().load_epoch(), 1, cg.kv_cache().version(), 0, 0, bytes(7, 16), 16);
	const auto gw = g.io.of_value(ValueName{ v_partial, 0, 1, 0 });
	CHECK(!cg.computing().sliced() && gw.size() == 6);
	for (size_t i = 0; i < 3 && gw.size() == 6; i++)	// each once, then each again, in the same order
		CHECK(gw[i].first == gw[i + 3].first && gw[i].first != gw[(i + 1) % 3].first);
}

// Where an all-reduce goes in slices (device::allreduce_in_slices, AllreduceForms): where they end it sooner on its
// busiest node (allreduce_ms): the longer of its link's busier way (Link's 20 Mbit up, 100 down; each piece with its
// header) and its core (the datagrams it takes in and sends, at the device's 60.256 and 26.432 µs), and a trip a round
// (Link::delay_ms, 20 ms), two in slices. A node sends to its tensor-parallel group's node of each other rank: a value of one datagram from two
// nodes (Settings::datagram_copies), a value in pieces from one with its parity. A decode step's partial sum is 8 KB
// (7 pieces, the last of 992 bytes), a chunk's of 64 tokens 512 KB, the head's best token 8 bytes.
TEST(slices_when)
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
	link.core.in = 60256;
	link.core.out = 26432;
	const Settings set;
	auto load = [&](const Layout &l, size_t b, bool slices, size_t own = 0) { return device::allreduce_load(link, set.delivery(), l.P, b, slices, own); };
	auto ms = [&](const Layout &l, size_t b, bool slices, size_t own = 0) { return device::allreduce_ms(link, set.delivery(), l.P, b, slices, own); };
	auto allreduce_in_slices = [](const Layout &l, const Link &k, const Settings &s, size_t b, size_t own = 0) {
		return device::allreduce_in_slices(k, s.delivery(), l.P, b, own);
	};
	auto sliced = [&](const Layout &l, size_t b, size_t own = 0) { return allreduce_in_slices(l, link, set, b, own); };
	// 14 x 16 shards: whole, a node sends its partial sum of 8 pieces (of piece_max) and their parity to 15 nodes and
	// takes in theirs (135 datagrams each way) in a trip; in slices, a slice of 15 partial sums and 15 slices of the sum
	// each way, each from two nodes (60 datagrams), in two trips. Every partial sum in slices, not the head's
	Layout g = layout(14, 16, 224);
	const device::AllreduceLoad gw = load(g, token, false), gs = load(g, token, true);
	const double headers = (double)link.wire_bytes(0);	// a datagram's bytes besides its data
	CHECK(gw.down == 15 * (8192 + 8 * headers + (link.piece_max() + device::parity_tail_bytes) + headers) && gw.up == gw.down && gw.in == 135 && gw.out == 135 &&
	      gw.rounds == 1);
	CHECK(gs.down == 60 * (512 + headers) && gs.up == gs.down && gs.in == 60 && gs.out == 60 && gs.rounds == 2);
	CHECK(near(ms(g, token, false), gw.up * 8 / 2e4 + 20) && near(ms(g, token, true), gs.up * 8 / 2e4 + 40));
	CHECK(sliced(g, token) && sliced(g, chunk) && !sliced(g, 8));
	// a mix's projection down (hc_lr + hc = 260 floats a token, all added): a decode step's 1040 bytes, a datagram whole
	// to 15 nodes twice (13.2 ms of the link up), against 15 slices of at most 17 floats and 15 of the sum each way,
	// twice, 60 datagrams and a trip more. Whole, with the core charged or not; a chunk's of 8 tokens in slices
	CHECK(near(ms(g, 1040, false), 30 * (1040 + headers) * 8 / 2e4 + 20) && !sliced(g, 1040) && sliced(g, 8 * 1040));
	CHECK(!allreduce_in_slices(g, Link{}, set, 1040));
	// 14 x 16 shards, two nodes each and 64 spares (three on some shards): the same within a group, the hot standbys'
	// sums apart. With five nodes a shard (1120) and each datagram from one node, a node takes in half as many
	Layout a = layout(14, 16, 512);
	const device::AllreduceLoad as = load(a, token, true);
	CHECK(as.down == gs.down && as.in == 60 && as.out == 60 && sliced(a, token) && sliced(a, chunk));
	Settings one;
	one.datagram_copies = 1;
	CHECK(device::allreduce_load(link, one.delivery(), 16, token, true).in == 30);
	CHECK(load(layout(14, 16, 1120), token, true).in == 60);
	// 2 x 8: 14 slices of an eighth (a datagram each, from two nodes: 12.2 ms of the link up and a trip more) against
	// 7 partial sums whole (27.7 ms): a token's whole; a chunk's in slices
	Layout b = layout(2, 8, 16);
	CHECK(load(b, token, true).down == 28 * (1024 + headers) && !sliced(b, token) && sliced(b, chunk) && !sliced(b, 1040));
	// 2 x 4 and 3 x 3, two nodes a shard or three, and 2 x 4 with one, alike within a group: a token's whole, the trip
	// more costing more than the slices save (2 x 4: its 6 slices of a quarter, 2 pieces and their parity, 48.3 ms
	// against 31.9); a chunk's in slices
	Layout c = layout(2, 4, 12), d = layout(3, 3, 18), c1 = layout(2, 4, 8);
	CHECK(!sliced(c, token) && !sliced(d, token) && sliced(c, chunk) && sliced(d, chunk));
	CHECK(load(c1, token, true).down == 6 * (2048 + 2 * headers + (link.piece_max() + device::parity_tail_bytes) + headers) && !sliced(c1, token) && sliced(c1, chunk));
	// 2 x 2: none, a node's links would carry as much and a trip more; with slices_save_ms negative, every one that can
	Layout e = layout(2, 2, 4);
	CHECK(!sliced(e, token) && !sliced(e, chunk));
	Settings any;
	any.slices_save_ms = -1000;
	CHECK(allreduce_in_slices(e, link, any, token) && allreduce_in_slices(e, link, any, chunk) && !allreduce_in_slices(e, link, any, 4));
	// with own bytes first (a node's share of a value put together: partial_out), only what is added goes in slices,
	// the own bytes once, before the slice of the sum. 14 x 16: a decode step's FFN input (a share of 512 bytes and 1024
	// to add) takes in 15 slices of 64 bytes and 15 of the sum of 576, each a datagram from two nodes, against 15
	// partial sums of two pieces and their parity whole (45 datagrams): whole, the trip more costing more than the
	// slices save; a chunk's of 8 tokens in slices. The mixer's input, the share alone (an all-gather), goes whole,
	// whatever slices would save
	CHECK(load(g, 1536, false, 512).down == 15 * (1536 + 2 * headers + (link.piece_max() + device::parity_tail_bytes) + headers) && load(g, 1536, false, 512).in == 45);
	CHECK(load(g, 1536, true, 512).down == 30 * ((64 + headers) + (576 + headers)));
	CHECK(!sliced(g, 1536, 512) && sliced(g, 8 * 1536, 8 * 512));
	CHECK(!sliced(g, 512, 512) && !allreduce_in_slices(g, link, any, 8 * 512, 8 * 512) && !allreduce_in_slices(e, link, any, 8, 8));
	// a slower link: the bytes weigh more, 2 x 4 a token's in slices at 2 Mbit each way; a shorter trip, more: at 5 ms
	// one way, 14 x 16's FFN input in slices; with a slices_save_ms no saving reaches, none
	Link slow = link, short_trip = link;
	slow.up_mbit = slow.down_mbit = 2;
	short_trip.delay_ms = 5;
	CHECK(allreduce_in_slices(c, slow, set, token) && allreduce_in_slices(g, short_trip, set, 1536, 512));
	Settings whole;
	whole.slices_save_ms = 1e9;
	CHECK(!allreduce_in_slices(a, link, whole, token) && !allreduce_in_slices(a, link, whole, chunk));
}

// A value of one datagram goes from two nodes of its shard, of two groups (Settings::datagram_copies): node 9, the
// second of shard 1 (group 1 of two: nodes 8 to 11), pushes its slices and its slice of the sum to its group's node of
// each other rank and to group 0's, as node 1 does, each one datagram once (the other's is its copy); so its partial
// sum whole, of one datagram. A slice of which nothing came is missing once both have passed it: node 0 (shard 0)
// waits for shard 1's slice of rank 0; shard 1's slice of the sum from node 1 shows node 1 sent it, not node 9 (no
// pull), then node 9's shows that both did (pulled at once). With node 9's record not able to progress, one group:
// node 1 alone pushes it, pulled after node 1's.
TEST(slices_two_pushers)
{
	auto A = [](int q, int s) { return ValueName{ v_partial, 0, q, 0, (uint8_t)(s + 1) }; };
	auto Sl = [](int s) { return ValueName{ v_sum, 0, 0, 0, (uint8_t)(s + 1) }; };
	std::vector<char> p(32);
	for (int i = 0; i < 32; i++)
		p[i] = (char)(i + 1);
	{
		TestBed b(9, 4);
		b.link.piece_bytes = 8;
		b.set.slices_save_ms = -1000;
		b.io.allreduce_sizes = { { 0, 32 } };
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		TestNode &n = *b.n;
		const NodeRequest &c = b.c();
		b.fresh();
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, std::vector<char>(p));
		CHECK(c.computing().sliced());
		std::multimap<int, ValueName> to;
		for (const auto &[x, m] : b.io.sent())
			if (m.h.type == MsgKind::value)
				to.emplace(x, name_of(m.h));
		CHECK(to == (std::multimap<int, ValueName>{ { 0, A(1, 0) }, { 2, A(1, 2) }, { 3, A(1, 3) }, { 8, A(1, 0) }, { 10, A(1, 2) }, { 11, A(1, 3) } }));
		for (int q : { 0, 2, 3 })
			n.message(++b.t, value_from(A(q, 1), std::vector<char>(8, (char)q), q));
		b.io.give_slices(n, ++b.t);
		CHECK(b.io.of_value(Sl(1)).size() == 6);	// to each node of the other shards
	}
	{	// its partial sum whole, of one datagram: to the same nodes
		TestBed b(9, 4);
		b.link.piece_bytes = 8;
		b.io.allreduce_sizes = { { 0, 3 } };
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		const NodeRequest &c = b.c();
		b.fresh();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		std::set<int> to;
		for (const auto &[x, m] : b.io.sent())
			if (m.h.type == MsgKind::value)
				to.insert(x);
		CHECK(!c.computing().sliced() && to == (std::set<int>{ 0, 2, 3, 8, 10, 11 }) && b.io.of_value(ValueName{ v_partial, 0, 1, 0 }).size() == 6);
	}
	for (bool nine : { true, false }) {
		TestBed b(0, 4);
		b.link.piece_bytes = 8;
		b.set.slices_save_ms = -1000;
		b.io.allreduce_sizes = { { 0, 32 } };
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		b.told(9, 1, nine);
		TestNode &n = *b.n;
		const NodeRequest &c = b.c();
		uint64_t t = b.t + 1;
		n.partial_out(t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, std::vector<char>(p));
		n.message(t += ns_per_ms, value_from(A(2, 0), std::vector<char>(8, 2), 2));
		n.message(t += ns_per_ms, value_from(A(3, 0), std::vector<char>(8, 3), 3));
		n.tick(t += ns_per_ms);
		CHECK(c.computing().sliced() && c.wait().values() == (std::vector<ValueName>{ A(1, 0) }));
		auto asked = [&] {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == A(1, 0))
						return true;
			return false;
		};
		b.fresh();
		n.message(t += ns_per_ms, value_from(Sl(1), std::vector<char>(8, 1), 1));
		CHECK(asked() == !nine && n.counts().missing_by_order == (nine ? 0u : 1u));
		if (!nine)
			continue;
		n.message(t += ns_per_ms, value_from(Sl(1), std::vector<char>(8, 1), 9));
		CHECK(t - b.t < (uint64_t)ms_ns(b.set.missing_timeout_ms) && asked() && n.counts().missing_by_order == 1);
	}
}

// A slice of the sum this node's shard makes, part of which came from the shard's other node, which is then failed
// (Retain): node 1 waits for its rank's slice of shard 2's partial sum, one piece short, and pulls what is missing of the
// slice of the sum instead, which stands for it, until it has pulled that from every node that can have it (node 9,
// failed) with none of it coming; then the slice of shard 2's partial sum itself, from node 2, which has it, and it makes
// the slice of the sum of its own inputs. Pulling the slice of the sum only (node 2 has it not), it would wait for what
// it makes, and its "not yet" would hold the stage.
TEST(slice_producer_failed)
{
	TestBed b(1, 4);
	b.link.piece_bytes = 2;
	b.set.slices_save_ms = -1000;
	b.io.allreduce_sizes = { { 0, 32 } };
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	TestNode &n = *b.n;
	const RequestDelivery &d = b.d();
	const NodeRequest &c = d.request;
	auto A = [](int q, int s) { return ValueName{ v_partial, 0, q, 0, (uint8_t)(s + 1) }; };
	const ValueName s1{ v_sum, 0, 0, 0, 2 };
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, std::vector<char>(32, 1));
	CHECK(c.computing().sliced());
	for (const Msg &m : datagrams(value_from(A(0, 1), std::vector<char>(8, 10), 0), 2))
		n.message(++b.t, Msg(m));
	for (const Msg &m : datagrams(value_from(A(3, 1), std::vector<char>(8, 40), 3), 2))
		n.message(++b.t, Msg(m));
	const std::vector<Msg> a2 = datagrams(value_from(A(2, 1), std::vector<char>(8, 30), 2), 2);
	const std::vector<Msg> ss = datagrams(value_from(s1, std::vector<char>(8, 77), 9), 2);
	CHECK(a2.size() == 4 && ss.size() == 4);
	for (int i : { 0, 1, 2 })
		n.message(++b.t, Msg(a2[i]));
	for (int i : { 0, 2 })
		n.message(++b.t, Msg(ss[i]));
	CHECK(c.wait().values() == (std::vector<ValueName>{ A(2, 1) }) && d.receiving.incoming(A(2, 1)) && d.receiving.incoming(s1));
	CHECK(PullTiming(n.pull_timing(), d).pulled_as(A(2, 1)) == s1);
	// node 9 answers nothing; nodes 2 and 10 have shard 2's slice and give what is pulled of it, and have not the
	// slice of the sum; the rest have neither
	bool sum_pulled = false;
	const uint64_t t0 = b.t;
	while (b.t < t0 + 3 * S && b.io.slice_adds.empty()) {	// a tick each millisecond
		b.fresh();
		n.tick(b.t += ns_per_ms);
		b.io.deliver([&](int x, const Msg &p) {
			std::vector<PullItem> ws;
			if (p.h.type != MsgKind::pull || !read_pull(p, ws))
				return;
			for (const PullItem &w : ws) {
				if (x == 9)
					continue;
				sum_pulled = sum_pulled || w.name == s1;
				if ((x == 2 || x == 10) && w.name == A(2, 1)) {
					if (w.how == PullMode::ask || w.how == PullMode::say)
						b.said(x, { w.name }, name_have, 1);
					else
						for (const Msg &m : a2)
							n.message(b.next(), Msg(m));
				} else
					b.said(x, { w.name }, 0, 1);
			}
		});
	}
	CHECK(sum_pulled && b.io.slice_adds.size() == 1 && b.io.slice_adds[0].slice == 1);
	CHECK(b.io.slice_adds[0].slices[2] == std::vector<char>(8, 30));
	b.io.give_slices(n, ++b.t);
	CHECK(c.values().has(s1) && c.values().at(s1).mine && !d.receiving.incoming(s1));
	CHECK(!b.io.logged("WRONG"));
}

// How long the compute side took on a step (StepComputation::computed, KvCacheState::took): from when it was given the
// step, or an all-reduce's sum or what to add, to when it gave a partial sum (or a slice of the sum) or did the step; its
// waits for the all-reduces taken off. Node 4 (shard 0, stage 0 of two, two shards a stage), step 2 begun as step 1 was
// done: its partial sum of all-reduce 0 100 ms on, shard 1's at 400 ms, given it to add; it adds, goes on with the sum
// whole and does the step at 450 ms: 150 ms
TEST(time_computing)
{
	TestBed b(4, 2, { 70, 71, 72, 73 });
	const NodeRequest &c = b.c();
	TestNode &n = *b.n;
	b.step_to(1);
	const uint64_t t0 = b.t;
	CHECK(c.computing().on() && c.computing().step() == 2);
	n.partial_out(t0 + ms_ns(100), n.assignment().load_epoch(), 1, c.kv_cache().version(), 2, 0, { 3, 1, 1 });
	n.message(t0 + ms_ns(400), value_from(ValueName{ v_partial, 0, 1, 2 }, { 4, 1, 1 }, 5));
	CHECK(b.io.adds.size() == 1 && c.computing().computed() == ms_ns(100));
	n.sum_out(t0 + ms_ns(401), n.assignment().load_epoch(), 1, c.kv_cache().version(), 2, 0, { 7, 2, 2 });
	step_done(n, t0 + ms_ns(450), 1, c.kv_cache().version(), 2);
	CHECK(c.kv_cache().done() == 2 && c.kv_cache().took(2) == ms_ns(150));
	CHECK(!b.io.logged("WRONG"));
}
