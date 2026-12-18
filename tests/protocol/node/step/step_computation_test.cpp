// Tests of an all-reduce in slices (protocol/node/step/step_computation.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// An all-reduce in slices, P of them (4 here, a slice a datagram; slices_save_ms negative: in slices whatever they save): node 1 (shard 1, rank 1,
// its shard's pushing node) sends slice s of its partial sum to the nodes of shard s, waits for slice 1 of the other shards',
// has the compute side add them in rank order, keeps and multicasts the slice of the sum it gives back, then waits for
// the other slices of the sum; with all of them in, the compute side goes on with the sum, its slices one after
// another. Each slice of the sum is then given for that slice of a partial sum, its own slices stay, and a slice of a
// shard's partial sum is known to be made once the slice of the sum that shard's nodes make is in. One whose slices
// would not save time (more than slices_save_ms) goes whole.
TEST(slices)
{
	TestBed b(1, {}, 4);
	b.link.datagram_max = 8;
	b.set.slices_save_ms = -1000;
	b.io.allreduce_sizes = { { 0, 32 }, { 0, 32 } };	// all-reduces 0 and 1: 32 bytes a token to add (a step of one)
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	Node &n = *b.n;
	const NodeRequest &c = b.c();
	CHECK(c.computing.on() && c.computing.step() == 0);
	auto A = [](int q, int s, uint8_t j = 0) { return ValueName{ v_partial, j, q, 0, (uint8_t)(s + 1) }; };
	auto S = [](int s, uint8_t j = 0) { return ValueName{ v_sum, j, 0, 0, (uint8_t)(s + 1) }; };
	std::vector<char> p(32);
	for (int i = 0; i < 32; i++)
		p[i] = (char)(i + 1);
	auto slice = [&](int s) { return std::vector<char>(p.begin() + 8 * s, p.begin() + 8 * s + 8); };
	b.io.out.clear();
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, std::vector<char>(p));
	CHECK(c.computing.sliced() && b.io.mc.empty());
	for (int s = 0; s < 4; s++)
		CHECK(c.values.has(A(1, s)) && c.values.at(A(1, s)).data == slice(s));
	// each slice once to each: node 9, of its shard, pushes them too (a slice from two: pushing_nodes_of), so no parity
	// (with_parity)
	std::multimap<int, ValueName> to;
	for (const auto &[x, m] : b.io.out)
		if (m.h.type == MsgKind::value) {
			CHECK(m.h.part == 0 && name_of(m.h).slice >= 1 && m.data == slice(name_of(m.h).slice - 1));
			to.emplace(x, name_of(m.h));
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
	CHECK(!c.values.has(A(0, 2)));
	n.message(++b.t, value_from(A(0, 1), sl[0], 0));
	n.message(++b.t, value_from(A(3, 1), sl[3], 3));
	CHECK(b.io.slice_adds.empty() && c.wait.values() == (std::vector<ValueName>{ A(2, 1) }));
	n.message(++b.t, value_from(A(2, 1), sl[2], 2));
	CHECK(b.io.slice_adds.size() == 1 && b.io.slice_adds[0].slice == 1 && b.io.slice_adds[0].allreduce == 0);
	CHECK(b.io.slice_adds[0].slices == (std::vector<std::vector<char>>{ sl[0], slice(1), sl[2], sl[3] }));
	// while it is added, it waits for the other slices of the sum
	CHECK(c.computing.adding() == 0 && c.wait.values() == (std::vector<ValueName>{ S(0), S(2), S(3) }) && b.io.adds.empty());
	b.io.out.clear();
	b.io.give_slices(n, ++b.t);
	const std::vector<char> s1 = b.io.slice_adds[0].sum;
	CHECK(c.values.has(S(1)) && c.values.at(S(1)).data == s1 && c.values.at(S(1)).mine);
	CHECK(b.io.mc.size() == 1 && name_of(b.io.mc[0].h) == S(1) && b.io.mc[0].data == s1);
	CHECK(!c.values.has(A(0, 1)) && !c.values.has(A(2, 1)) && b.io.sums.empty());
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
		CHECK(c.values.has(A(1, s)) && c.values.has(S(s)) && c.values.at(S(s)).mine);
	// pulled: its slice for rank 0 and shard 2's, slice 0 of the sum once for both; slice 2 of the sum as it is
	b.io.out.clear();
	n.message(++b.t, pull_from({ want(A(1, 0), PullMode::all), want(A(2, 0), PullMode::all), want(S(2), PullMode::ask) }, 8, 0));
	std::vector<ValueName> given;
	for (const auto &[x, m] : b.io.out)
		if (m.h.type == MsgKind::value && x == 8)
			given.push_back(name_of(m.h));
	CHECK(given == (std::vector<ValueName>{ S(0), S(2) }));
	// the next all-reduce: shard 2's slice of rank 1 is known made once slice 2 of its sum is in (shard 2's nodes
	// had their partial sum), and pulled at once; shard 0's is not
	b.io.out.clear();
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 1, std::vector<char>(p));
	CHECK(c.computing.sliced() && !pulled_value(b.io, A(2, 1, 1)) && !pulled_value(b.io, A(0, 1, 1)));
	n.message(++b.t, value_from(S(2, 1), ss[2], 10));
	n.tick(++b.t);
	CHECK(c.values.has(S(2, 1)) && pulled_value(b.io, A(2, 1, 1)) && !pulled_value(b.io, A(0, 1, 1)));
	// the sum of all-reduce 0 gone with its own slices: those of all-reduce 1 stay
	n.message(++b.t, value_from(A(0, 1, 1), sl[0], 0));
	n.message(++b.t, value_from(A(2, 1, 1), sl[2], 2));
	n.message(++b.t, value_from(A(3, 1, 1), sl[3], 3));
	b.io.give_slices(n, ++b.t);
	n.message(++b.t, value_from(S(0, 1), ss[0], 8));
	n.message(++b.t, value_from(S(3, 1), ss[3], 3));
	CHECK(b.io.sums.size() == 2 && c.computing.allreduces_done() == 2 && !c.values.has(A(1, 0)) && c.values.has(A(1, 0, 1)));
	CHECK(!b.io.logged("WRONG"));
	// a partial sum of a datagram goes whole (16 bytes here, a word a slice: in slices their pieces' headers would take a
	// node's link longer, even with slices_save_ms 0), and one larger with a slices_save_ms no saving reaches
	for (const bool off : { false, true }) {
		TestBed w(1, {}, 4);
		w.link.datagram_max = 16;
		w.set.slices_save_ms = off ? 1e9 : 0;
		w.io.allreduce_sizes = { { 0, off ? 32u : 16u } };
		const NodeRequest &cw = w.c();
		w.n->partial_out(++w.t, w.n->assignment().load_epoch(), 1, cw.kv_cache.version(), 0, 0, std::vector<char>(off ? 32 : 16, 1));
		CHECK(!cw.computing.sliced() && w.io.mc.size() == (off ? 3u : 1u));	// in pieces of 16 bytes, two with their parity
		for (const Msg &m : w.io.mc)
			CHECK(name_of(m.h) == (ValueName{ v_partial, 0, 1, 0 }));
	}
	// the head's (all its own: the best of them is taken) goes whole, whatever its slices would save
	TestBed h(1, {}, 4);
	h.set.slices_save_ms = -1000;
	h.io.allreduce_sizes = { { 32, 0 } };
	const NodeRequest &ch = h.c();
	h.n->partial_out(++h.t, h.n->assignment().load_epoch(), 1, ch.kv_cache.version(), 0, 0, std::vector<char>(32, 1), 32);
	CHECK(!ch.computing.sliced() && h.io.mc.size() == 17);	// its 16 pieces, the last twice	// in pieces of 2 bytes
}

// An all-reduce of partial sums with own bytes first (a node's share of a value put together: partial_out), in slices
// (slices_save_ms negative): only what is added is sliced. Node 1's own bytes go before its own rank's slice, which it adds
// with the other shards' slices of rank 1, and before the slice of the sum it makes; a slice of the sum without its
// own bytes is not of this all-reduce. With every slice of the sum in, the sum is their own bytes in rank order, then
// the rest of each. Partial sums of own bytes alone (an all-gather) go whole, whatever slices would save.
TEST(slices_own)
{
	TestBed b(1, {}, 4);
	b.link.datagram_max = 16;
	b.set.slices_save_ms = -1000;
	b.io.allreduce_sizes = { { 8, 32 } };
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	Node &n = *b.n;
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
	b.io.out.clear();
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, std::vector<char>(p), 8);
	CHECK(c.computing.sliced() && c.computing.own() == 8 && b.io.mc.empty());
	for (int s = 0; s < 4; s++)
		CHECK(c.values.has(A(1, s)) && c.values.at(A(1, s)).data == (s == 1 ? cat(own, slice(1)) : slice(s)));
	int pushed = 0;
	for (const auto &[x, m] : b.io.out)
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
	// the slice of the sum it makes, its own bytes before it: kept, multicast
	const std::vector<char> s1 = cat(own, bytes(51, 8));
	n.sum_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, std::vector<char>(s1));
	CHECK(c.values.has(S(1)) && c.values.at(S(1)).data == s1);
	CHECK(b.io.mc.size() == 1 && name_of(b.io.mc[0].h) == S(1) && b.io.mc[0].data == s1);
	// the other slices of the sum: one without its own bytes is not taken; with every one in, the sum
	std::vector<std::vector<char>> ss(4);
	for (int s : { 0, 2, 3 })
		ss[s] = cat(bytes((char)(100 + s), 8), bytes((char)(110 + s), 8));
	ss[1] = s1;
	n.message(++b.t, value_from(S(0), ss[0], 8));
	n.message(++b.t, value_from(S(2), ss[2], 2));
	CHECK(!b.io.logged("WRONG"));
	n.message(++b.t, value_from(S(3), bytes(43, 8), 3));
	CHECK(!c.values.has(S(3)) && b.io.logged("WRONG") && b.io.sums.empty());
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
	g.io.allreduce_sizes = { { 16, 0 } };
	const NodeRequest &cg = g.c();
	g.n->partial_out(++g.t, g.n->assignment().load_epoch(), 1, cg.kv_cache.version(), 0, 0, bytes(7, 16), 16);
	CHECK(!cg.computing.sliced() && g.io.mc.size() == 1 && name_of(g.io.mc[0].h) == (ValueName{ v_partial, 0, 1, 0 }));
}

// Where an all-reduce goes in slices (allreduce_in_slices): where they end it sooner on its busiest node, a pushing node
// (allreduce_ms): the longer of its link's busier way (Link::mbit, 100; each piece with its header) and its core (the
// datagrams it takes in and sends, at the device's 60.256 and 26.432 µs), and a trip a round (Link::delay_ms, 0.4 ms),
// two in slices. A slice comes from two nodes of its shard (Settings::slice_pushing_nodes; as many as it has), a value in
// pieces from one node with its parity (with_parity; a value of one datagram has none). A decode step's partial sum is
// 8 KB (7 pieces, the last of 992 bytes), a chunk's of 64 tokens 512 KB, the head's best token 8 bytes.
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
	// in 60 and a pushing node sends a slice to each of 15 x 3 nodes: still far less than 15 partial sums whole. With five
	// nodes a shard (1120) and a slice from one of them, a node takes in half as many
	Layout a = layout(14, 16, 512);
	const AllreduceLoad as = load(a, token, true);
	CHECK(as.down == 60 * (512 + 64.0) && as.in == 60 && as.out == 46 && sliced(a, token) && sliced(a, chunk));
	Settings one;
	one.slice_pushing_nodes = 1;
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

// A slice of an all-reduce goes from two nodes of its shard (pushing_nodes_of): node 9, the second of shard 1, pushes its
// slices to the nodes of each other shard and multicasts its slice of the sum, as node 1 does, each one datagram once
// (the other's is its copy); its partial sum whole it does not push. A slice of which nothing came is missing once both
// have passed it: node 0 (shard 0) waits for shard 1's slice of rank 0; shard 1's slice of the sum from node 1 shows
// node 1 sent it, not node 9 (no pull), then node 9's shows that both did (pulled at once). With node 9's record not
// able to progress, node 1 alone pushes it: pulled after node 1's.
TEST(slices_two_pushers)
{
	auto A = [](int q, int s) { return ValueName{ v_partial, 0, q, 0, (uint8_t)(s + 1) }; };
	auto Sl = [](int s) { return ValueName{ v_sum, 0, 0, 0, (uint8_t)(s + 1) }; };
	std::vector<char> p(32);
	for (int i = 0; i < 32; i++)
		p[i] = (char)(i + 1);
	{
		TestBed b(9, {}, 4);
		b.link.datagram_max = 8;
		b.set.slices_save_ms = -1000;
		b.io.allreduce_sizes = { { 0, 32 } };
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		CHECK(pushing_nodes_of(A(1, 0), n.set) == 2 && pushing_nodes_of(Sl(1), n.set) == 2 && pushing_nodes_of(ValueName{ v_partial, 0, 1, 0 }, n.set) == 1);
		b.io.out.clear();
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, std::vector<char>(p));
		CHECK(c.computing.sliced());
		std::multimap<int, ValueName> to;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == MsgKind::value)
				to.emplace(x, name_of(m.h));
		CHECK(to == (std::multimap<int, ValueName>{ { 0, A(1, 0) }, { 2, A(1, 2) }, { 3, A(1, 3) }, { 8, A(1, 0) }, { 10, A(1, 2) }, { 11, A(1, 3) } }));
		for (int q : { 0, 2, 3 })
			n.message(++b.t, value_from(A(q, 1), std::vector<char>(8, (char)q), q));
		b.io.give_slices(n, ++b.t);
		CHECK(b.io.mc.size() == 1 && name_of(b.io.mc[0].h) == Sl(1));
	}
	{	// its partial sum whole: node 1 pushes it, node 9 does not
		TestBed b(9, {}, 4);
		b.link.datagram_max = 8;
		b.io.allreduce_sizes = { { 0, 3 } };
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, { 3, 1, 1 });
		CHECK(!c.computing.sliced() && b.io.mc.empty() && std::none_of(b.io.out.begin(), b.io.out.end(), [](const auto &o) { return o.second.h.type == MsgKind::value; }));
	}
	for (bool nine : { true, false }) {
		TestBed b(0, {}, 4);
		b.link.datagram_max = 8;
		b.set.slices_save_ms = -1000;
		b.io.allreduce_sizes = { { 0, 32 } };
		for (int x : { 2, 3, 8, 10, 11 })
			b.told(x, x % 8, true);
		b.told(9, 1, nine);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		uint64_t t = b.t + 1;
		n.partial_out(t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, std::vector<char>(p));
		n.message(t += ns_per_ms, value_from(A(2, 0), std::vector<char>(8, 2), 2));
		n.message(t += ns_per_ms, value_from(A(3, 0), std::vector<char>(8, 3), 3));
		n.tick(t += ns_per_ms);
		CHECK(c.computing.sliced() && c.wait.values() == (std::vector<ValueName>{ A(1, 0) }));
		auto asked = [&] {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == A(1, 0))
						return true;
			return false;
		};
		b.io.out.clear();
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
	TestBed b(1, {}, 4);
	b.link.datagram_max = 2;
	b.set.slices_save_ms = -1000;
	b.io.allreduce_sizes = { { 0, 32 } };
	for (int x : { 2, 3, 8, 9, 10, 11 })
		b.told(x, x % 8, true);
	Node &n = *b.n;
	const NodeRequest &c = b.c();
	auto A = [](int q, int s) { return ValueName{ v_partial, 0, q, 0, (uint8_t)(s + 1) }; };
	const ValueName s1{ v_sum, 0, 0, 0, 2 };
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, std::vector<char>(32, 1));
	CHECK(c.computing.sliced());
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
	CHECK(c.wait.values() == (std::vector<ValueName>{ A(2, 1) }) && c.values.incoming(A(2, 1)) && c.values.incoming(s1));
	CHECK(PullTiming::pulled_as(A(2, 1), c.values, n.assignment().roles()) == s1);
	// node 9 answers nothing; nodes 2 and 10 have shard 2's slice and give what is pulled of it, and have not the
	// slice of the sum; the rest have neither
	bool sum_pulled = false;
	const uint64_t t0 = b.t;
	for (uint64_t t = t0 + ns_per_ms; t < t0 + 3 * S && b.io.slice_adds.empty(); t += ns_per_ms) {
		b.io.out.clear();
		n.tick(t);
		b.t = t;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws) {
				if (x == 9)
					continue;
				sum_pulled = sum_pulled || w.name == s1;
				if ((x == 2 || x == 10) && w.name == A(2, 1)) {
					if (w.how == PullMode::ask || w.how == PullMode::say)
						b.said(x, { w.name }, name_have, 1);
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
	CHECK(c.values.has(s1) && c.values.at(s1).mine && !c.values.incoming(s1));
	CHECK(!b.io.logged("WRONG"));
}
