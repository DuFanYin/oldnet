// Unit tests of the new protocol core's pure parts (the design notes): the division of a
// conversation into steps, the packing of the messages, and the client's two decisions (R9 fill,
// R10 start over) on given records. What needs nodes exchanging messages is the drill's
// (swarm-drill --suite, --random). Exits 1 on the first failure.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "swarm/core/client.h"

static int checks = 0;

#define CHECK(c)                                                                     \
	do {                                                                         \
		checks++;                                                            \
		if (!(c)) {                                                          \
			fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
			exit(1);                                                     \
		}                                                                    \
	} while (0)

// ---- the layout and the division into steps

// The tests are written for no saves, Settings' default before M53: their layouts take none, and the
// tests of saves set save_every themselves
static Layout layout_of(int G, int P, int N, int c, int leaf_size)
{
	Layout lay = ring_layout(G, P, N, c, leaf_size);
	lay.set.save_every = 0;
	return lay;
}

static void test_layout()
{
	const Layout lay = layout_of(3, 4, 29, 2, 8);	// 12 seats, 29 nodes
	CHECK(lay.S == 12 && lay.N == 29 && lay.G == 3 && lay.P == 4);
	CHECK(lay.home(0) == 0 && lay.home(13) == 1 && lay.home(28) == 4);
	CHECK(lay.stores[11] == (std::set<int>{ 11, 0 }));	// the shares wrap around
	CHECK(lay.stores[13] == (std::set<int>{ 1, 2 }));
	CHECK(lay.leaf[7] == 0 && lay.leaf[8] == 1 && lay.leaf[28] == 3);
	CHECK(lay.group(7) == 1 && lay.rank(7) == 3 && lay.seat(1, 3) == 7);
	CHECK(lay.seat(3, 2) == 2 && lay.seat(-1, 2) == 10);	// the last group and group 0 are neighbours
	CHECK(lay.first_group(3) && !lay.first_group(4) && lay.last_group(8) && !lay.last_group(7));
}

static std::vector<int> lengths(const Division &d)
{
	std::vector<int> v;
	for (int i = 0; i < d.M(); i++)
		v.push_back(d.T(i));
	return v;
}

static void test_division()
{
	CHECK(lengths(Division(20, 64)) == (std::vector<int>{ 20 }));
	CHECK(lengths(Division(64, 64)) == (std::vector<int>{ 64 }));
	CHECK(lengths(Division(65, 64)) == (std::vector<int>{ 63, 2 }));	// never one token alone
	CHECK(lengths(Division(129, 64)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(Division(1, 64)) == (std::vector<int>{ 1 }));		// unless the prompt is one
	CHECK(lengths(Division(3, 2)) == (std::vector<int>{ 3 }));
	// pieces of 512 first, as one node would cut it: the 513th token is a piece of its own
	const Division d(513, 64);
	CHECK(d.M() == 9 && d.T(7) == 64 && d.T(8) == 1 && d.pos(8) == 512);
	// the generated tokens: one step each, after the prompt's
	CHECK(d.T(9) == 1 && d.pos(9) == 513 && d.pos(12) == 516);
	CHECK(!d.final(7) && d.final(8) && d.final(9));
	// every prompt, every segment length: the steps cover the prompt in order, none is longer than
	// the segment length (3 when it is 2), and a token is alone only where a piece of 512 leaves it
	for (int L : { 2, 3, 8, 64 })
		for (int m = 1; m <= 1100; m++) {
			const Division v(m, L);
			int at = 0;
			for (int i = 0; i < v.M(); i++) {
				CHECK(v.pos(i) == at && v.T(i) >= 1 && v.T(i) <= std::max(L, 3));
				CHECK(v.T(i) > 1 || (at % 512 == 0 && m - at == 1));
				CHECK(at / 512 == (at + v.T(i) - 1) / 512);	// within one piece
				at += v.T(i);
			}
			CHECK(at == m);
		}
	// the division is a function of the prompt's length and the segment length alone: a start-over
	// repeats it (the model's L2). Pinned, so that a change of it is seen: pieces of 512 tokens, as
	// the reference computes them, each cut in segments; a segment of one token only where the
	// pieces leave one (L2: the state depends on which tokens are computed alone)
	auto lengths = [](const Division &d) {
		std::vector<int> v;
		for (int i = 0; i < d.M(); i++)
			v.push_back(d.T(i));
		return v;
	};
	std::vector<int> want(10, 64);
	want.push_back(60);
	CHECK(lengths(Division(700, 64)) == want);
	CHECK(lengths(Division(129, 64)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(Division(513, 600)) == (std::vector<int>{ 512, 1 }));
	want.assign(8, 64);
	want.push_back(1);
	CHECK(lengths(Division(513, 64)) == want);
}

// ---- packing

static bool same(const Record &a, const Record &b)
{
	if (a.seat != b.seat || a.ready != b.ready || a.ver != b.ver || a.counter != b.counter || a.stores != b.stores ||
	    a.saves != b.saves || a.convs.size() != b.convs.size())
		return false;
	for (size_t i = 0; i < a.convs.size(); i++)
		if (a.convs[i].conv != b.convs[i].conv || a.convs[i].round != b.convs[i].round || a.convs[i].done != b.convs[i].done ||
		    a.convs[i].usable != b.convs[i].usable)
			return false;
	return true;
}

template <class F> static bool every_prefix_fails(const std::vector<char> &d, F unpack)
{
	for (size_t n = 0; n < d.size(); n++)
		if (unpack(std::vector<char>(d.begin(), d.begin() + n)))
			return false;
	return true;
}

static void test_packing()
{
	Record r;
	r.seat = 7;
	r.ready = true;
	r.ver = 3u << 20 | 5;
	r.counter = 99;
	r.stores = { 7, 8, 11 };
	r.saves = { SaveSaid{ 1, 7, 0 }, SaveSaid{ 1, 3, 32 } };
	r.convs = { Said{ 1, 4, 17, true }, Said{ 2, 1ULL << 40, NO_STATE, false }, Said{ 9, 1, -1, true } };
	const std::vector<Name> names = { Name{ V_PART, 3, 5, 12 }, Name{ V_HIDDEN, 0, 2, 12 }, Name{ V_TOKEN, 0, 0, 30 },
					  Name{ V_REQ, 0, 0, 0 } };
	Record r2;
	std::vector<Name> names2;
	const std::vector<char> d = pack_record(r, names);
	CHECK(unpack_record(d, r2, names2) && same(r, r2) && names2 == names);
	CHECK(every_prefix_fails(d, [](const std::vector<char> &x) {
		Record a;
		std::vector<Name> b;
		return unpack_record(x, a, b);
	}));
	CHECK(unpack_record(pack_record(Record{}), r2, names2) && same(Record{}, r2) && names2.empty());

	CHECK(unpack_names(pack_names(names), names2) && names2 == names);
	CHECK(every_prefix_fails(pack_names(names), [](const std::vector<char> &x) {
		std::vector<Name> b;
		return unpack_names(x, b);
	}));

	// a save: the tokens up to its step and the compute side's bytes (whatever is left is those)
	Save sv, sv2;
	sv.M = 2;
	sv.last = 40;
	sv.n_past = 70;
	sv.tokens = { { 1, 11 }, { 2, 12 } };
	sv.blob = { 'a', 'b', 'c' };
	const std::vector<char> sd = pack_save(sv);
	CHECK(unpack_save(sd, sv2) && sv2.M == 2 && sv2.last == 40 && sv2.n_past == 70 && sv2.tokens == sv.tokens && sv2.blob == sv.blob);
	for (size_t k = 0; k < 16 + 2 * 8; k++)
		CHECK(!unpack_save(std::vector<char>(sd.begin(), sd.begin() + k), sv2));
	CHECK(round_count(make_round(3, 8)) == 3 && round_start(make_round(3, 8)) == 8 && round_start(make_round(1, -1)) == -1);
	CHECK(make_round(2, -1) < make_round(2, 0) && make_round(2, 100) < make_round(3, -1));

	Request q, q2;
	q.n_gen = 16;
	q.seg_len = 32;
	q.prompt = { 5, 6, 7, 8, 9 };
	q.have = { 100, 101 };
	CHECK(unpack_request(pack_request(q), q2) && q2.n_gen == 16 && q2.seg_len == 32 && q2.prompt == q.prompt && q2.have == q.have);
	CHECK(every_prefix_fails(pack_request(q), [](const std::vector<char> &x) {
		Request b;
		return unpack_request(x, b);
	}));

	const std::vector<Keep> keep = { { 1, 4, make_round(3, -1), 17 }, { 7, -1, 0, NO_STATE } };
	std::vector<Keep> keep2;
	CHECK(unpack_keep(pack_keep(keep), keep2) && keep2 == keep);
	CHECK(every_prefix_fails(pack_keep(keep), [](const std::vector<char> &x) {
		std::vector<Keep> b;
		return unpack_keep(x, b);
	}));

	// a count that the data cannot hold is refused, not allocated
	Writer w;
	w.put<int32_t>(INT32_MAX);
	CHECK(!unpack_names(w.d, names2) && !unpack_keep(w.d, keep2));
	w.d.clear();
	w.put<int32_t>(-1);
	CHECK(!unpack_names(w.d, names2) && !unpack_keep(w.d, keep2));

	// a value's name in the header
	for (const Name &n : names)
		for (bool final : { false, true }) {
			MsgHeader h{};
			set_name(h, n, final);
			CHECK(value_name(h) == n && ((h.flags & FINAL) != 0) == final);
		}

	// a message inside a relay
	Msg m = make_msg((uint16_t)K_ASK, 3, 12, 5, 0);
	m.h.round = 9;
	m.h.src = 41;
	m.data = pack_names(names);
	Msg in;
	CHECK(unpack_inner(pack_inner(m), in) && in.h.type == K_ASK && in.h.seq == 3 && in.h.round == 9 && in.h.src == 41 &&
	      in.data == m.data && in.h.bytes == m.data.size());
	CHECK(!unpack_inner(std::vector<char>(63), in));
}

// ---- the client's decisions on given records

constexpr uint64_t S = 1000000000;	// a second: the ask period; gone_ms is four of them
constexpr uint64_t MS = 1000000;

struct Cap : Net {
	std::vector<std::pair<int, Msg>> out;
	std::vector<std::string> lines;
	void send(int to, Msg &&m) override { out.push_back({ to, std::move(m) }); }
	void datagram(int to, Msg &&m) override { out.push_back({ to, std::move(m) }); }
	void multicast(Msg &&) override {}
	void log(const std::string &l) override { lines.push_back(l); }

	std::vector<const std::pair<int, Msg> *> of(Kind k) const
	{
		std::vector<const std::pair<int, Msg> *> v;
		for (const auto &x : out)
			if (x.second.h.type == k)
				v.push_back(&x);
		return v;
	}
	bool logged(const std::string &what) const
	{
		for (const std::string &l : lines)
			if (l.find(what) != std::string::npos)
				return true;
		return false;
	}
};

// 2 groups of 2 seats, 8 nodes: nodes n and n + 4 are on seat n; node n stores seats n mod 4 and the
// next. One client (endpoint 8), conversation 1: a prompt of one step, 4 tokens to generate.
static Layout scene_layout()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.seg_len = 64;	// the prompt of 20 tokens is one step
	return lay;
}

struct Scene {
	Layout lay = scene_layout();
	Cap net;
	Client c;

	Scene() : c(lay, net, 8, 1, std::vector<int32_t>(20, 5), 4)
	{
		c.start(1 * S);
		c.tick(1 * S);	// the first asking
	}
	// node n's record: on its home seat, ready, conversation 1 in `round`, done up to `done`
	Record rec(int n, bool usable = true, uint64_t round = make_round(1, -1), int32_t done = -1) const
	{
		Record r;
		r.seat = lay.home(n);
		r.ready = true;
		r.ver = 1u << 20;
		r.stores.assign(lay.stores[n].begin(), lay.stores[n].end());
		r.convs = { Said{ 1, round, done, usable } };
		return r;
	}
	std::map<int, Record> all(uint64_t round = make_round(1, -1)) const
	{
		std::map<int, Record> m;
		for (int n = 0; n < lay.N; n++)
			m[n] = rec(n, true, round);
		return m;
	}
	void tell(uint64_t t, int n, const Record &r, uint16_t why = REC_POLL, int to = -1)
	{
		Msg m = make_msg((uint16_t)K_RECORD, 0, c.poll_no, 0, 0);
		m.h.flags = why;
		m.h.to = to;
		m.h.src = n;
		m.data = pack_record(r);
		c.message(t, std::move(m));
	}
	void token(uint64_t t, int from, int k, int32_t tok)
	{
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 0);
		set_name(m.h, Name{ V_TOKEN, 0, 0, c.M - 1 + k });
		m.h.src = from;
		m.data.resize(4);
		memcpy(m.data.data(), &tok, 4);
		c.message(t, std::move(m));
	}
	// the nodes of `who` answer the asking that is out, then the period at t runs
	void period(uint64_t t, const std::map<int, Record> &who)
	{
		for (const auto &[n, r] : who)
			tell(t - S / 2, n, r);
		net.out.clear();
		c.tick(t);
	}
};

static void test_client_asks()
{
	Scene s;
	// the first asking: every node is asked for its record, the request goes to the nodes of group 0
	CHECK(s.net.of(K_POLL).size() == 8 && s.c.poll_no == 1);
	std::set<int> to;
	for (const auto *x : s.net.of(K_REQUEST))
		to.insert(x->first);
	CHECK(to == (std::set<int>{ 0, 1, 4, 5 }));
	Request q;
	CHECK(unpack_request(s.net.of(K_REQUEST)[0]->second.data, q) && q.n_gen == 4 && q.prompt.size() == 20 && q.have.empty());
	// nothing wrong: no decision
	s.period(2 * S, s.all());
	CHECK(s.c.assigns == 0 && s.c.startovers.empty() && round_count(s.c.round) == 1);
	CHECK(s.net.of(K_POLL).size() == 8 && s.net.of(K_POLL)[0]->second.h.step == 2 && s.net.of(K_ASSIGN).empty());

	// tokens: taken in order whatever order they come in; a different token for the same step is reported
	s.token(2 * S + 1, 6, 1, 71);
	CHECK(s.c.out.empty());
	s.token(2 * S + 2, 2, 0, 70);
	CHECK(s.c.out == (std::vector<int32_t>{ 70, 71 }) && !s.net.logged("WRONG"));
	s.token(2 * S + 3, 3, 1, 71);
	CHECK(!s.net.logged("WRONG"));
	s.token(2 * S + 4, 3, 1, 72);
	CHECK(s.net.logged("WRONG") && s.c.out == (std::vector<int32_t>{ 70, 71 }));

	// a node of group 0 asks for the request and for a token: the client has both
	s.net.out.clear();
	Msg a = make_msg((uint16_t)K_ASK, 1, 0, 0, 0);
	a.h.src = 4;
	a.data = pack_names({ Name{ V_REQ, 0, 0, 0 }, Name{ V_TOKEN, 0, 0, 1 }, Name{ V_TOKEN, 0, 0, 3 } });
	s.c.message(2 * S + 5, std::move(a));
	CHECK(s.net.of(K_REQUEST).size() == 1 && s.net.of(K_REQUEST)[0]->first == 4);
	CHECK(unpack_request(s.net.of(K_REQUEST)[0]->second.data, q) && q.have == (std::vector<int32_t>{ 70, 71 }));
	CHECK(s.net.of(K_VALUE).size() == 1 && value_name(s.net.of(K_VALUE)[0]->second.h) == (Name{ V_TOKEN, 0, 0, 1 }));
}

static void test_start_over()
{
	// R10: every seat has a ready node, both nodes of seat 2 say their state is not usable, and no
	// token came in the last ask period
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(s.c.startovers.size() == 1 && s.c.startovers[0].seats == (std::vector<int>{ 2 }) && round_count(s.c.round) == 2);
		CHECK(s.net.of(K_REQUEST).size() == 4 && s.net.of(K_REQUEST)[0]->second.h.round == make_round(2, -1));
		// records that are still of the old round say nothing about the new one
		s.period(3 * S, who);
		CHECK(s.c.startovers.size() == 1);
		// the new round, usable everywhere: nothing
		s.period(4 * S, s.all(make_round(2, -1)));
		CHECK(s.c.startovers.size() == 1 && round_count(s.c.round) == 2);
	}
	// one node of the seat has a usable state: no start-over
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.startovers.empty() && s.c.assigns == 0);
	}
	// a state that is not usable does not set how far the seat is: node 2, at step 0, is all the
	// seat has, and that is enough
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, true, make_round(1, -1), 0);
		who[6] = s.rec(6, false, make_round(1, -1), 40);
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.startovers.empty());
	}
	// the other node of the seat is silent: it counts as lacking only once the client itself has
	// waited gone_ms for it (the client started at 1 s: not at 5 s, at 6 s)
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who.erase(6);
		for (int t = 2; t <= 5; t++)
			s.period(t * S, who);
		CHECK(s.c.startovers.empty());
		s.period(6 * S, who);
		CHECK(s.c.startovers.size() == 1 && s.c.startovers[0].t == 6 * S && s.c.startovers[0].seats == (std::vector<int>{ 2 }));
		CHECK(s.c.assigns == 0);	// the seat has a ready node: nothing to fill
	}
	// tokens are still coming: first-hand evidence that every seat can go on. Not now.
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.token(1 * S + S / 2, 0, 0, 70);
		s.period(2 * S, who);
		CHECK(s.c.startovers.empty());
		s.period(3 * S, who);
		CHECK(s.c.startovers.size() == 1);
	}
	// a seat without a ready node: starting over would not help. Fill first (it is being read: wait).
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		who[3].ready = who[7].ready = false;
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.startovers.empty() && s.c.assigns == 0);
	}
	// the client has all its tokens: it does not start over
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		for (int k = 0; k < 4; k++)
			s.token(1 * S + 1, 0, k, 70 + k);
		CHECK(s.c.done());
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.startovers.empty());
	}
	// another client started a new round: follow it, and decide on the next asking's answers only
	{
		Scene s;
		auto who = s.all();
		who[0] = s.rec(0, true, make_round(3, -1));
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(round_count(s.c.round) == 3 && s.c.startovers.empty() && s.net.logged("follows round 3"));
		s.period(3 * S, s.all(make_round(3, -1)));
		CHECK(round_count(s.c.round) == 3 && s.c.startovers.empty());
	}
}

static const Msg *assign(const Cap &net, int *to = nullptr)
{
	const auto v = net.of(K_ASSIGN);
	if (v.size() != 1)
		return nullptr;
	if (to)
		*to = v[0]->first;
	return &v[0]->second;
}

static void test_fill()
{
	// R9: the nodes of seat 3 never answer. Not there once gone_ms has passed; then the seat is
	// given a node that is not the lowest-numbered good one of its seat, one that stores the share
	// before one that would have to copy it.
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		for (int t = 2; t <= 5; t++)
			s.period(t * S, who);
		CHECK(s.c.assigns == 0);
		s.period(6 * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<Keep> keep;
		CHECK(m && s.c.assigns == 1 && to == 6);	// 4 and 5 could go too; 6 stores seat 3's share
		CHECK(m->h.to == 3 && m->h.pos == -1 && m->h.gen == (1u << 20));
		// by conversation, the node that stays on the seat it leaves and how far that one is
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 2, make_round(1, -1), -1 } }));
		CHECK(s.c.startovers.empty());	// a seat without a ready node: no start-over yet
		// one assignment at a time for a seat, while the node has not been seen to move
		s.period(7 * S, who);
		CHECK(s.c.assigns == 1 && s.net.of(K_ASSIGN).empty());
		// it moved and reads the share: the seat is no longer without a node
		who[6].seat = 3;
		who[6].ready = false;
		who[6].ver++;
		for (int t = 8; t <= 12; t++)
			s.period(t * S, who);
		CHECK(s.c.assigns == 1 && s.c.startovers.empty());
		// ready, with no state of the conversation's round: now the chain of seat 3 is broken
		who[6].ready = true;
		who[6].ver++;
		who[6].convs = { Said{ 1, make_round(1, -1), NO_STATE, false } };
		s.period(13 * S, who);
		CHECK(s.c.startovers.size() == 1 && s.c.startovers[0].seats == (std::vector<int>{ 3 }) && s.c.assigns == 1);
	}
	// every other seat has one node left: nobody can go, and the seat stays empty
	{
		Scene s;
		std::map<int, Record> who;
		for (int n : { 0, 1, 2 })
			who[n] = s.rec(n);
		for (int t = 2; t <= 9; t++)
			s.period(t * S, who);
		CHECK(s.c.assigns == 0 && s.c.startovers.empty());
	}
	// nobody who can go stores the share: it is copied from a node that does
	{
		Scene s;
		auto who = s.all();
		for (int n : { 3, 6, 7 })
			who.erase(n);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<Keep> keep;
		CHECK(m && to == 4 && m->h.to == 3 && m->h.pos == 2);	// node 2 stores seats 2 and 3
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 0, make_round(1, -1), -1 } }));
	}
	// Two seats filled at once, both shares copied, both stored by nodes 0 and 1: from different
	// nodes (the lowest-numbered for both would put two copies on one link). Once the nodes are
	// ready on their seats their copies are over.
	{
		Scene s;
		auto who = s.all();
		for (int n : { 2, 3, 6, 7 })
			who.erase(n);
		for (int n : { 0, 1 })
			who[n].stores = { 0, 1, 2, 3 };
		for (int n : { 4, 5 })
			who[n].stores = { n % 4 };
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		const auto v = s.net.of(K_ASSIGN);
		CHECK(v.size() == 2 && s.c.assigns == 2);
		std::map<int, std::pair<int, int>> got;		// seat -> node, its share's source
		for (const auto *e : v)
			got[e->second.h.to] = { e->first, e->second.h.pos };
		CHECK(got == (std::map<int, std::pair<int, int>>{ { 2, { 4, 0 } }, { 3, { 5, 1 } } }));
		CHECK(s.c.copying.size() == 2);
		for (int n : { 4, 5 }) {
			who[n].seat = n - 2;
			who[n].ready = true;
			who[n].ver++;
		}
		s.period(7 * S, who);
		CHECK(s.c.copying.empty());
	}
	// A source that is moving itself (node 0, reading seat 0's share) comes after one that is ready
	// (node 1), though nothing is copied from either.
	{
		Scene s;
		auto who = s.all();
		for (int n : { 3, 4, 7 })
			who.erase(n);
		who[0].ready = false;
		who[0].stores = { 0, 3 };
		who[1].stores = { 1, 3 };
		who[2].stores = who[6].stores = { 2 };
		who[5].stores = { 1 };
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		CHECK(m && to == 5 && m->h.to == 3 && m->h.pos == 1);
	}
	// the node does not take the assignment (its guard): another one is asked, not the same again
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		CHECK(assign(s.net, &to) && to == 6);
		s.tell(6 * S + 1, 6, who[6], REC_REFUSE, 3);
		s.period(7 * S, who);
		const Msg *m = assign(s.net, &to);
		CHECK(m && to == 4 && m->h.pos == 2 && s.c.assigns == 2);
	}
	// The node that stays on a seat is the good one farthest on, not the lowest-numbered: node 2's
	// record says its state is usable (a state is usable until its node has found that it cannot go
	// on), yet 40 steps behind it may be one that cannot; node 6's state is all that node 2's could
	// become. Node 6 stays on seat 2, node 2 can go (it stores seat 3's share too).
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		who[2] = s.rec(2, true, make_round(1, -1), 0);
		who[6] = s.rec(6, true, make_round(1, -1), 40);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<Keep> keep;
		CHECK(m && to == 2 && m->h.to == 3);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 6, make_round(1, -1), 40 } }));
		CHECK(s.c.startovers.empty());
	}
	// a node that is its seat's only good one is not taken even when it is not the lowest-numbered:
	// node 0's state is not usable, so node 4 stays on seat 0
	{
		Scene s;
		auto who = s.all();
		for (int n : { 3, 5, 6, 7 })
			who.erase(n);
		who[0] = s.rec(0, false);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<Keep> keep;
		CHECK(m && to == 0 && m->h.to == 3);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 4, make_round(1, -1), -1 } }));
	}
}

// R10's premise when an answer is lost (M40): seat 3 has one node (node 7 never answers), and in the
// period in which both nodes of seat 2 say they have no usable state, node 3's answer to the latest
// asking is missing. Node 3's newest record stands while node 3 is there, so the client decides. A
// seat's lack of a usable state is another matter: that needs the latest asking's answers.
static void test_ready_while_there()
{
	{
		Scene s;
		auto who = s.all();
		who.erase(7);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		CHECK(s.c.startovers.empty() && s.c.assigns == 0);
		who.erase(3);
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(7 * S, who);
		CHECK(s.c.startovers.size() == 1 && s.c.startovers[0].seats == (std::vector<int>{ 2 }) && s.c.assigns == 0);
	}
	// node 3 has been silent for gone_ms (heard last at 1.5 s): its record no longer stands, seat 3
	// has no node, and the client fills it before it starts anything over
	{
		Scene s;
		auto who = s.all();
		who.erase(7);
		s.period(2 * S, who);
		who.erase(3);
		for (int t = 3; t <= 5; t++)
			s.period(t * S, who);
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(6 * S, who);
		CHECK(s.c.startovers.empty() && s.c.assigns == 1);
	}
	// the nodes of seat 2 said a period ago that they have no usable state, and their answers to
	// the latest asking are missing: not enough to start over
	{
		Scene s;
		auto who = s.all();
		s.token(1 * S + S / 2, 0, 0, 70);	// a token in the last period: not now
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(s.c.startovers.empty());
		who.erase(2);
		who.erase(6);
		s.period(3 * S, who);
		CHECK(s.c.startovers.empty());
		who[2] = s.rec(2, false);
		s.period(4 * S, who);			// one of the two answers again: the other is not gone
		CHECK(s.c.startovers.empty());
		who[6] = s.rec(6, false);
		s.period(5 * S, who);
		CHECK(s.c.startovers.size() == 1);
	}
}

// ---- a node on given messages

struct FakeIo : Io {
	std::vector<std::string> lines;
	int loads = 0, restores = 0;
	std::vector<std::pair<int, Msg>> out;	// what the node sent, to whom
	void send(int to, Msg &&m) override { out.emplace_back(to, std::move(m)); }
	void datagram(int to, Msg &&m) override { out.emplace_back(to, std::move(m)); }
	void multicast(Msg &&) override {}
	void log(const std::string &l) override { lines.push_back(l); }
	std::vector<std::pair<uint32_t, int32_t>> jobs;	// the steps given to compute: conversation, step
	void compute(Job &&j) override { jobs.emplace_back(j.conv, j.step); }
	bool bad_sum = false;		// the parts cannot be added
	std::vector<char> sum(uint32_t, int32_t, uint32_t, std::vector<std::vector<char>> &&parts) override
	{
		if (bad_sum)
			return {};
		std::vector<char> s(8, 0);	// the parts' first bytes added
		for (const auto &p : parts)
			if (!p.empty())
				s[0] = (char)(s[0] + p[0]);
		return s;
	}
	std::vector<std::vector<char>> sums;	// what the compute side was given to go on
	void sum_in(uint32_t, uint32_t, int32_t, uint32_t, std::vector<char> &&s) override { sums.push_back(std::move(s)); }
	void forget(uint32_t) override {}
	int snapshots = 0;
	void snapshot(uint32_t, uint32_t) override { snapshots++; }
	void restore(uint32_t, uint32_t, int32_t, std::vector<char> &&) override { restores++; }
	void load(int, int, uint32_t) override { loads++; }
	std::map<std::tuple<uint32_t, int, int32_t>, std::vector<char>> flash;	// the saves (M45)
	int drops = 0;
	bool flash_full = false;	// a save cannot be written
	bool save_put(uint32_t c, int q, int32_t i, std::vector<char> &&d) override
	{
		if (flash_full)
			return false;
		flash[{ c, q, i }] = std::move(d);
		return true;
	}
	bool save_get(uint32_t c, int q, int32_t i, std::vector<char> &d) override
	{
		auto it = flash.find({ c, q, i });
		if (it == flash.end())
			return false;
		d = it->second;
		return true;
	}
	void save_drop(uint32_t c, int q, int32_t i) override { drops += (int)flash.erase({ c, q, i }); }
	bool logged(const std::string &what) const
	{
		for (const std::string &l : lines)
			if (l.find(what) != std::string::npos)
				return true;
		return false;
	}
};

// node src's state of conversation 1 on seat q after step `step`, as the snapshot layer sends it
static Msg snapshot_from(int src, int q, uint64_t round, int32_t step, const Save &st)
{
	Msg m = make_msg((uint16_t)K_SNAPSHOT, 1, (uint32_t)step, 0, 0);
	m.h.to = q;
	m.h.round = round;
	m.h.src = src;
	m.data = pack_save(st);
	return m;
}

// a client's request for conversation `conv`, in round `round`
static Msg request_msg(const Request &q, uint64_t round, int src, uint32_t conv = 1)
{
	Msg m = make_msg((uint16_t)K_REQUEST, conv, 0, 0, 0);
	m.h.round = round;
	m.h.src = src;
	m.data = pack_request(q);
	return m;
}

// a client's assignment of a node to `seat`, the node's record at version `ver` seen
static Msg assign_msg(int seat, uint32_t ver, int src, const std::vector<Keep> &keep)
{
	Msg m = make_msg((uint16_t)K_ASSIGN, 0, 0, -1, 0);
	m.h.to = seat;
	m.h.gen = ver;
	m.h.src = src;
	m.data = pack_keep(keep);
	return m;
}

// node src's record, told for `why` (REC_*)
static Msg record_msg(const Record &r, int src, uint16_t why = REC_PERIODIC)
{
	Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
	m.h.flags = why;
	m.h.src = src;
	m.data = pack_record(r);
	return m;
}

// The prompt's steps and the last step are part of the request: a node learns them once, and a
// snapshot from a node that does not know them (one that has just restarted and has not the request
// yet) does not take them away. Found by a random run (seed 403303): the node then numbered the
// tokens a client handed in from the wrong step.
static void test_shape_learned_once()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 4, io);	// home seat 0; it stores the shares of seats 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	CHECK(n.ready && n.seat == 0);
	auto request = [&](uint64_t t, uint64_t round, std::vector<int32_t> have) {
		Request q;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		q.have = std::move(have);
		Msg m = request_msg(q, round, 8);
		n.message(t, std::move(m));
	};
	request(2 * S, make_round(1, -1), {});
	CHECK(n.convs.count(1) && n.convs.at(1).has_req && n.convs.at(1).M == 1 && n.convs.at(1).last == 7);
	// assigned to seat 1: every state goes, the conversation is still known
	Msg a = assign_msg(1, n.ver, 8, {});
	n.message(3 * S, std::move(a));
	n.loaded(3 * S + 1, n.epoch, true);
	CHECK(n.ready && n.seat == 1 && io.loads == 2 && !n.convs.at(1).has_state && n.convs.at(1).M == 1);
	// the empty state from a node of seat 1 that knows neither number
	n.message(4 * S, snapshot_from(1, 1, make_round(1, -1), -1, Save{ -1, -1, 0, {}, {} }));
	CHECK(io.restores == 1 && n.convs.at(1).has_state && n.convs.at(1).done == -1);
	CHECK(n.convs.at(1).M == 1 && n.convs.at(1).last == 7);
	// the client starts over with three tokens: they are the tokens of steps 0, 1, 2
	request(5 * S, make_round(2, -1), { 70, 71, 72 });
	const auto &ys = n.convs.at(1).ys;
	CHECK(ys.size() == 3 && ys.count(0) && ys.at(0).token == 70 && ys.at(1).token == 71 && ys.at(2).token == 72);
	CHECK(!io.logged("WRONG"));
	// two who know and do not agree: said aloud, and the node keeps what it had
	n.convs.at(1).stuck = true;	// it would take a state now
	n.message(6 * S, snapshot_from(1, 1, make_round(2, -1), 5, Save{ 3, 9, 0, {}, {} }));
	CHECK(io.logged("WRONG") && n.convs.at(1).M == 1 && n.convs.at(1).last == 7);
}

// A sync's parts are kept only until they are all in: then their sum is, and the sum is given to a
// node that asks for one of them. What a node made stays for the last K steps, what it took goes
// when it is used. Parts that come before their sync are kept only while there is room.
// R9, the node's side: a node with a usable state leaves its seat only for a node that is farther on
// than it is now: a later round; in the same round more steps done; as many and a lower number.
static void test_leaves_for_farther()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io;
	Core n(lay, 4, io);	// home seat 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	Msg r = request_msg(q, make_round(2, -1), 8);
	n.message(2 * S, std::move(r));
	CHECK(n.ready && n.seat == 0 && n.convs.at(1).has_state && n.convs.at(1).done == -1 && n.convs.at(1).round == make_round(2, -1));
	uint64_t t = 3 * S;
	auto assign_ = [&](std::vector<Keep> keep) {
		Msg a = assign_msg(1, n.ver, 8, keep);
		n.message(++t, std::move(a));
	};
	assign_({});				// nobody is said to stay
	CHECK(n.seat == 0 && n.refused == 1);
	assign_({ { 1, 7, make_round(2, -1), -1 } });		// as far, a higher number
	CHECK(n.seat == 0 && n.refused == 2);
	assign_({ { 1, 0, make_round(1, -1), 30 } });		// an earlier round
	CHECK(n.seat == 0 && n.refused == 3);
	assign_({ { 1, 4, make_round(2, -1), 30 } });		// itself
	CHECK(n.seat == 0 && n.refused == 4);
	assign_({ { 7, 0, make_round(2, -1), 30 } });		// another conversation's
	CHECK(n.seat == 0 && n.refused == 5);
	assign_({ { 1, 7, make_round(2, -1), 0 } });		// farther on
	CHECK(n.seat == 1 && n.refused == 5 && !n.convs.at(1).has_state);
	// as far and a lower number; a later round
	for (const Keep &k : { Keep{ 1, 0, make_round(2, -1), -1 }, Keep{ 1, 7, make_round(3, -1), NO_STATE + 1 } }) {
		FakeIo io2;
		Core m(lay, 4, io2);
		m.start(1 * S, 1, lay.stores[4]);
		m.loaded(1 * S + 1, m.epoch, true);
		Msg r2 = request_msg(q, make_round(2, -1), 8);
		m.message(2 * S, std::move(r2));
		Msg a = assign_msg(1, m.ver, 8, { k });
		m.message(3 * S, std::move(a));
		CHECK(m.seat == 1 && m.refused == 0);
	}
}

// The snapshot layer's second hint: a node that has waited an ask period while a node of its seat is
// farther on asks for that node's state and takes it; its own state stays usable all along.
static void test_takes_farther_state()
{
	Layout lay = layout_of(3, 2, 12, 2, 0);
	FakeIo io;
	Core n(lay, 8, io);	// seat 2 (group 1 of three), with node 2
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_round(1, -1), 12);
	n.message(2 * S, std::move(rq));
	Conv &c = n.convs.at(1);
	CHECK(c.has_state && c.done == -1 && n.usable(c));	// it waits for group 0's hidden state of step 0
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int32_t done) {
		Record r;
		r.seat = 2;
		r.ready = true;
		r.ver = 1u << 20;
		r.counter = ++counter;
		r.convs = { Said{ 1, make_round(1, -1), done, true } };
		Msg m = record_msg(r, 2);
		n.message(t, std::move(m));
	};
	auto asked = [&]() {
		int k = 0;
		for (const auto &[to, m] : io.out)
			k += m.h.type == K_SNAPREQ && to == 2;
		io.out.clear();
		return k;
	};
	n.tick(2 * S + 50 * MS);		// from here it waits
	told(2 * S + 100 * MS, 3);		// node 2 has done step 3, and this node has not waited long
	n.tick(2 * S + 900 * MS);
	CHECK(asked() == 0 && !n.lags(c));
	told(3 * S + 100 * MS, -1);		// it has waited an ask period, and node 2 is only as far
	n.tick(3 * S + 200 * MS);
	CHECK(asked() == 0 && !n.lags(c));
	told(3 * S + 300 * MS, 3);
	n.tick(3 * S + 400 * MS);
	CHECK(asked() == 1 && n.lags(c) && n.usable(c));
	n.message(3 * S + 500 * MS, snapshot_from(2, 2, make_round(1, -1), 3, Save{ 1, 7, 0, {}, {} }));
	CHECK(io.restores == 1 && c.done == 3 && n.usable(c) && io.logged("one less far"));
	CHECK(!io.logged("WRONG"));
}

static void test_sum_kept()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.K = 2;
	lay.set.ahead_kb = 1;
	FakeIo io;
	Core n(lay, 4, io);	// seat 0: group 0, with seat 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;		// a prompt of one token (step 0); the client has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.have = { 70, 71, 72, 73, 74 };
	Msg rq = request_msg(q, make_round(1, -1), 8);
	n.message(2 * S, std::move(rq));
	Conv &c = n.convs.at(1);
	CHECK(c.computing && c.step == 0);
	uint64_t t = 2 * S;
	auto value = [&](Name nm, std::vector<char> d, int32_t top = -1) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.gen = (uint32_t)(top + 1);	// how far the sender knows the last group to be
		m.h.round = make_round(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto ask = [&](std::vector<Name> names) {
		Msg m = make_msg((uint16_t)K_ASK, 1, 0, 0, 0);
		m.h.round = make_round(1, -1);
		m.h.src = 5;
		m.data = pack_names(names);
		io.out.clear();
		n.message(++t, std::move(m));
	};
	auto part = [&](uint8_t sync, int seat, int32_t step = 0) { return Name{ V_PART, sync, seat, step }; };
	auto sum = [&](uint8_t sync, int32_t step = 0) { return Name{ V_SUM, sync, 0, step }; };
	auto hidden = [&](int32_t step) { return Name{ V_HIDDEN, 0, 0, step }; };
	// its own part: kept and given while the other seat's is not in
	n.part_out(++t, n.epoch, 1, c.gen, 0, 0, { 3 });
	CHECK(c.sync == 0 && c.vals.count(part(0, 0)) && io.sums.empty());
	CHECK(n.counts.pushed == 1 && n.counts.pushed_bytes == 1 && n.counts.pushed_extra == 0);	// a multicast: once
	ask({ part(0, 0) });	// M47, R: its multicast is still on its way: not sent again, nor said not to be here
	CHECK(io.out.empty());
	CHECK(n.counts.answered == 0 && n.counts.said_no == 0);
	t += 1000000000ULL;
	ask({ part(0, 0) });
	CHECK(io.out.size() == 1 && io.out[0].first == 5 && value_name(io.out[0].second.h) == part(0, 0));
	CHECK(n.counts.answered == 1 && n.counts.answered_bytes == 1);	// asked late: rule L, but it pushes by its
	CHECK(n.counts.late == 0);					// records anyway: not counted
	ask({ part(0, 0) });	// ... and that answer too
	CHECK(io.out.empty());
	// the other seat's part comes: the sum is made, given to the compute side and kept; the parts go
	value(part(0, 1), { 4 });
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.sync == -1 && c.nsync == 1);
	CHECK(c.vals.count(sum(0)) && !c.vals.count(part(0, 0)) && !c.vals.count(part(0, 1)) && c.vals.size() == 1);
	// asked for both parts: the sum, once
	ask({ part(0, 0), part(0, 1) });
	CHECK(io.out.size() == 1 && value_name(io.out[0].second.h) == sum(0) && io.out[0].second.data[0] == 7);
	CHECK(n.counts.answered == 2 && n.counts.late == 0);
	// a part of a sync that has its sum is not taken again
	value(part(0, 1), { 4 });
	CHECK(c.vals.size() == 1);
	// before their sync: the next sync's part is taken whatever its size, the ones beyond while
	// there is room (1 KB here)
	value(part(1, 1), std::vector<char>(4000, 1));
	CHECK(c.vals.count(part(1, 1)));
	value(part(2, 1), std::vector<char>(2000, 1));
	CHECK(!c.vals.count(part(2, 1)));
	value(part(2, 1), std::vector<char>(500, 1));
	CHECK(c.vals.count(part(2, 1)));
	value(part(3, 1), std::vector<char>(600, 1));
	CHECK(!c.vals.count(part(3, 1)));
	n.part_out(++t, n.epoch, 1, c.gen, 0, 1, { 1 });
	CHECK(io.sums.size() == 2 && io.sums[1][0] == 2 && c.nsync == 2);
	n.part_out(++t, n.epoch, 1, c.gen, 0, 2, { 2 });
	CHECK(io.sums.size() == 3 && io.sums[2][0] == 3 && c.nsync == 3);
	// waiting at a sync, given the sum by a node that has it: the compute side goes on
	n.part_out(++t, n.epoch, 1, c.gen, 0, 3, { 9 });
	CHECK(c.sync == 3 && io.sums.size() == 3);
	value(sum(3), { 42, 0, 0, 0, 0, 0, 0, 0 });
	CHECK(io.sums.size() == 4 && io.sums[3][0] == 42 && c.sync == -1);
	CHECK(c.vals.size() == 4 && c.vals.count(sum(3)) && c.vals.at(sum(3)).mine);
	// the step's end: what the group hands on is kept with the sums
	auto done = [&](int32_t step) {
		Done d;
		d.hidden = { 1, 2, 3 };
		n.done(++t, n.epoch, 1, c.gen, step, std::move(d));
	};
	done(0);
	CHECK(c.done == 0 && c.vals.size() == 5 && c.vals.count(hidden(0)) && c.computing && c.step == 1);
	// What it made stays while a node at the front of a seat can need it: until the last group is K
	// steps beyond it (2 here; the prompt's segment: K_seg, 1). How far the last group is comes with
	// every value. Its own progress drops nothing.
	n.part_out(++t, n.epoch, 1, c.gen, 1, 0, { 1 });
	value(part(0, 1, 1), { 1 });
	done(1);
	done(2);
	done(3);
	CHECK(c.vals.size() == 9 && c.computing && c.step == 4 && n.top(c) == -1);
	value(part(0, 1, 4), { 1 }, 1);		// the last group has done step 1: the segment (step 0) goes
	n.tick(++t);
	CHECK(n.top(c) == 1 && c.vals.size() == 5 && !c.vals.count(hidden(0)) && c.vals.count(sum(0, 1)) && c.vals.count(hidden(1)));
	value(part(1, 1, 4), { 1 }, 3);		// step 3: what was made at step 1 goes
	n.tick(++t);
	CHECK(c.vals.size() == 4 && !c.vals.count(sum(0, 1)) && !c.vals.count(hidden(1)) && c.vals.count(hidden(2)) && c.vals.count(hidden(3)));
	// asked for a part of a step whose values are gone: its record, with the name
	ask({ part(0, 0, 1) });
	CHECK(io.out.size() == 1 && io.out[0].second.h.type == K_RECORD && io.out[0].second.h.flags == REC_NO);
	CHECK(n.counts.said_no == 1 && n.counts.answered == 2);
	// a part of a step done is not taken
	value(part(0, 1, 3), { 1 });
	CHECK(c.vals.size() == 4);
	// Node 0, of the same seat, says it can go on: it pushes, not this node. Asked late for what it
	// made, this node pushes too for two ask periods (rule L): counted apart. (The late ask above
	// made it push too until 2 s after it.)
	t += 3000000000ULL;
	{
		Record r;
		r.seat = 0;
		r.ready = true;
		r.ver = 1u << 20;
		r.counter = 1;
		r.convs = { Said{ 1, make_round(1, -1), 3, true } };
		n.message(++t, record_msg(r, 0));
	}
	const Core::Counts was = n.counts;
	n.part_out(++t, n.epoch, 1, c.gen, 4, 0, { 5 });
	CHECK(n.counts.pushed == was.pushed);
	t += 1000000000ULL;
	ask({ hidden(3) });
	CHECK(io.out.size() == 1 && n.counts.answered == was.answered + 1 && n.counts.late == was.late + 1);
	n.part_out(++t, n.epoch, 1, c.gen, 4, 1, { 6 });
	CHECK(n.counts.pushed == was.pushed + 1 && n.counts.pushed_extra == was.pushed_extra + 1 &&
	      n.counts.pushed_extra_bytes == was.pushed_extra_bytes + 1);
	CHECK(!io.logged("WRONG"));
}

// M50: a value made long ago is asked for as soon as it is waited for; one at the front after the
// wait. Node 8 on seat 2 (group 1 of three, with seat 3); node 0 on seat 0 makes its input, node 3
// on seat 3 the other part of each sync.
static void test_made_asked_at_once()
{
	Layout lay = layout_of(3, 2, 12, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 8, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.epoch, true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int seat, int32_t done) {
		Record r;
		r.seat = seat;
		r.ready = true;
		r.ver = 1u << 20;
		r.counter = ++counter;
		r.convs = { Said{ 1, make_round(1, -1), done, true } };
		Msg m = record_msg(r, x);
		n.message(++t, std::move(m));
	};
	auto value = [&](int from, Name nm, std::vector<char> d, int32_t pos) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.round = make_round(1, -1);
		m.h.src = from;
		m.h.pos = pos;
		m.h.T = 1;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto hidden_in = [&](int32_t step) {	// group 0's output of a step: M, last, the token, the bytes
		Writer w;
		w.put<int32_t>(1);
		w.put<int32_t>(7);
		w.put<int32_t>(5);
		w.put<int32_t>(0);
		value(0, Name{ V_HIDDEN, 0, 0, step }, w.d, step);
	};
	// asked for that name now, and to whom
	auto asked = [&](Name nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<Name> names;
			if (m.h.type == K_ASK && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done = [&](int32_t step) {
		Done d;
		d.hidden = { 1 };
		n.done(++t, n.epoch, 1, n.convs.at(1).gen, step, std::move(d));
	};
	told(0, 0, -1);
	told(3, 3, -1);
	hidden_in(0);
	Conv &c = n.convs.at(1);
	CHECK(c.computing && c.step == 0);
	// at the front: the other seat's part is on its way; not asked for before the wait
	io.out.clear();
	n.part_out(++t, n.epoch, 1, c.gen, 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(asked(Name{ V_PART, 0, 3, 0 }).empty());
	// node 3 says it has done step 2: the part was made; asked for at the next tick, not after the wait
	CHECK(n.counts.asks == 0 && n.counts.asks_at_once == 0);
	told(3, 3, 2);
	n.tick(t += 10 * MS);
	CHECK(asked(Name{ V_PART, 0, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts.asks == 1 && n.counts.asks_at_once == 1 && n.counts.asked_parts == 1 && n.counts.asked_inputs == 0);
	value(3, Name{ V_PART, 0, 3, 0 }, { 4 }, 0);
	CHECK(io.sums.size() == 1 && c.nsync == 1);
	// the next sync: asked for at once, as the part goes out
	io.out.clear();
	n.part_out(++t, n.epoch, 1, c.gen, 0, 1, { 3 });
	CHECK(asked(Name{ V_PART, 1, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts.asks_at_once == 2 && n.counts.asked_parts == 2);
	value(3, Name{ V_PART, 1, 3, 0 }, { 4 }, 0);
	// the step done: the next one's input, made long ago, asked for at once from the node that makes it
	io.out.clear();
	done(0);
	CHECK(!c.computing && asked(Name{ V_HIDDEN, 0, 0, 1 }) == std::set<int>{ 0 });
	CHECK(n.counts.asks_at_once == 3 && n.counts.asked_inputs == 1 && n.counts.asked_parts == 2);
	hidden_in(1);
	done(1);
	hidden_in(2);
	io.out.clear();
	done(2);
	// step 3 is beyond what anyone said: its input is waited for
	CHECK(c.done == 2 && asked(Name{ V_HIDDEN, 0, 0, 3 }).empty());
	n.tick(t += 10 * MS);
	CHECK(asked(Name{ V_HIDDEN, 0, 0, 3 }).empty());
	const Core::Counts was = n.counts;
	n.tick(t += lay.ns(lay.set.wait_in_ms) + 30 * MS);
	CHECK(asked(Name{ V_HIDDEN, 0, 0, 3 }) == std::set<int>{ 0 });
	CHECK(n.counts.asks == was.asks + 1 && n.counts.asked_inputs == was.asked_inputs + 1 &&
	      n.counts.asks_at_once == was.asks_at_once);	// after the wait, not at once
	CHECK(!io.logged("WRONG"));

	// A token too: node 4 on seat 0 (group 0 of two), node 2 on seat 2 makes the tokens.
	Layout lay2 = layout_of(2, 2, 8, 2, 0);
	lay2.set.guard = false;
	FakeIo io2;
	Core n2(lay2, 4, io2);
	n2.start(1 * S, 1, lay2.stores[4]);
	n2.loaded(1 * S + 1, n2.epoch, true);
	t = 2 * S;
	auto told2 = [&](int x, int seat, int32_t done_) {
		Record r;
		r.seat = seat;
		r.ready = true;
		r.ver = 1u << 20;
		r.counter = ++counter;
		r.convs = { Said{ 1, make_round(1, -1), done_, true } };
		Msg m = record_msg(r, x);
		n2.message(++t, std::move(m));
	};
	auto asked2 = [&](Name nm) {
		std::set<int> to;
		for (const auto &[x, m] : io2.out) {
			std::vector<Name> names;
			if (m.h.type == K_ASK && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done2 = [&](int32_t step) {
		Done d;
		d.hidden = { 1 };
		n2.done(++t, n2.epoch, 1, n2.convs.at(1).gen, step, std::move(d));
	};
	told2(2, 2, -1);
	Request q;		// a prompt of one token (step 0), then a token a step
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_round(1, -1), 8);
	n2.message(++t, std::move(rq));
	Conv &c2 = n2.convs.at(1);
	CHECK(c2.computing && c2.step == 0);
	io2.out.clear();
	done2(0);
	n2.tick(t += 10 * MS);
	CHECK(!c2.computing && asked2(Name{ V_TOKEN, 0, 0, 0 }).empty());
	told2(2, 2, 2);		// the last group has done step 2: token 0 was made
	n2.tick(t += 10 * MS);
	CHECK(asked2(Name{ V_TOKEN, 0, 0, 0 }) == (std::set<int>{ 2, 8 }));	// a token's clients have it too
	Msg tk = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(tk.h, Name{ V_TOKEN, 0, 0, 0 });
	tk.h.round = make_round(1, -1);
	tk.h.gen = 1;
	tk.h.src = 2;
	tk.data.resize(4);
	const int32_t tok0 = 9;
	memcpy(tk.data.data(), &tok0, 4);
	n2.message(++t, std::move(tk));
	CHECK(c2.computing && c2.step == 1);
	io2.out.clear();
	done2(1);		// token 1 was made too: asked for at once
	CHECK(asked2(Name{ V_TOKEN, 0, 0, 1 }) == (std::set<int>{ 2, 8 }));
	CHECK(!io2.logged("WRONG"));
}

// M45: the client's common save, told in its poll; a start-over from it, or from the empty state
// when the saves of the common save it told are no longer all heard of
static void test_saves_client()
{
	{
		Scene s;
		s.lay.set.save_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {	// every seat's save at step 0; at step 8 seats 0, 1, 2 only
			who[n].saves = { SaveSaid{ 1, n, 0 } };
			if (n < 3)
				who[n].saves.push_back(SaveSaid{ 1, n, 8 });
		}
		who[5].saves = { SaveSaid{ 2, 3, 8 } };	// another conversation's
		s.period(2 * S, who);
		CHECK(s.c.common == 0);
		s.period(3 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0);
		who[7].saves = { SaveSaid{ 1, 3, 8 } };	// seat 3's on a node off the seat does as well
		s.period(4 * S, who);
		CHECK(s.c.common == 8 && s.c.startovers.empty());
		who[2] = s.rec(2, false);
		who[2].saves = { SaveSaid{ 1, 2, 0 }, SaveSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false);
		s.period(5 * S, who);
		CHECK(s.c.startovers.size() == 1 && s.c.round == make_round(2, 8) && s.net.logged("round 2 from step 8"));
	}
	{
		Scene s;
		s.lay.set.save_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].saves = { SaveSaid{ 1, n, 0 }, SaveSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == 8);
		// seat 3's save at step 8 is no longer heard of; its save at step 0 is, but the nodes that
		// heard of the common save at step 8 may have dropped theirs
		who[3].saves = { SaveSaid{ 1, 3, 0 } };
		who[2] = s.rec(2, false);
		who[2].saves = { SaveSaid{ 1, 2, 0 }, SaveSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false);
		s.period(3 * S, who);
		// M48: the common save belongs to a round: the new one's is its start
		CHECK(s.c.startovers.size() == 1 && s.c.round == make_round(2, -1) && s.c.common == -1);
		s.period(4 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == -1 && p->second.h.round == make_round(2, -1));
	}
	{	// no saves in the settings: none counted
		Scene s;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].saves = { SaveSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == -1);
	}
}

// M45, a node: it keeps the saves of the seats whose shares it stores; tells them in answer to a
// poll; drops those older than the common save it hears; starts a round from its own save; asks for
// one it has not (its record says usable meanwhile); finds a dead end when every node there that
// can hold it says it has not
// M46: a node of group 0 has at most n_pre conversations in their prompt at once; in the order of the
// requests' keys; it gives one back to an earlier one, unless that one is through step 0 somewhere;
// one heard to be through step 0 is taken up again whatever the limit.
static void test_admit()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.n_pre = 1;
	FakeIo io;
	Core n(lay, 4, io);	// home seat 0, group 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	CHECK(n.ready && n.seat == 0 && lay.group(0) == 0 && lay.last_group(2));
	const uint64_t r1 = make_round(1, -1);
	auto request = [&](uint64_t t, uint32_t conv, uint64_t key) {
		Request q;
		q.key = key;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		Msg m = request_msg(q, r1, 8, conv);
		n.message(t, std::move(m));
	};
	std::map<int, uint32_t> counter;
	auto record = [&](uint64_t t, int from, int32_t seat, uint32_t conv, int32_t done) {
		Record r;
		r.seat = seat;
		r.ready = true;
		r.ver = 1u << 20;
		r.counter = ++counter[from];
		r.convs = { Said{ conv, r1, done, true } };
		Msg m = record_msg(r, from);
		n.message(t, std::move(m));
	};
	auto ticks = [&](uint64_t from, uint64_t to) {
		for (uint64_t t = from; t < to; t += n.tick_ns())
			n.tick(t);
	};
	auto started = [&](uint32_t conv) {
		int k = 0;
		for (const auto &[c, i] : io.jobs)
			k += c == conv && i == 0;
		return k;
	};
	request(2 * S, 2, 200);
	CHECK(started(2) == 1 && n.holds(n.convs.at(2)));
	request(2 * S + 1, 3, 300);		// full
	ticks(2 * S + 2, 3 * S);
	CHECK(started(3) == 0 && n.waits(n.convs.at(3)));
	// an earlier one: conversation 2 is given back (its step 0 is not done, and not heard done)
	request(3 * S, 1, 100);
	ticks(3 * S + 1, 4 * S);
	const Conv &c1 = n.convs.at(1), &c2 = n.convs.at(2);
	CHECK(started(1) == 1 && io.logged("gives back conversation 2 for 1"));
	CHECK(!c2.computing && c2.has_state && c2.done == -1 && n.waits(c2) && started(3) == 0);
	// node 5, of seat 1, has done step 0 of conversation 2 with this seat's part: it is taken up again
	record(4 * S, 5, 1, 2, 0);
	ticks(4 * S + 1, 5 * S);
	CHECK(n.passed(c2) && started(2) == 2 && n.holds(c1) && n.holds(c2) && started(3) == 0);
	// an earlier one again: it holds two, so giving one back makes no room; it waits
	request(5 * S, 0, 50);
	ticks(5 * S + 1, 6 * S);
	CHECK(started(0) == 0 && n.holds(c1) && n.holds(c2) && n.waits(n.convs.at(0)));
	// node 6, of the last group, has done the prompt's last step (step 0) of 2: not through its prompt
	// yet, the values of that step are still kept
	record(6 * S - S / 2, 6, 2, 2, 0);
	ticks(6 * S - S / 2 + 1, 6 * S);
	CHECK(!n.finished(c2) && started(0) == 0);
	// it has done step 1: through; now this node holds one, and gives back 1 (not through step 0), not 2
	record(6 * S, 6, 2, 2, 1);
	ticks(6 * S + 1, 7 * S);
	CHECK(n.finished(c2) && io.logged("gives back conversation 1 for 0") && started(0) == 1 && started(3) == 0);
	record(7 * S, 6, 2, 0, 1);	// 0 through its prompt: 1 again, 3 after it
	ticks(7 * S + 1, 8 * S);
	CHECK(started(1) == 2 && started(3) == 0);
	record(8 * S, 6, 2, 1, 1);
	ticks(8 * S + 1, 9 * S);
	CHECK(started(3) == 1);
}

// M48: a node's common save belongs to a round: a new round's is its start; a late poll of an older
// round neither raises it nor drops a save
static void test_common_round()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.save_every = 2;
	FakeIo io;
	Core n(lay, 4, io);	// home seat 0; it stores the shares of seats 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	auto save = [&](uint64_t t, int q, int32_t step, uint64_t round) {
		Save sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_SAVE, 1, 0, 0, 0);
		m.h.round = round;
		m.h.src = 1;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_save(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t round, int32_t common) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.round = round;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_round(1, -1), r2 = make_round(2, -1);
	poll(2 * S, r1, 4);
	CHECK(n.convs.at(1).common == 4 && n.fetch_step(n.convs.at(1)) == 4);
	poll(3 * S, r2, -1);
	const Conv &c = n.convs.at(1);
	CHECK(c.round == r2 && c.common == -1 && n.fetch_step(c) == -1 && c.has_state && c.done == -1);
	save(4 * S, 1, 2, r2);
	CHECK(n.saves.at(1).count({ 1, 2 }));
	poll(5 * S, r1, 4);		// late, of round 1
	CHECK(c.common == -1 && n.saves.at(1).count({ 1, 2 }));
	poll(6 * S, r2, 2);
	CHECK(c.common == 2 && n.saves.at(1).count({ 1, 2 }));
}

// M47: a node asks a node through others when it has not heard from it directly for two ask
// periods; what others passed on from it does not count (it says the other hears them, not that it
// hears this node). One not heard from at all for gone_ms is asked through others every four
// periods only. With relay_direct off: as before (any message heard; every period).
static void test_relay_direct()
{
	for (bool direct : { true, false }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.relay_direct = direct;
		FakeIo io;
		Core n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.epoch, true);
		auto from = [&](uint64_t t, int x, int via) {
			Record r;
			r.seat = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x, 0);
			if (via >= 0) {
				Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
				w.h.src = via;
				w.h.pos = 4;
				w.data = pack_inner(m);
				n.message(t, std::move(w));
			} else
				n.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// asks node 1 at t: sent through others too?
			io.out.clear();
			n.now = t;
			Msg q = make_msg((uint16_t)K_ASK, 1, 0, 0, 0);
			q.data = pack_names({ Name{ V_PART, 0, 1, 3 } });
			n.ask_to(1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == 1 && (to == 2 || to == 3));
				straight = straight || (m.h.type == K_ASK && to == 1);
			}
			CHECK(straight);
			return through;
		};
		// nodes 1, 2, 3 heard directly at 2 s; then 2 and 3 every second, 1 only through 2
		for (int x : { 1, 2, 3 })
			from(2 * S, x, -1);
		for (uint64_t t = 3; t <= 6; t++) {
			from(t * S, 2, -1);
			from(t * S, 3, -1);
			from(t * S + 1, 1, 2);
		}
		CHECK(n.there(1) && n.dir[1].heard == 6 * S + 1);
		CHECK(!relayed(3 * S + 2));			// heard directly a period ago
		CHECK(relayed(6 * S + 2) == direct);		// directly four periods ago, through 2 since
		// nothing at all from node 1 after 6 s
		std::vector<bool> got;
		for (uint64_t t = 7; t <= 16; t++) {
			from(t * S, 2, -1);
			from(t * S, 3, -1);
			got.push_back(relayed(t * S + 2));
		}
		CHECK(!n.there(1));
		// there until 10 s (heard 6 s, gone_ms 4 s): through others at 7, 8, 9; then four periods
		// after the last time, at 13
		if (direct)
			CHECK(got == (std::vector<bool>{ true, true, true, false, false, false, true, false, false, false }));
		else	// heard (through 2) at 6 s: through others from 8 s on, every period
			CHECK(got == (std::vector<bool>{ false, true, true, true, true, true, true, true, true, true }));
	}
}

// The compute side's and the storage's answers (core.h): a sum that cannot be made, a state the
// compute side lost, late answers, a save not kept; the whole state given to a node of the seat; a
// conversation too long for the nodes' memory.
static void test_contract()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.ctx = 40;
	FakeIo io;
	Core n(lay, 4, io);	// seat 0: group 0, with seat 1; node 0 is on seat 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	uint64_t t = 2 * S;
	auto request = [&](int m, int n_gen) {
		Request q;
		q.n_gen = n_gen;
		q.prompt.assign(m, 5);
		Msg rq = request_msg(q, make_round(1, -1), 8);
		n.message(++t, std::move(rq));
	};
	// 36 prompt tokens and 6 to generate need 41 positions: not taken, said once
	request(36, 6);
	request(36, 6);
	CHECK(n.convs.count(1) && !n.convs.at(1).has_req && n.convs.at(1).too_long && io.jobs.empty());
	int said = 0;
	for (const std::string &l : io.lines)
		said += l.find("do not fit") != std::string::npos;
	CHECK(said == 1);
	n.convs.erase(1);
	request(36, 5);		// 40: taken
	Conv &c = n.convs.at(1);
	CHECK(c.has_req && c.computing && c.step == 0);
	auto value = [&](Name nm, std::vector<char> d) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.round = make_round(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	const Name mine{ V_PART, 0, 0, 0 }, other{ V_PART, 0, 1, 0 };
	// parts that do not add up: said, the other seat's goes and is waited for again, its own stays
	io.bad_sum = true;
	n.part_out(++t, n.epoch, 1, c.gen, 0, 0, { 3 });
	value(other, { 4 });
	CHECK(io.logged("do not add up") && io.sums.empty() && c.sync == 0 && c.vals.count(mine) && !c.vals.count(other));
	CHECK(c.vals.at(mine).data == std::vector<char>{ 3 });
	CHECK(c.block == std::vector<Name>{ other });
	io.bad_sum = false;
	value(other, { 4 });
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.sync == -1);
	// late answers: of the state before (gen), of the share before (epoch)
	n.part_out(++t, n.epoch, 1, c.gen - 1, 0, 1, { 1 });
	n.part_out(++t, n.epoch - 1, 1, c.gen, 0, 1, { 1 });
	CHECK(c.sync == -1 && c.vals.size() == 1);
	Done d;
	d.hidden = { 1 };
	n.done(++t, n.epoch, 1, c.gen - 1, 0, Done(d));
	n.done(++t, n.epoch - 1, 1, c.gen, 0, Done(d));
	CHECK(c.computing && c.done == -1);
	n.done(++t, n.epoch, 1, c.gen, 0, Done(d));
	CHECK(c.done == 0 && !c.computing);	// step 1's input is step 0's token, from the last group
	n.loaded(++t, n.epoch - 1, false);	// a share read long replaced: nothing
	CHECK(n.ready && n.seat == 0);
	// the whole state asked for by node 0 of its seat: taken between steps, given as a save is
	Msg rq = make_msg((uint16_t)K_SNAPREQ, 1, (uint32_t)NO_STATE, 0, 0);
	rq.h.round = make_round(1, -1);
	rq.h.src = 0;
	rq.h.from = 0;
	n.message(++t, std::move(rq));
	CHECK(c.snap_for.count(0) && io.snapshots == 1 && c.snapping);
	io.out.clear();
	n.snapshot_ready(++t, n.epoch, 1, c.gen - 1, c.n_past, { 9 });	// late: nothing
	CHECK(io.out.empty() && c.snapping);
	n.snapshot_ready(++t, n.epoch, 1, c.gen, c.n_past, { 9, 8 });
	CHECK(!c.snapping && c.snap_for.empty() && io.out.size() == 1 && io.out[0].first == 0);
	const Msg &sn = io.out[0].second;
	Save got;
	CHECK(sn.h.type == K_SNAPSHOT && sn.h.to == 0 && (int32_t)sn.h.step == 0 && unpack_save(sn.data, got));
	CHECK(got.M == c.M && got.last == c.last && got.n_past == c.n_past && got.blob == (std::vector<char>{ 9, 8 }));
	// the compute side lost the state: as if it had none (a late word of it, nothing)
	n.lost(++t, n.epoch, 1, c.gen - 1);
	CHECK(c.has_state);
	const uint32_t g = c.gen;
	n.lost(++t, n.epoch, 1, g);
	CHECK(!c.has_state && !c.computing && c.gen == g + 1 && io.logged("lost its state"));
	Record r0;		// node 0 is ready on seat 0
	r0.seat = 0;
	r0.ready = true;
	r0.ver = r0.counter = 1;
	Msg rm = record_msg(r0, 0, 0);
	n.message(++t, std::move(rm));
	io.out.clear();
	n.tick(t + 600 * MS);	// it asks its seat for the whole state
	bool asked = false;
	for (const auto &[x, m] : io.out)
		asked = asked || (m.h.type == K_SNAPREQ && x == 0);
	CHECK(asked);
	// a save the storage could not keep is not said to be held
	io.flash_full = true;
	n.keep_save(1, 0, 3, { 1, 2 });
	CHECK(!n.saves.count(1) && io.logged("could not be kept"));
	io.flash_full = false;
	n.keep_save(1, 0, 3, { 1, 2 });
	CHECK(n.saves.count(1) && n.saves.at(1).count({ 0, 3 }));
	// the client does not start a conversation that does not fit
	FakeIo cio;
	Client big(lay, cio, 8, 2, std::vector<int32_t>(40, 5), 2);
	big.start(1 * S);
	CHECK(!big.on && cio.logged("does not fit"));
	Client fits(lay, cio, 8, 3, std::vector<int32_t>(39, 5), 2);
	fits.start(1 * S);
	CHECK(fits.on);
}

// M47, the client's side: it asks a node through others when it has not heard from it directly for
// two periods, and a node that is gone only every four periods.
static void test_client_relay()
{
	for (bool direct : { true, false }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.relay_direct = direct;
		FakeIo io;
		Client c(lay, io, 8, 1, { 5, 5 }, 4);
		c.start(1 * S);
		auto from = [&](uint64_t t, int x, int via) {	// a record of node x, through via (-1: directly)
			Record r;
			r.seat = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x);
			if (via >= 0) {
				Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
				w.h.src = via;
				w.h.pos = 8;
				w.data = pack_inner(m);
				c.message(t, std::move(w));
			} else
				c.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// asks node 1 at t: through others too?
			io.out.clear();
			c.now = t;
			Msg q = c.msg(K_ASK);
			q.data = pack_names({ Name{ V_TOKEN, 0, 0, 1 } });
			c.ask_to(1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == 1);
				straight = straight || (m.h.type == K_ASK && to == 1);
			}
			CHECK(straight);
			return through;
		};
		for (int x = 0; x < lay.N; x++)
			from(1 * S + 1, x, -1);
		for (uint64_t t = 2; t <= 5; t++) {
			for (int x = 0; x < lay.N; x++)
				if (x != 1)
					from(t * S, x, -1);
			from(t * S + 1, 1, 2);
		}
		CHECK(!relayed(2 * S + 2));			// heard directly a period ago
		CHECK(relayed(5 * S + 2) == direct);		// directly four periods ago, through 2 since
		std::vector<bool> got;
		for (uint64_t t = 6; t <= 15; t++) {
			for (int x = 0; x < lay.N; x++)
				if (x != 1)
					from(t * S, x, -1);
			got.push_back(relayed(t * S + 2));
		}
		CHECK(c.gone(1));
		// heard (through 2) at 5 s + 1 ns, gone_ms 4 s: gone from 9 s. Through others at 6, 7, 8;
		// gone, four periods after the last time: 12
		if (direct)
			CHECK(got == (std::vector<bool>{ true, true, true, false, false, false, true, false, false, false }));
		else	// heard (through 2) at 5 s: through others from 7 s on, every period
			CHECK(got == (std::vector<bool>{ false, true, true, true, true, true, true, true, true, true }));
	}
}

static void test_saves_node()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.save_every = 2;
	FakeIo io;
	Core n(lay, 4, io);	// home seat 0; it stores the shares of seats 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	auto save = [&](uint64_t t, int from, int q, int32_t step, uint64_t round) {
		Save sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_SAVE, 1, 0, 0, 0);
		m.h.round = round;
		m.h.src = from;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_save(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t round, int32_t common) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.round = round;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		io.out.clear();
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_round(1, -1);
	save(2 * S, 1, 1, 2, r1);	// it stores seat 1's share
	save(2 * S, 2, 2, 2, r1);	// not seat 2's
	save(2 * S, 0, 0, 4, r1);
	CHECK(n.saves.at(1).count({ 1, 2 }) && n.saves.at(1).count({ 0, 4 }) && !n.saves.at(1).count({ 2, 2 }) && io.flash.size() == 2);
	poll(3 * S, r1, -1);
	Record rec;
	std::vector<Name> names;
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.saves == (std::vector<SaveSaid>{ { 1, 0, 4 }, { 1, 1, 2 } }));
	poll(4 * S, r1, 4);		// the common save: step 4
	CHECK(n.saves.at(1).size() == 1 && io.drops == 1 && n.convs.at(1).common == 4);
	save(4 * S, 1, 1, 2, r1);	// older than the common save: not kept
	CHECK(n.saves.at(1).size() == 1);
	// a round from step 4: its own save
	poll(5 * S, make_round(2, 4), 4);
	const Conv &c = n.convs.at(1);
	CHECK(c.has_state && c.done == 4 && c.n_past == 24 && io.restores == 1 && c.ys.size() == 5 && c.ys.at(4).token == 104);
	CHECK(c.top == 4 && io.logged("starts from its own save at step 4"));
	// a round from step 6, which it has not: it asks for it, and its record says usable meanwhile
	poll(6 * S, make_round(3, 6), 4);
	CHECK(!c.has_state && n.fetching(c) && n.said_usable(c));
	std::set<int> asked;
	for (uint64_t t = 6 * S; t < 7 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_ASK && unpack_names(m.data, names) && names == std::vector<Name>{ Name{ V_SAVE, 0, 0, 6 } })
				asked.insert(to);
	}
	CHECK(asked == (std::set<int>{ 0, 3, 7 }));	// the nodes that store seat 0's share
	save(7 * S, 0, 0, 6, make_round(3, 6));
	CHECK(c.has_state && c.done == 6 && io.restores == 2 && n.saves.at(1).count({ 0, 6 }) && io.logged("starts from node 0's save at step 6"));
	// a round from step 8: node 0, the only one heard from, has not got it: a dead end
	poll(8 * S, make_round(4, 8), 4);
	CHECK(n.said_usable(c) && !c.has_state);
	Msg no = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
	no.h.flags = REC_NO;
	no.h.src = 0;
	Record r0;
	r0.seat = 0;
	r0.ready = true;
	r0.ver = 1u << 20;
	r0.counter = 1;
	r0.convs = { Said{ 1, make_round(4, 8), NO_STATE, false } };
	bool stuck = false;
	for (uint64_t t = 8 * S; t < 12 * S && !stuck; t += n.tick_ns()) {
		n.tick(t);
		if (!n.convs.at(1).no.empty() || t > 9 * S) {
			r0.counter++;
			no.data = pack_record(r0, { Name{ V_SAVE, 0, 0, 8 } });
			n.message(t, Msg(no));
		}
		stuck = c.stuck;
	}
	CHECK(stuck && !n.said_usable(c) && io.logged("a dead end"));
}

// M51: a node that comes to a step that stopped half done (its seat was empty) waits once, at the
// first sync; what it is given then says how far the group is in the step, and the syncs before
// that are asked for at once. Node 8 on seat 2 (group 1 of three, with seat 3); node 3 on seat 3.
static void test_mid_step_asked_at_once()
{
	Layout lay = layout_of(3, 2, 12, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 8, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.epoch, true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int seat, int32_t done) {
		Record r;
		r.seat = seat;
		r.ready = true;
		r.ver = 1u << 20;
		r.counter = ++counter;
		r.convs = { Said{ 1, make_round(1, -1), done, true } };
		n.message(++t, record_msg(r, x));
	};
	auto value = [&](Name nm, std::vector<char> d, int32_t syncs = 0, int from = 3) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.round = make_round(1, -1);
		m.h.src = from;
		m.h.pos = nm.step;
		m.h.T = 1;
		m.h.aux = syncs;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto asked = [&](Name nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<Name> names;
			if (m.h.type == K_ASK && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto part = [](uint8_t sync) { return Name{ V_PART, sync, 3, 0 }; };
	auto sum = [](uint8_t sync) { return Name{ V_SUM, sync, 1, 0 }; };
	told(0, 0, -1);
	told(3, 3, -1);
	Writer w;	// group 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	value(Name{ V_HIDDEN, 0, 0, 0 }, w.d, -1, 0);
	Conv &c = n.convs.at(1);
	CHECK(c.computing && c.step == 0);
	// sync 0: nothing says the part was made; asked for after the wait. Node 3 has the sum of the
	// first three syncs: it gives sync 0's, and says so
	io.out.clear();
	n.part_out(++t, n.epoch, 1, c.gen, 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(asked(part(0)).empty());
	n.tick(t += lay.ns(lay.set.wait_part_ms) + 30 * MS);
	CHECK(asked(part(0)) == std::set<int>{ 3 });
	value(sum(0), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
	CHECK(io.sums.size() == 1 && c.nsync == 1 && c.told_step == 0 && c.told_syncs == 3);
	// syncs 1 and 2: asked for at once, as its part goes out
	for (uint8_t s = 1; s <= 2; s++) {
		io.out.clear();
		n.part_out(++t, n.epoch, 1, c.gen, 0, s, { 3 });
		CHECK(asked(part(s)) == std::set<int>{ 3 });
		value(sum(s), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
		CHECK(c.nsync == s + 1);
	}
	// sync 3: the group's front; waited for
	io.out.clear();
	n.part_out(++t, n.epoch, 1, c.gen, 0, 3, { 3 });
	n.tick(t += 10 * MS);
	CHECK(asked(part(3)).empty());
	// what it sends says how far it is: a part of the step it computes, its syncs with their sum
	bool says = false;
	n.tick(t += lay.ns(lay.set.wait_part_ms) + 30 * MS);
	Msg q = make_msg((uint16_t)K_ASK, 1, 0, 0, 0);
	q.h.round = make_round(1, -1);
	q.h.src = 3;
	q.data = pack_names({ Name{ V_PART, 3, 2, 0 }, Name{ V_PART, 1, 2, 0 } });
	io.out.clear();
	n.message(++t, std::move(q));
	for (const auto &[x, m] : io.out)
		says = says || (x == 3 && m.h.type == K_VALUE && value_name(m.h) == Name{ V_PART, 3, 2, 0 } && m.h.aux == 3);
	CHECK(says);
	CHECK(!io.logged("WRONG"));
}

// ---- D18: what no test held yet

// The settings by name: a number for a number, a whole one for a count, a switch's words; nothing
// else is taken (a value that is not one was 0 before)
static void test_settings()
{
	Settings s;
	CHECK(s.save_every > 0 && s.save_every <= s.K);	// M53: a seat that loses all its nodes goes on from a save
	CHECK(set_setting(s, "wait_part_ms", "70") && s.wait_part_ms == 70);
	CHECK(set_setting(s, "wait_part_ms", "1e9") && s.wait_part_ms == 1e9);
	CHECK(set_setting(s, "K", "8") && s.K == 8);
	CHECK(!set_setting(s, "K", "8.5") && !set_setting(s, "K", "1e12") && s.K == 8);
	CHECK(!set_setting(s, "ask_ms", "") && !set_setting(s, "ask_ms", "abc") && !set_setting(s, "ask_ms", "5x") && s.ask_ms == 1000);
	CHECK(set_setting(s, "relay", "off") && !s.relay && set_setting(s, "relay", "1") && s.relay);
	CHECK(!set_setting(s, "relay", "maybe") && s.relay);
	CHECK(!set_setting(s, "no_such", "1"));
}

// R4: a node asked for a value it did not give answers with its record and what its "no" means.
// The value is at a dead end when every node there that can have it has answered, each that makes
// such values has no usable state or is beyond it, and one is beyond it; with none beyond, it is
// not (a seat without a usable state: the client's to start over). Node 4 on seat 0 waits at sync 0
// of step 0 for seat 1's part; node 0 is on seat 0 too, nodes 1 and 5 on seat 1.
static void test_dead_end()
{
	for (int beyond = 0; beyond < 2; beyond++) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.guard = false;
		FakeIo io;
		Core n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.epoch, true);
		uint64_t t = 2 * S;
		const Name want{ V_PART, 0, 1, 0 };
		std::map<int, uint32_t> counter;
		// how each node answers: 0 not yet, 1 no usable state, 2 beyond it
		std::map<int, int> says{ { 0, 0 }, { 1, 1 }, { 5, 0 } };
		auto told = [&](int x, bool no) {
			Record r;
			r.seat = lay.home(x);
			r.ready = true;
			r.ver = 1u << 20;
			r.counter = ++counter[x];
			r.convs = { Said{ 1, make_round(1, -1), says[x] == 1 ? NO_STATE : says[x] == 2 ? 2 : -1, says[x] != 1 } };
			std::vector<Name> names;
			if (no) {
				names.push_back(want);
				if (says[x] == 2)
					names.back().kind |= NAME_BEYOND;
			}
			Msg m = record_msg(r, x, no ? REC_NO : REC_PERIODIC);
			m.h.seq = 1;
			m.data = pack_record(r, names);
			n.message(t, std::move(m));
		};
		for (int x : { 0, 1, 5 })
			told(x, false);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		n.message(++t, request_msg(q, make_round(1, -1), 8));
		Conv &c = n.convs.at(1);
		CHECK(c.computing && c.step == 0);
		n.part_out(++t, n.epoch, 1, c.gen, 0, 0, { 3 });
		CHECK(c.sync == 0);
		// every node asked for the part says no at once; every node tells its record every second
		auto run = [&](uint64_t until) {
			for (; t < until; t += n.tick_ns()) {
				io.out.clear();
				n.tick(t);
				for (const auto &[x, m] : io.out) {
					std::vector<Name> names;
					if (m.h.type == K_ASK && says.count(x) && unpack_names(m.data, names) && std::count(names.begin(), names.end(), want))
						told(x, true);
				}
				if (t % S < n.tick_ns())
					for (int x : { 0, 1, 5 })
						told(x, false);
			}
		};
		run(6 * S);
		CHECK(c.no.count(want) && c.no.at(want).at(1) == NO_HOPE && c.no.at(want).at(5) == NOT_YET && c.no.at(want).at(0) == NOT_YET);
		CHECK(!c.wide && !c.stuck && n.usable(c));	// node 5 can still make it
		says[5] = beyond ? 2 : 1;
		run(12 * S);
		CHECK(c.no.at(want).at(5) == (beyond ? PASSED : NO_HOPE) && c.wide);	// no hope near by: everyone is asked
		if (beyond)
			CHECK(c.stuck && !n.usable(c) && io.logged("a dead end at step 0"));
		else
			CHECK(!c.stuck && n.usable(c) && !io.logged("a dead end"));
		CHECK(!io.logged("WRONG"));
	}
}

// R6: a value of an earlier round is not taken (the node that sent it drops its state when it hears
// of this round); one of this round is, and a greater round is taken
static void test_old_round_values()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 4, io);	// seat 0: group 0, with seat 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(++t, request_msg(q, make_round(2, -1), 8));
	Conv &c = n.convs.at(1);
	n.part_out(++t, n.epoch, 1, c.gen, 0, 0, { 3 });
	CHECK(c.computing && c.step == 0 && c.sync == 0);
	auto part = [&](uint64_t round) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
		set_name(m.h, Name{ V_PART, 0, 1, 0 });
		m.h.round = round;
		m.h.gen = 6;	// the last group has done step 5, says the sender
		m.h.src = 5;
		m.data = { 4 };
		n.message(++t, std::move(m));
	};
	part(make_round(1, -1));
	CHECK(io.sums.empty() && c.sync == 0 && c.top == -1 && c.round == make_round(2, -1));
	part(make_round(2, -1));
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.sync == -1 && c.top == 5);
	part(make_round(3, -1));		// a greater round: taken, step 0 computed again from the empty state
	CHECK(c.round == make_round(3, -1) && c.has_state && c.done == -1 && c.computing && c.step == 0 && c.top == 5);
	CHECK(!io.logged("WRONG"));
}

// A conversation lives on a node while a client's message reached it, itself or through other nodes
// (whose messages say how long ago that was: they cannot make it newer), within expire_s
static void test_expiry()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 4, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_round(1, -1), 8));
	n.tick(12 * S);
	CHECK(n.convs.count(1) && n.msg(K_ASK, 1, make_round(1, -1)).h.age == 10);
	// a node heard from the client 100 s before its message: the conversation lives until 802 s
	auto from_node = [&](uint64_t t, uint32_t conv, uint16_t age) {
		Msg m = make_msg((uint16_t)K_ASK, conv, 0, 0, 0);
		m.h.round = make_round(1, -1);
		m.h.src = 5;
		m.h.age = age;
		m.data = pack_names({ Name{ V_REQ, 0, 0, 0 } });
		n.message(t, std::move(m));
	};
	from_node(302 * S, 1, 100);
	from_node(400 * S, 1, 390);	// older than what the node has: nothing changes
	n.tick(700 * S);
	CHECK(n.convs.count(1) && n.msg(K_ASK, 1, 0).h.age == 498);
	n.tick(801 * S);
	CHECK(n.convs.count(1));
	n.tick(803 * S);
	CHECK(!n.convs.count(1));
	// what a node heard of a client 600 s ago or more does not start a conversation here
	from_node(804 * S, 2, 600);
	CHECK(!n.convs.count(2));
	from_node(805 * S, 2, 599);
	CHECK(n.convs.count(2));
}

// The nodes of a seat that push what they compute: the `pushers` lowest numbered of those there
// whose records say a usable state in this round; any node while its pushes are not arriving
static void test_pusher()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 4, io);	// seat 0; node 0 is on seat 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_round(2, -1), 8));
	const Conv &c = n.convs.at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, uint64_t round, bool usable) {
		Record r;
		r.seat = 0;
		r.ready = true;
		r.ver = 1u << 20;
		r.counter = ++counter;
		r.convs = { Said{ 1, round, usable ? -1 : NO_STATE, usable } };
		n.message(t, record_msg(r, 0));
	};
	CHECK(n.pusher(c));		// nobody before it
	told(3 * S, make_round(2, -1), true);
	CHECK(!n.pusher(c));
	told(4 * S, make_round(2, -1), false);
	CHECK(n.pusher(c));		// node 0 cannot go on
	told(5 * S, make_round(1, -1), true);
	CHECK(n.pusher(c));		// ... in this round
	told(6 * S, make_round(2, -1), true);
	n.tick(6 * S + 1);
	CHECK(!n.pusher(c));
	n.tick(11 * S);
	CHECK(n.pusher(c));		// silent for gone_ms: not there
	told(12 * S, make_round(2, -1), true);
	CHECK(!n.pusher(c));
	n.convs.at(1).push_until = 13 * S;
	CHECK(n.pusher(c));
	lay.set.pushers = 2;
	n.convs.at(1).push_until = 0;
	CHECK(n.pusher(c));
	lay.set.pushers = 0;
	CHECK(!n.pusher(c));
}

// The relay layer in the middle: a message for another node is passed on as this node's (its
// receiver answers through this node; a runtime would otherwise take this node's address for the
// asker's); one for this node is handled as if it came from the node inside, and the answer goes
// back the way it came; a relay inside a relay is not
static void test_relay_middle()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 4, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_round(1, -1), 8));
	Msg ask = make_msg((uint16_t)K_ASK, 1, 0, 0, 0);
	ask.h.round = make_round(1, -1);
	ask.h.src = 0;
	ask.data = pack_names({ Name{ V_REQ, 0, 0, 0 } });
	auto relay = [&](int pos, const Msg &inner) {
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = pos;
		w.data = pack_inner(inner);
		io.out.clear();
		n.message(3 * S, std::move(w));
	};
	relay(6, ask);			// for node 6: passed on to it
	CHECK(io.out.size() == 1 && io.out[0].first == 6 && io.out[0].second.h.type == K_RELAY && io.out[0].second.h.pos == 6 &&
	      io.out[0].second.h.src == 4 && io.out[0].second.data == pack_inner(ask));
	relay(4, ask);			// for this node: node 0 asks for the request, through node 1
	Msg inner;
	CHECK(io.out.size() == 1 && io.out[0].first == 1 && io.out[0].second.h.type == K_RELAY && io.out[0].second.h.pos == 0);
	CHECK(unpack_inner(io.out[0].second.data, inner) && inner.h.type == K_REQUEST && inner.h.src == 4 &&
	      inner.h.bytes == inner.data.size());
	CHECK(n.via == -1 && n.dir[0].heard == 3 * S && n.dir[0].direct == 0 && n.dir[1].direct == 3 * S);
	Msg twice = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
	twice.h.src = 0;
	twice.h.pos = 4;
	twice.data = pack_inner(ask);
	relay(4, twice);
	CHECK(io.out.empty());
	lay.set.relay = false;		// the layer off
	relay(6, ask);
	CHECK(io.out.empty());
}

// M45: a node starts with the saves its storage holds; a round from a save's step starts from it,
// and the node tells its clients it has it
static void test_start_with_saves()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Save sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	for (int32_t i = 0; i <= 6; i++)
		sv.tokens.push_back({ i, 100 + i });
	sv.blob = std::vector<char>(8, 6);
	io.flash[{ 1, 0, 6 }] = pack_save(sv);
	Core n(lay, 4, io);
	n.start(1 * S, 2, lay.stores[4], { SaveHeld{ 1, 0, 6, 1 * S } });
	CHECK(n.saves.count(1) && n.saves.at(1).count({ 0, 6 }) && n.inc == 2 && n.ver == 2u << 20);
	n.loaded(1 * S + 1, n.epoch, true);
	Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	m.h.round = make_round(3, 6);
	m.h.src = 8;
	m.h.step = 1;
	m.h.pos = 6;
	n.message(2 * S, std::move(m));
	const Conv &c = n.convs.at(1);
	CHECK(c.has_state && c.done == 6 && c.n_past == 26 && io.restores == 1 && c.ys.size() == 7 && c.ys.at(6).token == 106);
	CHECK(io.logged("conversation 1: starts from its own save at step 6"));
	Record rec;
	std::vector<Name> names;
	bool said = false;
	for (const auto &[x, o] : io.out)
		if (x == 8 && o.h.type == K_RECORD && o.h.flags == REC_POLL && unpack_record(o.data, rec, names))
			said = rec.saves == (std::vector<SaveSaid>{ { 1, 0, 6 } });
	CHECK(said);
}

// R1: a share that could not be read sends the node back to its home seat, to read its own; an
// answer of a read since replaced does nothing
static void test_load_failed()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Core n(lay, 4, io);	// home seat 0; it stores the shares of seats 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	Msg a = assign_msg(2, n.ver, 8, {});
	a.h.pos = 2;			// copied from node 2
	n.message(2 * S, std::move(a));
	CHECK(n.seat == 2 && !n.ready && io.loads == 2);
	const uint32_t ep = n.epoch;
	n.loaded(3 * S, ep, false);
	CHECK(n.seat == 0 && !n.ready && io.loads == 3 && n.epoch != ep && io.logged("could not read seat 2's share"));
	n.loaded(4 * S, ep, true);	// the read replaced
	CHECK(!n.ready);
	n.loaded(5 * S, n.epoch, true);
	CHECK(n.ready && n.seat == 0);
	n.loaded(6 * S, n.epoch, false);	// on its home seat: it stays
	CHECK(n.seat == 0 && io.loads == 3);
}

int main()
{
	test_layout();
	test_division();
	test_packing();
	test_client_asks();
	test_start_over();
	test_fill();
	test_ready_while_there();
	test_shape_learned_once();
	test_leaves_for_farther();
	test_takes_farther_state();
	test_sum_kept();
	test_made_asked_at_once();
	test_mid_step_asked_at_once();
	test_saves_client();
	test_saves_node();
	test_common_round();
	test_relay_direct();
	test_client_relay();
	test_contract();
	test_admit();
	test_settings();
	test_dead_end();
	test_old_round_values();
	test_expiry();
	test_pusher();
	test_relay_middle();
	test_start_with_saves();
	test_load_failed();
	printf("core-tests: %d checks passed\n", checks);
	return 0;
}
