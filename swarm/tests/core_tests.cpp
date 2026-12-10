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

static void test_layout()
{
	const Layout lay = ring_layout(3, 4, 29, 2, 8);	// 12 seats, 29 nodes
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
	// repeats it (the model's L2)
	CHECK(Division(700, 64).start == Division(700, 64).start);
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
	m.h.bytes = (uint32_t)m.data.size();
	Msg in;
	CHECK(unpack_inner(pack_inner(m), in) && in.h.type == K_ASK && in.h.seq == 3 && in.h.round == 9 && in.h.src == 41 &&
	      in.data == m.data);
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
struct Scene {
	Layout lay = ring_layout(2, 2, 8, 2, 0);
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
	std::vector<char> sum(uint32_t, int32_t, uint32_t, std::vector<std::vector<char>> &&parts) override
	{
		std::vector<char> s(8, 0);	// the parts' first bytes added
		for (const auto &p : parts)
			if (!p.empty())
				s[0] = (char)(s[0] + p[0]);
		return s;
	}
	std::vector<std::vector<char>> sums;	// what the compute side was given to go on
	void sum_in(uint32_t, uint32_t, int32_t, uint32_t, std::vector<char> &&s) override { sums.push_back(std::move(s)); }
	void forget(uint32_t) override {}
	void snapshot(uint32_t, uint32_t) override {}
	void restore(uint32_t, uint32_t, int32_t, std::vector<char> &&) override { restores++; }
	void load(int, int, uint32_t) override { loads++; }
	void unstore(int) override {}
	std::map<std::tuple<uint32_t, int, int32_t>, std::vector<char>> flash;	// the saves (M45)
	int drops = 0;
	void save_put(uint32_t c, int q, int32_t i, const std::vector<char> &d) override { flash[{ c, q, i }] = d; }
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

// The prompt's steps and the last step are part of the request: a node learns them once, and a
// snapshot from a node that does not know them (one that has just restarted and has not the request
// yet) does not take them away. Found by a random run (seed 403303): the node then numbered the
// tokens a client handed in from the wrong step.
static void test_shape_learned_once()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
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
		Msg m = make_msg((uint16_t)K_REQUEST, 1, 0, 0, 0);
		m.h.round = round;
		m.h.src = 8;
		m.data = pack_request(q);
		m.h.bytes = (uint32_t)m.data.size();
		n.message(t, std::move(m));
	};
	request(2 * S, make_round(1, -1), {});
	CHECK(n.convs.count(1) && n.convs.at(1).has_req && n.convs.at(1).M == 1 && n.convs.at(1).last == 7);
	// assigned to seat 1: every state goes, the conversation is still known
	Msg a = make_msg((uint16_t)K_ASSIGN, 0, 0, -1, 0);
	a.h.to = 1;
	a.h.gen = n.ver;
	a.h.src = 8;
	a.data = pack_keep({});
	a.h.bytes = (uint32_t)a.data.size();
	n.message(3 * S, std::move(a));
	n.loaded(3 * S + 1, n.epoch, true);
	CHECK(n.ready && n.seat == 1 && io.loads == 2 && !n.convs.at(1).has_state && n.convs.at(1).M == 1);
	// the empty state from a node of seat 1 that knows neither number
	Msg sn = make_msg((uint16_t)K_SNAPSHOT, 1, (uint32_t)-1, 0, 0);
	sn.h.to = 1;
	sn.h.round = make_round(1, -1);
	sn.h.src = 1;
	Writer w;
	w.put<int32_t>(-1);
	w.put<int32_t>(-1);
	w.put<int32_t>(0);
	sn.data = w.d;
	sn.h.bytes = (uint32_t)sn.data.size();
	n.message(4 * S, std::move(sn));
	CHECK(io.restores == 1 && n.convs.at(1).has_state && n.convs.at(1).done == -1);
	CHECK(n.convs.at(1).M == 1 && n.convs.at(1).last == 7);
	// the client starts over with three tokens: they are the tokens of steps 0, 1, 2
	request(5 * S, make_round(2, -1), { 70, 71, 72 });
	const auto &ys = n.convs.at(1).ys;
	CHECK(ys.size() == 3 && ys.count(0) && ys.at(0).token == 70 && ys.at(1).token == 71 && ys.at(2).token == 72);
	CHECK(!io.logged("WRONG"));
	// two who know and do not agree: said aloud, and the node keeps what it had
	Msg s2 = make_msg((uint16_t)K_SNAPSHOT, 1, 5, 0, 0);
	s2.h.to = 1;
	s2.h.round = make_round(2, -1);
	s2.h.src = 1;
	Writer w2;
	w2.put<int32_t>(3);
	w2.put<int32_t>(9);
	w2.put<int32_t>(0);
	s2.data = w2.d;
	s2.h.bytes = (uint32_t)s2.data.size();
	n.convs.at(1).stuck = true;	// it would take a state now
	n.message(6 * S, std::move(s2));
	CHECK(io.logged("WRONG") && n.convs.at(1).M == 1 && n.convs.at(1).last == 7);
}

// A sync's parts are kept only until they are all in: then their sum is, and the sum is given to a
// node that asks for one of them. What a node made stays for the last K steps, what it took goes
// when it is used. Parts that come before their sync are kept only while there is room.
// R9, the node's side: a node with a usable state leaves its seat only for a node that is farther on
// than it is now: a later round; in the same round more steps done; as many and a lower number.
static void test_leaves_for_farther()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	FakeIo io;
	Core n(lay, 4, io);	// home seat 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	Msg r = make_msg((uint16_t)K_REQUEST, 1, 0, 0, 0);
	r.h.round = make_round(2, -1);
	r.h.src = 8;
	r.data = pack_request(q);
	r.h.bytes = (uint32_t)r.data.size();
	n.message(2 * S, std::move(r));
	CHECK(n.ready && n.seat == 0 && n.convs.at(1).has_state && n.convs.at(1).done == -1 && n.convs.at(1).round == make_round(2, -1));
	uint64_t t = 3 * S;
	auto assign_ = [&](std::vector<Keep> keep) {
		Msg a = make_msg((uint16_t)K_ASSIGN, 0, 0, -1, 0);
		a.h.to = 1;
		a.h.gen = n.ver;
		a.h.src = 8;
		a.data = pack_keep(keep);
		a.h.bytes = (uint32_t)a.data.size();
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
		Msg r2 = make_msg((uint16_t)K_REQUEST, 1, 0, 0, 0);
		r2.h.round = make_round(2, -1);
		r2.h.src = 8;
		r2.data = pack_request(q);
		r2.h.bytes = (uint32_t)r2.data.size();
		m.message(2 * S, std::move(r2));
		Msg a = make_msg((uint16_t)K_ASSIGN, 0, 0, -1, 0);
		a.h.to = 1;
		a.h.gen = m.ver;
		a.h.src = 8;
		a.data = pack_keep({ k });
		a.h.bytes = (uint32_t)a.data.size();
		m.message(3 * S, std::move(a));
		CHECK(m.seat == 1 && m.refused == 0);
	}
}

// The snapshot layer's second hint: a node that has waited an ask period while a node of its seat is
// farther on asks for that node's state and takes it; its own state stays usable all along.
static void test_takes_farther_state()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	FakeIo io;
	Core n(lay, 8, io);	// seat 2 (group 1 of three), with node 2
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = make_msg((uint16_t)K_REQUEST, 1, 0, 0, 0);
	rq.h.round = make_round(1, -1);
	rq.h.src = 12;
	rq.data = pack_request(q);
	rq.h.bytes = (uint32_t)rq.data.size();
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
		Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
		m.h.flags = REC_PERIODIC;
		m.h.src = 2;
		m.data = pack_record(r);
		m.h.bytes = (uint32_t)m.data.size();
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
	Msg sn = make_msg((uint16_t)K_SNAPSHOT, 1, 3, 0, 0);
	sn.h.to = 2;
	sn.h.round = make_round(1, -1);
	sn.h.src = 2;
	Writer w;
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(0);
	sn.data = w.d;
	sn.h.bytes = (uint32_t)sn.data.size();
	n.message(3 * S + 500 * MS, std::move(sn));
	CHECK(io.restores == 1 && c.done == 3 && n.usable(c) && io.logged("one less far"));
	CHECK(!io.logged("WRONG"));
}

static void test_sum_kept()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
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
	Msg rq = make_msg((uint16_t)K_REQUEST, 1, 0, 0, 0);
	rq.h.round = make_round(1, -1);
	rq.h.src = 8;
	rq.data = pack_request(q);
	rq.h.bytes = (uint32_t)rq.data.size();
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
		m.h.bytes = (uint32_t)m.data.size();
		n.message(++t, std::move(m));
	};
	auto ask = [&](std::vector<Name> names) {
		Msg m = make_msg((uint16_t)K_ASK, 1, 0, 0, 0);
		m.h.round = make_round(1, -1);
		m.h.src = 5;
		m.data = pack_names(names);
		m.h.bytes = (uint32_t)m.data.size();
		io.out.clear();
		n.message(++t, std::move(m));
	};
	auto part = [&](uint8_t sync, int seat, int32_t step = 0) { return Name{ V_PART, sync, seat, step }; };
	auto sum = [&](uint8_t sync, int32_t step = 0) { return Name{ V_SUM, sync, 0, step }; };
	auto hidden = [&](int32_t step) { return Name{ V_HIDDEN, 0, 0, step }; };
	// its own part: kept and given while the other seat's is not in
	n.part_out(++t, n.epoch, 1, c.gen, 0, 0, { 3 });
	CHECK(c.sync == 0 && c.vals.count(part(0, 0)) && io.sums.empty());
	ask({ part(0, 0) });	// M47, R: its multicast is still on its way: not sent again, nor said not to be here
	CHECK(io.out.empty());
	t += 1000000000ULL;
	ask({ part(0, 0) });
	CHECK(io.out.size() == 1 && io.out[0].first == 5 && value_name(io.out[0].second.h) == part(0, 0));
	ask({ part(0, 0) });	// ... and that answer too
	CHECK(io.out.empty());
	// the other seat's part comes: the sum is made, given to the compute side and kept; the parts go
	value(part(0, 1), { 4 });
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.sync == -1 && c.nsync == 1);
	CHECK(c.vals.count(sum(0)) && !c.vals.count(part(0, 0)) && !c.vals.count(part(0, 1)) && c.vals.size() == 1);
	// asked for both parts: the sum, once
	ask({ part(0, 0), part(0, 1) });
	CHECK(io.out.size() == 1 && value_name(io.out[0].second.h) == sum(0) && io.out[0].second.data[0] == 7);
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
	// a part of a step done is not taken
	value(part(0, 1, 3), { 1 });
	CHECK(c.vals.size() == 4);
	CHECK(!io.logged("WRONG"));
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
	Layout lay = ring_layout(2, 2, 8, 2, 0);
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
		Msg m = make_msg((uint16_t)K_REQUEST, conv, 0, 0, 0);
		m.h.round = r1;
		m.h.src = 8;
		m.data = pack_request(q);
		m.h.bytes = (uint32_t)m.data.size();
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
		Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
		m.h.flags = REC_PERIODIC;
		m.h.src = from;
		m.data = pack_record(r);
		m.h.bytes = (uint32_t)m.data.size();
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
	const Conv &c1 = n.convs.at(1), &c2 = n.convs.at(2), &c3 = n.convs.at(3);
	CHECK(started(1) == 1 && io.logged("gives back conversation 2 for 1"));
	CHECK(!c2.computing && c2.has_state && c2.done == -1 && n.waits(c2) && started(3) == 0);
	// node 5, of seat 1, has done step 0 of conversation 2 with this seat's part: it is taken up again
	record(4 * S, 5, 1, 2, 0);
	ticks(4 * S + 1, 5 * S);
	CHECK(n.passed(c2) && started(2) == 2 && n.holds(c1) && n.holds(c2) && started(3) == 0);
	// an earlier one again: it holds two, so giving one back makes no room; it waits
	request(5 * S, 0, 50);
	ticks(5 * S + 1, 6 * S);
	CHECK(started(0) == 0 && !io.logged("for 0"));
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
	Layout lay = ring_layout(2, 2, 8, 2, 0);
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
		m.h.bytes = (uint32_t)m.data.size();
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
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		lay.set.relay_direct = direct;
		FakeIo io;
		Core n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.epoch, true);
		auto from = [&](uint64_t t, int x, int via) {
			Record r;
			r.seat = lay.home(x);
			r.ready = true;
			Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
			m.h.src = x;
			m.data = pack_record(r);
			m.h.bytes = (uint32_t)m.data.size();
			if (via >= 0) {
				Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
				w.h.src = via;
				w.h.pos = 4;
				w.data = pack_inner(m);
				w.h.bytes = (uint32_t)w.data.size();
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

static void test_saves_node()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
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
		m.h.bytes = (uint32_t)m.data.size();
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
			no.h.bytes = (uint32_t)no.data.size();
			n.message(t, Msg(no));
		}
		stuck = c.stuck;
	}
	CHECK(stuck && !n.said_usable(c) && io.logged("a dead end"));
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
	test_saves_client();
	test_saves_node();
	test_common_round();
	test_relay_direct();
	test_admit();
	printf("core-tests: %d checks passed\n", checks);
	return 0;
}
