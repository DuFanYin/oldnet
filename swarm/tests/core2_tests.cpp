// Unit tests of the new protocol core's pure parts (the design notes): the division of a
// conversation into steps, the packing of the messages, and the client's two decisions (R9 fill,
// R10 start over) on given records. What needs nodes exchanging messages is the drill's
// (swarm-drill2 --suite, --random). Exits 1 on the first failure.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "swarm/core2/client.h"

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
	    a.convs.size() != b.convs.size())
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

	const std::vector<std::pair<uint32_t, int32_t>> keep = { { 1, 4 }, { 7, -1 } };
	std::vector<std::pair<uint32_t, int32_t>> keep2;
	CHECK(unpack_keep(pack_keep(keep), keep2) && keep2 == keep);
	CHECK(every_prefix_fails(pack_keep(keep), [](const std::vector<char> &x) {
		std::vector<std::pair<uint32_t, int32_t>> b;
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
	Msg m = make_msg((MsgType)K_ASK, 3, 12, 5, 0);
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
	Record rec(int n, bool usable = true, uint64_t round = 1, int32_t done = -1) const
	{
		Record r;
		r.seat = lay.home(n);
		r.ready = true;
		r.ver = 1u << 20;
		r.stores.assign(lay.stores[n].begin(), lay.stores[n].end());
		r.convs = { Said{ 1, round, done, usable } };
		return r;
	}
	std::map<int, Record> all(uint64_t round = 1) const
	{
		std::map<int, Record> m;
		for (int n = 0; n < lay.N; n++)
			m[n] = rec(n, true, round);
		return m;
	}
	void tell(uint64_t t, int n, const Record &r, uint16_t why = REC_POLL, int to = -1)
	{
		Msg m = make_msg((MsgType)K_RECORD, 0, c.poll_no, 0, 0);
		m.h.flags = why;
		m.h.to = to;
		m.h.src = n;
		m.data = pack_record(r);
		c.message(t, std::move(m));
	}
	void token(uint64_t t, int from, int k, int32_t tok)
	{
		Msg m = make_msg((MsgType)K_VALUE, 1, 0, 0, 0);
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
	CHECK(s.c.assigns == 0 && s.c.startovers.empty() && s.c.round == 1);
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
	Msg a = make_msg((MsgType)K_ASK, 1, 0, 0, 0);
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
		CHECK(s.c.startovers.size() == 1 && s.c.startovers[0].seats == (std::vector<int>{ 2 }) && s.c.round == 2);
		CHECK(s.net.of(K_REQUEST).size() == 4 && s.net.of(K_REQUEST)[0]->second.h.round == 2);
		// records that are still of the old round say nothing about the new one
		s.period(3 * S, who);
		CHECK(s.c.startovers.size() == 1);
		// the new round, usable everywhere: nothing
		s.period(4 * S, s.all(2));
		CHECK(s.c.startovers.size() == 1 && s.c.round == 2);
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
		who[2] = s.rec(2, true, 1, 0);
		who[6] = s.rec(6, false, 1, 40);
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
		who[0] = s.rec(0, true, 3);
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(s.c.round == 3 && s.c.startovers.empty() && s.net.logged("follows round 3"));
		s.period(3 * S, s.all(3));
		CHECK(s.c.round == 3 && s.c.startovers.empty());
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
		std::vector<std::pair<uint32_t, int32_t>> keep;
		CHECK(m && s.c.assigns == 1 && to == 6);	// 4 and 5 could go too; 6 stores seat 3's share
		CHECK(m->h.to == 3 && m->h.pos == -1 && m->h.gen == (1u << 20));
		// the guard's data: the node that stays on the seat it leaves, by conversation
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<std::pair<uint32_t, int32_t>>{ { 1, 2 } }));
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
		who[6].convs = { Said{ 1, 1, NO_STATE, false } };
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
		std::vector<std::pair<uint32_t, int32_t>> keep;
		CHECK(m && to == 4 && m->h.to == 3 && m->h.pos == 2);	// node 2 stores seats 2 and 3
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<std::pair<uint32_t, int32_t>>{ { 1, 0 } }));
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
	// a usable state behind its seat's farthest by more than the values are kept (16 steps) cannot
	// catch up by asking: it does not count as good. Node 6 stays on seat 2 and node 2 can go.
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		who[2] = s.rec(2, true, 1, 0);
		who[6] = s.rec(6, true, 1, 40);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<std::pair<uint32_t, int32_t>> keep;
		CHECK(m && to == 2 && m->h.to == 3 && m->h.pos == -1);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<std::pair<uint32_t, int32_t>>{ { 1, 6 } }));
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
		std::vector<std::pair<uint32_t, int32_t>> keep;
		CHECK(m && to == 0 && m->h.to == 3);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<std::pair<uint32_t, int32_t>>{ { 1, 4 } }));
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
	void send(int, Msg &&) override {}
	void datagram(int, Msg &&) override {}
	void multicast(Msg &&) override {}
	void log(const std::string &l) override { lines.push_back(l); }
	void compute(Job &&) override {}
	void sum_in(uint32_t, uint32_t, int32_t, uint32_t, std::vector<std::vector<char>> &&) override {}
	void forget(uint32_t) override {}
	void snapshot(uint32_t, uint32_t) override {}
	void restore(uint32_t, uint32_t, int32_t, std::vector<char> &&) override { restores++; }
	void load(int, int, uint32_t) override { loads++; }
	void unstore(int) override {}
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
		Msg m = make_msg((MsgType)K_REQUEST, 1, 0, 0, 0);
		m.h.round = round;
		m.h.src = 8;
		m.data = pack_request(q);
		m.h.bytes = (uint32_t)m.data.size();
		n.message(t, std::move(m));
	};
	request(2 * S, 1, {});
	CHECK(n.convs.count(1) && n.convs.at(1).has_req && n.convs.at(1).M == 1 && n.convs.at(1).last == 7);
	// assigned to seat 1: every state goes, the conversation is still known
	Msg a = make_msg((MsgType)K_ASSIGN, 0, 0, -1, 0);
	a.h.to = 1;
	a.h.gen = n.ver;
	a.h.src = 8;
	a.data = pack_keep({});
	a.h.bytes = (uint32_t)a.data.size();
	n.message(3 * S, std::move(a));
	n.loaded(3 * S + 1, n.epoch, true);
	CHECK(n.ready && n.seat == 1 && io.loads == 2 && !n.convs.at(1).has_state && n.convs.at(1).M == 1);
	// the empty state from a node of seat 1 that knows neither number
	Msg sn = make_msg((MsgType)K_SNAPSHOT, 1, (uint32_t)-1, 0, 0);
	sn.h.to = 1;
	sn.h.round = 1;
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
	request(5 * S, 2, { 70, 71, 72 });
	const auto &ys = n.convs.at(1).ys;
	CHECK(ys.size() == 3 && ys.count(0) && ys.at(0).token == 70 && ys.at(1).token == 71 && ys.at(2).token == 72);
	CHECK(!io.logged("WRONG"));
	// two who know and do not agree: said aloud, and the node keeps what it had
	Msg s2 = make_msg((MsgType)K_SNAPSHOT, 1, 5, 0, 0);
	s2.h.to = 1;
	s2.h.round = 2;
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
	printf("core2-tests: %d checks passed\n", checks);
	return 0;
}
