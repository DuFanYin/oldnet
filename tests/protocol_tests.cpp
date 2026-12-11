// Unit tests of the protocol's pure parts (the design notes): the division of a
// request into steps, the packing of the messages, and the client's two decisions (R9 assign,
// R10 recompute) on given records. What needs nodes exchanging messages is the simulation's
// (simulate --suite, --random). Exits 1 on the first failure.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>

#include "protocol/client.h"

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

// The tests are written for no checkpoints, Settings' default before M53: their layouts take none, and the
// tests of checkpoints set checkpoint_every themselves
// relay_heard off: the messages the tests make up do not say whether their senders hear the node (HEARD), and
// a node would ask and answer them through others too (P8, tested on its own: test_relay_heard and the like)
static Layout layout_of(int G, int P, int N, int c, int leaf_size)
{
	Layout lay = ring_layout(G, P, N, c, leaf_size);
	lay.set.checkpoint_every = 0;
	lay.set.relay_heard = false;
	return lay;
}

static void test_layout()
{
	const Layout lay = layout_of(3, 4, 29, 2, 8);	// 12 shards, 29 nodes
	CHECK(lay.S == 12 && lay.N == 29 && lay.G == 3 && lay.P == 4);
	CHECK(lay.home(0) == 0 && lay.home(13) == 1 && lay.home(28) == 4);
	CHECK(lay.stores[11] == (std::set<int>{ 11, 0 }));	// the shards wrap around
	CHECK(lay.stores[13] == (std::set<int>{ 1, 2 }));
	CHECK(lay.leaf[7] == 0 && lay.leaf[8] == 1 && lay.leaf[28] == 3);
	CHECK(lay.stage(7) == 1 && lay.rank(7) == 3 && lay.shard(1, 3) == 7);
	CHECK(lay.shard(3, 2) == 2 && lay.shard(-1, 2) == 10);	// the last stage and stage 0 are neighbours
	CHECK(lay.first_stage(3) && !lay.first_stage(4) && lay.last_stage(8) && !lay.last_stage(7));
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
	// every prompt, every chunk length: the steps cover the prompt in order, none is longer than
	// the chunk length (3 when it is 2), and a token is alone only where a piece of 512 leaves it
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
	// the division is a function of the prompt's length and the chunk length alone: a recomputation
	// repeats it (the model's L2). Pinned, so that a change of it is seen: pieces of 512 tokens, as
	// the reference computes them, each cut in chunks; a chunk of one token only where the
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
	if (a.shard != b.shard || a.ready != b.ready || a.version != b.version || a.counter != b.counter || a.stores != b.stores ||
	    a.checkpoints != b.checkpoints || a.requests.size() != b.requests.size())
		return false;
	for (size_t i = 0; i < a.requests.size(); i++)
		if (a.requests[i].req_id != b.requests[i].req_id || a.requests[i].attempt != b.requests[i].attempt || a.requests[i].done != b.requests[i].done ||
		    a.requests[i].usable != b.requests[i].usable)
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
	r.shard = 7;
	r.ready = true;
	r.version = 3u << 20 | 5;
	r.counter = 99;
	r.stores = { 7, 8, 11 };
	r.checkpoints = { CheckpointSaid{ 1, 7, 0 }, CheckpointSaid{ 1, 3, 32 } };
	r.requests = { Said{ 1, 4, 17, true }, Said{ 2, 1ULL << 40, NO_STATE, false }, Said{ 9, 1, -1, true } };
	const std::vector<Name> names = { Name{ V_PARTIAL, 3, 5, 12 }, Name{ V_HIDDEN, 0, 2, 12 }, Name{ V_TOKEN, 0, 0, 30 },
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

	// a checkpoint: the tokens up to its step and the compute side's bytes (whatever is left is those)
	Snapshot sv, sv2;
	sv.M = 2;
	sv.last = 40;
	sv.n_past = 70;
	sv.tokens = { { 1, 11 }, { 2, 12 } };
	sv.blob = { 'a', 'b', 'c' };
	const std::vector<char> sd = pack_snapshot(sv);
	CHECK(unpack_snapshot(sd, sv2) && sv2.M == 2 && sv2.last == 40 && sv2.n_past == 70 && sv2.tokens == sv.tokens && sv2.blob == sv.blob);
	for (size_t k = 0; k < 16 + 2 * 8; k++)
		CHECK(!unpack_snapshot(std::vector<char>(sd.begin(), sd.begin() + k), sv2));
	CHECK(attempt_count(make_attempt(3, 8)) == 3 && attempt_start(make_attempt(3, 8)) == 8 && attempt_start(make_attempt(1, -1)) == -1);
	CHECK(make_attempt(2, -1) < make_attempt(2, 0) && make_attempt(2, 100) < make_attempt(3, -1));

	Request q, q2;
	q.n_gen = 16;
	q.chunk_len = 32;
	q.prompt = { 5, 6, 7, 8, 9 };
	q.have = { 100, 101 };
	CHECK(unpack_request(pack_request(q), q2) && q2.n_gen == 16 && q2.chunk_len == 32 && q2.prompt == q.prompt && q2.have == q.have);
	CHECK(every_prefix_fails(pack_request(q), [](const std::vector<char> &x) {
		Request b;
		return unpack_request(x, b);
	}));

	const std::vector<Keep> keep = { { 1, 4, make_attempt(3, -1), 17 }, { 7, -1, 0, NO_STATE } };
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

	// a value's name in the header, with FINAL and AGAIN beside it (an all-reduce's number up to 255); the bits a
	// value does not use (0x1000, 0x4000) stay clear
	std::vector<Name> in_header = names;
	in_header.push_back(Name{ V_SUM, 255, 3, 7 });
	for (const Name &n : in_header)
		for (bool final : { false, true })
			for (bool again : { false, true }) {
				MsgHeader h{};
				set_name(h, n, final, again);
				CHECK(value_name(h) == n && ((h.flags & FINAL) != 0) == final && ((h.flags & AGAIN) != 0) == again &&
				      (h.flags & 0x5000) == 0);
			}

	// a message inside a relay
	Msg m = make_msg((uint16_t)K_PULL, 3, 12, 5, 0);
	m.h.attempt = 9;
	m.h.src = 41;
	m.data = pack_names(names);
	Msg in;
	CHECK(unpack_inner(pack_inner(m), in) && in.h.type == K_PULL && in.h.req_id == 3 && in.h.attempt == 9 && in.h.src == 41 &&
	      in.data == m.data && in.h.bytes == m.data.size());
	CHECK(!unpack_inner(std::vector<char>(63), in));
}

// ---- a node's directory

// Its lists, kept by shard, are what a scan of every entry gives, in the same order, whatever records
// it takes (newer ones only), and it never lists itself.
static void test_directory()
{
	const Layout lay = layout_of(3, 4, 29, 2, 8);	// 12 shards, 29 nodes
	const int self = 5;
	Directory d(lay, self);
	auto scan = [&](auto in) {
		std::vector<int> out;
		for (int n = 0; n < lay.N; n++)
			if (n != self && in(n, d[n]))
				out.push_back(n);
		return out;
	};
	auto check = [&] {
		for (int q = 0; q < lay.S; q++) {
			const int g = lay.stage(q), k = lay.rank(q);
			auto near = [&](int s) { return s >= 0 && (lay.stage(s) == g || s == lay.shard(g + 1, k) || s == lay.shard(g - 1, k)); };
			CHECK(d.holders(q) == scan([&](int, const DirectoryEntry &e) { return e.shard == q && e.ready; }));
			CHECK(d.neighbours(q) == scan([&](int n, const DirectoryEntry &e) { return near(e.shard) || near(lay.home(n)); }));
			CHECK(d.checkpoint_holders(q) ==
			      scan([&](int n, const DirectoryEntry &e) { return e.shard == q || lay.stores[n].count(q); }));
			CHECK(d.storers_off(q) == scan([&](int n, const DirectoryEntry &e) { return e.shard != q && lay.stores[n].count(q); }));
		}
		for (int g = 0; g < lay.G; g++)
			CHECK(d.stage_holders(g) ==
			      scan([&](int, const DirectoryEntry &e) { return e.shard >= 0 && lay.stage(e.shard) == g && e.ready; }));
	};
	check();
	uint64_t rng = 7;
	auto draw = [&](uint64_t m) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		return (int)((rng >> 33) % m);
	};
	for (int i = 0; i < 2000; i++) {
		const int n = draw(lay.N);
		const DirectoryEntry was = d[n];
		const uint64_t v = was.version + (uint64_t)draw(3);	// a third of them not newer: not taken
		const int32_t q = draw(lay.S + 1) - 1;		// -1 now and then: on no shard
		const bool ready = draw(2);
		d.learn(n, q, ready, v);
		if (n != self && v > was.version)
			CHECK(d[n].shard == q && d[n].ready == ready && d[n].version == v);
		else
			CHECK(d[n].shard == was.shard && d[n].ready == was.ready && d[n].version == was.version);
		check();
	}
	CHECK(d.holders(-1).empty() && d.holders(lay.S).empty() && d.stage_holders(lay.G).empty());
	// a telling of a record is taken once, at its version
	d.learn(3, 2, true, 1u << 21);
	CHECK(d[3].counter == 0 && !d.told(3, 1u << 20, 4) && d.told(3, 1u << 21, 4) && !d.told(3, 1u << 21, 4) && d.told(3, 1u << 21, 5));
	CHECK(d[3].counter == 5);
}

// ---- the client's decisions on given records

constexpr uint64_t S = 1000000000;	// a second: the poll period; gone_ms is four of them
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

// 2 stages of 2 shards, 8 nodes: nodes n and n + 4 are on shard n; node n stores shards n mod 4 and the
// next. One client (endpoint 8), request 1: a prompt of one step, 4 tokens to generate.
static Layout scene_layout()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.chunk_len = 64;	// the prompt of 20 tokens is one step
	return lay;
}

struct Scene {
	Layout lay = scene_layout();
	Cap net;
	ClientProtocol c;

	Scene() : c(lay, net, 8, 1, std::vector<int32_t>(20, 5), 4)
	{
		c.start(1 * S);
		c.tick(1 * S);	// the first poll
	}
	// node n's record: on its home shard, ready, request 1 in `attempt`, done up to `done`
	Record rec(int n, bool usable = true, uint64_t attempt = make_attempt(1, -1), int32_t done = -1) const
	{
		Record r;
		r.shard = lay.home(n);
		r.ready = true;
		r.version = 1u << 20;
		r.stores.assign(lay.stores[n].begin(), lay.stores[n].end());
		r.requests = { Said{ 1, attempt, done, usable } };
		return r;
	}
	std::map<int, Record> all(uint64_t attempt = make_attempt(1, -1)) const
	{
		std::map<int, Record> m;
		for (int n = 0; n < lay.N; n++)
			m[n] = rec(n, true, attempt);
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
	// the nodes of `who` answer the poll that is out, then the period at t runs
	void period(uint64_t t, const std::map<int, Record> &who)
	{
		for (const auto &[n, r] : who)
			tell(t - S / 2, n, r);
		net.out.clear();
		c.tick(t);
	}
};

static void test_client_polls()
{
	Scene s;
	// the first poll: every node is polled for its record, the request goes to the nodes of stage 0
	CHECK(s.net.of(K_POLL).size() == 8 && s.c.poll_no == 1);
	std::set<int> to;
	for (const auto *x : s.net.of(K_REQUEST))
		to.insert(x->first);
	CHECK(to == (std::set<int>{ 0, 1, 4, 5 }));
	Request q;
	CHECK(unpack_request(s.net.of(K_REQUEST)[0]->second.data, q) && q.n_gen == 4 && q.prompt.size() == 20 && q.have.empty());
	// nothing wrong: no decision
	s.period(2 * S, s.all());
	CHECK(s.c.counts.assigns == 0 && s.c.counts.recomputations.empty() && attempt_count(s.c.attempt) == 1);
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

	// a node of stage 0 pulls the request and a token: the client has both
	s.net.out.clear();
	Msg a = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	a.h.src = 4;
	a.data = pack_names({ Name{ V_REQ, 0, 0, 0 }, Name{ V_TOKEN, 0, 0, 1 }, Name{ V_TOKEN, 0, 0, 3 } });
	s.c.message(2 * S + 5, std::move(a));
	CHECK(s.net.of(K_REQUEST).size() == 1 && s.net.of(K_REQUEST)[0]->first == 4);
	CHECK(unpack_request(s.net.of(K_REQUEST)[0]->second.data, q) && q.have == (std::vector<int32_t>{ 70, 71 }));
	CHECK(s.net.of(K_VALUE).size() == 1 && value_name(s.net.of(K_VALUE)[0]->second.h) == (Name{ V_TOKEN, 0, 0, 1 }));
}

static void test_start_over()
{
	// R10: every shard has a ready node, both nodes of shard 2 say their state is not usable, and no
	// token came in the last poll period
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.counts.recomputations[0].shards == (std::vector<int>{ 2 }) && attempt_count(s.c.attempt) == 2);
		CHECK(s.net.of(K_REQUEST).size() == 4 && s.net.of(K_REQUEST)[0]->second.h.attempt == make_attempt(2, -1));
		// records that are still of the old attempt say nothing about the new one
		s.period(3 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1);
		// the new attempt, usable everywhere: nothing
		s.period(4 * S, s.all(make_attempt(2, -1)));
		CHECK(s.c.counts.recomputations.size() == 1 && attempt_count(s.c.attempt) == 2);
	}
	// one node of the shard has a usable state: no recomputation
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.recomputations.empty() && s.c.counts.assigns == 0);
	}
	// a state that is not usable does not set how far the shard is: node 2, at step 0, is all the
	// shard has, and that is enough
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, true, make_attempt(1, -1), 0);
		who[6] = s.rec(6, false, make_attempt(1, -1), 40);
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.recomputations.empty());
	}
	// the other node of the shard is silent: it counts as lacking only once the client itself has
	// waited gone_ms for it (the client started at 1 s: not at 5 s, at 6 s)
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who.erase(6);
		for (int t = 2; t <= 5; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.recomputations.empty());
		s.period(6 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.counts.recomputations[0].t == 6 * S && s.c.counts.recomputations[0].shards == (std::vector<int>{ 2 }));
		CHECK(s.c.counts.assigns == 0);	// the shard has a ready node: nothing to assign
	}
	// tokens are still coming: first-hand evidence that every shard can go on. Not now.
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.token(1 * S + S / 2, 0, 0, 70);
		s.period(2 * S, who);
		CHECK(s.c.counts.recomputations.empty());
		s.period(3 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1);
	}
	// a shard without a ready node: recomputing would not help. Assign first (it is being read: wait).
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		who[3].ready = who[7].ready = false;
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.recomputations.empty() && s.c.counts.assigns == 0);
	}
	// the client has all its tokens: it does not recompute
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
		CHECK(s.c.counts.recomputations.empty());
	}
	// another client started a new attempt: follow it, and decide on the next poll's answers only
	{
		Scene s;
		auto who = s.all();
		who[0] = s.rec(0, true, make_attempt(3, -1));
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(attempt_count(s.c.attempt) == 3 && s.c.counts.recomputations.empty() && s.net.logged("follows attempt 3"));
		s.period(3 * S, s.all(make_attempt(3, -1)));
		CHECK(attempt_count(s.c.attempt) == 3 && s.c.counts.recomputations.empty());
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

static void test_assign()
{
	// R9: the nodes of shard 3 never answer. Not there once gone_ms has passed; then the shard is
	// given a node that is not the lowest-numbered good one of its shard, one that stores the shard
	// before one that would have to fetch it.
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		for (int t = 2; t <= 5; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.assigns == 0);
		s.period(6 * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<Keep> keep;
		CHECK(m && s.c.counts.assigns == 1 && to == 6);	// 4 and 5 could go too; 6 stores shard 3
		CHECK(m->h.to == 3 && m->h.pos == -1 && m->h.attempt == (1u << 20));
		// by request, the node that stays on the shard it leaves and how far that one is
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 2, make_attempt(1, -1), -1 } }));
		CHECK(s.c.counts.recomputations.empty());	// a shard without a ready node: no recomputation yet
		// one assignment at a time for a shard, while the node has not been seen to move
		s.period(7 * S, who);
		CHECK(s.c.counts.assigns == 1 && s.net.of(K_ASSIGN).empty());
		// it moved and loads the shard: the shard is no longer without a node
		who[6].shard = 3;
		who[6].ready = false;
		who[6].version++;
		for (int t = 8; t <= 12; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.assigns == 1 && s.c.counts.recomputations.empty());
		// ready, with no state of the request's attempt: now the chain of shard 3 is broken
		who[6].ready = true;
		who[6].version++;
		who[6].requests = { Said{ 1, make_attempt(1, -1), NO_STATE, false } };
		s.period(13 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.counts.recomputations[0].shards == (std::vector<int>{ 3 }) && s.c.counts.assigns == 1);
	}
	// every other shard has one node left: nobody can go, and the shard stays empty
	{
		Scene s;
		std::map<int, Record> who;
		for (int n : { 0, 1, 2 })
			who[n] = s.rec(n);
		for (int t = 2; t <= 9; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.assigns == 0 && s.c.counts.recomputations.empty());
	}
	// nobody who can go stores the shard: it is fetched from a node that does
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
		CHECK(m && to == 4 && m->h.to == 3 && m->h.pos == 2);	// node 2 stores shards 2 and 3
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 0, make_attempt(1, -1), -1 } }));
	}
	// Two shards assigned at once, both shards fetched, both stored by nodes 0 and 1: from different
	// nodes (the lowest-numbered for both would put two fetches on one link). Once the nodes are
	// ready on their shards their fetches are over.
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
		CHECK(v.size() == 2 && s.c.counts.assigns == 2);
		std::map<int, std::pair<int, int>> got;		// shard -> node, its shard's source
		for (const auto *e : v)
			got[e->second.h.to] = { e->first, e->second.h.pos };
		CHECK(got == (std::map<int, std::pair<int, int>>{ { 2, { 4, 0 } }, { 3, { 5, 1 } } }));
		CHECK(s.c.fetching.size() == 2);
		for (int n : { 4, 5 }) {
			who[n].shard = n - 2;
			who[n].ready = true;
			who[n].version++;
		}
		s.period(7 * S, who);
		CHECK(s.c.fetching.empty());
	}
	// A source that is moving itself (node 0, loading shard 0) comes after one that is ready
	// (node 1), though nothing is fetched from either.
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
		CHECK(m && to == 4 && m->h.pos == 2 && s.c.counts.assigns == 2);
	}
	// The node that stays on a shard is the good one farthest on, not the lowest-numbered: node 2's
	// record says its state is usable (a state is usable until its node has found that it cannot go
	// on), yet 40 steps behind it may be one that cannot; node 6's state is all that node 2's could
	// become. Node 6 stays on shard 2, node 2 can go (it stores shard 3 too).
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		who[2] = s.rec(2, true, make_attempt(1, -1), 0);
		who[6] = s.rec(6, true, make_attempt(1, -1), 40);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<Keep> keep;
		CHECK(m && to == 2 && m->h.to == 3);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 6, make_attempt(1, -1), 40 } }));
		CHECK(s.c.counts.recomputations.empty());
	}
	// a node that is its shard's only good one is not taken even when it is not the lowest-numbered:
	// node 0's state is not usable, so node 4 stays on shard 0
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
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<Keep>{ { 1, 4, make_attempt(1, -1), -1 } }));
	}
}

// R9 with access switches. The switches do not route multicast: a node of a stage under another switch
// than the node that takes a shard of it over costs a copy of every partial sum. Of the nodes that can
// go, those that store the shard first, then those under the switch with most of the stage, then by
// number; the shard is fetched from a node under the same switch of those as ready and as busy. With
// one switch, or none given, the order is the old one.
static void test_assign_switches()
{
	// 2 stages of 2 shards, 12 nodes: n, n + 4 and n + 8 on shard n mod 4, node n storing shards n mod 4
	// and the next. Shard 3's nodes (3, 7, 11) are gone. Who can go: 4 and 8 (shard 0), 5 and 9 (shard 1),
	// 6 and 10 (shard 2); 6 and 10 store shard 3.
	Layout lay = layout_of(2, 2, 12, 2, 0);
	lay.set.chunk_len = 64;
	Cap net;
	ClientProtocol c(lay, net, 12, 1, std::vector<int32_t>(20, 5), 4);
	c.start(1 * S);
	std::vector<ClientProtocol::PollAnswer> ans(lay.N);
	ClientProtocol::Answers fresh;
	for (int n = 0; n < lay.N; n++)
		if (lay.home(n) != 3) {
			Record &r = ans[n].rec;
			r.shard = lay.home(n);
			r.ready = true;
			r.version = 1u << 20;
			r.stores.assign(lay.stores[n].begin(), lay.stores[n].end());
			r.requests = { Said{ 1, make_attempt(1, -1), -1, true } };
			ans[n].t = 1 * S;
			fresh[n] = &ans[n];
		}
	auto order = [&] {
		std::vector<int> v;
		for (const auto &m : c.movable(3, fresh, c.picture(fresh)))
			v.push_back(m.node);
		return v;
	};
	// one switch, or none given: those that store the shard, then by number
	CHECK(order() == (std::vector<int>{ 6, 10, 4, 5, 8, 9 }));
	lay.leaf = std::vector<int>();
	CHECK(order() == (std::vector<int>{ 6, 10, 4, 5, 8, 9 }));
	// Three switches; on stage 1, nodes 2 and 10 under switch 1, node 6 under switch 2. Of those that
	// store shard 3, node 10 (one of the stage under another switch) before node 6 (two); then node 8
	// (switch 1: one), node 5 (switch 2: two), nodes 4 and 9 (switch 0: three)
	lay.leaf = { 0, 0, 1, 1, 0, 2, 2, 2, 1, 0, 1, 2 };
	CHECK(order() == (std::vector<int>{ 10, 6, 8, 5, 4, 9 }));
	// a node loading a shard of the stage is on it: node 5 (switch 2) loads shard 2, and switches 1 and 2
	// have two of the stage each
	ans[5].rec.shard = 2;
	ans[5].rec.ready = false;
	CHECK(order() == (std::vector<int>{ 6, 10, 5, 8, 4, 9 }));
	ans[5].rec.shard = 1;
	ans[5].rec.ready = true;

	// node 4 (switch 0) fetches shard 3, which nodes 2, 6 and 10 store: from node 6, under switch 0
	lay.leaf = { 0, 0, 1, 1, 0, 2, 0, 2, 1, 0, 1, 2 };
	CHECK(c.fetch_from(4, 3, fresh) == 6);
	CHECK(c.fetch_from(8, 3, fresh) == 2);		// node 8, under switch 1: node 2 (10 is too)
	// one that is ready, or has fewer fetches going from it, comes first all the same
	ans[6].rec.ready = false;
	CHECK(c.fetch_from(4, 3, fresh) == 2);
	ans[6].rec.ready = true;
	c.fetching[9] = { 3, 6 };
	CHECK(c.fetch_from(4, 3, fresh) == 2);
	c.fetching.clear();
	// one switch: the lowest-numbered
	lay.leaf.assign(lay.N, 0);
	CHECK(c.fetch_from(4, 3, fresh) == 2);

	// The two together, by the answers to the polls (2 stages of 2 shards, 8 nodes: nodes n and n + 4 on
	// shard n). Shard 3's nodes never answer; no node that can go (4, 5, 6) stores shard 3, nodes 1 and
	// 2 do. With one switch node 4 goes and fetches the shard from node 1.
	for (bool switches : { false, true }) {
		Scene s;
		if (switches)	// stage 1's nodes 2 and 6 under switch 1, with node 5; node 1 under switch 0
			s.lay.leaf = { 0, 0, 1, 1, 0, 1, 1, 1 };
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		who[1].stores = { 1, 3 };
		who[6].stores = { 2 };
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		CHECK(m && m->h.to == 3 && to == (switches ? 5 : 4) && m->h.pos == (switches ? 2 : 1));
	}
}

// R10's premise when an answer is lost (M40): shard 3 has one node (node 7 never answers), and in the
// period in which both nodes of shard 2 say they have no usable state, node 3's answer to the latest
// poll is missing. Node 3's newest record stands while node 3 is there, so the client decides. A
// shard's lack of a usable state is another matter: that needs the latest poll's answers.
static void test_ready_while_there()
{
	{
		Scene s;
		auto who = s.all();
		who.erase(7);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		CHECK(s.c.counts.recomputations.empty() && s.c.counts.assigns == 0);
		who.erase(3);
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(7 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.counts.recomputations[0].shards == (std::vector<int>{ 2 }) && s.c.counts.assigns == 0);
	}
	// node 3 has been silent for gone_ms (heard last at 1.5 s): its record no longer stands, shard 3
	// has no node, and the client assigns it a node before it recomputes anything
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
		CHECK(s.c.counts.recomputations.empty() && s.c.counts.assigns == 1);
	}
	// the nodes of shard 2 said a period ago that they have no usable state, and their answers to
	// the latest poll are missing: not enough to recompute
	{
		Scene s;
		auto who = s.all();
		s.token(1 * S + S / 2, 0, 0, 70);	// a token in the last period: not now
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(s.c.counts.recomputations.empty());
		who.erase(2);
		who.erase(6);
		s.period(3 * S, who);
		CHECK(s.c.counts.recomputations.empty());
		who[2] = s.rec(2, false);
		s.period(4 * S, who);			// one of the two answers again: the other is not gone
		CHECK(s.c.counts.recomputations.empty());
		who[6] = s.rec(6, false);
		s.period(5 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1);
	}
}

// ---- a node on given messages

struct FakeIo : Io {
	std::vector<std::string> lines;
	int loads = 0, restores = 0;
	std::vector<std::pair<int, Msg>> out;	// what the node sent, to whom
	void send(int to, Msg &&m) override { out.emplace_back(to, std::move(m)); }
	void datagram(int to, Msg &&m) override { out.emplace_back(to, std::move(m)); }
	std::vector<Msg> mc;			// what it multicast
	void multicast(Msg &&m) override { mc.push_back(std::move(m)); }
	void log(const std::string &l) override { lines.push_back(l); }
	std::vector<std::pair<uint32_t, int32_t>> jobs;	// the steps given to compute: request, step
	std::vector<bool> again;			// ... and whether the next step is of as many tokens
	void compute(Job &&j) override
	{
		jobs.emplace_back(j.req_id, j.step);
		again.push_back(j.again);
	}
	// partial sums given to add: their sum (their first bytes added) is what the compute side goes on with, and
	// what it gives back when the test says (give_sums)
	struct Add {
		uint32_t req_id, state_version;
		int32_t step;
		uint32_t allreduce;
		std::vector<std::vector<char>> partials;
		std::vector<char> sum;
	};
	std::vector<Add> adds, to_give;
	void add(uint32_t r, uint32_t v, int32_t st, uint32_t a, std::vector<std::vector<char>> &&partials) override
	{
		std::vector<char> s(8, 0);
		for (const auto &p : partials)
			if (!p.empty())
				s[0] = (char)(s[0] + p[0]);
		sums.push_back(s);
		adds.push_back(Add{ r, v, st, a, std::move(partials), s });
		to_give.push_back(adds.back());
	}
	void give_sums(NodeProtocol &n, uint64_t t)
	{
		for (Add &a : to_give)
			n.sum_made(t, n.load_epoch, a.req_id, a.state_version, a.step, a.allreduce, std::move(a.sum));
		to_give.clear();
	}
	std::vector<std::vector<char>> sums;	// what the compute side was given to go on
	void sum_in(uint32_t, uint32_t, int32_t, uint32_t, std::vector<char> &&s) override { sums.push_back(std::move(s)); }
	void forget(uint32_t) override {}
	int snapshots = 0;
	void snapshot(uint32_t, uint32_t) override { snapshots++; }
	void restore(uint32_t, uint32_t, int32_t, std::vector<char> &&) override { restores++; }
	void load(int, int, uint32_t) override { loads++; }
	std::map<std::tuple<uint32_t, int, int32_t>, std::vector<char>> flash;	// the checkpoints (M45)
	int drops = 0;
	bool flash_full = false;	// a checkpoint cannot be written
	bool checkpoint_put(uint32_t c, int q, int32_t i, std::vector<char> &&d) override
	{
		if (flash_full)
			return false;
		flash[{ c, q, i }] = std::move(d);
		return true;
	}
	std::vector<std::tuple<uint32_t, int, int32_t>> reads;	// X13: asked of the storage, told by give_reads
	void checkpoint_read(uint32_t c, int q, int32_t i) override { reads.push_back({ c, q, i }); }
	void give_reads(NodeProtocol &n, uint64_t t)
	{
		const auto rs = std::move(reads);
		reads.clear();
		for (const auto &[c, q, i] : rs) {
			auto it = flash.find({ c, q, i });
			n.checkpoint_read_done(t, c, q, i, it != flash.end(), it != flash.end() ? std::vector<char>(it->second) : std::vector<char>());
		}
	}
	void checkpoint_drop(uint32_t c, int q, int32_t i) override { drops += (int)flash.erase({ c, q, i }); }
	uint32_t incarnation = 0;	// P5: the incarnation kept, learnt from the others
	void incarnation_kept(uint32_t v) override { incarnation = v; }
	bool logged(const std::string &what) const
	{
		for (const std::string &l : lines)
			if (l.find(what) != std::string::npos)
				return true;
		return false;
	}
};

// node src's state of request 1 on shard q after step `step`, as state transfer sends it
static Msg state_from(int src, int q, uint64_t attempt, int32_t step, const Snapshot &st)
{
	Msg m = make_msg((uint16_t)K_STATE, 1, (uint32_t)step, 0, 0);
	m.h.to = q;
	m.h.attempt = attempt;
	m.h.src = src;
	m.data = pack_snapshot(st);
	return m;
}

// a client's K_REQUEST message for request `req_id`, in attempt `attempt`
static Msg request_msg(const Request &q, uint64_t attempt, int src, uint32_t req_id = 1)
{
	Msg m = make_msg((uint16_t)K_REQUEST, req_id, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = src;
	m.data = pack_request(q);
	return m;
}

// a client's assignment of a node to `shard`, the node's record at version `version` seen
static Msg assign_msg(int shard, uint64_t version, int src, const std::vector<Keep> &keep)
{
	Msg m = make_msg((uint16_t)K_ASSIGN, 0, 0, -1, 0);
	m.h.to = shard;
	m.h.attempt = version;
	m.h.src = src;
	m.data = pack_keep(keep);
	return m;
}

// node src's record, told for `why` (REC_*)
// why a record that a node sent was told, the HEARD bit aside (P8)
static uint16_t why_of(const Msg &m)
{
	return (uint16_t)(m.h.flags & ~HEARD);
}

static Msg record_msg(const Record &r, int src, uint16_t why = REC_PERIODIC)
{
	Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
	m.h.flags = why;
	m.h.src = src;
	m.data = pack_record(r);
	return m;
}

// other nodes' records passed on by node src (REC_OF): for each, the node, its shard, whether it is
// ready and the record's version
struct PassedOn {
	int node;
	int32_t shard;
	bool ready;
	uint64_t version;
};
static Msg passed_on_msg(const std::vector<PassedOn> &recs, int src)
{
	Writer w;
	w.put<int32_t>((int32_t)recs.size());
	for (const PassedOn &p : recs) {
		w.put<int32_t>(p.node);
		w.put<int32_t>(p.shard);
		w.put<uint32_t>(p.ready);
		w.put<uint64_t>(p.version);
	}
	Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
	m.h.flags = REC_OF;
	m.h.src = src;
	m.data = std::move(w.d);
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
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	CHECK(n.ready && n.shard == 0);
	auto request = [&](uint64_t t, uint64_t attempt, std::vector<int32_t> have) {
		Request q;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		q.have = std::move(have);
		Msg m = request_msg(q, attempt, 8);
		n.message(t, std::move(m));
	};
	request(2 * S, make_attempt(1, -1), {});
	CHECK(n.requests.count(1) && n.requests.at(1).known.has_req && n.requests.at(1).known.M == 1 && n.requests.at(1).known.last == 7);
	// assigned to shard 1: every state goes, the request is still known
	Msg a = assign_msg(1, n.record_version, 8, {});
	n.message(3 * S, std::move(a));
	n.loaded(3 * S + 1, n.load_epoch, true);
	CHECK(n.ready && n.shard == 1 && io.loads == 2 && !n.requests.at(1).state.held && n.requests.at(1).known.M == 1);
	// the empty state from a node of shard 1 that knows neither number
	n.message(4 * S, state_from(1, 1, make_attempt(1, -1), -1, Snapshot{ -1, -1, 0, {}, {} }));
	CHECK(io.restores == 1 && n.requests.at(1).state.held && n.requests.at(1).state.done == -1);
	CHECK(n.requests.at(1).known.M == 1 && n.requests.at(1).known.last == 7);
	// the client recomputes with three tokens: they are the tokens of steps 0, 1, 2
	request(5 * S, make_attempt(2, -1), { 70, 71, 72 });
	const auto &ys = n.requests.at(1).kept.ys;
	CHECK(ys.size() == 3 && ys.count(0) && ys.at(0).token == 70 && ys.at(1).token == 71 && ys.at(2).token == 72);
	CHECK(!io.logged("WRONG"));
	// two who know and do not agree: said aloud, and the node keeps what it had
	n.requests.at(1).wait.stuck = true;	// it would take a state now
	n.message(6 * S, state_from(1, 1, make_attempt(2, -1), 5, Snapshot{ 3, 9, 0, {}, {} }));
	CHECK(io.logged("WRONG") && n.requests.at(1).known.M == 1 && n.requests.at(1).known.last == 7);
}

// An all-reduce's partial sums are kept only until they are all in: then their sum is, and the sum is given to a
// node that pulls one of them. What a node made stays for steps_kept steps, what it took goes
// when it is used. Partial sums that come before their all-reduce are kept only while there is room.
// R9, the node's side: a node with a usable state leaves its shard only for a node that is farther on
// than it is now: a later attempt; in the same attempt more steps done; as many and a lower number.
static void test_leaves_for_farther()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	Msg r = request_msg(q, make_attempt(2, -1), 8);
	n.message(2 * S, std::move(r));
	CHECK(n.ready && n.shard == 0 && n.requests.at(1).state.held && n.requests.at(1).state.done == -1 && n.requests.at(1).attempt == make_attempt(2, -1));
	uint64_t t = 3 * S;
	auto assign_ = [&](std::vector<Keep> keep) {
		Msg a = assign_msg(1, n.record_version, 8, keep);
		n.message(++t, std::move(a));
	};
	assign_({});				// nobody is said to stay
	CHECK(n.shard == 0 && n.counts.refused == 1);
	assign_({ { 1, 7, make_attempt(2, -1), -1 } });		// as far, a higher number
	CHECK(n.shard == 0 && n.counts.refused == 2);
	assign_({ { 1, 0, make_attempt(1, -1), 30 } });		// an earlier attempt
	CHECK(n.shard == 0 && n.counts.refused == 3);
	assign_({ { 1, 4, make_attempt(2, -1), 30 } });		// itself
	CHECK(n.shard == 0 && n.counts.refused == 4);
	assign_({ { 7, 0, make_attempt(2, -1), 30 } });		// another request's
	CHECK(n.shard == 0 && n.counts.refused == 5);
	assign_({ { 1, 7, make_attempt(2, -1), 0 } });		// farther on
	CHECK(n.shard == 1 && n.counts.refused == 5 && !n.requests.at(1).state.held);
	// as far and a lower number; a later attempt
	for (const Keep &k : { Keep{ 1, 0, make_attempt(2, -1), -1 }, Keep{ 1, 7, make_attempt(3, -1), NO_STATE + 1 } }) {
		FakeIo io2;
		NodeProtocol m(lay, 4, io2);
		m.start(1 * S, 1, lay.stores[4]);
		m.loaded(1 * S + 1, m.load_epoch, true);
		Msg r2 = request_msg(q, make_attempt(2, -1), 8);
		m.message(2 * S, std::move(r2));
		Msg a = assign_msg(1, m.record_version, 8, { k });
		m.message(3 * S, std::move(a));
		CHECK(m.shard == 1 && m.counts.refused == 0);
	}
}

// State transfer's second hint: a node that has waited a poll period while a node of its shard is
// farther on asks for that node's state and takes it; its own state stays usable all along.
static void test_takes_farther_state()
{
	Layout lay = layout_of(3, 2, 12, 2, 0);
	FakeIo io;
	NodeProtocol n(lay, 8, io);	// shard 2 (stage 1 of three), with node 2
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_attempt(1, -1), 12);
	n.message(2 * S, std::move(rq));
	RequestState &c = n.requests.at(1);
	CHECK(c.state.held && c.state.done == -1 && n.usable(c));	// it waits for stage 0's hidden state of step 0
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int32_t done) {
		Record r;
		r.shard = 2;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { Said{ 1, make_attempt(1, -1), done, true } };
		Msg m = record_msg(r, 2);
		n.message(t, std::move(m));
	};
	auto asked = [&]() {
		int k = 0;
		for (const auto &[to, m] : io.out)
			k += m.h.type == K_STATE_REQ && to == 2;
		io.out.clear();
		return k;
	};
	n.tick(2 * S + 50 * MS);		// from here it waits
	told(2 * S + 100 * MS, 3);		// node 2 has done step 3, and this node has not waited long
	n.tick(2 * S + 900 * MS);
	CHECK(asked() == 0 && !n.lags(c));
	told(3 * S + 100 * MS, -1);		// it has waited a poll period, and node 2 is only as far
	n.tick(3 * S + 200 * MS);
	CHECK(asked() == 0 && !n.lags(c));
	told(3 * S + 300 * MS, 3);
	n.tick(3 * S + 400 * MS);
	CHECK(asked() == 1 && n.lags(c) && n.usable(c));
	n.message(3 * S + 500 * MS, state_from(2, 2, make_attempt(1, -1), 3, Snapshot{ 1, 7, 0, {}, {} }));
	CHECK(io.restores == 1 && c.state.done == 3 && n.usable(c) && io.logged("one less far"));
	CHECK(!io.logged("WRONG"));
}

static void test_sum_kept()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.steps_kept = 2;
	lay.set.ahead_kb = 1;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;		// a prompt of one token (step 0); the client has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.have = { 70, 71, 72, 73, 74 };
	Msg rq = request_msg(q, make_attempt(1, -1), 8);
	n.message(2 * S, std::move(rq));
	RequestState &c = n.requests.at(1);
	CHECK(c.computing.on && c.computing.step == 0);
	uint64_t t = 2 * S;
	auto value = [&](Name nm, std::vector<char> d, int32_t top = -1) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.aux2 = (uint32_t)(top + 1);	// how far the sender knows the last stage to be
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto pull = [&](std::vector<Name> names) {
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = pack_names(names);
		io.out.clear();
		n.message(++t, std::move(m));
	};
	auto partial = [&](uint8_t allreduce, int shard, int32_t step = 0) { return Name{ V_PARTIAL, allreduce, shard, step }; };
	auto sum = [&](uint8_t allreduce, int32_t step = 0) { return Name{ V_SUM, allreduce, 0, step }; };
	auto hidden = [&](int32_t step) { return Name{ V_HIDDEN, 0, 0, step }; };
	// its own partial sum: kept and given while the other shard's is not in
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3 });
	CHECK(c.computing.allreduce == 0 && c.kept.vals.count(partial(0, 0)) && io.sums.empty());
	CHECK(n.counts.pushed == 1 && n.counts.pushed_bytes == 1 && n.counts.pushed_rule_l == 0);	// a multicast: once
	pull({ partial(0, 0) });	// M47, R: its multicast is still on its way: not sent again, nor said not to be here
	CHECK(io.out.empty());
	CHECK(n.counts.answered == 0 && n.counts.said_no == 0);
	t += 1000000000ULL;
	pull({ partial(0, 0) });
	CHECK(io.out.size() == 1 && io.out[0].first == 5 && value_name(io.out[0].second.h) == partial(0, 0));
	CHECK(n.counts.answered == 1 && n.counts.answered_bytes == 1);	// pulled late: rule L, but it pushes by its
	CHECK(n.counts.rule_l_times == 0);					// records anyway: not counted
	pull({ partial(0, 0) });	// ... and that answer too
	CHECK(io.out.empty());
	// the other shard's partial sum comes: the partial sums are given to the compute side to add (its own kept
	// meanwhile, nothing pulled, the others' not given again); the sum it gives back is kept, the partial sums go
	value(partial(0, 1), { 4 });
	CHECK(io.adds.size() == 1 && io.adds[0].partials == (std::vector<std::vector<char>>{ { 3 }, { 4 } }) && io.sums[0][0] == 7);
	CHECK(c.computing.allreduce == 0 && c.computing.adding == 0 && c.computing.allreduces_done == 0);
	CHECK(c.kept.vals.count(partial(0, 0)) && !c.kept.vals.count(partial(0, 1)) && !c.kept.vals.count(sum(0)));
	n.tick(t += 100 * MS);
	CHECK(c.wait.block.empty() && io.adds.size() == 1);
	value(partial(0, 1), { 4 });
	CHECK(io.adds.size() == 1);
	pull({ partial(0, 0) });
	CHECK(io.out.size() == 1 && value_name(io.out[0].second.h) == partial(0, 0) && io.out[0].second.data[0] == 3);
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing.allreduce == -1 && c.computing.adding == -1 && c.computing.allreduces_done == 1);
	CHECK(c.kept.vals.count(sum(0)) && !c.kept.vals.count(partial(0, 0)) && !c.kept.vals.count(partial(0, 1)) && c.kept.vals.size() == 1);
	// pulled both partial sums: the sum, once
	pull({ partial(0, 0), partial(0, 1) });
	CHECK(io.out.size() == 1 && value_name(io.out[0].second.h) == sum(0) && io.out[0].second.data[0] == 7);
	CHECK(n.counts.answered == 3 && n.counts.rule_l_times == 0);
	// a partial sum of an all-reduce that has its sum is not taken again
	value(partial(0, 1), { 4 });
	CHECK(c.kept.vals.size() == 1);
	// before their all-reduce: the next all-reduce's partial sum is taken whatever its size, the ones beyond while
	// there is room (1 KB here)
	value(partial(1, 1), std::vector<char>(4000, 1));
	CHECK(c.kept.vals.count(partial(1, 1)));
	value(partial(2, 1), std::vector<char>(2000, 1));
	CHECK(!c.kept.vals.count(partial(2, 1)));
	value(partial(2, 1), std::vector<char>(500, 1));
	CHECK(c.kept.vals.count(partial(2, 1)));
	value(partial(3, 1), std::vector<char>(600, 1));
	CHECK(!c.kept.vals.count(partial(3, 1)));
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 1, std::vector<char>(4000, 1));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 2 && io.sums[1][0] == 2 && c.computing.allreduces_done == 2);
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 2, std::vector<char>(500, 2));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 3 && io.sums[2][0] == 3 && c.computing.allreduces_done == 3);
	// waiting at an all-reduce, given the sum by a node that has it: the compute side goes on
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 3, { 9 });
	CHECK(c.computing.allreduce == 3 && io.sums.size() == 3);
	value(sum(3), { 42, 0, 0, 0, 0, 0, 0, 0 });
	CHECK(io.sums.size() == 4 && io.sums[3][0] == 42 && c.computing.allreduce == -1);
	CHECK(c.kept.vals.size() == 4 && c.kept.vals.count(sum(3)) && c.kept.vals.at(sum(3)).mine);
	// the step's end: what the stage hands on is kept with the sums
	auto done = [&](int32_t step) {
		Done d;
		d.hidden = { 1, 2, 3 };
		n.done(++t, n.load_epoch, 1, c.state.version, step, std::move(d));
	};
	done(0);
	CHECK(c.state.done == 0 && c.kept.vals.size() == 5 && c.kept.vals.count(hidden(0)) && c.computing.on && c.computing.step == 1);
	// What it made stays while a node at the front of a shard can need it: until the last stage is
	// steps_kept steps beyond it (2 here; the prompt's chunk: chunks_kept, 1). How far the last stage
	// is comes with every value. Its own progress drops nothing.
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 1, 0, { 1 });
	value(partial(0, 1, 1), { 1 });
	io.give_sums(n, ++t);
	done(1);
	done(2);
	done(3);
	CHECK(c.kept.vals.size() == 9 && c.computing.on && c.computing.step == 4 && n.top(c) == -1);
	value(partial(0, 1, 4), { 1 }, 1);		// the last stage has done step 1: the chunk (step 0) goes
	n.tick(++t);
	CHECK(n.top(c) == 1 && c.kept.vals.size() == 5 && !c.kept.vals.count(hidden(0)) && c.kept.vals.count(sum(0, 1)) && c.kept.vals.count(hidden(1)));
	value(partial(1, 1, 4), { 1 }, 3);		// step 3: what was made at step 1 goes
	n.tick(++t);
	CHECK(c.kept.vals.size() == 4 && !c.kept.vals.count(sum(0, 1)) && !c.kept.vals.count(hidden(1)) && c.kept.vals.count(hidden(2)) && c.kept.vals.count(hidden(3)));
	// pulled a partial sum of a step whose values are gone: its record, with the name
	pull({ partial(0, 0, 1) });
	CHECK(io.out.size() == 1 && io.out[0].second.h.type == K_RECORD && why_of(io.out[0].second) == REC_NO);
	CHECK(n.counts.said_no == 1 && n.counts.answered == 3);
	// a partial sum of a step done is not taken
	value(partial(0, 1, 3), { 1 });
	CHECK(c.kept.vals.size() == 4);
	// Node 0, of the same shard, says it can go on: it pushes, not this node. What it made pulled
	// late, this node pushes too for two poll periods (rule L): counted apart. (The late pull above
	// made it push too until 2 s after it.)
	t += 3000000000ULL;
	{
		Record r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		r.requests = { Said{ 1, make_attempt(1, -1), 3, true } };
		n.message(++t, record_msg(r, 0));
	}
	const NodeProtocol::Counts was = n.counts;
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 4, 0, { 5 });
	CHECK(n.counts.pushed == was.pushed);
	t += 1000000000ULL;
	pull({ hidden(3) });
	CHECK(io.out.size() == 1 && n.counts.answered == was.answered + 1 && n.counts.rule_l_times == was.rule_l_times + 1);
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 4, 1, { 6 });
	CHECK(n.counts.pushed == was.pushed + 1 && n.counts.pushed_rule_l == was.pushed_rule_l + 1 &&
	      n.counts.pushed_rule_l_bytes == was.pushed_rule_l_bytes + 1);
	CHECK(!io.logged("WRONG"));
}

// M50: a value made long ago is pulled as soon as it is waited for; one at the front after the
// wait. Node 8 on shard 2 (stage 1 of three, with shard 3); node 0 on shard 0 makes its input, node 3
// on shard 3 the other partial sum of each all-reduce.
static void test_made_pulled_at_once()
{
	Layout lay = layout_of(3, 2, 12, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 8, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int shard, int32_t done) {
		Record r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { Said{ 1, make_attempt(1, -1), done, true } };
		Msg m = record_msg(r, x);
		n.message(++t, std::move(m));
	};
	auto value = [&](int from, Name nm, std::vector<char> d, int32_t pos) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.pos = pos;
		m.h.T = 1;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto hidden_in = [&](int32_t step) {	// stage 0's output of a step: M, last, the token, the bytes
		Writer w;
		w.put<int32_t>(1);
		w.put<int32_t>(7);
		w.put<int32_t>(5);
		w.put<int32_t>(0);
		value(0, Name{ V_HIDDEN, 0, 0, step }, w.d, step);
	};
	// pulled that name now, and from whom
	auto pulled = [&](Name nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<Name> names;
			if (m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done = [&](int32_t step) {
		Done d;
		d.hidden = { 1 };
		n.done(++t, n.load_epoch, 1, n.requests.at(1).state.version, step, std::move(d));
	};
	told(0, 0, -1);
	told(3, 3, -1);
	hidden_in(0);
	RequestState &c = n.requests.at(1);
	CHECK(c.computing.on && c.computing.step == 0);
	// at the front: the other shard's partial sum is on its way; not pulled before the wait
	io.out.clear();
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(Name{ V_PARTIAL, 0, 3, 0 }).empty());
	// node 3 says it has done step 2: the partial sum was made; pulled at the next tick, not after the wait
	CHECK(n.counts.pulls == 0 && n.counts.pulls_at_once == 0);
	told(3, 3, 2);
	n.tick(t += 10 * MS);
	CHECK(pulled(Name{ V_PARTIAL, 0, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts.pulls == 1 && n.counts.pulls_at_once == 1 && n.counts.pulled_partials == 1 && n.counts.pulled_inputs == 0);
	value(3, Name{ V_PARTIAL, 0, 3, 0 }, { 4 }, 0);
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && c.computing.allreduces_done == 1);
	// the next all-reduce: pulled at once, as the partial sum goes out
	io.out.clear();
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 1, { 3 });
	CHECK(pulled(Name{ V_PARTIAL, 1, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts.pulls_at_once == 2 && n.counts.pulled_partials == 2);
	value(3, Name{ V_PARTIAL, 1, 3, 0 }, { 4 }, 0);
	// the step done: the next one's input, made long ago, pulled at once from the node that makes it
	io.out.clear();
	done(0);
	CHECK(!c.computing.on && pulled(Name{ V_HIDDEN, 0, 0, 1 }) == std::set<int>{ 0 });
	CHECK(n.counts.pulls_at_once == 3 && n.counts.pulled_inputs == 1 && n.counts.pulled_partials == 2);
	hidden_in(1);
	done(1);
	hidden_in(2);
	io.out.clear();
	done(2);
	// step 3 is beyond what anyone said: its input is waited for
	CHECK(c.state.done == 2 && pulled(Name{ V_HIDDEN, 0, 0, 3 }).empty());
	n.tick(t += 10 * MS);
	CHECK(pulled(Name{ V_HIDDEN, 0, 0, 3 }).empty());
	const NodeProtocol::Counts was = n.counts;
	n.tick(t += lay.ns(lay.set.wait_in_ms) + 30 * MS);
	CHECK(pulled(Name{ V_HIDDEN, 0, 0, 3 }) == std::set<int>{ 0 });
	CHECK(n.counts.pulls == was.pulls + 1 && n.counts.pulled_inputs == was.pulled_inputs + 1 &&
	      n.counts.pulls_at_once == was.pulls_at_once);	// after the wait, not at once
	CHECK(!io.logged("WRONG"));

	// A token too: node 4 on shard 0 (stage 0 of two), node 2 on shard 2 makes the tokens.
	Layout lay2 = layout_of(2, 2, 8, 2, 0);
	lay2.set.guard = false;
	FakeIo io2;
	NodeProtocol n2(lay2, 4, io2);
	n2.start(1 * S, 1, lay2.stores[4]);
	n2.loaded(1 * S + 1, n2.load_epoch, true);
	t = 2 * S;
	auto told2 = [&](int x, int shard, int32_t done_) {
		Record r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { Said{ 1, make_attempt(1, -1), done_, true } };
		Msg m = record_msg(r, x);
		n2.message(++t, std::move(m));
	};
	auto pulled2 = [&](Name nm) {
		std::set<int> to;
		for (const auto &[x, m] : io2.out) {
			std::vector<Name> names;
			if (m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done2 = [&](int32_t step) {
		Done d;
		d.hidden = { 1 };
		n2.done(++t, n2.load_epoch, 1, n2.requests.at(1).state.version, step, std::move(d));
	};
	told2(2, 2, -1);
	Request q;		// a prompt of one token (step 0), then a token a step
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_attempt(1, -1), 8);
	n2.message(++t, std::move(rq));
	RequestState &c2 = n2.requests.at(1);
	CHECK(c2.computing.on && c2.computing.step == 0);
	io2.out.clear();
	done2(0);
	n2.tick(t += 10 * MS);
	CHECK(!c2.computing.on && pulled2(Name{ V_TOKEN, 0, 0, 0 }).empty());
	told2(2, 2, 2);		// the last stage has done step 2: token 0 was made
	n2.tick(t += 10 * MS);
	CHECK(pulled2(Name{ V_TOKEN, 0, 0, 0 }) == (std::set<int>{ 2, 8 }));	// a token's clients have it too
	Msg tk = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(tk.h, Name{ V_TOKEN, 0, 0, 0 });
	tk.h.attempt = make_attempt(1, -1);
	tk.h.aux2 = 1;
	tk.h.src = 2;
	tk.data.resize(4);
	const int32_t tok0 = 9;
	memcpy(tk.data.data(), &tok0, 4);
	n2.message(++t, std::move(tk));
	CHECK(c2.computing.on && c2.computing.step == 1);
	io2.out.clear();
	done2(1);		// token 1 was made too: pulled at once
	CHECK(pulled2(Name{ V_TOKEN, 0, 0, 1 }) == (std::set<int>{ 2, 8 }));
	CHECK(!io2.logged("WRONG"));
}

// M45: the client's common checkpoint, told in its poll; a recomputation from it, or from the empty state
// when the checkpoints of the common checkpoint it told are no longer all heard of
static void test_checkpoints_client()
{
	{
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {	// every shard's checkpoint at step 0; at step 8 shards 0, 1, 2 only
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointSaid{ 1, n, 8 });
		}
		who[5].checkpoints = { CheckpointSaid{ 2, 3, 8 } };	// another request's
		s.period(2 * S, who);
		CHECK(s.c.common == 0);
		s.period(3 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0);
		who[7].checkpoints = { CheckpointSaid{ 1, 3, 8 } };	// shard 3's on its other node does as well
		s.period(4 * S, who);
		CHECK(s.c.common == 8 && s.c.counts.recomputations.empty());
		who[2] = s.rec(2, false);
		who[2].checkpoints = { CheckpointSaid{ 1, 2, 0 }, CheckpointSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false);
		s.period(5 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, 8) && s.net.logged("attempt 2 from step 8"));
	}
	{
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == 8);
		// shard 3's checkpoint at step 8 is no longer heard of; its checkpoint at step 0 is, but the nodes that
		// heard of the common checkpoint at step 8 may have dropped theirs
		who[3].checkpoints = { CheckpointSaid{ 1, 3, 0 } };
		who[2] = s.rec(2, false);
		who[2].checkpoints = { CheckpointSaid{ 1, 2, 0 }, CheckpointSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false);
		s.period(3 * S, who);
		// M48: the common checkpoint belongs to an attempt: the new one's is its start
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, -1) && s.c.common == -1);
		s.period(4 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == -1 && p->second.h.attempt == make_attempt(2, -1));
	}
	{	// another client's attempt, followed: its common checkpoint is that attempt's start, and so is the one
		// told in the polls (M48); one told above it would have the nodes drop the checkpoint the attempt
		// starts from
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == 8 && s.c.told == 8);
		s.period(3 * S, s.all(make_attempt(2, 0)));
		CHECK(s.c.attempt == make_attempt(2, 0) && s.c.common == 0 && s.c.told == 8 && s.c.counts.recomputations.empty());
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0 && p->second.h.attempt == make_attempt(2, 0));
		// one from a step beyond the greatest told: told in the polls, it is the greatest told
		s.period(4 * S, s.all(make_attempt(3, 16)));
		CHECK(s.c.attempt == make_attempt(3, 16) && s.c.common == 16 && s.c.told == 16);
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 16);
	}
	// P1: a checkpoint counts only on a node the shard's nodes pull it from: on the shard, or storing it
	// (nodes n stores shards n mod 4 and n + 1 mod 4). Node 5 is on shard 1 and stores 1 and 2: shard 3's
	// checkpoint it says it has (it was on shard 3 and left) is not counted; on shard 3 it is; so is node 6's,
	// which stores shard 3 from shard 2
	for (int k = 0; k < 3; k++) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointSaid{ 1, n, 8 });
		}
		const int by = k == 2 ? 6 : 5;
		who[by].checkpoints = { CheckpointSaid{ 1, 3, 8 } };
		if (k == 1)
			who[5].shard = 3;
		s.period(2 * S, who);
		CHECK(s.c.common == (k == 0 ? 0 : 8));
	}
	{	// no checkpoints in the settings: none counted
		Scene s;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == -1);
	}
}

// P1: a node keeps a checkpoint only while the shard's nodes would pull it from it: on the shard or storing
// it. Moved off a shard it does not store, it drops that shard's checkpoints; off one it stores, it keeps them.
static void test_checkpoints_leave()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	auto checkpoint = [&](uint64_t t, int from, int q, int32_t step) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto has = [&](int q, int32_t step) { return n.checkpoints.count(1) && n.checkpoints.at(1).count({ q, step }); };
	checkpoint(2 * S, 1, 1, 2);	// it stores shard 1
	checkpoint(2 * S, 0, 0, 4);	// its shard
	CHECK(has(1, 2) && has(0, 4) && io.flash.size() == 2);
	n.message(3 * S, assign_msg(2, n.record_version, 8, {}));	// to shard 2, which it does not store by the layout
	n.loaded(3 * S + 1, n.load_epoch, true);
	n.stored(3 * S + 2, 2);		// its storage holds shard 2 now, fetched: no node pulls shard 2's checkpoints from it
	CHECK(n.shard == 2 && has(1, 2) && has(0, 4) && io.drops == 0);	// it stores shards 0 and 1 still
	checkpoint(4 * S, 6, 2, 6);	// its shard's, now
	CHECK(has(2, 6) && io.flash.size() == 3);
	n.message(5 * S, assign_msg(3, n.record_version, 8, {}));	// to shard 3: off shard 2, which it does not store
	n.loaded(5 * S + 1, n.load_epoch, true);
	CHECK(n.shard == 3 && !has(2, 6) && has(1, 2) && has(0, 4) && io.drops == 1 && io.flash.size() == 2);
	checkpoint(6 * S, 6, 2, 8);	// shard 2's: neither on it nor storing it, it keeps none
	CHECK(!has(2, 8) && io.flash.size() == 2);
	// a client's poll is answered with the checkpoints it keeps
	Msg pm = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	pm.h.attempt = make_attempt(1, -1);
	pm.h.src = 8;
	pm.h.step = 1;
	pm.h.pos = -1;
	io.out.clear();
	n.message(7 * S, std::move(pm));
	Record rec;
	std::vector<Name> names;
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.shard == 3 && rec.checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 4 }, { 1, 1, 2 } }));
	n.message(8 * S, assign_msg(0, n.record_version, 8, {}));	// back home: off shard 3, which it does not store
	n.loaded(8 * S + 1, n.load_epoch, true);
	CHECK(n.shard == 0 && has(1, 2) && has(0, 4) && io.drops == 1);
	CHECK(!io.logged("WRONG"));
}

// P3: a client's poll that says it has every token: the node lets the request go (its state, values and
// checkpoints), says nothing more of it in its record, keeps its tokens and answers a pull of one, and does
// nothing more for it (a later attempt, its ticks)
static void test_request_over()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0, of stage 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	q.have = { 70, 71 };
	const uint64_t r1 = make_attempt(1, -1);
	n.message(2 * S, request_msg(q, r1, 8));
	RequestState &c = n.requests.at(1);
	CHECK(c.state.held && c.computing.on && c.kept.ys.size() == 2 && io.jobs.size() == 1);
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 22;
	sv.tokens = { { 0, 70 }, { 1, 71 }, { 2, 72 } };
	sv.blob = std::vector<char>(8, 2);
	Msg cp = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
	cp.h.attempt = r1;
	cp.h.src = 0;
	cp.h.to = 0;
	cp.h.step = 2;
	cp.data = pack_snapshot(sv);
	n.message(2 * S + 1, std::move(cp));
	CHECK(io.flash.size() == 1 && n.checkpoints.count(1));
	auto poll = [&](uint64_t t, uint16_t flags) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = r1;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = -1;
		m.h.flags = flags;
		io.out.clear();
		n.message(t, std::move(m));
	};
	Record rec;
	std::vector<Name> names;
	poll(3 * S, 0);
	CHECK(!c.over && io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names) && rec.requests.size() == 1);
	poll(4 * S, POLL_DONE);
	CHECK(c.over && !c.state.held && !c.computing.on && c.kept.vals.empty() && c.kept.ys.size() == 2);
	CHECK(!n.checkpoints.count(1) && io.drops == 1 && io.logged("request 1 is over"));
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names) && rec.requests.empty() && rec.checkpoints.empty());
	// nothing more is done for it: a later attempt, a checkpoint, a value, a state given are not taken; its ticks
	// ask nobody for anything (a node without its state asks for one: state transfer)
	const size_t jobs = io.jobs.size();
	io.out.clear();
	n.message(5 * S, request_msg(q, make_attempt(2, -1), 8));
	CHECK(c.attempt == r1 && !c.state.held && io.jobs.size() == jobs);
	Msg cp2 = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
	cp2.h.attempt = r1;
	cp2.h.src = 0;
	cp2.h.to = 0;
	cp2.h.step = 2;
	cp2.data = pack_snapshot(sv);
	n.message(5 * S + 1, std::move(cp2));
	CHECK(!n.checkpoints.count(1) && io.flash.empty());
	Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 3, 1);
	set_name(v.h, Name{ V_PARTIAL, 0, 1, 3 });
	v.h.attempt = r1;
	v.h.src = 5;
	v.data = std::vector<char>(8, 1);
	n.message(5 * S + 2, std::move(v));
	CHECK(c.kept.vals.empty());
	sv.n_past = 23;
	n.message(5 * S + 3, state_from(0, 0, r1, 3, sv));
	CHECK(!c.state.held);
	Record r0;	// node 0, ready on shard 0: a node to ask for the state
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	n.message(5 * S + 4, record_msg(r0, 0));
	bool has0 = false;
	for (int x : n.directory.holders(0))
		has0 = has0 || x == 0;
	CHECK(has0);
	n.tick(6 * S);
	n.tick(7 * S);
	n.tick(9 * S);
	int asked = 0;
	for (const auto &[to, m] : io.out)
		asked += m.h.req_id == 1 && m.h.type != K_RECORD;
	CHECK(io.jobs.size() == jobs && !c.state.held && c.over && asked == 0);
	// a pull of a token it keeps is answered
	Msg pm = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	pm.h.attempt = r1;
	pm.h.src = 8;
	const int32_t first = c.kept.ys.begin()->first;
	pm.data = pack_names({ Name{ V_TOKEN, 0, 0, first } });
	io.out.clear();
	n.message(10 * S, std::move(pm));
	CHECK(io.out.size() == 1 && io.out[0].first == 8 && value_name(io.out[0].second.h) == (Name{ V_TOKEN, 0, 0, first }));
	CHECK(!io.logged("WRONG"));
}

// M45, a node: it keeps the checkpoints of the shards it stores; tells them in answer to a
// poll; drops those older than the common checkpoint it hears; starts an attempt from its own checkpoint; pulls
// one it has not (its record says usable meanwhile); finds a dead end when every node there that
// can hold it says it has not
// M46: a node of stage 0 has at most n_pre requests in their prompt at once; in the order of the
// requests' keys; it gives one back to an earlier one, unless that one is through step 0 somewhere;
// one heard to be through step 0 is taken up again whatever the limit.
static void test_admit()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.n_pre = 1;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0, stage 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	CHECK(n.ready && n.shard == 0 && lay.stage(0) == 0 && lay.last_stage(2));
	const uint64_t r1 = make_attempt(1, -1);
	auto request = [&](uint64_t t, uint32_t req_id, uint64_t key) {
		Request q;
		q.key = key;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		Msg m = request_msg(q, r1, 8, req_id);
		n.message(t, std::move(m));
	};
	std::map<int, uint32_t> counter;
	auto record = [&](uint64_t t, int from, int32_t shard, uint32_t req_id, int32_t done) {
		Record r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter[from];
		r.requests = { Said{ req_id, r1, done, true } };
		Msg m = record_msg(r, from);
		n.message(t, std::move(m));
	};
	auto ticks = [&](uint64_t from, uint64_t to) {
		for (uint64_t t = from; t < to; t += n.tick_ns())
			n.tick(t);
	};
	auto started = [&](uint32_t req_id) {
		int k = 0;
		for (const auto &[c, i] : io.jobs)
			k += c == req_id && i == 0;
		return k;
	};
	request(2 * S, 2, 200);
	CHECK(started(2) == 1 && n.holds(n.requests.at(2)));
	request(2 * S + 1, 3, 300);		// full
	ticks(2 * S + 2, 3 * S);
	CHECK(started(3) == 0 && n.waits(n.requests.at(3)));
	// an earlier one: request 2 is given back (its step 0 is not done, and not heard done)
	request(3 * S, 1, 100);
	ticks(3 * S + 1, 4 * S);
	const RequestState &c1 = n.requests.at(1), &c2 = n.requests.at(2);
	CHECK(started(1) == 1 && io.logged("gives back request 2 for 1"));
	CHECK(!c2.computing.on && c2.state.held && c2.state.done == -1 && n.waits(c2) && started(3) == 0);
	// node 5, of shard 1, has done step 0 of request 2 with this shard's partial sum: it is taken up again
	record(4 * S, 5, 1, 2, 0);
	ticks(4 * S + 1, 5 * S);
	CHECK(n.passed(c2) && started(2) == 2 && n.holds(c1) && n.holds(c2) && started(3) == 0);
	// an earlier one again: it holds two, so giving one back makes no room; it waits
	request(5 * S, 0, 50);
	ticks(5 * S + 1, 6 * S);
	CHECK(started(0) == 0 && n.holds(c1) && n.holds(c2) && n.waits(n.requests.at(0)));
	// node 6, of the last stage, has done the prompt's last step (step 0) of 2: not through its prompt
	// yet, the values of that step are still kept
	record(6 * S - S / 2, 6, 2, 2, 0);
	ticks(6 * S - S / 2 + 1, 6 * S);
	CHECK(!n.finished(c2) && started(0) == 0);
	// it has done step 1: through; now this node holds one, and gives back 1 (not through step 0), not 2
	record(6 * S, 6, 2, 2, 1);
	ticks(6 * S + 1, 7 * S);
	CHECK(n.finished(c2) && io.logged("gives back request 1 for 0") && started(0) == 1 && started(3) == 0);
	record(7 * S, 6, 2, 0, 1);	// 0 through its prompt: 1 again, 3 after it
	ticks(7 * S + 1, 8 * S);
	CHECK(started(1) == 2 && started(3) == 0);
	record(8 * S, 6, 2, 1, 1);
	ticks(8 * S + 1, 9 * S);
	CHECK(started(3) == 1);
}

// M48: a node's common checkpoint belongs to an attempt: a new attempt's is its start; a late poll of an older
// attempt neither raises it nor drops a checkpoint
static void test_common_attempt()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	auto checkpoint = [&](uint64_t t, int q, int32_t step, uint64_t attempt) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 1;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_attempt(1, -1), r2 = make_attempt(2, -1);
	poll(2 * S, r1, 4);
	CHECK(n.requests.at(1).checkpoints.common == 4 && n.fetch_step(n.requests.at(1)) == 4);
	poll(3 * S, r2, -1);
	const RequestState &c = n.requests.at(1);
	CHECK(c.attempt == r2 && c.checkpoints.common == -1 && n.fetch_step(c) == -1 && c.state.held && c.state.done == -1);
	checkpoint(4 * S, 1, 2, r2);
	CHECK(n.checkpoints.at(1).count({ 1, 2 }));
	poll(5 * S, r1, 4);		// late, of attempt 1
	CHECK(c.checkpoints.common == -1 && n.checkpoints.at(1).count({ 1, 2 }));
	poll(6 * S, r2, 2);
	CHECK(c.checkpoints.common == 2 && n.checkpoints.at(1).count({ 1, 2 }));
}

// M47: a node asks a node through others when it has not heard from it directly for two poll
// periods; what others passed on from it does not count (it says the other hears them, not that it
// hears this node). One not heard from at all for gone_ms is asked through others every four
// periods only. With relay_direct off (and P8's relay_heard): as before (any message heard; every period).
static void test_relay_direct()
{
	for (bool direct : { true, false }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.relay_direct = lay.set.relay_heard = direct;
		FakeIo io;
		NodeProtocol n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		auto from = [&](uint64_t t, int x, int via) {	// node x hears this node (P8)
			Record r;
			r.shard = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x, 0);
			m.h.flags |= HEARD;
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
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.data = pack_names({ Name{ V_PARTIAL, 0, 1, 3 } });
			n.ask_to(1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == 1 && (to == 2 || to == 3));
				straight = straight || (m.h.type == K_PULL && to == 1);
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
		CHECK(n.there(1) && n.directory[1].heard == 6 * S + 1);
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

// X15: a question to a client goes through others as one to a node does. A node that hears a client only
// through other nodes asks it through others too (a node of stage 0 cut from the client pulls the
// request); a client not heard of for Settings::expire_s is forgotten.
static void test_relay_client()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io;
	NodeProtocol n(lay, 4, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	const int cl = lay.N;	// the client
	auto poll = [&](uint64_t t, int via) {	// a poll from the client, directly or through `via`
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, -1, 0);
		m.h.src = cl;
		if (via >= 0) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = via;
			w.h.pos = 4;
			w.data = pack_inner(m);
			n.message(t, std::move(w));
		} else
			n.message(t, std::move(m));
	};
	auto node = [&](uint64_t t, int x) {
		Record r;
		r.shard = lay.home(x);
		r.ready = true;
		n.message(t, record_msg(r, x, 0));
	};
	auto relayed = [&](uint64_t t) {	// asks the client for the request at t: through others too?
		io.out.clear();
		n.now = t;
		Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		q.data = pack_names({ Name{ V_REQ, 0, 0, 0 } });
		n.ask_to(cl, std::move(q));
		bool through = false, straight = false;
		for (const auto &[to, m] : io.out) {
			through = through || (m.h.type == K_RELAY && m.h.pos == cl && (to == 2 || to == 3));
			straight = straight || (m.h.type == K_PULL && to == cl);
		}
		CHECK(straight);
		return through;
	};
	// nodes 2 and 3 heard directly every second; the client directly at 2 s, then only through node 2
	poll(2 * S, -1);
	for (uint64_t t = 2; t <= 6; t++) {
		node(t * S, 2);
		node(t * S, 3);
		if (t > 2)
			poll(t * S + 1, 2);
	}
	CHECK(n.client_links.count(cl) && n.client_links[cl].direct == 2 * S && n.client_links[cl].heard == 6 * S + 1);
	CHECK(!relayed(3 * S + 2));	// heard directly a period ago
	CHECK(relayed(6 * S + 2));	// directly four periods ago, through 2 since
	// heard directly again: directly only
	poll(7 * S, -1);
	CHECK(!relayed(7 * S + 2));
	// not heard of for expire_s: forgotten at the next period
	const uint64_t later = 7 * S + (uint64_t)(lay.set.expire_s * 1e9);
	n.tick(later);
	CHECK(n.client_links.count(cl));
	n.tick(later + 2 * S);
	CHECK(!n.client_links.count(cl));
}

// P8: that a node is heard directly says nothing of whether it hears this one. A node asks another through
// others too when what it sent it directly for two poll periods has not been heard, as far as the other said
// (HEARD in what it sent directly; what others pass on from it does not count). What a node sends to a node or
// a client says whether it heard that one directly within two periods; HEARD is taken off a message before
// anything looks at its flags. With relay_heard off: as before (M47).
static void test_relay_heard()
{
	for (bool on : { true, false }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.relay_heard = on;
		FakeIo io;
		NodeProtocol n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		auto from = [&](uint64_t t, int x, bool heard_you, int via) {	// a record of node x, through via (-1: directly)
			Record r;
			r.shard = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x, 0);
			if (heard_you)
				m.h.flags |= HEARD;
			if (via >= 0) {
				Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
				w.h.src = via;
				w.h.pos = 4;
				w.h.flags = HEARD;	// node via hears this node
				w.data = pack_inner(m);
				n.message(t, std::move(w));
			} else
				n.message(t, std::move(m));
		};
		bool heard = false, heard_relays = true;	// what the question said: heard node 1, ... the relays
		auto relayed = [&](uint64_t t) {	// asks node 1 at t: sent through others too?
			io.out.clear();
			n.now = t;
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.data = pack_names({ Name{ V_PARTIAL, 0, 1, 3 } });
			n.ask_to(1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out)
				if (m.h.type == K_RELAY && m.h.pos == 1 && (to == 2 || to == 3)) {
					through = true;
					heard_relays = heard_relays && (m.h.flags & HEARD);
				} else if (m.h.type == K_PULL && to == 1) {
					straight = true;
					heard = (m.h.flags & HEARD) != 0;
				}
			CHECK(straight);
			return through;
		};
		for (int x : { 1, 2, 3 })
			from(2 * S, x, true, -1);
		CHECK(n.directory[1].unheard == 0);
		CHECK(!relayed(2 * S + 2) && heard && n.directory[1].unheard == 2 * S + 2);
		// from 3 s on node 1 is heard directly every second, but it does not hear this node, and says so
		for (uint64_t t = 3; t <= 5; t++) {
			for (int x : { 2, 3 })
				from(t * S, x, true, -1);
			from(t * S, 1, false, -1);
			if (t == 4)
				CHECK(!relayed(4 * S + 2));	// two periods after the first message to it: not past them
		}
		CHECK(n.directory[1].unheard == 2 * S + 2 && n.directory[1].direct == 5 * S);
		CHECK(relayed(5 * S + 2) == on && heard);	// past them: through others too, while heard directly
		// node 1 says it heard this node: directly only
		from(6 * S, 1, true, -1);
		CHECK(n.directory[1].unheard == 0 && !relayed(6 * S + 2) && n.directory[1].unheard == 6 * S + 2);
		// what node 2 passes on from node 1, saying it heard this node, does not count
		for (uint64_t t = 7; t <= 9; t++) {
			from(t * S, 1, false, -1);
			from(t * S + 1, 1, true, 2);
		}
		CHECK(n.directory[1].unheard == 6 * S + 2 && n.directory[1].direct == 9 * S);
		CHECK(relayed(9 * S + 2) == on && heard_relays);
		// to a node heard directly within two periods (2, at 9 s + 1, as the relay): HEARD; not (3, at 5 s)
		io.out.clear();
		n.now = 9 * S + 3;
		n.to(2, make_msg((uint16_t)K_PULL, 1, 0, 0, 0), false);
		n.to(3, make_msg((uint16_t)K_PULL, 1, 0, 0, 0), false);
		CHECK(io.out.size() == 2 && (io.out[0].second.h.flags & HEARD) && !(io.out[1].second.h.flags & HEARD));
		// a pull that came directly from node 1, which does not say it hears this node: the answer (not here) goes
		// directly and through others too; from node 2, which says so, directly only
		auto pulled = [&](uint64_t t, int x) {	// x pulls directly at t: answers to x, directly and through others
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.h.src = x;
			q.h.flags = x == 2 ? HEARD : 0;
			q.data = pack_names({ Name{ V_PARTIAL, 0, 1, 3 } });
			io.out.clear();
			n.message(t, std::move(q));
			std::pair<int, int> k{ 0, 0 };
			for (const auto &[to, m] : io.out) {
				k.first += to == x && m.h.type == K_RECORD;
				k.second += m.h.type == K_RELAY && m.h.pos == x;
			}
			return k;
		};
		CHECK(pulled(9 * S + 4, 1) == std::make_pair(1, on ? 1 : 0));
		CHECK(pulled(9 * S + 5, 2) == std::make_pair(1, 0));
		// a client: its poll heard directly, the answer says so; two periods later, not
		Msg poll = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		poll.h.src = 8;
		poll.h.step = 1;
		io.out.clear();
		n.message(10 * S, std::move(poll));
		CHECK(io.out.size() == 1 && io.out[0].first == 8 && why_of(io.out[0].second) == REC_POLL &&
		      (io.out[0].second.h.flags & HEARD));
		io.out.clear();
		n.now = 12 * S + 1;
		n.to(8, make_msg((uint16_t)K_VALUE, 1, 0, 0, 0), false);
		CHECK(io.out.size() == 1 && !(io.out[0].second.h.flags & HEARD));
		// HEARD is taken off before the flags are looked at: records passed on, with it, are taken as such
		Msg of = passed_on_msg({ { 6, 2, true, (uint64_t)5 << 32 } }, 2);
		of.h.flags |= HEARD;
		n.message(13 * S, std::move(of));
		CHECK(n.version_of(6) == (uint64_t)5 << 32 && n.directory[6].shard == 2);
	}
}

// The compute side's and the storage's answers (node.h): a sum that cannot be made, a state the
// compute side lost, late answers, a checkpoint not kept; the whole state given to a node of the shard; a
// request too long for the nodes' memory.
static void test_contract()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.ctx = 40;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0: stage 0, with shard 1; node 0 is on shard 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	uint64_t t = 2 * S;
	auto request = [&](int m, int n_gen) {
		Request q;
		q.n_gen = n_gen;
		q.prompt.assign(m, 5);
		Msg rq = request_msg(q, make_attempt(1, -1), 8);
		n.message(++t, std::move(rq));
	};
	// 36 prompt tokens and 6 to generate need 41 positions: not taken, said once
	request(36, 6);
	request(36, 6);
	CHECK(n.requests.count(1) && !n.requests.at(1).known.has_req && n.requests.at(1).known.too_long && io.jobs.empty());
	int said = 0;
	for (const std::string &l : io.lines)
		said += l.find("do not fit") != std::string::npos;
	CHECK(said == 1);
	n.requests.erase(1);
	request(36, 5);		// 40: taken
	RequestState &c = n.requests.at(1);
	CHECK(c.known.has_req && c.computing.on && c.computing.step == 0);
	auto value = [&](Name nm, std::vector<char> d) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	const Name mine{ V_PARTIAL, 0, 0, 0 }, other{ V_PARTIAL, 0, 1, 0 };
	// partial sums that do not add up (of two sizes): said, the other shard's goes and is waited for again, its own
	// stays; none given to the compute side
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3 });
	value(other, { 4, 4 });
	CHECK(io.logged("do not add up") && io.adds.empty() && c.computing.allreduce == 0 && c.kept.vals.count(mine) && !c.kept.vals.count(other));
	CHECK(c.kept.vals.at(mine).data == std::vector<char>{ 3 });
	CHECK(c.wait.block == std::vector<Name>{ other });
	value(other, { 4 });
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing.allreduce == -1);
	// a sum given back again, or of the state before: nothing changes
	io.adds.back().sum = { 9 };
	io.to_give = { io.adds.back() };
	io.give_sums(n, ++t);
	io.adds.back().state_version--;
	io.adds.back().allreduce = 1;
	io.to_give = { io.adds.back() };
	io.give_sums(n, ++t);
	CHECK(c.computing.allreduces_done == 1 && c.kept.vals.size() == 1 && c.kept.vals.begin()->second.data[0] == 7);
	// late answers: of the state before (state version), of the shard before (load epoch)
	n.partial_out(++t, n.load_epoch, 1, c.state.version - 1, 0, 1, { 1 });
	n.partial_out(++t, n.load_epoch - 1, 1, c.state.version, 0, 1, { 1 });
	CHECK(c.computing.allreduce == -1 && c.kept.vals.size() == 1);
	Done d;
	d.hidden = { 1 };
	n.done(++t, n.load_epoch, 1, c.state.version - 1, 0, Done(d));
	n.done(++t, n.load_epoch - 1, 1, c.state.version, 0, Done(d));
	CHECK(c.computing.on && c.state.done == -1);
	n.done(++t, n.load_epoch, 1, c.state.version, 0, Done(d));
	CHECK(c.state.done == 0 && !c.computing.on);	// step 1's input is step 0's token, from the last stage
	n.loaded(++t, n.load_epoch - 1, false);	// a shard load long replaced: nothing
	CHECK(n.ready && n.shard == 0);
	// the whole state asked for by node 0 of its shard: taken between steps, given as a checkpoint is
	Msg rq = make_msg((uint16_t)K_STATE_REQ, 1, (uint32_t)NO_STATE, 0, 0);
	rq.h.attempt = make_attempt(1, -1);
	rq.h.src = 0;
	rq.h.from = 0;
	n.message(++t, std::move(rq));
	CHECK(c.transfer.asked_by.count(0) && io.snapshots == 1 && c.transfer.snapping);
	io.out.clear();
	n.snapshot_ready(++t, n.load_epoch, 1, c.state.version - 1, c.state.n_past, { 9 });	// late: nothing
	CHECK(io.out.empty() && c.transfer.snapping);
	n.snapshot_ready(++t, n.load_epoch, 1, c.state.version, c.state.n_past, { 9, 8 });
	CHECK(!c.transfer.snapping && c.transfer.asked_by.empty() && io.out.size() == 1 && io.out[0].first == 0);
	const Msg &sn = io.out[0].second;
	Snapshot got;
	CHECK(sn.h.type == K_STATE && sn.h.to == 0 && (int32_t)sn.h.step == 0 && unpack_snapshot(sn.data, got));
	CHECK(got.M == c.known.M && got.last == c.known.last && got.n_past == c.state.n_past && got.blob == (std::vector<char>{ 9, 8 }));
	// the compute side lost the state: as if it had none (a late word of it, nothing)
	n.lost(++t, n.load_epoch, 1, c.state.version - 1);
	CHECK(c.state.held);
	const uint32_t g = c.state.version;
	n.lost(++t, n.load_epoch, 1, g);
	CHECK(!c.state.held && !c.computing.on && c.state.version == g + 1 && io.logged("lost its state"));
	Record r0;		// node 0 is ready on shard 0
	r0.shard = 0;
	r0.ready = true;
	r0.version = r0.counter = 1;
	Msg rm = record_msg(r0, 0, 0);
	n.message(++t, std::move(rm));
	io.out.clear();
	n.tick(t + 600 * MS);	// it asks its shard for the whole state
	bool asked = false;
	for (const auto &[x, m] : io.out)
		asked = asked || (m.h.type == K_STATE_REQ && x == 0);
	CHECK(asked);
	// a checkpoint the storage could not keep is not said to be held
	io.flash_full = true;
	n.keep_checkpoint(1, 0, 3, { 1, 2 });
	CHECK(!n.checkpoints.count(1) && io.logged("could not be kept"));
	io.flash_full = false;
	n.keep_checkpoint(1, 0, 3, { 1, 2 });
	CHECK(n.checkpoints.count(1) && n.checkpoints.at(1).count({ 0, 3 }));
	// the client does not start a request that does not fit
	FakeIo cio;
	ClientProtocol big(lay, cio, 8, 2, std::vector<int32_t>(40, 5), 2);
	big.start(1 * S);
	CHECK(!big.on && cio.logged("does not fit"));
	ClientProtocol fits(lay, cio, 8, 3, std::vector<int32_t>(39, 5), 2);
	fits.start(1 * S);
	CHECK(fits.on);
}

// M47, the client's side: it asks a node through others when it has not heard from it directly for
// two periods, and a node that is gone only every four periods. With relay_direct off (and relay_heard): as before.
static void test_client_relay()
{
	for (bool direct : { true, false }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.relay_direct = lay.set.relay_heard = direct;
		FakeIo io;
		ClientProtocol c(lay, io, 8, 1, { 5, 5 }, 4);
		c.start(1 * S);
		auto from = [&](uint64_t t, int x, int via) {	// a record of node x, through via (-1: directly); x hears the client
			Record r;
			r.shard = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x);
			m.h.flags |= HEARD;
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
			Msg q = c.msg(K_PULL);
			q.data = pack_names({ Name{ V_TOKEN, 0, 0, 1 } });
			c.ask_to(1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == 1);
				straight = straight || (m.h.type == K_PULL && to == 1);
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

// P3, the client's side: its polls say it has every token once it has them, not before, nor while held (the
// simulation's, until it has checked the run)
static void test_client_done()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io;
	auto flags = [&](ClientProtocol &c) {
		io.out.clear();
		c.now = 2 * S;
		c.poll();
		std::set<uint16_t> f;
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_POLL)
				f.insert(m.h.flags);
		return f;
	};
	ClientProtocol a(lay, io, 8, 1, { 5, 5 }, 4, { 70, 71 });
	a.start(1 * S);
	CHECK(!a.done() && flags(a) == (std::set<uint16_t>{ 0 }));
	ClientProtocol b(lay, io, 8, 1, { 5, 5 }, 4, { 70, 71, 72, 73 });
	b.start(1 * S);
	CHECK(b.done() && flags(b) == (std::set<uint16_t>{ POLL_DONE }));
	b.simulation.hold_done = true;
	CHECK(flags(b) == (std::set<uint16_t>{ 0 }));
	b.simulation.hold_done = false;
	CHECK(flags(b) == (std::set<uint16_t>{ POLL_DONE }));
	// with its last token it says so at once (not held), and has told it once every node not gone answered since
	for (bool held : { false, true }) {
		ClientProtocol c(lay, io, 8, 1, { 5, 5 }, 4, { 70, 71 });
		c.start(1 * S);
		c.simulation.hold_done = held;
		auto token = [&](uint64_t t, int k) {
			Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 0);
			set_name(m.h, Name{ V_TOKEN, 0, 0, c.M - 1 + k });
			m.h.src = 0;
			m.data.resize(4);
			const int32_t tok = 70 + k;
			memcpy(m.data.data(), &tok, 4);
			io.out.clear();
			c.message(t, std::move(m));
		};
		auto polls_done = [&] {
			int k = 0;
			for (const auto &[to, m] : io.out)
				k += m.h.type == K_POLL && (m.h.flags & POLL_DONE);
			return k;
		};
		token(1 * S + 1, 2);
		CHECK(!c.done() && polls_done() == 0 && c.done_poll == 0);
		token(1 * S + 2, 3);
		CHECK(c.done() && polls_done() == (held ? 0 : lay.N) && c.done_poll == (held ? 0 : c.poll_no) && !c.told_done());
		if (held)
			continue;
		auto answer = [&](uint64_t t, int x, uint32_t poll) {
			Record r;
			r.shard = lay.home(x);
			r.ready = true;
			r.version = 1u << 20;
			Msg m = record_msg(r, x, REC_POLL);
			m.h.step = poll;
			c.message(t, std::move(m));
		};
		for (int x = 0; x < lay.N; x++)
			answer(1 * S + 3, x, x == 5 ? c.done_poll - 1 : c.done_poll);	// node 5 answers an earlier poll
		CHECK(!c.told_done());
		answer(1 * S + 4, 5, c.done_poll);
		CHECK(c.told_done());
	}
}

// P8, the client's side: it asks a node through others too when what it sent it directly for two periods has
// not been heard, as far as the node said; HEARD is taken off before a record's flags are looked at.
// P8 with X15: a node asks a client through others too while the client, heard directly, does not say it hears
// this node; the client says whether it hears a node in what it sends it
static void test_relay_heard_client()
{
	for (bool on : { true, false }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.relay_heard = on;
		FakeIo io;
		NodeProtocol n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		const int cl = lay.N;
		auto poll = [&](uint64_t t, bool heard_you) {	// a poll from the client, directly
			Msg m = make_msg((uint16_t)K_POLL, 1, 0, -1, 0);
			m.h.src = cl;
			if (heard_you)
				m.h.flags |= HEARD;
			n.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// asks the client for the request at t: through others too?
			io.out.clear();
			n.now = t;
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.data = pack_names({ Name{ V_REQ, 0, 0, 0 } });
			n.ask_to(cl, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == cl);
				straight = straight || (m.h.type == K_PULL && to == cl);
			}
			CHECK(straight);
			return through;
		};
		auto nodes = [&](uint64_t t) {	// nodes 2 and 3 heard directly, hearing this node
			for (int x : { 2, 3 }) {
				Record r;
				r.shard = lay.home(x);
				r.ready = true;
				Msg m = record_msg(r, x, 0);
				m.h.flags |= HEARD;
				n.message(t, std::move(m));
			}
		};
		nodes(2 * S);
		poll(2 * S + 1, true);	// answered directly: unheard from then
		CHECK(n.client_links[cl].unheard == 2 * S + 1 && !relayed(2 * S + 2));
		// heard directly every second from 3 s on, but the client does not say it hears this node
		for (uint64_t t = 3; t <= 5; t++) {
			nodes(t * S);
			poll(t * S + 1, false);
		}
		CHECK(n.client_links[cl].direct == 5 * S + 1 && n.client_links[cl].unheard == 2 * S + 1);
		CHECK(relayed(5 * S + 2) == on);
		nodes(6 * S);
		poll(6 * S + 1, true);	// it says it does (the poll's answer starts a new count): directly only
		CHECK(n.client_links[cl].unheard == 6 * S + 1 && !relayed(6 * S + 2));
	}
	// the client's messages say whether it heard the node directly within two periods
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.relay_heard = true;
	FakeIo io;
	ClientProtocol c(lay, io, 8, 1, { 5, 5 }, 4);
	c.start(1 * S);
	Record r;
	r.shard = lay.home(1);
	r.ready = true;
	c.message(2 * S, record_msg(r, 1));
	auto said = [&](uint64_t t) {	// the client's question to node 1 at t says it heard node 1?
		io.out.clear();
		c.now = t;
		Msg q = c.msg(K_PULL);
		q.data = pack_names({ Name{ V_TOKEN, 0, 0, 1 } });
		c.ask_to(1, std::move(q));
		for (const auto &[to, m] : io.out)
			if (to == 1 && m.h.type == K_PULL)
				return (m.h.flags & HEARD) != 0;
		CHECK(false);
		return false;
	};
	CHECK(said(3 * S));
	CHECK(!said(5 * S));
}

static void test_client_relay_heard()
{
	for (bool on : { true, false }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.relay_heard = on;
		FakeIo io;
		ClientProtocol c(lay, io, 8, 1, { 5, 5 }, 4);
		c.start(1 * S);
		auto from = [&](uint64_t t, int x, bool heard_you) {	// a record of node x, directly
			Record r;
			r.shard = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x);
			if (heard_you)
				m.h.flags |= HEARD;
			c.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// asks node 1 at t: through others too?
			io.out.clear();
			c.now = t;
			Msg q = c.msg(K_PULL);
			q.data = pack_names({ Name{ V_TOKEN, 0, 0, 1 } });
			c.ask_to(1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == 1);
				straight = straight || (m.h.type == K_PULL && to == 1);
			}
			CHECK(straight);
			return through;
		};
		for (int x = 0; x < lay.N; x++)
			from(1 * S + 1, x, true);
		CHECK(c.unheard[1] == 0 && !relayed(1 * S + 2) && c.unheard[1] == 1 * S + 2);
		for (uint64_t t = 2; t <= 4; t++) {
			for (int x = 0; x < lay.N; x++)
				from(t * S, x, x != 1);
			if (t == 3)
				CHECK(!relayed(3 * S + 2));	// two periods after the first message to it: not past them
		}
		CHECK(c.unheard[1] == 1 * S + 2 && c.direct[1] == 4 * S && relayed(4 * S + 2) == on);
		// the client's answer to a question that came directly: through others too on the same terms
		auto pulled = [&](uint64_t t) {	// node 1 pulls the request directly: answered through others too?
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.h.src = 1;
			q.data = pack_names({ Name{ V_REQ, 0, 0, 0 } });
			io.out.clear();
			c.message(t, std::move(q));
			bool straight = false, through = false;
			for (const auto &[to, m] : io.out) {
				straight = straight || (to == 1 && m.h.type == K_REQUEST);
				through = through || (m.h.type == K_RELAY && m.h.pos == 1);
			}
			CHECK(straight);
			return through;
		};
		CHECK(pulled(4 * S + 3) == on);
		from(5 * S, 1, true);
		CHECK(c.unheard[1] == 0 && !relayed(5 * S + 2) && !pulled(5 * S + 3));
		// a poll's answer with HEARD is taken as one
		Record r;
		r.shard = 3;
		r.ready = true;
		Msg a = record_msg(r, 2, REC_POLL);
		a.h.step = 7;
		a.h.flags |= HEARD;
		c.message(6 * S, std::move(a));
		CHECK(c.poll_answers[2].t == 6 * S && c.shard_of[2] == 3);
	}
}

static void test_checkpoints_node()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	auto checkpoint = [&](uint64_t t, int from, int q, int32_t step, uint64_t attempt, uint32_t req_id = 1) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_CHECKPOINT, req_id, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = from;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common, uint32_t req_id = 1) {
		Msg m = make_msg((uint16_t)K_POLL, req_id, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		io.out.clear();
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_attempt(1, -1);
	checkpoint(2 * S, 1, 1, 2, r1);	// it stores shard 1
	checkpoint(2 * S, 2, 2, 2, r1);	// not shard 2's
	checkpoint(2 * S, 0, 0, 4, r1);
	checkpoint(2 * S, 0, 0, 3, r1, 2);	// another request's
	CHECK(n.checkpoints.at(1).count({ 1, 2 }) && n.checkpoints.at(1).count({ 0, 4 }) && !n.checkpoints.at(1).count({ 2, 2 }) && io.flash.size() == 3);
	poll(3 * S, r1, -1);	// a client's poll is answered with the checkpoints of its request
	Record rec;
	std::vector<Name> names;
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 4 }, { 1, 1, 2 } }) && rec.requests.size() == 2);
	poll(3 * S, r1, -1, 2);
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointSaid>{ { 2, 0, 3 } }));
	poll(4 * S, r1, 4);		// the common checkpoint: step 4
	CHECK(n.checkpoints.at(1).size() == 1 && io.drops == 1 && n.requests.at(1).checkpoints.common == 4);
	checkpoint(4 * S, 1, 1, 2, r1);	// older than the common checkpoint: not kept
	CHECK(n.checkpoints.at(1).size() == 1);
	// X13: a checkpoint pulled is read from the storage once for the nodes that pull it meanwhile, sent to each when
	// read; while it is read nobody is told it is not here: each is answered with the node's record, with no "no"
	// (it may not have heard of this node, which is not near it: it is not gone)
	const uint64_t given = n.counts.checkpoints_answered;
	auto pull_checkpoint = [&](uint64_t t, int from, int32_t step = 4, uint64_t attempt = make_attempt(1, -1)) {
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = from;
		m.data = pack_names({ Name{ V_CHECKPOINT, 0, 0, step } });
		n.message(t, std::move(m));
	};
	auto sent = [&](int to) {
		int k = 0;
		for (const auto &[x, m] : io.out)
			k += x == to && m.h.type == K_CHECKPOINT && m.h.step == 4;
		return k;
	};
	auto coming = [&](int to) {	// its record, with no "no"
		int k = 0;
		for (const auto &[x, m] : io.out) {
			Record r;
			std::vector<Name> v;
			k += x == to && m.h.type == K_RECORD && why_of(m) == REC_NO && unpack_record(m.data, r, v) && v.empty();
		}
		return k;
	};
	io.out.clear();
	pull_checkpoint(4 * S + 1, 5);
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	pull_checkpoint(4 * S + 1, 5);
	pull_checkpoint(4 * S + 1, 6);
	CHECK(io.reads.size() == 1 && io.out.size() == 3 && coming(5) == 2 && coming(6) == 1);
	// one pulled through another node (3 through 2) is sent it the same way, as an answer given at once is: where
	// the pull did not come, a connection may not work (the two cut from each other, both reaching the rest)
	{
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 3;
		m.data = pack_names({ Name{ V_CHECKPOINT, 0, 0, 4 } });
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 2;
		w.h.pos = 4;
		w.data = pack_inner(m);
		n.message(4 * S + 1, std::move(w));
	}
	CHECK(io.reads.size() == 1 && io.out.size() == 4 && n.via == -1);
	io.out.clear();
	io.give_reads(n, 4 * S + 2);
	int through = 0;
	for (const auto &[x, m] : io.out) {
		Msg inner;
		through += x == 2 && m.h.type == K_RELAY && m.h.pos == 3 && unpack_inner(m.data, inner) && inner.h.type == K_CHECKPOINT &&
			   inner.h.step == 4;
	}
	CHECK(io.out.size() == 3 && sent(5) == 1 && sent(6) == 1 && sent(3) == 0 && through == 1 &&
	      n.counts.checkpoints_answered == given + 3 && n.reading.empty());
	// M47, R: a checkpoint given is not read and sent again to the same node while it is on its way, nor said not to
	// be here (its record says it is there); to another node it is
	io.out.clear();
	pull_checkpoint(4 * S + 3, 5);
	CHECK(io.reads.empty() && io.out.size() == 1 && coming(5) == 1);
	pull_checkpoint(4 * S + lay.ns(lay.set.wait_in_ms) - MS, 5);
	CHECK(io.reads.empty() && io.out.size() == 2 && coming(5) == 2);
	pull_checkpoint(4 * S + lay.ns(lay.set.wait_in_ms) + 10 * MS, 5);
	pull_checkpoint(4 * S + lay.ns(lay.set.wait_in_ms) + 10 * MS, 7);
	io.give_reads(n, 4 * S + lay.ns(lay.set.wait_in_ms) + 11 * MS);
	CHECK(sent(5) == 1 && sent(7) == 1 && n.counts.checkpoints_answered == given + 5);
	// an attempt from step 4: its own checkpoint, read off the loop; usable meanwhile
	poll(5 * S, make_attempt(2, 4), 4);
	const RequestState &c = n.requests.at(1);
	CHECK(!c.state.held && n.said_usable(c) && io.reads.size() == 1 && io.restores == 0);
	bool pulls_it = false;				// it has it: it does not pull it from the others
	for (uint64_t t = 5 * S + 1; t < 6 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			pulls_it = pulls_it || (m.h.type == K_PULL && unpack_names(m.data, names) && !names.empty() && names[0].kind == V_CHECKPOINT);
	}
	CHECK(io.reads.size() == 1 && !pulls_it);	// read once
	io.give_reads(n, 6 * S - 1);
	CHECK(c.state.held && c.state.done == 4 && c.state.n_past == 24 && io.restores == 1 && c.kept.ys.size() == 5 && c.kept.ys.at(4).token == 104);
	CHECK(c.heard.top == 4 && io.logged("starts from its own checkpoint at step 4"));
	// an attempt from step 6, which it has not: it pulls it, and its record says usable meanwhile
	poll(6 * S, make_attempt(3, 6), 4);
	CHECK(!c.state.held && n.fetching(c) && n.said_usable(c));
	std::set<int> pulled;
	for (uint64_t t = 6 * S; t < 7 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<Name>{ Name{ V_CHECKPOINT, 0, 0, 6 } })
				pulled.insert(to);
	}
	CHECK(pulled == (std::set<int>{ 0, 3, 7 }));	// the nodes that store shard 0
	checkpoint(7 * S, 0, 0, 6, make_attempt(3, 6));
	CHECK(c.state.held && c.state.done == 6 && io.restores == 2 && n.checkpoints.at(1).count({ 0, 6 }) && io.logged("starts from node 0's checkpoint at step 6"));
	// an attempt from step 8: node 0, the only one heard from, has not got it: a dead end
	poll(8 * S, make_attempt(4, 8), 4);
	CHECK(n.said_usable(c) && !c.state.held);
	Msg no = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
	no.h.flags = REC_NO;
	no.h.src = 0;
	Record r0;
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	r0.counter = 1;
	r0.requests = { Said{ 1, make_attempt(4, 8), NO_STATE, false } };
	bool stuck = false;
	for (uint64_t t = 8 * S; t < 12 * S && !stuck; t += n.tick_ns()) {
		n.tick(t);
		if (!n.requests.at(1).wait.no.empty() || t > 9 * S) {
			r0.counter++;
			no.data = pack_record(r0, { Name{ V_CHECKPOINT, 0, 0, 8 } });
			n.message(t, Msg(no));
		}
		stuck = c.wait.stuck;
	}
	CHECK(stuck && !n.said_usable(c) && io.logged("a dead end"));
	// a checkpoint that cannot be read: forgotten, and nothing sent when that is found
	io.flash.erase({ 1, 0, 6 });
	io.out.clear();
	pull_checkpoint(12 * S, 5, 6, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 1);
	CHECK(io.out.empty() && !n.checkpoints.at(1).count({ 0, 6 }) && io.logged("its checkpoint of shard 0 at step 6 cannot be read"));
	// one read but not whole (its tokens cut off): forgotten as one that cannot be read, here and in the storage
	io.flash[{ 1, 0, 7 }] = std::vector<char>(20, 0);
	io.flash[{ 1, 0, 7 }][12] = 9;	// 9 tokens, none there
	n.checkpoints[1][{ 0, 7 }] = 12 * S;
	const int drops = io.drops;
	io.out.clear();
	pull_checkpoint(12 * S + 2, 5, 7, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 3);
	CHECK(io.out.empty() && !n.checkpoints.at(1).count({ 0, 7 }) && io.drops == drops + 1 && !io.flash.count({ 1, 0, 7 }) &&
	      io.logged("its checkpoint of shard 0 at step 7 cannot be read whole"));
	// A dead end waits for the answers to settle. An attempt from step 10: node 0's "no" comes long after the node
	// pulled from everyone (as after a cut); node 3, not heard of before, answers a moment later that it has the
	// checkpoint and sends it later: no dead end while it is there. Heard no more, it is gone and the dead end comes.
	poll(13 * S, make_attempt(5, 10), 4);
	CHECK(!c.state.held && n.fetching(c) && n.said_usable(c) && !n.there(3));
	const uint64_t t0 = 15 * S, half = lay.ns(lay.set.wait_in_ms) / 2;
	for (uint64_t t = 13 * S; t < t0; t += n.tick_ns())
		n.tick(t);
	CHECK(!c.wait.stuck && c.wait.t_wide && c.wait.t_wide + lay.ns(lay.set.wait_in_ms) < t0 && !n.there(0));
	r0.requests = { Said{ 1, make_attempt(5, 10), NO_STATE, false } };
	auto no0 = [&](uint64_t t) {
		r0.counter++;
		no.data = pack_record(r0, { Name{ V_CHECKPOINT, 0, 0, 10 } });
		n.message(t, Msg(no));
	};
	no0(t0);
	bool early = false;
	for (uint64_t t = t0; t < t0 + half; t += n.tick_ns()) {
		n.tick(t);
		early = early || c.wait.stuck;
	}
	CHECK(!early && n.there(0) && n.said_usable(c));	// the answers have not settled
	Record r3 = r0;
	r3.shard = 3;
	Msg rec3 = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
	rec3.h.flags = REC_NO;
	rec3.h.src = 3;
	for (uint64_t t = t0 + half; t < t0 + 3 * S; t += n.tick_ns()) {	// each pull answered by both
		no0(t);
		r3.counter++;
		rec3.data = pack_record(r3, {});
		n.message(t, Msg(rec3));
		n.tick(t);
		early = early || c.wait.stuck;
	}
	CHECK(!early && n.there(3) && n.said_usable(c));
	stuck = false;
	for (uint64_t t = t0 + 3 * S; t < t0 + 3 * S + lay.ns(lay.set.gone_ms) + 2 * S && !stuck; t += n.tick_ns()) {
		no0(t);
		n.tick(t);
		stuck = c.wait.stuck;
	}
	CHECK(stuck && !n.there(3) && !n.said_usable(c));
}

// A state dropped while the snapshot for a checkpoint was being taken (here: a new attempt): that
// checkpoint is not taken when the node comes to the step again, in an attempt whose common
// checkpoint is beyond it (M45)
// A message larger than multicast_max goes in pieces, put together whatever order they come in; one lost, or of
// another message, leaves nothing; they wait a while and within a budget
static void test_pieces()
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
	auto whole = [&](const std::optional<Msg> &w) {
		return w && w->data == m.data && w->h.part == 0 && w->h.bytes == 250 && w->h.req_id == 7 && w->h.src == 2 && w->h.to == 5 &&
		       w->h.attempt == 9;
	};
	{
		Pieces p;
		CHECK(!p.add(1, Msg(ps[2])) && !p.add(2, Msg(ps[0])) && !p.add(3, Msg(ps[0])));	// out of order, doubled
		CHECK(p.messages() == 1 && p.bytes() == 150);
		CHECK(whole(p.add(4, Msg(ps[1]))) && p.messages() == 0 && p.bytes() == 0 && p.whole == 1);
		Msg w = m;
		w.h.bytes = 250;
		CHECK(whole(p.add(5, std::move(w))) && p.whole == 1);	// a whole message: as it is
	}
	{	// one lost: given up after KEEP_NS
		Pieces p;
		CHECK(!p.add(1, Msg(ps[0])) && !p.add(2, Msg(ps[1])) && p.messages() == 1 && p.bytes() == 200);
		Msg other = ps[0];
		other.h.req_id = 8;
		CHECK(!p.add(Pieces::KEEP_NS + 1, Msg(other)) && p.given_up == 0 && p.messages() == 2);
		CHECK(!p.add(Pieces::KEEP_NS + 2, Msg(other)) && p.given_up == 1 && p.messages() == 1 && p.bytes() == 100);
	}
	{	// pieces of another message under the same name (its header otherwise not the same): the first's go
		Pieces p;
		Msg a = ps[0];
		a.h.aux2 = 10;
		CHECK(!p.add(1, std::move(a)) && !p.add(2, Msg(ps[1])) && p.given_up == 1 && !p.add(3, Msg(ps[2])));
		CHECK(whole(p.add(4, Msg(ps[0]))));
	}
	{	// pieces that do not fit: none given
		Pieces p;
		Msg beyond = ps[0], alone = ps[0];
		beyond.h.part = 3u << 16 | 3;
		alone.h.part = 1u << 16;
		CHECK(!p.add(1, std::move(beyond)) && !p.add(2, std::move(alone)) && p.wrong == 2 && p.messages() == 0);
		std::vector<Msg> qs = pieces_of(Msg(m), 100);
		qs[1].data.resize(90);	// a middle piece shorter
		CHECK(!p.add(3, Msg(qs[0])) && !p.add(4, Msg(qs[1])) && !p.add(5, Msg(qs[2])) && p.wrong == 3 && p.messages() == 0 && p.bytes() == 0);
	}
	{	// over the budget: the oldest message's pieces go; the last piece of one needs no room
		Pieces p;
		std::vector<std::vector<Msg>> big;
		for (uint32_t r = 0; r < 4; r++) {
			Msg b = m;
			b.h.req_id = r;
			b.data.assign(Pieces::BUDGET / 2, (char)r);
			big.push_back(pieces_of(std::move(b), Pieces::BUDGET / 4 + 1));
		}
		for (int r = 0; r < 3; r++)
			CHECK(!p.add(1 + r, Msg(big[r][0])));
		CHECK(p.messages() == 3 && p.given_up == 0);
		CHECK(!p.add(4, Msg(big[3][0])) && p.messages() == 3 && p.given_up == 1 && p.bytes() == 3 * (Pieces::BUDGET / 4 + 1));
		CHECK(!p.add(5, Msg(big[0][1])) && p.given_up == 2 && p.messages() == 3);	// its first piece gone: the next oldest's go
		const std::optional<Msg> w = p.add(6, Msg(big[2][1]));
		CHECK(w && w->h.req_id == 2 && w->data == std::vector<char>(Pieces::BUDGET / 2, 2) && p.given_up == 2);
	}
	{	// a node: its partial sum multicast in pieces of multicast_max; the other shard's put together
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.guard = false;
		lay.set.multicast_max = 2;
		FakeIo io;
		NodeProtocol n(lay, 4, io);	// shard 0: stage 0, with shard 1
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.have = { 70 };
		n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
		RequestState &c = n.requests.at(1);
		CHECK(c.computing.on && c.computing.step == 0);
		n.partial_out(2 * S + 1, n.load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		CHECK(io.mc.size() == 2 && io.mc[0].data == (std::vector<char>{ 3, 1 }) && io.mc[1].data == std::vector<char>{ 1 });
		CHECK(io.mc[1].h.part == (2u << 16 | 1) && n.counts.pushed == 1 && n.counts.pushed_bytes == 3);
		Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
		set_name(v.h, Name{ V_PARTIAL, 0, 1, 0 });
		v.h.attempt = make_attempt(1, -1);
		v.h.src = 5;
		v.data = { 4, 1, 1 };
		const std::vector<Msg> vs = pieces_of(std::move(v), 2);
		n.message(2 * S + 2, Msg(vs[1]));
		CHECK(io.adds.empty() && n.pieces.messages() == 1);
		n.message(2 * S + 3, Msg(vs[0]));
		CHECK(io.adds.size() == 1 && io.adds[0].partials == (std::vector<std::vector<char>>{ { 3, 1, 1 }, { 4, 1, 1 } }) && n.pieces.whole == 1);
	}
}

// The access switches do not route multicast (push.cpp): a partial sum is multicast only when a node of the
// stage is under the sender's switch, and the same datagrams go to each node of the stage under another; a
// multicast still on its way keeps an answer only from the nodes under the sender's switch. 2 stages of 2
// shards, 8 nodes: node 4 (shard 0, stage 0) under switch 1 with stage 1's nodes, stage 0's others under
// switch 0.
static void test_push_across_switches()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.multicast_max = 2;
	lay.leaf = { 0, 0, 1, 1, 1, 0, 1, 1 };
	for (const bool three : { false, true }) {	// node 3 (switch 1) on shard 1 too
		FakeIo io;
		NodeProtocol n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		CHECK(n.switches);
		uint64_t t = 2 * S;
		uint32_t counter = 0;
		auto told = [&](int x, int shard) {
			Record r;
			r.shard = shard;
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter;
			n.message(++t, record_msg(r, x));
		};
		told(0, 0);
		told(1, 1);
		told(5, 1);
		if (three)
			told(3, 1);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.have = { 70 };
		n.message(++t, request_msg(q, make_attempt(1, -1), 8));
		RequestState &c = n.requests.at(1);
		CHECK(c.computing.on && c.computing.step == 0);
		io.out.clear();
		n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		// without node 3 no node of the stage is under this node's switch: not multicast
		CHECK(io.mc.size() == (three ? 2u : 0u));
		CHECK(io.out.size() == 4 && io.out[0].first == 1 && io.out[1].first == 1 && io.out[2].first == 5 && io.out[3].first == 5);
		CHECK(io.out[0].second.data == (std::vector<char>{ 3, 1 }) && io.out[1].second.data == std::vector<char>{ 1 });
		CHECK(io.out[1].second.h.part == (2u << 16 | 1) && io.out[3].second.h.src == 4);
		CHECK(n.counts.pushed == (three ? 3u : 2u) && n.counts.pushed_bytes == (three ? 9u : 6u));
		CHECK(n.counts.pushed_away == 2 && n.counts.pushed_away_bytes == 6);
		// what a node of shard 1 sends of its partial sum: a multicast (node 0 is under its switch), and to this node
		CHECK(n.partial_fan(1) == 2);
		auto pull = [&](int x) {
			Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			m.h.attempt = make_attempt(1, -1);
			m.h.src = x;
			m.data = pack_names({ Name{ V_PARTIAL, 0, 0, 0 } });
			io.out.clear();
			n.message(++t, std::move(m));
			return io.out.size() == 1 && io.out[0].first == x && value_name(io.out[0].second.h) == Name{ V_PARTIAL, 0, 0, 0 };
		};
		CHECK(!pull(5) && io.out.empty());	// its copy is on its way
		CHECK(pull(0));			// switch 0: neither a copy nor the multicast
		CHECK(pull(7) == !three);	// switch 1: the multicast (when there was one) on its way
	}
}

static void test_checkpoint_of_dropped_state()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0: stage 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;		// a prompt of one token (step 0); the client has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.have = { 70, 71, 72, 73, 74 };
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	RequestState &c = n.requests.at(1);
	uint64_t t = 2 * S;
	auto done = [&](int32_t step) {
		Done d;
		d.hidden = { 1 };
		n.done(++t, n.load_epoch, 1, c.state.version, step, std::move(d));
	};
	auto poll = [&](uint64_t attempt, int32_t common) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		n.message(++t, std::move(m));
		n.tick(++t);
	};
	done(0);	// a checkpoint step: its snapshot, then the checkpoint
	CHECK(io.snapshots == 1 && c.checkpoints.taking == 0);
	n.snapshot_ready(++t, n.load_epoch, 1, c.state.version, c.state.n_past, std::vector<char>(8, 0));
	CHECK(io.flash.count({ 1, 0, 0 }) && c.computing.on && c.computing.step == 1);
	done(1);
	done(2);	// the next checkpoint's snapshot is being taken ...
	CHECK(io.snapshots == 2 && c.transfer.snapping && c.checkpoints.taking == 2);
	poll(make_attempt(2, -1), -1);	// ... when another attempt, from the empty state, drops the state
	CHECK(c.attempt == make_attempt(2, -1) && !c.transfer.snapping && c.computing.on && c.computing.step == 0);
	poll(make_attempt(2, -1), 4);	// the common checkpoint of this attempt: step 4
	CHECK(c.checkpoints.common == 4 && io.flash.empty());
	done(0);
	done(1);
	done(2);	// older than the common checkpoint: no checkpoint
	CHECK(io.snapshots == 2 && !c.transfer.snapping && c.computing.on && c.computing.step == 3);
	CHECK(!io.logged("WRONG"));
}

// M51: a node that comes to a step that stopped half done (its shard was empty) waits once, at the
// first all-reduce; what it is given then says how far the stage is in the step, and the all-reduces before
// that are pulled at once. Node 8 on shard 2 (stage 1 of three, with shard 3); node 3 on shard 3.
static void test_mid_step_pulled_at_once()
{
	Layout lay = layout_of(3, 2, 12, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 8, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int shard, int32_t done) {
		Record r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { Said{ 1, make_attempt(1, -1), done, true } };
		n.message(++t, record_msg(r, x));
	};
	auto value = [&](Name nm, std::vector<char> d, int32_t allreduces = 0, int from = 3) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.pos = nm.step;
		m.h.T = 1;
		m.h.aux = allreduces;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto pulled = [&](Name nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<Name> names;
			if (m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto partial = [](uint8_t allreduce) { return Name{ V_PARTIAL, allreduce, 3, 0 }; };
	auto sum = [](uint8_t allreduce) { return Name{ V_SUM, allreduce, 1, 0 }; };
	told(0, 0, -1);
	told(3, 3, -1);
	Writer w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	value(Name{ V_HIDDEN, 0, 0, 0 }, w.d, -1, 0);
	RequestState &c = n.requests.at(1);
	CHECK(c.computing.on && c.computing.step == 0);
	// all-reduce 0: nothing says the partial sum was made; pulled after the wait. Node 3 has the sum of the
	// first three all-reduces: it gives all-reduce 0's, and says so
	io.out.clear();
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(partial(0)).empty());
	n.tick(t += lay.ns(lay.set.partial_timeout_ms) + 30 * MS);
	CHECK(pulled(partial(0)) == std::set<int>{ 3 });
	value(sum(0), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
	CHECK(io.sums.size() == 1 && c.computing.allreduces_done == 1 && c.heard.told_step == 0 && c.heard.told_allreduces == 3);
	// all-reduces 1 and 2: pulled at once, as its partial sum goes out
	for (uint8_t s = 1; s <= 2; s++) {
		io.out.clear();
		n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, s, { 3 });
		CHECK(pulled(partial(s)) == std::set<int>{ 3 });
		value(sum(s), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
		CHECK(c.computing.allreduces_done == s + 1);
	}
	// all-reduce 3: the stage's front; waited for
	io.out.clear();
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 3, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(partial(3)).empty());
	// what it sends says how far it is: a partial sum of the step it computes, its all-reduces with their sum
	bool says = false;
	n.tick(t += lay.ns(lay.set.partial_timeout_ms) + 30 * MS);
	Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	q.h.attempt = make_attempt(1, -1);
	q.h.src = 3;
	q.data = pack_names({ Name{ V_PARTIAL, 3, 2, 0 }, Name{ V_PARTIAL, 1, 2, 0 } });
	io.out.clear();
	n.message(++t, std::move(q));
	for (const auto &[x, m] : io.out)
		says = says || (x == 3 && m.h.type == K_VALUE && value_name(m.h) == Name{ V_PARTIAL, 3, 2, 0 } && m.h.aux == 3);
	CHECK(says);
	CHECK(!io.logged("WRONG"));
}

// ---- D18: what no test held yet

// The settings by name: a number for a number, a whole one for a count, a switch's words; nothing
// else is taken (a value that is not one was 0 before)
static void test_settings()
{
	Settings s;
	CHECK(s.checkpoint_every > 0 && s.checkpoint_every <= s.steps_kept);	// M53: a shard that loses all its nodes goes on from a checkpoint
	CHECK(set_setting(s, "partial_timeout_ms", "70") && s.partial_timeout_ms == 70);
	CHECK(set_setting(s, "partial_timeout_ms", "1e9") && s.partial_timeout_ms == 1e9);
	CHECK(set_setting(s, "steps_kept", "8") && s.steps_kept == 8);
	CHECK(set_setting(s, "load_retry_ms", "2000") && s.load_retry_ms == 2000);
	CHECK(!set_setting(s, "steps_kept", "8.5") && !set_setting(s, "steps_kept", "1e12") && s.steps_kept == 8);
	CHECK(!set_setting(s, "poll_ms", "") && !set_setting(s, "poll_ms", "abc") && !set_setting(s, "poll_ms", "5x") && s.poll_ms == 1000);
	CHECK(set_setting(s, "relay", "off") && !s.relay && set_setting(s, "relay", "1") && s.relay);
	CHECK(!set_setting(s, "relay", "maybe") && s.relay);
	CHECK(!set_setting(s, "no_such", "1"));
}

// R4: a node that does not give a value pulled from it answers with its record and what its "no" means.
// The value is at a dead end when every node there that can have it has answered, each that makes
// such values has no usable state or is beyond it, and one is beyond it; with none beyond, it is
// not (a shard without a usable state: the client's to recompute). Node 4 on shard 0 waits at all-reduce 0
// of step 0 for shard 1's partial sum; node 0 is on shard 0 too, nodes 1 and 5 on shard 1.
static void test_dead_end()
{
	for (int beyond = 0; beyond < 2; beyond++) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.guard = false;
		FakeIo io;
		NodeProtocol n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		uint64_t t = 2 * S;
		const Name want{ V_PARTIAL, 0, 1, 0 };
		std::map<int, uint32_t> counter;
		// how each node answers: 0 not yet, 1 no usable state, 2 beyond it
		std::map<int, int> says{ { 0, 0 }, { 1, 1 }, { 5, 0 } };
		auto told = [&](int x, bool no) {
			Record r;
			r.shard = lay.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter[x];
			r.requests = { Said{ 1, make_attempt(1, -1), says[x] == 1 ? NO_STATE : says[x] == 2 ? 2 : -1, says[x] != 1 } };
			std::vector<Name> names;
			if (no) {
				names.push_back(want);
				if (says[x] == 2)
					names.back().kind |= NAME_BEYOND;
			}
			Msg m = record_msg(r, x, no ? REC_NO : REC_PERIODIC);
			m.h.req_id = 1;
			m.data = pack_record(r, names);
			n.message(t, std::move(m));
		};
		for (int x : { 0, 1, 5 })
			told(x, false);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		n.message(++t, request_msg(q, make_attempt(1, -1), 8));
		RequestState &c = n.requests.at(1);
		CHECK(c.computing.on && c.computing.step == 0);
		n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3 });
		CHECK(c.computing.allreduce == 0);
		// every node the partial sum is pulled from says no at once; every node tells its record every second
		auto run = [&](uint64_t until) {
			for (; t < until; t += n.tick_ns()) {
				io.out.clear();
				n.tick(t);
				for (const auto &[x, m] : io.out) {
					std::vector<Name> names;
					if (m.h.type == K_PULL && says.count(x) && unpack_names(m.data, names) && std::count(names.begin(), names.end(), want))
						told(x, true);
				}
				if (t % S < n.tick_ns())
					for (int x : { 0, 1, 5 })
						told(x, false);
			}
		};
		run(6 * S);
		CHECK(c.wait.no.count(want) && c.wait.no.at(want).at(1) == NO_HOPE && c.wait.no.at(want).at(5) == NOT_YET && c.wait.no.at(want).at(0) == NOT_YET);
		CHECK(!c.wait.wide && !c.wait.stuck && n.usable(c));	// node 5 can still make it
		says[5] = beyond ? 2 : 1;
		run(12 * S);
		CHECK(c.wait.no.at(want).at(5) == (beyond ? PASSED : NO_HOPE) && c.wait.wide);	// no hope near by: everyone is pulled from
		if (beyond)
			CHECK(c.wait.stuck && !n.usable(c) && io.logged("a dead end at step 0"));
		else
			CHECK(!c.wait.stuck && n.usable(c) && !io.logged("a dead end"));
		CHECK(!io.logged("WRONG"));
	}
}

// R6: a value of an earlier attempt is not taken (the node that sent it drops its state when it hears
// of this attempt); one of this attempt is, and a greater attempt is taken
static void test_old_attempt_values()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(++t, request_msg(q, make_attempt(2, -1), 8));
	RequestState &c = n.requests.at(1);
	n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3 });
	CHECK(c.computing.on && c.computing.step == 0 && c.computing.allreduce == 0);
	auto partial = [&](uint64_t attempt) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
		set_name(m.h, Name{ V_PARTIAL, 0, 1, 0 });
		m.h.attempt = attempt;
		m.h.aux2 = 6;	// the last stage has done step 5, says the sender
		m.h.src = 5;
		m.data = { 4 };
		n.message(++t, std::move(m));
	};
	partial(make_attempt(1, -1));
	CHECK(io.sums.empty() && c.computing.allreduce == 0 && c.heard.top == -1 && c.attempt == make_attempt(2, -1));
	partial(make_attempt(2, -1));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing.allreduce == -1 && c.heard.top == 5);
	partial(make_attempt(3, -1));		// a greater attempt: taken, step 0 computed again from the empty state
	CHECK(c.attempt == make_attempt(3, -1) && c.state.held && c.state.done == -1 && c.computing.on && c.computing.step == 0 && c.heard.top == 5);
	CHECK(!io.logged("WRONG"));
}

// A request lives on a node while a client's message reached it, itself or through other nodes
// (whose messages say how long ago that was: they cannot make it newer), within expire_s
static void test_expiry()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 4, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	n.tick(12 * S);
	CHECK(n.requests.count(1) && n.msg(K_PULL, 1, make_attempt(1, -1)).h.age == 10);
	// a node heard from the client 100 s before its message: the request lives until 802 s
	auto from_node = [&](uint64_t t, uint32_t req_id, uint16_t age) {
		Msg m = make_msg((uint16_t)K_PULL, req_id, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.h.age = age;
		m.data = pack_names({ Name{ V_REQ, 0, 0, 0 } });
		n.message(t, std::move(m));
	};
	from_node(302 * S, 1, 100);
	from_node(400 * S, 1, 390);	// older than what the node has: nothing changes
	n.tick(700 * S);
	CHECK(n.requests.count(1) && n.msg(K_PULL, 1, 0).h.age == 498);
	n.tick(801 * S);
	CHECK(n.requests.count(1));
	n.tick(803 * S);
	CHECK(!n.requests.count(1));
	// what a node heard of a client 600 s ago or more does not start a request here
	from_node(804 * S, 2, 600);
	CHECK(!n.requests.count(2));
	from_node(805 * S, 2, 599);
	CHECK(n.requests.count(2));
}

// The nodes of a shard that push what they compute: the `pushers` lowest numbered of those there
// whose records say a usable state in this attempt; any node while its pushes are not arriving
static void test_pusher()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0; node 0 is on shard 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(2, -1), 8));
	const RequestState &c = n.requests.at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, uint64_t attempt, bool usable) {
		Record r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { Said{ 1, attempt, usable ? -1 : NO_STATE, usable } };
		n.message(t, record_msg(r, 0));
	};
	CHECK(n.pusher(c));		// nobody before it
	told(3 * S, make_attempt(2, -1), true);
	CHECK(!n.pusher(c));
	told(4 * S, make_attempt(2, -1), false);
	CHECK(n.pusher(c));		// node 0 cannot go on
	told(5 * S, make_attempt(1, -1), true);
	CHECK(n.pusher(c));		// ... in this attempt
	told(6 * S, make_attempt(2, -1), true);
	n.tick(6 * S + 1);
	CHECK(!n.pusher(c));
	n.tick(11 * S);
	CHECK(n.pusher(c));		// silent for gone_ms: not there
	told(12 * S, make_attempt(2, -1), true);
	CHECK(!n.pusher(c));
	n.requests.at(1).kept.push_until = 13 * S;
	CHECK(n.pusher(c));
	lay.set.pushers = 2;
	n.requests.at(1).kept.push_until = 0;
	CHECK(n.pusher(c));
	lay.set.pushers = 0;
	CHECK(!n.pusher(c));
}

// P4: what a node's record tells of a request is its progress on the shard it is on. Once its record has
// another version (it has moved or restarted: its state is gone), that progress counts no more, on its old
// shard or its new one; its record at the new version tells how far it is there.
static void test_peer_moved()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);	// shards 0 and 1 of stage 0, 2 and 3 of the last stage
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	const uint64_t a = make_attempt(1, -1);
	n.message(2 * S, request_msg(q, a, 8));
	const RequestState &c = n.requests.at(1);
	auto told = [&](uint64_t t, int x, int32_t on, uint64_t version, const std::vector<Said> &said) {
		Record r;
		r.shard = on;
		r.ready = true;
		r.version = version;
		r.counter = 1;
		r.requests = said;
		n.message(t, record_msg(r, x));
	};
	const uint64_t v = (uint64_t)1 << 32;
	told(3 * S, 1, 1, v, { Said{ 1, a, 5, true } });	// node 1 on shard 1, through step 5
	told(3 * S, 3, 1, v, { Said{ 1, a, 2, true } });	// node 3 on shard 1 too
	told(3 * S, 6, 2, v, { Said{ 1, a, 3, true } });	// node 6 on shard 2, through step 3
	const Name hidden{ V_HIDDEN, 0, 1, 4 };			// stage 1's output of step 4
	CHECK(n.top(c) == 3 && !n.made(c, hidden) && n.pusher(c));
	// node 1 has moved to shard 3, node 3 to this node's shard: their new records passed on by node 2
	n.message(4 * S, passed_on_msg({ { 1, 3, true, v + 1 }, { 3, 0, true, v + 1 } }, 2));
	CHECK(n.top(c) == 3 && !n.made(c, hidden) && n.pusher(c));
	// node 6 has restarted: its record does not tell of the request
	told(5 * S, 6, 2, (uint64_t)2 << 32, {});
	CHECK(n.top(c) == -1);
	// node 1's own record at its new version: through step 4 on shard 3
	told(6 * S, 1, 3, v + 1, { Said{ 1, a, 4, true } });
	CHECK(n.top(c) == 4 && n.made(c, hidden));
}

// The relay feature in the middle: a message for another node is passed on as this node's (its
// receiver answers through this node; a runtime would otherwise take this node's address for the
// asker's); one for this node is handled as if it came from the node inside, and the answer goes
// back the way it came; a relay inside a relay is not
static void test_relay_middle()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 4, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	Msg pull = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	pull.h.attempt = make_attempt(1, -1);
	pull.h.src = 0;
	pull.data = pack_names({ Name{ V_REQ, 0, 0, 0 } });
	auto relay = [&](int pos, const Msg &inner) {
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = pos;
		w.data = pack_inner(inner);
		io.out.clear();
		n.message(3 * S, std::move(w));
	};
	relay(6, pull);			// for node 6: passed on to it
	CHECK(io.out.size() == 1 && io.out[0].first == 6 && io.out[0].second.h.type == K_RELAY && io.out[0].second.h.pos == 6 &&
	      io.out[0].second.h.src == 4 && io.out[0].second.data == pack_inner(pull));
	relay(4, pull);			// for this node: node 0 pulls the request, through node 1
	Msg inner;
	CHECK(io.out.size() == 1 && io.out[0].first == 1 && io.out[0].second.h.type == K_RELAY && io.out[0].second.h.pos == 0);
	CHECK(unpack_inner(io.out[0].second.data, inner) && inner.h.type == K_REQUEST && inner.h.src == 4 &&
	      inner.h.bytes == inner.data.size());
	CHECK(n.via == -1 && n.directory[0].heard == 3 * S && n.directory[0].direct == 0 && n.directory[1].direct == 3 * S);
	Msg twice = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
	twice.h.src = 0;
	twice.h.pos = 4;
	twice.data = pack_inner(pull);
	relay(4, twice);
	CHECK(io.out.empty());
	lay.set.relay = false;		// the feature off
	relay(6, pull);
	CHECK(io.out.empty());
}

// M45: a node starts with the checkpoints its storage holds; an attempt from a checkpoint's step starts from it,
// and the node tells its clients it has it
static void test_start_with_checkpoints()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	for (int32_t i = 0; i <= 6; i++)
		sv.tokens.push_back({ i, 100 + i });
	sv.blob = std::vector<char>(8, 6);
	io.flash[{ 1, 0, 6 }] = pack_snapshot(sv);
	NodeProtocol n(lay, 4, io);
	n.start(1 * S, 2, lay.stores[4], { CheckpointHeld{ 1, 0, 6, 1 * S } });
	CHECK(n.checkpoints.count(1) && n.checkpoints.at(1).count({ 0, 6 }) && n.incarnation == 2 && n.record_version == (uint64_t)2 << 32);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	m.h.attempt = make_attempt(3, 6);
	m.h.src = 8;
	m.h.step = 1;
	m.h.pos = 6;
	n.message(2 * S, std::move(m));
	const RequestState &c = n.requests.at(1);
	io.give_reads(n, 2 * S + 1);
	CHECK(c.state.held && c.state.done == 6 && c.state.n_past == 26 && io.restores == 1 && c.kept.ys.size() == 7 && c.kept.ys.at(6).token == 106);
	CHECK(io.logged("request 1: starts from its own checkpoint at step 6"));
	Record rec;
	std::vector<Name> names;
	bool said = false;
	for (const auto &[x, o] : io.out)
		if (x == 8 && o.h.type == K_RECORD && why_of(o) == REC_POLL && unpack_record(o.data, rec, names))
			said = rec.checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 6 } });
	CHECK(said);
	// X13: a checkpoint read that comes when it is no longer the one to start from (here an attempt from the empty
	// state came meanwhile) is not taken
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common) {
		Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		p.h.attempt = attempt;
		p.h.src = 8;
		p.h.step = 1;
		p.h.pos = common;
		n.message(t, std::move(p));
	};
	poll(3 * S, make_attempt(4, 6), 6);
	CHECK(!c.state.held && io.reads.size() == 1);
	poll(3 * S + 1, make_attempt(5, -1), -1);
	CHECK(c.state.held && c.state.done == -1);
	io.give_reads(n, 3 * S + 2);
	CHECK(io.restores == 1 && c.state.held && c.state.done == -1 && n.reading.empty());
	// ... one without a state in the middle of an attempt, with its own checkpoint to start from, says its state is
	// usable while it is read, as it will once started from it
	RequestState &w = n.requests.at(1);
	w.heard.top = 6;			// the last stage is at step 6
	n.lost(4 * S, n.load_epoch, 1, w.state.version);
	CHECK(!w.state.held && !n.fetching(w) && n.said_usable(w));
	n.tick(4 * S + 1);
	CHECK(io.reads.size() == 1 && n.said_usable(w));
	io.give_reads(n, 4 * S + 2);
	CHECK(w.state.held && w.state.done == 6 && io.restores == 2);
}

// A record's version is the node's incarnation and a count of the record's changes: a later incarnation's
// is newer, however many restarts there were; so it is in the directories and in their exchange
static void test_record_versions()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io, io0, io5;
	NodeProtocol n(lay, 4, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	NodeProtocol before(lay, 0, io0);	// node 0 at its 4095th start, then at its 4096th
	before.start(2 * S, 4095, lay.stores[0]);
	before.loaded(2 * S + 1, before.load_epoch, true);
	n.message(3 * S, record_msg(before.record(false), 0));
	CHECK(n.directory[0].ready && n.version_of(0) == before.record_version);
	NodeProtocol after(lay, 0, io0);
	after.start(4 * S, 4096, lay.stores[0]);
	CHECK(after.record_version > before.record_version);
	n.message(5 * S, record_msg(after.record(false), 0));
	CHECK(!n.directory[0].ready && n.version_of(0) == after.record_version);
	// node 5 learns it in the exchange: node 4's versions (of the one group); back, the record node 4 lacks
	// (node 5's own) and node 5's versions, as it has older ones; then the records node 5 lacks
	NodeProtocol m(lay, 5, io5);
	m.start(6 * S, 1, lay.stores[5]);
	Msg v = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
	v.h.flags = REC_VERSIONS;
	v.h.src = 4;
	v.data = n.versions({ 0 });
	m.message(7 * S, std::move(v));
	CHECK(io5.out.size() == 2 && io5.out[0].first == 4 && why_of(io5.out[0].second) == REC_OF &&
	      io5.out[1].first == 4 && why_of(io5.out[1].second) == REC_VERSIONS2);
	io.out.clear();
	n.message(8 * S, std::move(io5.out[0].second));
	CHECK(n.version_of(5) == m.record_version && n.directory[5].shard == 1 && !n.directory[5].ready);
	n.message(8 * S, std::move(io5.out[1].second));
	CHECK(io.out.size() == 1 && io.out[0].first == 5 && why_of(io.out[0].second) == REC_OF);
	m.message(9 * S, std::move(io.out[0].second));
	CHECK(m.version_of(0) == after.record_version && m.directory[0].shard == 0 && !m.directory[0].ready);
	CHECK(m.version_of(4) == n.record_version && m.directory[4].shard == 0 && m.directory[4].ready);
}

// P5: a node's storage wiped, its incarnation starts again from 1. A node with a record of it newer than the one it
// tells, or of its version but not the same, does not take it and tells it the one it has (REC_OF, with the
// counter, once a poll period at most); the node, told so or seeing it in the exchange of versions, takes the
// incarnation after that one, keeps it in its storage and tells its neighbours. A record told twice or late in
// the same life is not taken for one of an earlier life.
static void test_storage_wiped()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io4;
	NodeProtocol m(lay, 4, io4);
	m.start(1 * S, 1, lay.stores[4]);
	m.loaded(1 * S + 1, m.load_epoch, true);
	auto rec = [&](int32_t shard, bool ready, uint64_t version, uint32_t counter) {
		Record r;
		r.shard = shard;
		r.ready = ready;
		r.version = version;
		r.counter = counter;
		return record_msg(r, 5);
	};
	auto told = [&](Record &r, uint64_t &attempt) {	// the REC_OF node 4 sent node 5, with node 5's record
		int k = 0;
		for (auto &[to, msg] : io4.out)
			if (to == 5 && msg.h.type == K_RECORD && why_of(msg) == REC_OF) {
				Reader rd(msg.data);
				k += rd.get<int32_t>() == 1 && rd.get<int32_t>() == 5;
				r.shard = rd.get<int32_t>();
				r.ready = rd.get<uint32_t>() != 0;
				r.version = rd.get<uint64_t>();
				attempt = msg.h.attempt;
			}
		return k;
	};
	const uint64_t old = 3ull << 32 | 2;	// node 5's record in an earlier life: incarnation 3
	m.message(2 * S, rec(1, true, old, 10));
	CHECK(m.version_of(5) == old && m.directory[5].ready && m.directory[5].counter == 10);
	Record r;
	uint64_t a = 0;
	io4.out.clear();
	m.message(3 * S, rec(1, false, 1ull << 32, 1));	// the storage wiped: incarnation 1
	CHECK(m.version_of(5) == old && m.directory[5].counter == 10 && told(r, a) == 1);
	CHECK(r.shard == 1 && r.ready && r.version == old && a == 11 && m.counts.told_older == 1);
	io4.out.clear();
	m.message(3 * S + 1, rec(1, true, 1ull << 32 | 1, 2));	// once a poll period at most
	CHECK(told(r, a) == 0 && m.directory[5].counter == 10);
	m.message(5 * S, rec(2, true, old, 11));	// its version, not the same: not taken
	CHECK(told(r, a) == 1 && m.directory[5].shard == 1 && m.directory[5].counter == 10);
	io4.out.clear();
	m.message(7 * S, rec(1, true, old, 12));	// the same: taken, nobody told
	CHECK(told(r, a) == 0 && m.directory[5].counter == 12);
	m.message(9 * S, rec(1, true, old, 12));	// told twice, nothing taken for a period: not taken, told
	CHECK(told(r, a) == 1 && a == 13 && m.directory[5].counter == 12);
	io4.out.clear();
	const uint64_t n_told = m.counts.told_older;
	m.message(11 * S, rec(1, true, old, 13));	// taken
	m.message(11 * S + S / 2, rec(1, true, old, 12));	// late or told twice, among ones taken: not told
	m.message(11 * S + S / 2 + 1, rec(1, true, old - 1, 9));	// one from before its last change, late: not told
	CHECK(told(r, a) == 0 && m.counts.told_older == n_told && m.directory[5].counter == 13 && m.version_of(5) == old);
	m.message(11 * S + S / 2 + 2, rec(2, true, old, 14));	// its version, not the same: told at once
	CHECK(told(r, a) == 1 && m.directory[5].shard == 1);
	// node 5's side
	auto wiped = [&](FakeIo &io) {
		auto n = std::make_unique<NodeProtocol>(lay, 5, io);
		n->start(1 * S, 1, lay.stores[5]);
		n->loaded(1 * S + 1, n->load_epoch, true);
		n->tell(REC_PERIODIC, { 4 });
		n->tell(REC_PERIODIC, { 4 });
		io.out.clear();
		return n;
	};
	auto of = [&](int32_t shard, bool ready, uint64_t version, uint64_t attempt) {	// node 4 tells node 5 its record
		Writer w;
		w.put<int32_t>(1);
		w.put<int32_t>(5);
		w.put<int32_t>(shard);
		w.put<uint32_t>(ready);
		w.put<uint64_t>(version);
		Msg x = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
		x.h.flags = REC_OF;
		x.h.src = 4;
		x.h.attempt = attempt;
		x.data = std::move(w.d);
		return x;
	};
	auto said = [&](FakeIo &io) {	// its record told its neighbours, after the change
		int k = 0;
		for (auto &[to, msg] : io.out)
			k += msg.h.type == K_RECORD && why_of(msg) == REC_PERIODIC;
		return k;
	};
	{	// a newer one (passed on, no counter)
		FakeIo io;
		auto n = wiped(io);
		CHECK(n->record_version == (1ull << 32 | 1) && n->counter >= 2);
		n->message(4 * S, of(1, true, old, 0));
		CHECK(n->incarnation == 4 && n->record_version == 4ull << 32 && io.incarnation == 4 && said(io) > 0);
		CHECK(io.logged("earlier life") && n->counts.incarnations_learnt == 1);
		Record t = n->record(false);
		CHECK(t.version > old);
		io.out.clear();
		n->message(5 * S, of(1, true, old, 0));	// learnt once
		CHECK(n->incarnation == 4 && said(io) == 0);
	}
	{	// its own version, told as here: as often as it told it, or less (late, twice): nothing changes
		FakeIo io;
		auto n = wiped(io);
		const uint64_t v = n->record_version;
		const uint32_t c = n->counter;	// told as often as this life told it (attempt: counter + 1), or less
		n->message(4 * S, of(1, true, v, c + 1));
		n->message(4 * S, of(1, true, v, 1));
		n->message(4 * S, of(1, true, v, 0));
		CHECK(n->incarnation == 1 && n->record_version == v && io.incarnation == 0 && said(io) == 0);
		n->message(4 * S, of(1, true, v - 1, 0));	// an older one: nothing either
		CHECK(n->incarnation == 1 && n->record_version == v);
		n->message(5 * S, of(1, true, v, c + 2));	// told more often than this life told it: an earlier life's
		CHECK(n->incarnation == 2 && n->record_version == 2ull << 32 && io.incarnation == 2 && said(io) > 0);
	}
	{	// its version, not the same: an earlier life's
		FakeIo io;
		auto n = wiped(io);
		n->message(4 * S, of(3, true, n->record_version, 0));
		CHECK(n->incarnation == 2 && io.incarnation == 2);
	}
	{	// in the exchange of versions: another's version of it, newer
		FakeIo io;
		auto n = wiped(io);
		NodeProtocol z(lay, 4, io4);
		z.start(1 * S, 1, lay.stores[4]);
		z.message(2 * S, rec(1, true, old, 10));
		Msg v = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
		v.h.flags = REC_VERSIONS;
		v.h.src = 4;
		v.data = z.versions({ 0 });
		n->message(4 * S, std::move(v));
		CHECK(n->incarnation == 4 && io.incarnation == 4);
		// its versions back carry the new one
		bool back = false;
		for (auto &[to, msg] : io.out)
			if (to == 4 && why_of(msg) == REC_VERSIONS2) {
				Reader rd(msg.data);
				rd.get<int32_t>();
				rd.get<int32_t>();
				for (int x = 0; x < 5; x++)	// nodes 0 to 4, then node 5's
					rd.get<uint64_t>();
				back = rd.get<uint64_t>() == 4ull << 32;
			}
		CHECK(back);
	}
	CHECK(!io4.logged("WRONG"));
}

// the digest node n tells in the directory's anti-entropy
static Msg digest_msg(const NodeProtocol &n)
{
	Writer w;
	for (int g = 0; g < n.groups(); g++)
		w.put<uint64_t>(n.digest(g));
	Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
	m.h.flags = REC_DIGEST;
	m.h.src = n.id;
	m.data = std::move(w.d);
	return m;
}

// the groups a REC_VERSIONS or REC_VERSIONS2 holds
static std::vector<int> groups_in(const Msg &m)
{
	Reader r(m.data);
	std::vector<int> gs;
	const int32_t k = r.get<int32_t>();
	for (int i = 0; i < k && r.ok; i++) {
		const int32_t g = r.get<int32_t>();
		gs.push_back(g);
		for (int x = 0; x < DIGEST_GROUP && r.left >= 8; x++)
			r.get<uint64_t>();
	}
	return gs;
}

// The directory's anti-entropy by digests: nodes whose directories agree exchange a digest only; one
// newer entry costs its group's versions and its record; when more groups differ than a datagram holds,
// an answer takes some and the next begins elsewhere; the records passed on are as many as a datagram
// holds; two nodes that know nothing of each other's directories come to agree, every message a datagram.
static void test_directory_digest()
{
	Layout lay = layout_of(2, 2, 200, 2, 0);	// 7 groups of 32 nodes, the last of 8
	CHECK(lay.N == 200);
	FakeIo ia, ib, ic;
	NodeProtocol a(lay, 0, ia), b(lay, 1, ib), c(lay, 2, ic);
	a.start(1 * S, 1, lay.stores[0]);
	b.start(1 * S, 1, lay.stores[1]);
	c.start(1 * S, 1, lay.stores[2]);
	CHECK(a.groups() == 7 && digest_msg(a).data.size() == 56);
	// a and b know only themselves: their digests differ in group 0 alone
	b.message(2 * S, digest_msg(a));
	CHECK(ib.out.size() == 1 && ib.out[0].first == 0 && why_of(ib.out[0].second) == REC_VERSIONS &&
	      groups_in(ib.out[0].second) == std::vector<int>{ 0 });
	a.message(2 * S, std::move(ib.out[0].second));
	ib.out.clear();
	CHECK(ia.out.size() == 2 && why_of(ia.out[0].second) == REC_OF && why_of(ia.out[1].second) == REC_VERSIONS2);
	b.message(3 * S, std::move(ia.out[0].second));
	b.message(3 * S, std::move(ia.out[1].second));
	ia.out.clear();
	CHECK(b.version_of(0) == a.record_version && ib.out.size() == 1 && why_of(ib.out[0].second) == REC_OF);
	a.message(4 * S, std::move(ib.out[0].second));
	ib.out.clear();
	CHECK(a.version_of(1) == b.record_version && ia.out.empty());
	b.message(5 * S, digest_msg(a));	// they agree: nothing comes back
	CHECK(ib.out.empty());
	// c has the records of every node: all of b's groups differ from c's; an answer holds 4 (a datagram of
	// 1200 bytes), each answer starting one group further on (b has answered once already, a's digest: from
	// group 1, then from group 2)
	std::vector<PassedOn> all;
	for (int x = 3; x < lay.N; x++)
		all.push_back({ x, lay.home(x), true, ((uint64_t)1 << 32) + 1 });
	c.message(6 * S, passed_on_msg(all, 3));
	c.message(6 * S, passed_on_msg({ { 0, lay.home(0), false, a.record_version }, { 1, lay.home(1), false, b.record_version } }, 3));
	b.message(7 * S, digest_msg(c));
	b.message(7 * S, digest_msg(c));
	CHECK(ib.out.size() == 2 && groups_in(ib.out[0].second) == (std::vector<int>{ 1, 2, 3, 4 }) &&
	      groups_in(ib.out[1].second) == (std::vector<int>{ 2, 3, 4, 5 }) &&
	      ib.out[0].second.data.size() <= (size_t)lay.set.datagram_max);
	c.message(8 * S, std::move(ib.out[0].second));
	ib.out.clear();
	CHECK(ic.out.size() == 1 && why_of(ic.out[0].second) == REC_OF && ic.out[0].second.data.size() <= (size_t)lay.set.datagram_max &&
	      ic.out[0].second.data.size() + 20 > (size_t)lay.set.datagram_max);
	ic.out.clear();
	// b and c exchange until they agree: every message a datagram, a few exchanges
	std::map<int, std::pair<NodeProtocol *, FakeIo *>> at{ { 1, { &b, &ib } }, { 2, { &c, &ic } } };
	int exchanges = 0;
	bool small = true;
	for (; exchanges < 40; exchanges++) {
		bool agree = true;
		for (int g = 0; g < b.groups(); g++)
			agree = agree && b.digest(g) == c.digest(g);
		if (agree)
			break;
		(exchanges % 2 ? b : c).message((9 + exchanges) * S, digest_msg(exchanges % 2 ? c : b));
		for (bool moved = true; moved;) {
			moved = false;
			for (auto &[id, nio] : at) {
				std::vector<std::pair<int, Msg>> out = std::move(nio.second->out);
				nio.second->out.clear();
				for (auto &[to, m] : out) {
					small = small && m.data.size() <= (size_t)lay.set.datagram_max;
					if (at.count(to)) {
						at[to].first->message((9 + exchanges) * S, std::move(m));
						moved = true;
					}
				}
			}
		}
	}
	CHECK(exchanges > 2 && exchanges < 20 && small);
	CHECK(b.version_of(199) == ((uint64_t)1 << 32) + 1 && c.version_of(1) == b.record_version);
}

// An input that does not fit the state (a position other than the state's) is logged once and dropped,
// to be pulled again; not logged on every tick
static void test_wrong_input_dropped()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 6, io);	// shard 2: stage 1
	n.start(1 * S, 1, lay.stores[6]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Writer w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(m.h, Name{ V_HIDDEN, 0, 0, 0 });
	m.h.attempt = make_attempt(1, -1);
	m.h.src = 0;
	m.h.pos = 3;		// the state is at position 0
	m.h.T = 1;
	m.data = w.d;
	n.message(2 * S, std::move(m));
	for (uint64_t t = 2 * S; t < 3 * S; t += n.tick_ns())
		n.tick(t);
	int wrong = 0;
	for (const std::string &l : io.lines)
		wrong += l.find("WRONG") != std::string::npos;
	const RequestState &c = n.requests.at(1);
	CHECK(wrong == 1 && !c.kept.vals.count(Name{ V_HIDDEN, 0, 0, 0 }) && !c.computing.on && io.jobs.empty());
}

// M8: the compute side is told whether the request's next step is of as many tokens (Job::again), so that it
// builds a step's graphs to be kept only when they are to be run again. Stage 0 has it from the request's
// division, the next stage from its input's header (AGAIN), as the stage before was told. A prompt of 25
// tokens in chunks of 8 is cut 8, 8, 7, 2; then two generated tokens' steps, the last followed by none.
static void test_steps_again()
{
	const std::vector<bool> want = { true, false, false, false, true, false };
	CHECK(Division(25, 8).M() == 4 && Division(25, 8).T(2) == 7);
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io, io1;
	NodeProtocol n(lay, 4, io);	// shard 0: stage 0
	NodeProtocol n1(lay, 6, io1);	// shard 2: stage 1, of the same rank
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	n1.start(1 * S, 1, lay.stores[6]);
	n1.loaded(1 * S + 1, n1.load_epoch, true);
	uint64_t t = 2 * S;
	Record r;		// node 6, told to node 4: it hands its steps on to node 6
	r.shard = 2;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	n.message(++t, record_msg(r, 6));
	Request q;
	q.n_gen = 3;
	q.chunk_len = 8;
	q.prompt.assign(25, 5);
	n.message(++t, request_msg(q, make_attempt(1, -1), 8));
	for (int32_t step = 0; step < 6; step++) {
		RequestState &c = n.requests.at(1);
		if (step >= 4) {	// a generated token's step: the token of the step before, from the last stage
			Msg tk = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
			set_name(tk.h, Name{ V_TOKEN, 0, 0, step - 1 });
			tk.h.attempt = make_attempt(1, -1);
			tk.h.aux2 = 1;
			tk.h.src = 6;
			tk.data.resize(4);
			const int32_t tok = 9;
			memcpy(tk.data.data(), &tok, 4);
			n.message(++t, std::move(tk));
		}
		CHECK(c.computing.on && c.computing.step == step);
		Done d;
		d.hidden = { 1 };
		n.done(++t, n.load_epoch, 1, c.state.version, step, std::move(d));
	}
	CHECK(io.jobs.size() == 6 && io.again == want);
	// what it handed on: AGAIN as it was told; given to node 6, which is told the same
	int handed = 0;
	for (const auto &[x, m] : io.out)
		if (x == 6 && m.h.type == K_VALUE && value_name(m.h).kind == V_HIDDEN) {
			const int32_t step = value_name(m.h).step;
			CHECK(step == handed && ((m.h.flags & AGAIN) != 0) == want[step]);
			handed++;
			n1.message(++t, Msg(m));
			RequestState &c1 = n1.requests.at(1);
			CHECK(c1.computing.on && c1.computing.step == step);
			n1.done(++t, n1.load_epoch, 1, c1.state.version, step, Done{});
		}
	CHECK(handed == 6 && io1.again == want);
	CHECK(!io.logged("WRONG") && !io1.logged("WRONG"));
}

// A node started at time 0 (the simulation's first instant) has started: it takes messages and is ticked
static void test_start_at_zero()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io;
	NodeProtocol n(lay, 4, io);
	n.start(0, 1, lay.stores[4]);
	n.loaded(1, n.load_epoch, true);
	Record r;
	r.shard = 1;
	r.ready = true;
	r.version = (uint64_t)1 << 32;
	r.counter = 1;
	n.message(2, record_msg(r, 1));
	CHECK(n.directory[1].ready && n.directory[1].shard == 1);
	io.out.clear();
	n.tick(lay.ns(lay.set.poll_ms));
	CHECK(!io.out.empty());		// its record, told to its neighbours
}

// R1: a shard that could not be loaded sends the node back to its home shard, to load its own; an
// answer of a read since replaced does nothing
static void test_load_failed()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Msg a = assign_msg(2, n.record_version, 8, {});
	a.h.pos = 2;			// fetched from node 2
	n.message(2 * S, std::move(a));
	CHECK(n.shard == 2 && !n.ready && io.loads == 2);
	const uint32_t load_epoch = n.load_epoch;
	n.loaded(3 * S, load_epoch, false);
	CHECK(n.shard == 0 && !n.ready && io.loads == 3 && n.load_epoch != load_epoch && io.logged("could not load shard 2"));
	n.loaded(4 * S, load_epoch, true);	// the read replaced
	CHECK(!n.ready);
	n.loaded(5 * S, n.load_epoch, true);
	CHECK(n.ready && n.shard == 0);
	n.loaded(6 * S, n.load_epoch, false);	// on its home shard: it stays
	CHECK(n.shard == 0 && io.loads == 3);
}

// R1: a node whose home shard could not be loaded (its memory empty) stays on it, and loads it again
// after a while; then again, while it cannot
static void test_home_load_failed()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0
	n.start(1 * S, 1, lay.stores[4]);
	CHECK(io.loads == 1);
	n.loaded(2 * S, n.load_epoch, false);
	CHECK(n.shard == 0 && !n.ready && io.loads == 1 && io.logged("could not load shard 0"));
	uint64_t t = 2 * S;
	for (; t < 12 * S && io.loads == 1; t += n.tick_ns())
		n.tick(t);
	const uint64_t retry = lay.ns(lay.set.load_retry_ms);	// the tick after load_retry_ms, then one more
	CHECK(io.loads == 2 && t > 2 * S + retry && t <= 2 * S + retry + 2 * n.tick_ns() && io.logged("loads shard 0 again"));
	CHECK(n.shard == 0 && !n.ready);
	n.loaded(t, n.load_epoch, false);
	for (const uint64_t from = t; t < from + 10 * S && io.loads == 2; t += n.tick_ns())
		n.tick(t);
	CHECK(io.loads == 3 && n.shard == 0 && !n.ready);
	n.loaded(t, n.load_epoch, true);
	CHECK(n.ready && n.shard == 0);
	for (const uint64_t from = t; t < from + 20 * S; t += n.tick_ns())
		n.tick(t);
	CHECK(io.loads == 3);
	// assigned to another shard meanwhile: it loads that one, not its home shard again
	FakeIo io2;
	NodeProtocol m(lay, 4, io2);
	m.start(1 * S, 1, lay.stores[4]);
	m.loaded(2 * S, m.load_epoch, false);
	m.message(3 * S, assign_msg(1, m.record_version, 8, {}));
	CHECK(m.shard == 1 && io2.loads == 2);
	for (t = 3 * S; t < 20 * S; t += m.tick_ns())
		m.tick(t);
	CHECK(m.shard == 1 && io2.loads == 2);
}

int main()
{
	test_layout();
	test_division();
	test_packing();
	test_directory();
	test_client_polls();
	test_start_over();
	test_assign();
	test_assign_switches();
	test_ready_while_there();
	test_shape_learned_once();
	test_leaves_for_farther();
	test_takes_farther_state();
	test_sum_kept();
	test_made_pulled_at_once();
	test_mid_step_pulled_at_once();
	test_checkpoints_client();
	test_checkpoints_node();
	test_request_over();
	test_client_done();
	test_checkpoints_leave();
	test_pieces();
	test_push_across_switches();
	test_checkpoint_of_dropped_state();
	test_common_attempt();
	test_relay_direct();
	test_relay_heard();
	test_relay_client();
	test_relay_heard_client();
	test_client_relay();
	test_client_relay_heard();
	test_contract();
	test_admit();
	test_settings();
	test_dead_end();
	test_old_attempt_values();
	test_expiry();
	test_pusher();
	test_peer_moved();
	test_relay_middle();
	test_start_with_checkpoints();
	test_record_versions();
	test_storage_wiped();
	test_directory_digest();
	test_start_at_zero();
	test_wrong_input_dropped();
	test_steps_again();
	test_load_failed();
	test_home_load_failed();
	printf("protocol-tests: %d checks passed\n", checks);
	return 0;
}
