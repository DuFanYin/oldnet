// The protocol's tests (main.cpp): a client on given records: its polls, its two decisions (R9 assign, R10
// recompute), its polls once it has every token (POLL_DONE).
#include "tests/protocol/harness.h"

void test_client_polls()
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

void test_start_over()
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

void test_assign()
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
void test_assign_switches()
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

// R10's premise when an answer is lost: shard 3 has one node (node 7 never answers), and in the
// period in which both nodes of shard 2 say they have no usable state, node 3's answer to the latest
// poll is missing. Node 3's newest record stands while node 3 is there, so the client decides. A
// shard's lack of a usable state is another matter: that needs the latest poll's answers.
void test_ready_while_there()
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

// POLL_DONE, the client's side: its polls say it has every token once it has them, not before, nor while held (the
// simulation's, until it has checked the run)
void test_client_done()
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
