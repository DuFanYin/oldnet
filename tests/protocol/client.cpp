// The protocol's tests (main.cpp): a client on given records: its polls, its two decisions (Assign, Recompute), its
// polls once it has every token (POLL_DONE).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

void test_client_polls()
{
	Scene s;
	// the first poll: every node is polled for its record; the request is not sent (its requester sent it to every
	// node), each poll telling its node its place in the order of succession and the tokens it lacks (none yet)
	CHECK(s.net.of(K_POLL).size() == 8 && s.c.polls().poll_no() == 1 && s.net.of(K_REQUEST).empty());
	PollData pd;
	CHECK(unpack_poll(s.net.of(K_POLL)[0]->second.data, pd) && pd.tokens.empty());
	Request q;
	// nothing wrong: no decision
	s.period(2 * S, s.all());
	CHECK(s.c.counts().assigns == 0 && s.c.counts().recomputations.empty() && attempt_count(s.c.attempt()) == 1);
	CHECK(s.net.of(K_POLL).size() == 8 && s.net.of(K_POLL)[0]->second.h.step == 2 && s.net.of(K_ASSIGN).empty());

	// tokens: taken in order whatever order they come in; a different token for the same step is reported
	s.token(2 * S + 1, 6, 1, 71);
	CHECK(s.c.tokens().out().empty());
	s.token(2 * S + 2, 2, 0, 70);
	CHECK(s.c.tokens().out() == (std::vector<int32_t>{ 70, 71 }) && !s.net.logged("WRONG"));
	s.token(2 * S + 3, 3, 1, 71);
	CHECK(!s.net.logged("WRONG"));
	s.token(2 * S + 4, 3, 1, 72);
	CHECK(s.net.logged("WRONG") && s.c.tokens().out() == (std::vector<int32_t>{ 70, 71 }));

	// a node of stage 0 pulls the request and a token: the client has both
	s.net.out.clear();
	Msg a = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	a.h.src = 4;
	a.data = pack_names({ ValueName{ V_REQ, 0, 0, 0 }, ValueName{ V_TOKEN, 0, 0, 1 }, ValueName{ V_TOKEN, 0, 0, 3 } });
	s.c.message(2 * S + 5, std::move(a));
	CHECK(s.net.of(K_REQUEST).size() == 1 && s.net.of(K_REQUEST)[0]->first == 4);
	CHECK(unpack_request(s.net.of(K_REQUEST)[0]->second.data, q) && q.tokens == (std::vector<int32_t>{ 70, 71 }));
	CHECK(s.net.of(K_VALUE).size() == 1 && value_name(s.net.of(K_VALUE)[0]->second.h) == (ValueName{ V_TOKEN, 0, 0, 1 }));
}

void test_start_over()
{
	// Recompute: both nodes of shard 2 say their state is not usable, and no token came in the last poll period
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == (std::vector<int>{ 2 }) && attempt_count(s.c.attempt()) == 2);
		CHECK(s.net.of(K_REQUEST).empty() && s.net.of(K_POLL).size() == 8 && s.net.of(K_POLL)[0]->second.h.attempt == make_attempt(2, -1));
		// records that are still of the old attempt say nothing about the new one
		s.period(3 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1);
		// the new attempt, usable everywhere: nothing
		s.period(4 * S, s.all(make_attempt(2, -1)));
		CHECK(s.c.counts().recomputations.size() == 1 && attempt_count(s.c.attempt()) == 2);
	}
	// one node of the shard has a usable state: no recomputation
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().recomputations.empty() && s.c.counts().assigns == 0);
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
		CHECK(s.c.counts().recomputations.empty());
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
		CHECK(s.c.counts().recomputations.empty());
		s.period(6 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].t == 6 * S && s.c.counts().recomputations[0].shards == (std::vector<int>{ 2 }));
		CHECK(s.c.counts().assigns == 0);	// the shard has a ready node: nothing to assign
	}
	// tokens are still coming: first-hand evidence that every shard can go on. Not now.
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.token(1 * S + S / 2, 0, 0, 70);
		s.period(2 * S, who);
		CHECK(s.c.counts().recomputations.empty());
		s.period(3 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1);
	}
	// shard 3 without a ready node (both its nodes load it) while shard 2 cannot go on: recomputed at once, shard 2
	// alone, as a node of shard 3 would take the empty state; the stages that are there compute again meanwhile.
	// Without the empty state a checkpoint (empty_checkpoint), the client waits for every shard to have a ready
	// node; nothing is assigned (shard 3 is being read)
	for (bool empty : { true, false }) {
		Scene s;
		s.set.empty_checkpoint = empty;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		who[3].ready = who[7].ready = false;
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0);
		if (empty)
			CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].t == 2 * S &&
			      s.c.counts().recomputations[0].shards == (std::vector<int>{ 2 }));
		else
			CHECK(s.c.counts().recomputations.empty());
	}
	// Get's kept line: the last stage one past the prompt (step M), values kept one step; shard 1's nodes load it.
	// While they do, the client waits for them as before (the empty state counts: the nodes it took to be gone may
	// come back). Once node 1 is ready and says it has no state, the line counts: a node of shard 1 would take nothing
	// behind it (kept_from: a state after step M - 1 at least), so with no holder, or one of X(1, M - 1), the client
	// recomputes at once; with a holder of X(1, M) it does not
	for (int held : { -2, -1, 0 }) {
		Scene s;
		s.set.chunks_kept = s.set.steps_kept = 1;
		const int32_t M = s.c.M;
		auto who = s.all();
		for (int n = 0; n < s.lay.N; n++)
			who[n] = s.rec(n, true, make_attempt(1, -1), M + 1);
		for (int n : { 1, 5 }) {
			who[n] = s.rec(n);
			who[n].ready = false;
		}
		if (held > -2)
			who[0].checkpoints = { CheckpointEntry{ 1, 1, M + held, true } };
		for (int t = 2; t <= 4; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0 && s.c.counts().recomputations.empty());
		// (one period: node 1 told the holders and saying in the next it pulls nothing would be a dead end found)
		who[1] = s.rec(1, false, make_attempt(1, -1), NO_STATE);
		s.period(5 * S, who);
		if (held < 0)
			CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].t == 5 * S &&
			      s.c.counts().recomputations[0].shards == (std::vector<int>{ 1 }));
		else
			CHECK(s.c.counts().recomputations.empty());
	}
	// The line goes by the farthest the client has heard the last stage is in the attempt: what every node says it
	// knows of it counts (RequestStatus::top), and what was heard stays when its teller leaves the view
	// (Client::last_step). Values kept one step, the prompt one step (M = 1): the empty state is behind the line once the
	// last stage is at step 1, not at step 0. Shard 1's nodes load it, then node 1 is ready without a state. (a) The
	// last stage's records say step 0 throughout, but node 1 says it knows step 1: by its line it takes nothing, so
	// the client recomputes at once. (b) Nodes 2 and 3 of the last stage said step 1 while shard 1 loaded, then went
	// quiet past gone_ms; nodes 6 and 7 say step 0: the client still knows step 1, and recomputes at once. (c) Neither:
	// the client waits, node 1 would take the empty state
	for (char k : { 'a', 'b', 'c' }) {
		Scene s;
		s.set.chunks_kept = s.set.steps_kept = 1;
		CHECK(s.c.M == 1);
		auto who = s.all();
		for (int n = 0; n < s.lay.N; n++)
			who[n] = s.rec(n, true, make_attempt(1, -1), 0);
		for (int n : { 1, 5 }) {
			who[n] = s.rec(n);
			who[n].ready = false;
		}
		if (k == 'b')
			for (int n : { 2, 3 })
				who[n] = s.rec(n, true, make_attempt(1, -1), 1);
		for (int t = 2; t <= 3; t++)
			s.period(t * S, who);
		if (k == 'b')
			for (int n : { 2, 3 })
				who.erase(n);
		for (int t = 4; t <= 9; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0 && s.c.counts().recomputations.empty());
		CHECK(k != 'b' || (s.c.nodes().gone(2, s.c.now()) && s.c.nodes().gone(3, s.c.now())));
		who[1] = s.rec(1, false, make_attempt(1, -1), NO_STATE);
		if (k == 'a')
			who[1].requests[0].top = 1;
		s.period(10 * S, who);
		if (k == 'c')
			CHECK(s.c.counts().recomputations.empty());
		else
			CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].t == 10 * S &&
			      s.c.counts().recomputations[0].shards == (std::vector<int>{ 1 }));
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
		CHECK(s.c.counts().recomputations.empty());
	}
	// another client started a new attempt: follow it, and decide on the next poll's answers only
	{
		Scene s;
		auto who = s.all();
		who[0] = s.rec(0, true, make_attempt(3, -1));
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(attempt_count(s.c.attempt()) == 3 && s.c.counts().recomputations.empty() && s.net.logged("follows attempt 3"));
		s.period(3 * S, s.all(make_attempt(3, -1)));
		CHECK(attempt_count(s.c.attempt()) == 3 && s.c.counts().recomputations.empty());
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
	// Assign: the nodes of shard 3 never answer. Not there once gone_ms has passed; then the shard is given a node that
	// is not the lowest-numbered good one of its shard, one that stores the shard before one that would have to fetch
	// it.
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		for (int t = 2; t <= 5; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0);
		s.period(6 * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<StayingNode> keep;
		CHECK(m && s.c.counts().assigns == 1 && to == 6);	// 4 and 5 could go too; 6 stores shard 3
		CHECK(m->h.to == 3 && m->h.pos == -1 && m->h.attempt == (1u << 20));
		// by request, the node that stays on the shard it leaves and how far that one is
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<StayingNode>{ { 1, 2, make_attempt(1, -1), -1 } }));
		CHECK(s.c.counts().recomputations.empty());	// a node of shard 3 would take the empty state: not broken
		// one assignment at a time for a shard, while the node has not been seen to move: node 6 does not answer the
		// poll sent after it
		auto but6 = who;
		but6.erase(6);
		s.period(7 * S, but6);
		CHECK(s.c.counts().assigns == 1 && s.net.of(K_ASSIGN).empty());
		// it answers the next one with the record the assignment was sent for: the assignment did not get there
		// before that poll did; shard 3 is decided again at once, node 6 again
		s.period(8 * S, who);
		m = assign(s.net, &to);
		CHECK(m && s.c.counts().assigns == 2 && to == 6 && m->h.to == 3);
		// it moved and loads the shard: the shard is no longer without a node
		who[6].shard = 3;
		who[6].ready = false;
		who[6].version++;
		for (int t = 9; t <= 13; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 2 && s.c.counts().recomputations.empty());
		// ready, with no state of the request's attempt: in an attempt from -1 it takes the empty state (Get), so the
		// shard is not broken yet
		who[6].ready = true;
		who[6].version++;
		who[6].requests = { RequestStatus{ 1, make_attempt(1, -1), NO_STATE, false } };
		s.period(14 * S, who);
		CHECK(s.c.counts().recomputations.empty());
		// it took it and cannot go on from it (the values after it are gone), with no checkpoint to take: now the
		// chain of shard 3 is broken
		who[6].requests = { RequestStatus{ 1, make_attempt(1, -1), -1, false } };
		s.period(15 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == (std::vector<int>{ 3 }) && s.c.counts().assigns == 2);
	}
	// every other shard has one node left: nobody can go, and the shard stays empty
	{
		Scene s;
		std::map<int, NodeRecord> who;
		for (int n : { 0, 1, 2 })
			who[n] = s.rec(n);
		for (int t = 2; t <= 9; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0 && s.c.counts().recomputations.empty());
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
		std::vector<StayingNode> keep;
		CHECK(m && to == 4 && m->h.to == 3 && m->h.pos == 2);	// node 2 stores shards 2 and 3
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<StayingNode>{ { 1, 0, make_attempt(1, -1), -1 } }));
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
		CHECK(v.size() == 2 && s.c.counts().assigns == 2);
		std::map<int, std::pair<int, int>> got;		// shard -> node, its shard's source
		for (const auto *e : v)
			got[e->second.h.to] = { e->first, e->second.h.pos };
		CHECK(got == (std::map<int, std::pair<int, int>>{ { 2, { 4, 0 } }, { 3, { 5, 1 } } }));
		CHECK(s.c.assignments().fetching().size() == 2);
		for (int n : { 4, 5 }) {
			who[n].shard = n - 2;
			who[n].ready = true;
			who[n].version++;
		}
		s.period(7 * S, who);
		CHECK(s.c.assignments().fetching().empty());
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
	// the node does not take the assignment (its guard): it has done a step since its record, and is farther on
	// than node 2, named to stay. Its refusal carries its record as it is, which the client takes: node 6 stays
	// on shard 2 and node 2 goes (it stores shard 3 too), at the next period
	{
		Scene s;
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		std::vector<StayingNode> keep;
		CHECK(m && to == 6 && unpack_keep(m->data, keep) && keep == (std::vector<StayingNode>{ { 1, 2, make_attempt(1, -1), -1 } }));
		who[6] = s.rec(6, true, make_attempt(1, -1), 0);
		s.tell(6 * S + 1, 6, who[6], REC_REFUSE, 3);
		CHECK(s.c.nodes().of(6).rec.requests.at(0).done == 0);
		s.period(7 * S, who);
		m = assign(s.net, &to);
		keep.clear();
		CHECK(m && to == 2 && m->h.to == 3 && s.c.counts().assigns == 2);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<StayingNode>{ { 1, 6, make_attempt(1, -1), 0 } }));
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
		std::vector<StayingNode> keep;
		CHECK(m && to == 2 && m->h.to == 3);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<StayingNode>{ { 1, 6, make_attempt(1, -1), 40 } }));
		CHECK(s.c.counts().recomputations.empty());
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
		std::vector<StayingNode> keep;
		CHECK(m && to == 0 && m->h.to == 3);
		CHECK(unpack_keep(m->data, keep) && keep == (std::vector<StayingNode>{ { 1, 4, make_attempt(1, -1), -1 } }));
	}
}

// Assign with domains. A multicast reaches one domain: a node of a stage in another domain than the node that takes a
// shard of it over costs a copy of every partial sum. Of the nodes that can go, those that store the shard first, then
// those in the domain with most of the stage, then by number; the shard is fetched from a node in the same domain of
// those as ready and as busy. With one domain, or none given, the order is the old one.
void test_assign_domains()
{
	// 2 stages of 2 shards, 12 nodes: n, n + 4 and n + 8 on shard n mod 4, node n storing shards n mod 4
	// and the next. Shard 3's nodes (3, 7, 11) are gone. Who can go: 4 and 8 (shard 0), 5 and 9 (shard 1),
	// 6 and 10 (shard 2); 6 and 10 store shard 3.
	Layout lay = ring_layout(2, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.chunk_len = 64;
	Cap net;
	Client c(lay, set, net, 12, client_start(set, 1, std::vector<int32_t>(20, 5), 4));
	c.start(1 * S);
	std::vector<ViewEntry> ans(lay.N);
	View fresh(c.nodes(), c.now());
	for (int n = 0; n < lay.N; n++)
		if (lay.home(n) != 3) {
			NodeRecord &r = ans[n].rec;
			r.shard = lay.home(n);
			r.ready = true;
			r.version = 1u << 20;
			r.stores.assign(lay.stores[n].begin(), lay.stores[n].end());
			r.requests = { RequestStatus{ 1, make_attempt(1, -1), -1, true } };
			ans[n].t = 1 * S;
			fresh.add(n, ans[n]);
		}
	auto order = [&] {
		std::vector<int> v;
		for (const auto &m : c.assignments().movable(3, protocol::ShardSummary(c.lay, c.set, c.req_id, c.attempt(), fresh), c.simulation.blind))
			v.push_back(m.node);
		return v;
	};
	// one domain, or none given: those that store the shard, then by number
	CHECK(order() == (std::vector<int>{ 6, 10, 4, 5, 8, 9 }));
	lay.set_domains({});
	CHECK(order() == (std::vector<int>{ 6, 10, 4, 5, 8, 9 }));
	// Three domains; on stage 1, nodes 2 and 10 in domain 1, node 6 in domain 2. Of those that store shard 3,
	// node 10 (one of the stage in another domain) before node 6 (two); then node 8 (domain 1: one), node 5
	// (domain 2: two), nodes 4 and 9 (domain 0: three)
	lay.set_domains({ 0, 0, 1, 1, 0, 2, 2, 2, 1, 0, 1, 2 });
	CHECK(order() == (std::vector<int>{ 10, 6, 8, 5, 4, 9 }));
	// a node loading a shard of the stage is on it: node 5 (domain 2) loads shard 2, and domains 1 and 2
	// have two of the stage each
	ans[5].rec.shard = 2;
	ans[5].rec.ready = false;
	CHECK(order() == (std::vector<int>{ 6, 10, 5, 8, 4, 9 }));
	ans[5].rec.shard = 1;
	ans[5].rec.ready = true;

	// node 4 (domain 0) fetches shard 3, which nodes 2, 6 and 10 store: from node 6, in domain 0
	lay.set_domains({ 0, 0, 1, 1, 0, 2, 0, 2, 1, 0, 1, 2 });
	CHECK(c.assignments().fetch_from(4, 3, fresh) == 6);
	CHECK(c.assignments().fetch_from(8, 3, fresh) == 2);		// node 8, in domain 1: node 2 (10 is too)
	// one that is ready, or has fewer fetches going from it, comes first all the same
	ans[6].rec.ready = false;
	CHECK(c.assignments().fetch_from(4, 3, fresh) == 2);
	ans[6].rec.ready = true;
	ProtocolTest::fetching(c)[9] = { 3, 6 };
	CHECK(c.assignments().fetch_from(4, 3, fresh) == 2);
	ProtocolTest::fetching(c).clear();
	// node 5 (domain 2) fetches shard 3, which no node of its domain stores: from node 2 (domain 1), the
	// lowest-numbered; with node 9 (domain 0) fetching from node 10 (domain 1), from node 6 (domain 0: no fetch goes
	// out of it), not node 2, whose domain's link out carries node 9's fetch already
	CHECK(c.assignments().fetch_from(5, 3, fresh) == 2);
	ProtocolTest::fetching(c)[9] = { 3, 10 };
	CHECK(c.assignments().fetch_from(5, 3, fresh) == 6);
	ProtocolTest::fetching(c).clear();
	// one domain: the lowest-numbered
	lay.set_domains(std::vector<int>(lay.N, 0));
	CHECK(c.assignments().fetch_from(4, 3, fresh) == 2);

	// The two together, by the answers to the polls (2 stages of 2 shards, 8 nodes: nodes n and n + 4 on
	// shard n). Shard 3's nodes never answer; no node that can go (4, 5, 6) stores shard 3, nodes 1 and
	// 2 do. With one domain node 4 goes and fetches the shard from node 1.
	for (bool domains : { false, true }) {
		Scene s;
		if (domains)	// stage 1's nodes 2 and 6 in domain 1, with node 5; node 1 in domain 0
			s.lay.set_domains({ 0, 0, 1, 1, 0, 1, 1, 1 });
		auto who = s.all();
		who.erase(3);
		who.erase(7);
		who[1].stores = { 1, 3 };
		who[2].stores = { 2, 3 };	// as one domain has it (in domains shard 3 has a home node in node 2's)
		who[6].stores = { 2 };
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		CHECK(m && m->h.to == 3 && to == (domains ? 5 : 4) && m->h.pos == (domains ? 2 : 1));
	}
}

// Recompute on the view (Polling): each node's newest record stands while the node is there. Shard 3 has one node (node
// 7 never answers), and in the period in which both nodes of shard 2 say they have no usable state, node 3's answer to
// the latest poll is missing: node 3's record stands, so the client decides. So do the records of shard 2's nodes when
// their answers to the latest poll are missing; a telling older than the record the client has, that comes late, does
// not replace it.
void test_ready_while_there()
{
	{
		Scene s;
		auto who = s.all();
		who.erase(7);
		for (int t = 2; t <= 6; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().recomputations.empty() && s.c.counts().assigns == 0);
		who.erase(3);
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(7 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == (std::vector<int>{ 2 }) && s.c.counts().assigns == 0);
	}
	// node 3 has been silent for gone_ms (heard last at 1.5 s): its record no longer stands, shard 3 has no node,
	// and the client assigns it a node; in the same period it recomputes shard 2, without waiting for the new node:
	// a node of shard 3 would take the empty state, and so would its new node, of the new attempt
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
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().assigns == 1);
	}
	// the nodes of shard 2 said a period ago that they have no usable state, and their answers to the
	// latest poll are missing: their records stand
	{
		Scene s;
		auto who = s.all();
		s.token(1 * S + S / 2, 0, 0, 70);	// a token in the last period: not now
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, who);
		CHECK(s.c.counts().recomputations.empty());
		who.erase(2);
		who.erase(6);
		s.period(3 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == (std::vector<int>{ 2 }));
	}
	// node 6 said at its fifth telling that it has no usable state; then comes its fourth (late), or its sixth,
	// saying it has one: only the sixth is taken
	for (uint32_t later : { 4u, 6u }) {
		Scene s;
		auto who = s.all();
		s.token(1 * S + S / 2, 0, 0, 70);
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		who[6].counter = 5;
		s.period(2 * S, who);
		who[6] = s.rec(6, true);
		who[6].counter = later;
		s.period(3 * S, who);
		CHECK(s.c.counts().recomputations.size() == (later < 5 ? 1u : 0u));
		CHECK(s.c.nodes().of(6).rec.counter == std::max(5u, later));
	}
}

// ask_neighbours, a client's side. Node 3 answers until 1.5 s, then never; node 7, the other node of shard 3, never.
// Once it has not heard from node 3 for two periods the client asks of it in its polls to the nodes on shards next to
// shard 3 (1, 2 and 3: nodes 1, 2, 5, 6 and 7), not to those on shard 0. Node 2 says from 4.5 s on that it heard
// from node 3 0.1 s before: node 3 is there, and shard 3 has a node all along. Node 3 is gone at 6 s, and shard 3 is
// assigned a node, when the client does not ask (ask_neighbours off), when node 2 last heard from it more than
// gone_ms before, or never did, or when node 2's answers come three periods late: it heard from node 3 0.1 s before
// the poll it answers, four periods before, not 0.1 s before the answer came. A record of node 3 that node 2 has,
// told later than the client's, is taken; one told earlier is not.
void test_ask_neighbours()
{
	for (int k = 0; k < 5; k++) {
		Scene s;
		s.set.ask_neighbours = k != 1;
		const uint64_t a1 = make_attempt(1, -1);
		auto who = s.all();
		who.erase(7);
		s.period(2 * S, who);
		who.erase(3);
		for (int t = 3; t <= 8; t++) {
			const NeighbourReport of3{ 3, k == 2 ? 4100 : k == 3 ? -1 : 100, 3, true, 1u << 20, 0, true, RequestStatus{ 1, a1, -1, true } };
			if (t >= 5 && k != 4)
				who[2].heard = { of3 };
			if (t >= 5 && k == 4) {
				NodeRecord late = who[2];
				late.heard = { of3 };
				s.tell(t * S - S / 2, 2, late, REC_POLL, -1, 3);
			}
			s.period(t * S, who);
			int to = -1;
			if (const Msg *m = assign(s.net, &to)) {	// the node takes it
				who[to].shard = m->h.to;
				who[to].ready = false;
				who[to].version++;
			}
			if (t == 4 && k != 1) {		// the polls out at 4 s
				for (const auto *p : s.net.of(K_POLL)) {
					PollData pd;
					CHECK(unpack_poll(p->second.data, pd));
					const std::vector<int> &about = pd.about;
					const bool near = p->first != 0 && p->first != 4;
					CHECK(near == (std::find(about.begin(), about.end(), 3) != about.end()) || p->first == 3);
				}
			}
		}
		CHECK(s.c.counts().assigns == (k == 0 ? 0u : 1u) && s.c.counts().recomputations.empty());
		CHECK(s.c.nodes().gone(3, s.c.now()) == (k != 0));
		if (k != 0)
			continue;
		// node 2's record of node 3 says, at its third telling, that its state is not usable: taken, and shard 3
		// (node 7 gone) has no usable state
		who[2].heard[0].counter = 3;
		who[2].heard[0].said.usable = false;
		s.period(9 * S, who);
		CHECK(s.c.nodes().of(3).rec.counter == 3 && !s.c.nodes().of(3).rec.requests.at(0).usable);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == (std::vector<int>{ 3 }));
		// its second telling, late: not taken
		who[2].heard[0].counter = 2;
		who[2].heard[0].said = RequestStatus{ 1, s.c.attempt(), -1, true };
		s.period(10 * S, who);
		CHECK(s.c.nodes().of(3).rec.counter == 3 && !s.c.nodes().of(3).rec.requests.at(0).usable);
	}
}

// Polling: a client that hears no node decides nothing. Every node answers until 1.5 s, shard 3's two nodes until 2.5
// s, then none: at 6 s the nodes of shards 0, 1 and 2 are gone and those of shard 3 are there by their records, but
// nobody answered the latest poll: no assignment. Shard 3's nodes answering again at 7.5 s, the client decides again,
// on the poll of 7 s: the other nodes, gone, were last polled at 6 s, while it heard no node, and are not taken as not
// there; polled at 8 s and silent, at 9 s shards 0, 1 and 2 have no node, and node 7, the one of shard 3 that can go,
// is assigned one of them. Shard 3's nodes are quiet at 6 s, which alone would stop the assignment: so also with shard
// 3's nodes (the last stage) sending the client tokens from 3.5 s without answering a poll (its polls reach no node:
// they are heard of, not quiet).
void test_cut_off()
{
	for (int k : { 0, 2 }) {
		Scene s;
		auto who = s.all();
		s.period(2 * S, who);
		s.period(3 * S, { { 3, who[3] }, { 7, who[7] } });
		for (int t = 4; t <= 6; t++) {
			if (k == 2)
				for (int n : { 3, 7 })
					s.token(t * S - S / 2, n, t - 4, 5);
			s.period(t * S, {});
		}
		CHECK(s.c.counts().assigns == 0 && s.c.nodes().gone(0, s.c.now()) && !s.c.nodes().gone(3, s.c.now()) && !s.c.nodes().gone(7, s.c.now()));
		CHECK(s.c.nodes().quiet(3, s.c.now()) == (k == 0));
		s.period(7 * S, {});
		s.period(8 * S, { { 3, who[3] }, { 7, who[7] } });
		CHECK(s.c.counts().assigns == 0);
		s.period(9 * S, { { 3, who[3] }, { 7, who[7] } });
		CHECK(s.c.counts().assigns == 1 && s.net.logged("assigns node 7"));
	}
}

// A quiet node (not heard of for two poll periods) is neither relied on nor taken as gone. Shard 3's nodes (3, 7)
// answer until 2 s (heard at 1.5 s): gone at 6 s, and the shard is given a node. (a) Node 6, the node that would go
// (it stores shard 3), answers until 3 s: quiet at 6 s, and shard 2 lends none: node 4 goes, fetching shard 3 from
// node 2. (b) Node 2, farther on than node 6, answers until 3 s: which of shard 2's nodes stays is not known, and node 6
// does not go: node 4 does, fetching from node 6. (c) Node 5, on shard 2 by its record, answers until 3 s: quiet at
// 6 s, but not the node that stays there (node 2, as far on and lower-numbered): node 6 goes.
void test_quiet()
{
	const uint64_t a1 = make_attempt(1, -1);
	for (int k = 0; k < 2; k++) {
		const bool farther = k == 1;
		Scene s;
		auto who = s.all();
		if (farther)
			who[2] = s.rec(2, true, a1, 3);
		s.period(2 * S, who);
		who.erase(3);
		who.erase(7);
		s.period(3 * S, who);
		who.erase(farther ? 2 : 6);
		for (int t = 4; t <= 5; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0 && s.c.nodes().quiet(farther ? 2 : 6, s.c.now()) && !s.c.nodes().gone(3, s.c.now()));
		s.period(6 * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		CHECK(m && to == 4 && m->h.pos == (farther ? 6 : 2));
	}
	{
		Scene s;
		auto who = s.all();
		who[5].shard = 2;
		s.period(2 * S, who);
		who.erase(3);
		who.erase(7);
		s.period(3 * S, who);
		who.erase(5);
		for (int t = 4; t <= 5; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0 && s.c.nodes().quiet(5, s.c.now()) && !s.c.nodes().gone(3, s.c.now()));
		s.period(6 * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		CHECK(m && to == 6 && m->h.pos == -1);
	}
	// Recompute: shard 3's node 7 said at 1.5 s that it has no state of the attempt, then is silent; node 3 says so
	// from 5 s. The shard is without a usable state once node 7 is gone (6 s), not while it is quiet.
	{
		Scene s;
		auto who = s.all();
		who[7] = s.rec(7, false);
		s.period(2 * S, who);
		who.erase(7);
		for (int t = 3; t <= 4; t++)
			s.period(t * S, who);
		who[3] = s.rec(3, false);
		s.period(5 * S, who);
		CHECK(s.c.counts().recomputations.empty());
		s.period(6 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == (std::vector<int>{ 3 }));
	}
	// Recompute: shard 1's one ready node (node 1, the other loading) answers until 2 s: quiet from 4 s, it still
	// counts as the shard's ready node (all_ready: without any_holder Recompute waits for every shard to have one),
	// and shard 3, without a usable state from 5 s, is recomputed at 5 s (it is not known of a node heard a moment ago
	// either that it is there through the recomputation)
	{
		Scene s;
		s.set.any_holder = false;
		auto who = s.all();
		who[5].ready = false;
		s.period(2 * S, who);
		who.erase(1);
		for (int t = 3; t <= 4; t++)
			s.period(t * S, who);
		who[3] = s.rec(3, false);
		who[7] = s.rec(7, false);
		s.period(5 * S, who);
		CHECK(s.c.nodes().quiet(1, s.c.now()) && s.c.counts().recomputations.size() == 1u);
	}
}

// backoff_max: a node gone is polled every 2, 4, 8, 16, 16 ... periods, and asked of only in those periods' polls;
// every period again once a neighbour says it heard from it. Node 3 answers until 2 s: gone at 6 s. With
// backoff_max 0, every period.
void test_backoff()
{
	for (int most : { 16, 0 }) {
		Scene s;
		s.set.backoff_max = most;
		auto who = s.all();
		s.period(2 * S, who);
		who.erase(3);
		std::vector<int> polled, asked;
		for (int t = 3; t <= 62; t++) {
			if (t == 53)
				who[2].heard = { NeighbourReport{ 3, 100, 3, true, 1u << 20, 0, false, RequestStatus{} } };
			if (t == 55)
				who[2].heard.clear();
			s.period(t * S, who);
			bool to3 = false, of3 = false;
			for (const auto *p : s.net.of(K_POLL)) {
				PollData pd;
				CHECK(unpack_poll(p->second.data, pd));
				const std::vector<int> &about = pd.about;
				to3 = to3 || p->first == 3;
				of3 = of3 || std::find(about.begin(), about.end(), 3) != about.end();
			}
			if (to3)
				polled.push_back(t);
			if (of3)
				asked.push_back(t);
		}
		if (most == 0) {
			CHECK(polled.size() == 60 && asked.size() == 59);	// asked of from 4 s (not heard for two periods)
			continue;
		}
		// heard of at 52.9 s last (0.1 s before the poll of 53 s that node 2 answered): gone again at 57 s, and
		// polled every 2, 4 ... periods again
		CHECK(polled == (std::vector<int>{ 3, 4, 5, 6, 8, 12, 20, 36, 52, 53, 54, 55, 56, 57, 59 }));
		CHECK(asked == (std::vector<int>{ 4, 5, 6, 8, 12, 20, 36, 52, 53, 54, 55, 56, 57, 59 }));
	}
}

// backoff_max: a node gone is taken as not there only on the latest poll, the one the client decides on. (a) Assign:
// every node answers until 1.5 s, then the client is cut off; shard 3's nodes (3, 7: the last stage) send it tokens
// until 4.5 s. The others are gone at 6 s (gone_ms 4 s; polled at 6, 8, 12, 20), nodes 3 and 7 at 9 s (polled at 9, 11,
// 15, 23). The cut heals at 20.5 s, or at 12.5 s: a node answers the polls it is sent. At 21 s (13 s) the others have
// answered the poll of 20 s (12 s), nodes 3 and 7 were last polled at 15 s (11 s, the poll before the latest): shard 3
// is not taken to be without a node; they are polled at 21 s (13 s), out of their turn, answer, and are there. With
// backoff_max 0 every node answers the poll of 20 s (12 s): no assignment either.
void test_probe()
{
	auto polls = [](const Scene &s) {
		std::set<int> to;
		for (const auto *p : s.net.of(K_POLL))
			to.insert(p->first);
		return to;
	};
	for (int heals : { 21, 13 })
		for (int most : { 16, 0 }) {
			Scene s;
			s.set.backoff_max = most;
			const auto all = s.all();
			s.period(2 * S, all);
			std::set<int> polled, at_heal;
			for (int t = 3; t <= 24; t++) {
				std::map<int, NodeRecord> who;
				if (t >= heals)
					for (int n : polled)
						who[n] = all.at(n);
				if (t <= 5)
					for (int n : { 3, 7 })
						s.token(t * S - S / 2, n, t - 3, 5);
				s.period(t * S, who);
				polled = polls(s);
				if (t == 10)
					CHECK(s.c.nodes().gone(0, s.c.now()) && s.c.nodes().gone(3, s.c.now()) && s.c.counts().assigns == 0);
				if (t == heals)
					at_heal = polled;
			}
			CHECK(s.c.counts().assigns == 0 && !s.c.nodes().gone(3, s.c.now()) && !s.c.nodes().gone(7, s.c.now()));
			CHECK(at_heal.count(3) && at_heal.count(7));
		}
	// (b) Recompute: shard 3's node 3, the one with its state, is cut off from 2 s (gone at 6 s, polled at 6, 8, 12,
	// 20); node 7 says from 17 s that its state is not usable. Node 3's poll of 12 s is too old to take the shard to be
	// without a usable state: the recomputation waits and node 3 is polled at 17 s. Back from 16.5 s, it answers and
	// nothing is recomputed; still cut off, the shard is recomputed at 18 s, on the poll of 17 s. With backoff_max 0,
	// node 3 back answers the poll of 16 s; cut off, the shard is recomputed at 17 s.
	for (int k = 0; k < 4; k++) {
		const bool back = k % 2 == 0;
		Scene s;
		s.set.backoff_max = k < 2 ? 16 : 0;
		auto all = s.all();
		s.period(2 * S, all);
		std::set<int> polled;
		size_t at17 = 0;
		for (int t = 3; t <= 19; t++) {
			if (t == 17)
				all[7] = s.rec(7, false);
			std::map<int, NodeRecord> who = all;
			who.erase(3);
			if (back && t >= 17 && polled.count(3))
				who[3] = all.at(3);
			s.period(t * S, who);
			polled = polls(s);
			if (t == 17)
				at17 = s.c.counts().recomputations.size();
		}
		CHECK(at17 == (!back && k >= 2 ? 1u : 0u));
		CHECK(s.c.counts().recomputations.size() == (back ? 0u : 1u));
	}
	// (c) Assign, a shard's gone nodes on one poll: the client is cut off from 1.5 s as in (a); node 3 sends it tokens
	// until 4.5 s, node 7 until 5.5 s, and neither answers again: node 3 is polled at 9, 11, 15 ..., node 7 at 10, 12,
	// 16 .... The cut heals at 12.5 s for the others. At 13 s node 7 is on the latest poll (12 s) and node 3 is not:
	// both are polled at 13 s, and at 14 s shard 3 has no node and is given one. Polling node 3 alone would leave node
	// 7 out of the poll of 13 s (its turn is 16 s), and the two would take turns, never on one poll. So also with node
	// 2 (stage 1) at the last step, shard 3 not needed (Recompute asks for no node of it: Assign alone).
	for (bool needed : { true, false }) {
		Scene s;
		auto all = s.all();
		if (!needed)
			all[2] = s.rec(2, true, make_attempt(1, -1), 3);
		s.period(2 * S, all);
		std::set<int> polled;
		int at = -1;
		for (int t = 3; t <= 24 && at < 0; t++) {
			std::map<int, NodeRecord> who;
			if (t >= 13)
				for (int n : polled)
					if (n != 3 && n != 7)
						who[n] = all.at(n);
			for (int n : { 3, 7 })
				if (t <= (n == 3 ? 5 : 6))
					s.token(t * S - S / 2, n, t - 3, 5);
			s.period(t * S, who);
			polled = polls(s);
			if (s.c.counts().assigns > 0)
				at = t;
		}
		CHECK(at == 14);
	}
	// (d) Recompute, the broken shards' gone nodes on one poll: node 3 (shard 3) is cut off from 2 s (polled at 6, 8,
	// 12, 20), node 2 (shard 2) from 3 s (polled at 7, 9, 13, 21); nodes 6 and 7 say from 13 s that their states are
	// not usable. At 13 s node 3 is on the latest poll (12 s) and node 2 is not: both are polled at 13 s, and at 14 s
	// shards 2 and 3 are recomputed. Polling node 2 alone would leave node 3 out of the poll of 13 s, and the two would
	// take turns.
	{
		Scene s;
		auto all = s.all();
		s.period(2 * S, all);
		int at = -1;
		for (int t = 3; t <= 24 && at < 0; t++) {
			if (t == 13) {
				all[6] = s.rec(6, false);
				all[7] = s.rec(7, false);
			}
			std::map<int, NodeRecord> who = all;
			who.erase(3);
			if (t >= 4)
				who.erase(2);
			s.period(t * S, who);
			if (!s.c.counts().recomputations.empty())
				at = t;
		}
		CHECK(at == 14 && s.c.counts().recomputations[0].shards == (std::vector<int>{ 2, 3 }));
	}
	// (e) Recompute held by its other conditions every other period: node 3 (shard 3) is cut off from 3 s (polled at 7,
	// 9, 13, 21), node 7 says from 13 s that its state is not usable, and node 6 sends tokens at 13.5, 15.5 and 17.5 s
	// (no recomputation within a period of a token). The gone node a pending recomputation rests on is polled in every
	// poll, held or not: polled at 13 and 14 s, the shard is recomputed at 15 s. Polled only when the recomputation
	// waits on it, its poll would be old at 15, 17 and 19 s, and the recomputation would be at 20 s. (f) The same
	// without tokens, the others answering only every other poll from 13 s (the client decides at 13, 15 ...): node 3,
	// asked for at 13 s, is polled at 14 s too, and the shard is recomputed at 15 s; asked for only in the periods
	// that decide, it would never be on the latest poll when the client decides.
	for (bool tokens : { true, false }) {
		Scene s;
		auto all = s.all();
		s.period(2 * S, all);
		int at = -1;
		for (int t = 3; t <= 24 && at < 0; t++) {
			if (t == 13)
				all[7] = s.rec(7, false);
			std::map<int, NodeRecord> who = all;
			if (t >= 4)
				who.erase(3);
			if (!tokens && t >= 14 && t % 2 == 0)
				who.clear();
			if (tokens && t >= 14 && t <= 18 && t % 2 == 0)
				s.token(t * S - S / 2, 6, t / 2 - 7, 5);
			s.period(t * S, who);
			if (!s.c.counts().recomputations.empty())
				at = t;
		}
		CHECK(at == 15);
	}
}

// Recompute: a shard without a usable state has the client recompute only when a step still to be made needs it. The
// request's last step is step 3 (the prompt's one step gives the first token, three steps the others). Shard 2
// (stage 1) has no usable state; node 3 (shard 3, stage 1) has done step 3, usable, in this attempt: its stage's sums
// and what it hands on stand for shard 2's, nothing is recomputed. It is, when node 3 has done step 2 only, when its
// state is not usable, or when the node that has done step 3 is of stage 0 (node 1).
void test_needed()
{
	for (int k = 0; k < 4; k++) {
		Scene s;
		const uint64_t a1 = make_attempt(1, -1);
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		if (k == 3)
			who[1] = s.rec(1, true, a1, 3);
		else
			who[3] = s.rec(3, k != 2, a1, k == 1 ? 2 : 3);
		s.period(2 * S, who);
		CHECK(s.c.counts().recomputations.size() == (k == 0 ? 0u : 1u));
	}
	// shard 0 (stage 0) without a usable state, node 1 of stage 0 has done the last step: not needed; of the last
	// stage, shard 3, with node 2 at the last step: not needed either (node 2 has the last token)
	for (int q : { 0, 3 }) {
		Scene s;
		auto who = s.all();
		who[q] = s.rec(q, false);
		who[q + 4] = s.rec(q + 4, false);
		const int other = q == 0 ? 1 : 2;
		who[other] = s.rec(other, true, make_attempt(1, -1), 3);
		s.period(2 * S, who);
		CHECK(s.c.counts().recomputations.empty());
	}
	// shard 0 (stage 0) without a usable state; every shard of stage 1 has a node at step 2 holding the last step's
	// input (nodes 2 and 3): nothing stage 0 makes is asked for again, not needed. It is when node 3 does not hold
	// it, or its state is not usable (node 7, at -1 without it, holds nothing either)
	for (int k = 0; k < 3; k++) {
		Scene s;
		const uint64_t a1 = make_attempt(1, -1);
		auto who = s.all();
		who[0] = s.rec(0, false);
		who[4] = s.rec(4, false);
		who[2] = s.rec(2, true, a1, 2, true);
		who[3] = s.rec(3, k != 2, a1, 2, k != 1);
		s.period(2 * S, who);
		CHECK(s.c.counts().recomputations.size() == (k == 0 ? 0u : 1u));
	}
	// three stages: shard 0 (stage 0) without a usable state; every shard of stage 2 holds the last step's input
	// (nodes 4 and 5), stage 1 nothing: stage 1 is not needed, so neither is stage 0. It is when node 5 does not
	// hold it (stage 1, needed then, does not hold it either). Not when stage 2 holds nothing but every shard of
	// stage 1 holds it (nodes 2 and 3): stage 2 is needed, stage 1 is, and stage 0 is not
	for (int k = 0; k < 3; k++) {
		Scene s(3);
		const uint64_t a1 = make_attempt(1, -1);
		auto who = s.all();
		who[0] = s.rec(0, false);
		who[6] = s.rec(6, false);
		if (k == 2) {
			who[2] = s.rec(2, true, a1, 2, true);
			who[3] = s.rec(3, true, a1, 2, true);
		} else {
			who[4] = s.rec(4, true, a1, 2, true);
			who[5] = s.rec(5, true, a1, 2, k == 0);
		}
		s.period(2 * S, who);
		CHECK(s.c.counts().recomputations.size() == (k == 1 ? 1u : 0u));
	}
}

// POLL_DONE, the client's side: its polls say it has every token once it has them, not before, nor while held (the
// simulation's, until it has checked the run)
void test_client_done()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	auto flags = [&](Client &c) {
		io.out.clear();
		ProtocolTest::now(c) = 2 * S;
		ProtocolTest::poll(c);
		std::set<uint16_t> f;
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_POLL)
				f.insert(m.h.flags);
		return f;
	};
	Client a(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4, { 70, 71 }));
	a.start(1 * S);
	CHECK(!a.done() && flags(a) == (std::set<uint16_t>{ 0 }));
	Client b(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4, { 70, 71, 72, 73 }));
	b.start(1 * S);
	CHECK(b.done() && flags(b) == (std::set<uint16_t>{ POLL_DONE }));
	b.simulation.hold_done = true;
	CHECK(flags(b) == (std::set<uint16_t>{ 0 }));
	b.simulation.hold_done = false;
	CHECK(flags(b) == (std::set<uint16_t>{ POLL_DONE }));
	// with its last token it says so at once (not held), and has told it once every node not gone answered since
	for (bool held : { false, true }) {
		Client c(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4, { 70, 71 }));
		c.start(1 * S);
		c.simulation.hold_done = held;
		auto token = [&](uint64_t t, int k) {
			Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 0);
			set_name(m.h, ValueName{ V_TOKEN, 0, 0, c.M - 1 + k });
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
		CHECK(!c.done() && polls_done() == 0 && c.done_poll() == 0);
		token(1 * S + 2, 3);
		CHECK(c.done() && polls_done() == (held ? 0 : lay.N) && c.done_poll() == (held ? 0 : c.polls().poll_no()) && !c.told_done());
		if (held)
			continue;
		auto answer = [&](uint64_t t, int x, uint32_t poll) {
			NodeRecord r;
			r.shard = lay.home(x);
			r.ready = true;
			r.version = 1u << 20;
			Msg m = record_msg(r, x, REC_POLL, 1);
			m.h.step = poll;
			c.message(t, std::move(m));
		};
		for (int x = 0; x < lay.N; x++)
			answer(1 * S + 3, x, x == 5 ? c.done_poll() - 1 : c.done_poll());	// node 5 answers an earlier poll
		CHECK(!c.told_done());
		answer(1 * S + 4, 5, c.done_poll());
		CHECK(c.told_done());
	}
}
