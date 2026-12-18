// Tests of a client's two decisions, and what its view tells of the request (protocol/coordinator/decisions.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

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
	// shard 3 without a ready node (both its nodes load it, and say they can go on: they take the start once ready) while
	// shard 2 cannot go on: recomputed at once, shard 2 alone; the stages that are there compute again meanwhile.
	// Nothing is assigned (shard 3 is being read)
	{
		Scene s;
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		who[3].ready = who[7].ready = false;
		for (int t = 2; t <= 8; t++)
			s.period(t * S, who);
		CHECK(s.c.counts().assigns == 0);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].t == 2 * S &&
		      s.c.counts().recomputations[0].shards == (std::vector<int>{ 2 }));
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
		CHECK(read_keep(*m, keep) && keep == (std::vector<StayingNode>{ { 1, 2, make_attempt(1, -1), -1 } }));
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
		// ready, with no state of the request's attempt: in an attempt from -1 it takes the empty state (Get), and its
		// record says it can go on: the shard is not stuck yet
		who[6].ready = true;
		who[6].version++;
		who[6].requests = { RequestStatus{ 1, make_attempt(1, -1), NO_STATE, true } };
		s.period(14 * S, who);
		CHECK(s.c.counts().recomputations.empty());
		// it took it and cannot go on from it (the values after it are gone), with no checkpoint to take: shard 3 is
		// stuck. Its gone nodes, polled by the backoff, are asked in the next poll: the recomputation rests on their
		// being absent from it
		who[6].requests = { RequestStatus{ 1, make_attempt(1, -1), -1, false } };
		s.period(15 * S, who);
		std::set<int> polled;
		for (const auto *x : s.net.of(K_POLL))
			polled.insert(x->first);
		CHECK(s.c.counts().recomputations.empty() && polled.count(3) && polled.count(7));
		s.period(16 * S, who);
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
		CHECK(read_keep(*m, keep) && keep == (std::vector<StayingNode>{ { 1, 0, make_attempt(1, -1), -1 } }));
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
		CHECK(m && to == 6 && read_keep(*m, keep) && keep == (std::vector<StayingNode>{ { 1, 2, make_attempt(1, -1), -1 } }));
		who[6] = s.rec(6, true, make_attempt(1, -1), 0);
		s.tell(6 * S + 1, 6, who[6], REC_REFUSE, 3);
		CHECK(s.c.nodes().of(6).rec.requests.at(0).done == 0);
		s.period(7 * S, who);
		m = assign(s.net, &to);
		keep.clear();
		CHECK(m && to == 2 && m->h.to == 3 && s.c.counts().assigns == 2);
		CHECK(read_keep(*m, keep) && keep == (std::vector<StayingNode>{ { 1, 6, make_attempt(1, -1), 0 } }));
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
		CHECK(read_keep(*m, keep) && keep == (std::vector<StayingNode>{ { 1, 6, make_attempt(1, -1), 40 } }));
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
		CHECK(read_keep(*m, keep) && keep == (std::vector<StayingNode>{ { 1, 4, make_attempt(1, -1), -1 } }));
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
		for (const auto &m : c.assignments().movable(3, protocol::ShardSummary(c.lay, c.req_id, c.attempt(), fresh), c.simulation.blind))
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

// The client's common checkpoint: the greatest step every shard has a checkpoint of, written by the storage of a holder
// that is there (another request's, or one not written yet, does not count), whose token the client has (an attempt from
// it makes the later tokens); it only rises, and its polls tell it (pos). A recomputation starts from it when every
// shard has it written on a holder that is there, else from the empty state; another client's attempt followed leaves it.
void test_checkpoints_client()
{
	{
		Scene s(2, 40);
		s.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {	// every shard's checkpoint at step 0; at step 8 shards 0, 1, 2 only
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointEntry{ 1, n, 8 });
		}
		who[5].checkpoints = { CheckpointEntry{ 2, 3, 8 } };	// another request's
		s.period(2 * S, who);
		CHECK(s.c.common() == -1);	// no token yet: step 0's not had
		s.tokens(2 * S + 1, 9);
		s.period(3 * S, who);
		CHECK(s.c.common() == 0);
		s.period(4 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0);
		who[7].checkpoints = { CheckpointEntry{ 1, 3, 8 } };	// shard 3's on its other node does as well
		s.period(5 * S, who);
		CHECK(s.c.common() == 8 && s.c.counts().recomputations.empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 8);
		// every shard's at step 16, the token of step 16 not had yet: 8 stays, until it comes
		for (int n = 0; n < 4; n++)
			who[n].checkpoints.push_back(CheckpointEntry{ 1, n, 16 });
		s.period(6 * S, who);
		CHECK(s.c.common() == 8);
		s.tokens(6 * S + 1, 17);
		s.period(7 * S, who);
		CHECK(s.c.common() == 16);
		// shard 3's checkpoints at 8 and 16 no longer heard of: it only rises
		who[3].checkpoints = { CheckpointEntry{ 1, 3, 0 } };
		who[7].checkpoints.clear();
		s.period(8 * S, who);
		CHECK(s.c.common() == 16);
		// shard 2's nodes cannot go on: a recomputation, from the empty state, shard 3's X(3, 16) not held
		who[2] = s.rec(2, false, make_attempt(1, -1), 20);
		who[6] = s.rec(6, false, make_attempt(1, -1), 20);
		s.period(9 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, -1) && s.net.logged("attempt 2 from step -1"));
		CHECK(s.c.common() == 16);	// it belongs to no attempt
		s.period(10 * S, s.all(make_attempt(2, -1)));
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 16 && p->second.h.attempt == make_attempt(2, -1));
	}
	{	// the same with shard 3's X(3, 16) still held: from it
		Scene s(2, 40);
		s.set.checkpoint_every = 8;
		s.tokens(1 * S + 1, 17);
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 8 }, CheckpointEntry{ 1, n, 16 } };
		s.period(2 * S, who);
		CHECK(s.c.common() == 16);
		who[2] = s.rec(2, false, make_attempt(1, -1), 20);
		who[6] = s.rec(6, false, make_attempt(1, -1), 20);
		who[2].checkpoints = { CheckpointEntry{ 1, 2, 16 } };
		s.period(3 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, 16) && s.net.logged("attempt 2 from step 16"));
	}
	{	// a checkpoint its storage has not written yet does not make the common checkpoint
		Scene s(2, 40);
		s.set.checkpoint_every = 8;
		s.tokens(1 * S + 1, 9);
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8, n != 1 } };
		s.period(2 * S, who);
		CHECK(s.c.common() == 0);
	}
	{	// another client's attempt, followed: the common checkpoint stays, and the polls tell it
		Scene s(2, 40);
		s.set.checkpoint_every = 8;
		s.tokens(1 * S + 1, 9);
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common() == 8);
		s.period(3 * S, s.all(make_attempt(2, 0)));
		CHECK(s.c.attempt() == make_attempt(2, 0) && s.c.common() == 8 && s.c.counts().recomputations.empty());
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 8 && p->second.h.attempt == make_attempt(2, 0));
	}
	{	// The holders: a checkpoint counts on any node that holds it, on its shard or not, storing it or not
		Scene s(2, 40);
		s.set.checkpoint_every = 8;
		s.tokens(1 * S + 1, 9);
		auto who = s.all();
		for (int n = 0; n < 3; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 8 } };
		who[5].checkpoints = { CheckpointEntry{ 1, 3, 8 } };	// node 5 is on shard 1 and stores 1 and 2
		s.period(2 * S, who);
		CHECK(s.c.common() == 8);
	}
	{	// no checkpoints in the settings: none taken, none counted
		Scene s(2, 40);
		auto who = s.all();
		s.period(2 * S, who);
		CHECK(s.c.common() == -1);
	}
}

// The window (Keep): every poll tells the least of the shards' fronts in the attempt (aux), as the view has them: a
// shard's front is the farthest step a node of it in the view has done in the attempt, the attempt's start for one
// without such a node (no state, an older attempt, none there), and the last stage's step (aux2: 1 + it)
void test_least_front()
{
	Scene s;
	auto who = s.all();
	for (int n = 0; n < 8; n++)
		who[n] = s.rec(n, true, make_attempt(1, -1), n % 4 == 1 ? 1 : 3);
	who[5] = s.rec(5, true, make_attempt(1, -1), 0);	// shard 1: 1 and 0, its front 1
	auto front = [&](int32_t least, int32_t last) {
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(poll_in(p->second).least_front == least && poll_in(p->second).last == last);
	};
	s.period(2 * S, who);
	front(1, 3);
	who[1] = s.rec(1, true, make_attempt(1, -1), NO_STATE);	// shard 1: no state and 0
	s.period(3 * S, who);
	front(0, 3);
	who[5] = s.rec(5, true, make_attempt(1, -1), NO_STATE);	// shard 1 works from the attempt's start
	s.period(4 * S, who);
	front(-1, 3);
	s.period(5 * S, s.all(make_attempt(2, 2)));	// another attempt, followed: from its start
	front(2, 2);
}

// Tell the holders: to a node with no state of the attempt (its record has none in it), the client tells in its poll
// the nodes whose records say they hold its shard's checkpoint at the attempt's start, written or not, itself not among
// them, those that answered the latest poll first, HOLDERS_MOST at most; none in an attempt from the empty state.
// Recompute goes by the nodes' own records: a node that pulls the start says it can go on, until every holder there has
// said it has not.
void test_holders_told()
{
	Scene s(3, 40);	// 6 shards, 12 nodes: shard 2 has nodes 2 and 8
	s.set.checkpoint_every = 8;
	const uint64_t a = make_attempt(2, 8);
	auto who = s.all(a);
	for (int n : { 2, 8 })	// no state, pulling X(2, 8)
		who[n] = s.rec(n, true, a, NO_STATE);
	for (int n : { 0, 1, 3, 4, 5, 6, 7, 9, 10, 11 })
		who[n].checkpoints = { CheckpointEntry{ 1, 2, 8, n != 5 } };	// written or not
	who[2].checkpoints = { CheckpointEntry{ 1, 2, 8 } };		// node 2 itself: not told it
	who[0].checkpoints.push_back(CheckpointEntry{ 1, 2, 16 });	// another step
	who[1].checkpoints.push_back(CheckpointEntry{ 1, 3, 8 });	// another shard's
	auto told = [&](int to) {
		std::vector<int> l;
		for (const auto *p : s.net.of(K_POLL)) {
			PollData pd;
			CHECK(read_poll(p->second, pd));
			if (p->first == to)
				l = pd.holders;
			else if (p->first != 2 && p->first != 8)
				CHECK(pd.holders.empty());
		}
		return l;
	};
	s.period(2 * S, who);	// attempt 2 followed
	CHECK(s.c.attempt() == a);
	auto quiet = who;
	quiet.erase(3);		// node 3 does not answer this poll
	s.period(3 * S, quiet);
	CHECK(told(2) == (std::vector<int>{ 0, 1, 4, 5, 6, 7, 9, 10 }) && told(8) == (std::vector<int>{ 0, 1, 2, 4, 5, 6, 7, 9 }));
	CHECK(s.c.counts().recomputations.empty());
	// they found it at a dead end: the shard is stuck, and recomputed (from the empty state: the client has no token)
	for (int n : { 2, 8 })
		who[n].requests[0].usable = false;
	s.period(4 * S, who);
	CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == std::vector<int>{ 2 } &&
	      s.c.attempt() == make_attempt(3, -1));
	// an attempt from the empty state: nobody to tell
	s.period(5 * S, who);
	CHECK(told(2).empty() && told(8).empty());
}
