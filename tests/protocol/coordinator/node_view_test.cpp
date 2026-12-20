// Tests of a coordinator's view of the nodes and its polling (protocol/coordinator/node_view.h).
#include "tests/protocol/harness.h"

using namespace protocol;

TEST(coordinator_polls)
{
	Scene s;
	// the first poll: every node is polled for its record; the request is not sent (its requester sent it to every
	// node), each poll telling its node its place in the order of succession and the tokens it lacks (none yet)
	CHECK(s.net.of(MsgKind::poll).size() == 8 && s.net.poll.number == 1 && s.net.of(MsgKind::request).empty());
	PollData pd;
	CHECK(read_poll(s.net.of(MsgKind::poll)[0]->second, pd) && pd.tokens.empty());
	Request q;
	// nothing wrong: no decision
	s.period(2 * S, s.all());
	CHECK(s.c.counts().assigns == 0 && s.c.counts().recomputations.empty() && attempt_count(s.c.attempt()) == 1);
	CHECK(s.net.of(MsgKind::poll).size() == 8 && s.net.of(MsgKind::poll)[0]->second.h.step == 2 && s.net.of(MsgKind::assign).empty());

	// tokens: taken in order whatever order they come in; a different token for the same step is reported
	s.token(2 * S + 1, 6, 1, 71);
	CHECK(s.c.tokens().out().empty());
	s.token(2 * S + 2, 2, 0, 70);
	CHECK(s.c.tokens().out() == (std::vector<int32_t>{ 70, 71 }) && !s.net.logged("WRONG"));
	s.token(2 * S + 3, 3, 1, 71);
	CHECK(!s.net.logged("WRONG"));
	s.token(2 * S + 4, 3, 1, 72);
	CHECK(s.net.logged("WRONG") && s.c.tokens().out() == (std::vector<int32_t>{ 70, 71 }));

	// a node of stage 0 pulls the request and a token: the coordinator has both
	s.net.out.clear();
	Msg a = make_msg(MsgKind::pull, 1, 0, 0, 0);
	a.h.src = 4;
	a.data = ask_data({ ValueName{ v_request, 0, 0, 0 }, ValueName{ v_token, 0, 0, 1 }, ValueName{ v_token, 0, 0, 3 } });
	s.c.message(2 * S + 5, std::move(a));
	CHECK(s.net.of(MsgKind::request).size() == 1 && s.net.of(MsgKind::request)[0]->first == 4);
	CHECK(unpack_request(s.net.of(MsgKind::request)[0]->second.data, q) && q.tokens == (std::vector<int32_t>{ 70, 71 }));
	CHECK(s.net.of(MsgKind::value).size() == 1 && name_of(s.net.of(MsgKind::value)[0]->second.h) == (ValueName{ v_token, 0, 0, 1 }));
}

// Polling: a coordinator that hears no node decides nothing. Every node answers until 1.5 s, shard 3's two nodes until 2.5
// s, then none: at 6 s the nodes of shards 0, 1 and 2 have failed and those of shard 3 are alive by their records, but
// nobody answered the latest poll: no assignment. Shard 3's nodes answering again at 7.5 s, the coordinator decides again,
// on the poll of 7 s: the other nodes, failed, were last polled at 6 s, while it heard no node, and are not taken as not
// there; polled at 8 s and silent, at 9 s shards 0, 1 and 2 have no node, and node 7, the one of shard 3 that can go,
// is assigned one of them. Shard 3's nodes are suspect at 6 s, which alone would stop the assignment: so also with shard
// 3's nodes (the last stage) sending the coordinator tokens from 3.5 s without answering a poll (its polls reach no node:
// they are heard of, not suspect).
TEST(cut_off)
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
		CHECK(s.c.counts().assigns == 0 && s.c.nodes().failed(0, s.now) && !s.c.nodes().failed(3, s.now) && !s.c.nodes().failed(7, s.now));
		CHECK(s.c.nodes().suspect(3, s.now) == (k == 0));
		s.period(7 * S, {});
		s.period(8 * S, { { 3, who[3] }, { 7, who[7] } });
		CHECK(s.c.counts().assigns == 0);
		s.period(9 * S, { { 3, who[3] }, { 7, who[7] } });
		CHECK(s.c.counts().assigns == 1 && s.net.logged("assigns node 7"));
	}
}

// A suspect node (not heard of for two poll periods) is neither relied on nor taken as failed. Shard 3's nodes (3, 7)
// answer until 2 s (heard at 1.5 s): failed at 6 s, and the shard is given a node. (a) Node 6, the node that would go
// (it stores shard 3), answers until 3 s: suspect at 6 s, and shard 2 lends none: node 4 goes, fetching shard 3 from
// node 2. (b) Node 2, farther on than node 6, answers until 3 s: which of shard 2's nodes stays is not known, and node 6
// does not go: node 4 does, fetching from node 6. (c) Node 5, on shard 2 by its record, answers until 3 s: suspect at
// 6 s, but not the node that stays there (node 2, as far on and lower-numbered): node 6 goes.
TEST(suspect)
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
		CHECK(s.c.counts().assigns == 0 && s.c.nodes().suspect(farther ? 2 : 6, s.now) && !s.c.nodes().failed(3, s.now));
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
		CHECK(s.c.counts().assigns == 0 && s.c.nodes().suspect(5, s.now) && !s.c.nodes().failed(3, s.now));
		s.period(6 * S, who);
		int to = -1;
		const Msg *m = assign(s.net, &to);
		CHECK(m && to == 6 && m->h.pos == -1);
	}
	// Recompute: shard 3's node 7 said at 1.5 s that it has no KV cache of the attempt, then is silent; node 3 says so
	// from 5 s. The shard is without a KV cache that can progress once node 7 has failed (6 s), not while it is suspect.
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
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations.at(0).shards == (std::vector<int>{ 3 }));
	}
	// Recompute: shard 1's one ready node (node 1, the other loading) answers until 2 s: suspect from 4 s, it holds back
	// a decision on its own shard only, and shard 3, stalled from 5 s, is recomputed at 5 s (it is not known of a node
	// heard a moment ago either that it is alive through the recomputation)
	{
		Scene s;
		auto who = s.all();
		who[5].ready = false;
		s.period(2 * S, who);
		who.erase(1);
		for (int t = 3; t <= 4; t++)
			s.period(t * S, who);
		who[3] = s.rec(3, false);
		who[7] = s.rec(7, false);
		s.period(5 * S, who);
		CHECK(s.c.nodes().suspect(1, s.now) && s.c.counts().recomputations.size() == 1u);
	}
}

// backoff_max: a failed node is polled every 2, 4, 8, 16, 16 ... periods, and asked of only in those periods' polls;
// every period again once a neighbour says it heard from it. Node 3 answers until 2 s: failed at 6 s. With
// backoff_max 0, every period.
TEST(backoff)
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
			for (const auto *p : s.net.of(MsgKind::poll)) {
				PollData pd;
				CHECK(read_poll(p->second, pd));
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
		// heard of at 52.9 s last (0.1 s before the poll of 53 s that node 2 answered): failed again at 57 s, and
		// polled every 2, 4 ... periods again
		CHECK(polled == (std::vector<int>{ 3, 4, 5, 6, 8, 12, 20, 36, 52, 53, 54, 55, 56, 57, 59 }));
		CHECK(asked == (std::vector<int>{ 4, 5, 6, 8, 12, 20, 36, 52, 53, 54, 55, 56, 57, 59 }));
	}
}

// backoff_max: a failed node is taken as failed only on the latest poll, the one the coordinator decides on. (a) Assign:
// every node answers until 1.5 s, then the coordinator is cut off; shard 3's nodes (3, 7: the last stage) send it tokens
// until 4.5 s. The others have failed at 6 s (failure_timeout_ms 4 s; polled at 6, 8, 12, 20), nodes 3 and 7 at 9 s (polled at 9, 11,
// 15, 23). The cut heals at 20.5 s, or at 12.5 s: a node answers the polls it is sent. At 21 s (13 s) the others have
// answered the poll of 20 s (12 s), nodes 3 and 7 were last polled at 15 s (11 s, the poll before the latest): shard 3
// is not taken to be without a node; they are polled at 21 s (13 s), out of their turn, answer, and are alive. With
// backoff_max 0 every node answers the poll of 20 s (12 s): no assignment either.
TEST(probe)
{
	auto polls = [](const Scene &s) {
		std::set<int> to;
		for (const auto *p : s.net.of(MsgKind::poll))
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
					CHECK(s.c.nodes().failed(0, s.now) && s.c.nodes().failed(3, s.now) && s.c.counts().assigns == 0);
				if (t == heals)
					at_heal = polled;
			}
			CHECK(s.c.counts().assigns == 0 && !s.c.nodes().failed(3, s.now) && !s.c.nodes().failed(7, s.now));
			CHECK(at_heal.count(3) && at_heal.count(7));
		}
	// (b) Recompute: shard 3's node 3, the one with its KV cache, is cut off from 2 s (failed at 6 s, polled at 6, 8, 12,
	// 20); node 7 says from 17 s that its KV cache cannot progress. Node 3's poll of 12 s is too old to take the shard to be
	// without a KV cache that can progress: the recomputation waits and node 3 is polled at 17 s. Back from 16.5 s, it answers and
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
	// (c) Assign, a shard's failed nodes on one poll: the coordinator is cut off from 1.5 s as in (a); node 3 sends it tokens
	// until 4.5 s, node 7 until 5.5 s, and neither answers again: node 3 is polled at 9, 11, 15 ..., node 7 at 10, 12,
	// 16 .... The cut heals at 12.5 s for the others. At 13 s node 7 is on the latest poll (12 s) and node 3 is not:
	// both are polled at 13 s, and at 14 s shard 3 has no node and is given one. Polling node 3 alone would leave node
	// 7 out of the poll of 13 s (its turn is 16 s), and the two would take turns, never on one poll. So also with node
	// 2 (stage 1) at the last step, shard 3 not needed (Recompute asks for no node of it: Assign alone).
	for (bool must_make : { true, false }) {
		Scene s;
		auto all = s.all();
		if (!must_make)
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
	// (d) Recompute, the broken shards' failed nodes on one poll: node 3 (shard 3) is cut off from 2 s (polled at 6, 8,
	// 12, 20), node 2 (shard 2) from 3 s (polled at 7, 9, 13, 21); nodes 6 and 7 say from 13 s that their KV caches are
	// unable to progress. At 13 s node 3 is on the latest poll (12 s) and node 2 is not: both are polled at 13 s, and at 14 s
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
		CHECK(at == 14 && s.c.counts().recomputations.at(0).shards == (std::vector<int>{ 2, 3 }));
	}
	// (e) Recompute held by its other conditions every other period: node 3 (shard 3) is cut off from 3 s (polled at 7,
	// 9, 13, 21), node 7 says from 13 s that its KV cache cannot progress, and node 6 sends tokens at 13.5, 15.5 and 17.5 s
	// (no recomputation within a period of a token). The failed node a pending recomputation rests on is polled in every
	// poll, held or not: polled at 13 and 14 s, the shard is recomputed at 15 s. Polled only when the recomputation
	// waits on it, its poll would be old at 15, 17 and 19 s, and the recomputation would be at 20 s. (f) The same
	// without tokens, the others answering only every other poll from 13 s (the coordinator decides at 13, 15 ...): node 3,
	// asked for at 13 s, is polled at 14 s too, and the shard is recomputed at 15 s; asked for only in the periods
	// that decide, it would never be on the latest poll when the coordinator decides.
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

// ask_neighbours, a coordinator's side. Of four stages of two shards (node x on shard x mod 8), node 3 answers until 1.5 s,
// then never; node 11, the other node of shard 3, never. Once it has not heard from node 3 for two periods the coordinator
// asks of it in its polls to the nodes on shards next to shard 3 (every shard of stages 0 to 2, and its partner, shard
// 7), not to those on shard 6. Node 2 says from 4.5 s on that it heard
// from node 3 0.1 s before: node 3 is alive, and shard 3 has a node all along. Node 3 has failed at 6 s, and shard 3 is
// assigned a node, when the coordinator does not ask (ask_neighbours off), when node 2 last heard from it more than
// failure_timeout_ms before, or never did, or when node 2's answers come three periods late: it heard from node 3 0.1 s before
// the poll it answers, four periods before, not 0.1 s before the answer came. A record of node 3 that node 2 has,
// told later than the coordinator's, is taken; one told earlier is not.
TEST(ask_neighbours)
{
	for (int k = 0; k < 5; k++) {
		Scene s(4);
		s.set.ask_neighbours = k != 1;
		const uint64_t a1 = make_attempt(1, -1);
		auto who = s.all();
		who.erase(11);
		s.period(2 * S, who);
		who.erase(3);
		for (int t = 3; t <= 8; t++) {
			const NeighbourReport of3{ 3, k == 2 ? 4100 : k == 3 ? -1 : 100, 3, true, 1u << 20, 0, true, RequestStatus{ 1, a1, -1, true } };
			if (t >= 5 && k != 4)
				who[2].heard = { of3 };
			if (t >= 5 && k == 4) {
				NodeRecord late = who[2];
				late.heard = { of3 };
				s.tell(t * S - S / 2, 2, late, rec_poll, -1, 3);
			}
			s.period(t * S, who);
			int to = -1;
			if (const Msg *m = assign(s.net, &to)) {	// the node takes it
				who[to].shard = m->h.to;
				who[to].ready = false;
				who[to].version++;
			}
			if (t == 4 && k != 1) {		// the polls out at 4 s
				for (const auto *p : s.net.of(MsgKind::poll)) {
					PollData pd;
					CHECK(read_poll(p->second, pd));
					const std::vector<int> &about = pd.about;
					const bool near = p->first != 6 && p->first != 14;
					CHECK(near == (std::find(about.begin(), about.end(), 3) != about.end()) || p->first == 3);
				}
			}
		}
		CHECK(s.c.counts().assigns == (k == 0 ? 0u : 1u) && s.c.counts().recomputations.empty());
		CHECK(s.c.nodes().failed(3, s.now) == (k != 0));
		if (k != 0)
			continue;
		// node 2's record of node 3 says, at its third telling, that its KV cache cannot progress: taken, and shard 3
		// (node 11 failed) has no KV cache that can progress
		who[2].heard[0].counter = 3;
		who[2].heard[0].said.can_progress = false;
		s.period(9 * S, who);
		CHECK(s.c.nodes().of(3).record.counter == 3 && !s.c.nodes().of(3).record.requests.at(0).can_progress);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations.at(0).shards == (std::vector<int>{ 3 }));
		// its second telling, late: not taken
		who[2].heard[0].counter = 2;
		who[2].heard[0].said = RequestStatus{ 1, s.c.attempt(), -1, true };
		s.period(10 * S, who);
		CHECK(s.c.nodes().of(3).record.counter == 3 && !s.c.nodes().of(3).record.requests.at(0).can_progress);
	}
}

// Recompute on the view (Polling): each node's newest record stands while the node is alive. Shard 3 has one node (node
// 7 never answers), and in the period in which both nodes of shard 2 say they have no KV cache that can progress, node 3's answer to
// the latest poll is missing: node 3's record stands, so the coordinator decides. So do the records of shard 2's nodes when
// their answers to the latest poll are missing; a telling older than the record the coordinator has, that comes late, does
// not replace it.
TEST(ready_while_alive)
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
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations.at(0).shards == (std::vector<int>{ 2 }) && s.c.counts().assigns == 0);
	}
	// node 3 has been silent for failure_timeout_ms (heard last at 1.5 s): its record no longer stands, shard 3 has no node,
	// and the coordinator assigns it a node; in the same period it recomputes shard 2, without waiting for the new node:
	// a node of shard 3 would take the empty KV cache, and so would its new node, of the new attempt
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
	// the nodes of shard 2 said a period ago that they have no KV cache that can progress, and their answers to the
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
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations.at(0).shards == (std::vector<int>{ 2 }));
	}
	// node 6 said at its fifth telling that it has no KV cache that can progress; then comes its fourth (late), or its sixth,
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
		CHECK(s.c.nodes().of(6).record.counter == std::max(5u, later));
	}
}
