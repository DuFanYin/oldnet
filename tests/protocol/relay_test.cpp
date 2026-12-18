// Tests of whom an endpoint heard and how an answer goes back (protocol/relay.h).
#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// What an endpoint heard from another and sent it (Contact, relay.h), at the edges of its times (a poll period 1 s,
// failure_timeout_ms 4 s): the other is alive while heard from within failure_timeout_ms, and heard while heard from directly within two
// periods; a question to it also goes through others once it has not been heard from directly for two periods, or
// has not said for two periods that it hears this endpoint, and to one failed only every four
// periods. The nodes a question goes through are those there but the two, in the one order (protocol/order.h):
// those known to hear the one asked first, then those on a shard next to its shard, then round from where the
// asker starts for the one asked: a node's and a coordinator's alike, each from its own start.
TEST(link)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	const uint64_t failure_timeout = ms_ns(set.failure_timeout_ms), period = ms_ns(set.poll_ms);
	CHECK(failure_timeout == 4 * S && period == S);
	Contact l;
	CHECK(!l.alive(set, 1 * S) && !l.hears(set, 1 * S));	// never heard from
	l.heard_from(10 * S, false, false);			// through others
	CHECK(l.heard == 10 * S && l.direct == 0 && !l.hears(set, 10 * S));
	CHECK(l.alive(set, 10 * S + failure_timeout) && !l.alive(set, 10 * S + failure_timeout + 1));
	// heard directly at 20 s: heard for two periods; a question goes through others too after them
	l.heard_from(20 * S, true, false);
	CHECK(l.hears(set, 20 * S + 2 * period) && !l.hears(set, 20 * S + 2 * period + 1));
	CHECK(!l.relay_due(set, 20 * S + 2 * period, 0, true) && l.relayed == 0);
	CHECK(l.relay_due(set, 20 * S + 2 * period + 1, 0, true) && l.relayed == 20 * S + 2 * period + 1);
	// never heard from: from when the asker started
	Contact never;
	CHECK(!never.relay_due(set, 30 * S + 2 * period, 30 * S, true) && never.relay_due(set, 30 * S + 2 * period + 1, 30 * S, true));
	// heard directly all along, and what was sent to it from 40 s on not said to be heard
	Contact p8;
	p8.heard_from(40 * S, true, false);
	p8.sent_to(40 * S);
	p8.sent_to(41 * S);
	p8.heard_from(41 * S, true, false);
	CHECK(p8.unheard == 40 * S && p8.hears(set, 42 * S));
	CHECK(!p8.relay_due(set, 40 * S + 2 * period, 0, true) && p8.relay_due(set, 40 * S + 2 * period + 1, 0, true));
	p8.heard_from(42 * S + 2, false, true);			// said through others: not taken
	CHECK(p8.unheard == 40 * S);
	p8.heard_from(42 * S + 3, true, true);
	CHECK(p8.unheard == 0 && !p8.relay_due(set, 42 * S + 4, 0, true));
	// failed (heard last at 50 s): through others, then only every four periods
	Contact away;
	away.heard_from(50 * S, true, false);
	const uint64_t t = 50 * S + failure_timeout + 1;
	CHECK(!away.alive(set, t) && away.relay_due(set, t, 0, false) && away.relayed == t);
	CHECK(!away.relay_due(set, t + 4 * period - 1, 0, false) && away.relay_due(set, t + 4 * period, 0, false));
	CHECK(away.relay_due(set, t + 4 * period + 1, 0, true));	// one the asker takes to be alive: each time

	// The nodes a question goes through (relays_to), a node's (Transport::relays: what the node heard, the shards its
	// directory has) and a coordinator's (Coordinator::through_others: what it heard, the shards its records have, and
	// the nodes that said they heard the one asked). A question to node 3 at 10 s, through others: of those heard at 9 s
	// (node 1), 7 s (4), 6 s (6: failure_timeout_ms ago) and 10 s (7); not node 2 (heard at 5 s), node 5 (never) nor the
	// asker (node 0 itself; the coordinator heard nothing of it). Nothing known of them (the node has them on no shard
	// yet): round from the asker's start
	std::map<int, Contact> of_node, of_coordinator;		// what node 0 heard of each endpoint; the coordinator, of each node
	for (const auto &[x, h] : std::map<int, uint64_t>{ { 1, 9 * S }, { 2, 5 * S }, { 3, 10 * S }, { 4, 7 * S }, { 6, 6 * S }, { 7, 10 * S } }) {
		of_node[x].heard = h;
		of_coordinator[x].heard = h;
	}
	std::vector<int> shard_at_node(layout.N, -1);	// the shard node 0's directory has each node on
	std::map<int, uint64_t> said_heard_3;		// when each node told the coordinator it heard node 3
	auto by_node = [&](int to, int most, uint64_t now) {
		return relays_to(
			layout, set, 0, to, now, most, [&](int x) -> const Contact & { return of_node[x]; },
			[&](int x) { return layout.is_node(x) ? shard_at_node[x] : -1; });
	};
	auto by_coordinator = [&](int to, int most) {	// the coordinator has the nodes on the shards the layout gives
		const uint64_t now = 10 * S;
		return relays_to(
			layout, set, layout.N, to, now, most, [&](int x) -> const Contact & { return of_coordinator[x]; },
			[&](int x) { return layout.is_node(x) ? layout.home(x) : -1; },
			[&](int x) { return said_heard_3.count(x) && now - said_heard_3[x] <= failure_timeout; });
	};
	auto round_from = [&](std::vector<int> v, int asker, int to, int most) {	// v round from asker's start for `to`
		const int r = (int)(order_start(asker, (uint64_t)to) % (uint64_t)layout.N);
		std::sort(v.begin(), v.end(), [&](int a, int b) { return (a - r + layout.N) % layout.N < (b - r + layout.N) % layout.N; });
		v.resize(std::min((int)v.size(), most));
		return v;
	};
	for (int most : { 2, 4, 6 }) {		// Settings::relays
		const std::vector<int> v = by_node(3, most, 10 * S);
		CHECK(v == round_from({ 1, 4, 6, 7 }, 0, 3, most) && by_node(3, most, 10 * S) == v);
		const std::vector<int> cv = by_coordinator(3, most);	// on the shards the layout gives: those next to shard 3 first
		CHECK((int)cv.size() == std::min(most, 4) && std::set<int>(cv.begin(), cv.end()).size() == cv.size());
		CHECK(std::all_of(cv.begin(), cv.end(), [](int x) { return x == 1 || x == 4 || x == 6 || x == 7; }));
	}
	// first the node known to hear node 3 (node 4 passed on a message from it at 10 s), then those on a shard
	// next to shard 3 (1, 6 and 7, on shards 1, 2 and 3), round from each asker's start
	for (int x = 1; x < layout.N; x++)
		shard_at_node[x] = layout.home(x);
	of_node[3].heard_from(10 * S, false, false, 4);
	of_coordinator[3].heard_from(10 * S, false, false, 4);
	for (int most : { 1, 2, 3, 4, 6 }) {
		std::vector<int> want_node{ 4 }, want_coordinator{ 4 };
		for (int x : round_from({ 1, 6, 7 }, 0, 3, most - 1))
			want_node.push_back(x);
		for (int x : round_from({ 1, 6, 7 }, layout.N, 3, most - 1))
			want_coordinator.push_back(x);
		CHECK(by_node(3, most, 10 * S) == want_node && by_coordinator(3, most) == want_coordinator);
	}
	// one heard directly lately comes first, before the one known to hear node 3 (only a message straight from a
	// node says anything of the link to it); then the rest as before
	of_node[7].direct = 10 * S;
	CHECK(by_node(3, 2, 10 * S) == (std::vector<int>{ 7, 4 }));
	of_node[7].direct = 0;
	// the one that passed it on longer ago than failure_timeout_ms is not known to hear it
	const uint64_t later = 10 * S + 4 * S + 1;
	of_node[3].heard = of_node[4].heard = of_node[1].heard = later;
	CHECK(by_node(3, 1, later) == std::vector<int>{ 1 });	// node 4 (shard 0) is not next to shard 3
	// a node's question to a coordinator (endpoint 8): the node that passed on a message from it within failure_timeout_ms first
	// (node 4); a coordinator is on no shard, so then the others there (nodes 1 and 3) round from the node's start
	of_node[8].heard_from(later, false, false, 4);
	{
		std::vector<int> want{ 4 };
		for (int x : round_from({ 1, 3 }, 0, 8, 2))
			want.push_back(x);
		CHECK(by_node(8, 3, later) == want);
	}
	// a coordinator also takes the nodes that said they heard from node 3 within failure_timeout_ms (ask_neighbours)
	of_coordinator[3] = Contact{};
	of_coordinator[3].heard = 10 * S;
	said_heard_3[6] = 9 * S;
	said_heard_3[1] = 5 * S;	// failure_timeout_ms before 10 s: not
	CHECK(by_coordinator(3, 1) == std::vector<int>{ 6 });
}

// How an answer goes (answer_route), a node's and a coordinator's alike: back through the node that passed the question on;
// one to a question that came straight (or through the asker itself, or with relay off) straight, and through others too
// when the asker's contact says so, which is asked only then (asking counts as relaying)
TEST(answer_way)
{
	Settings set;
	set.relay = true;
	int asked = 0;
	auto due = [&](bool says) {
		return [&asked, says](int) {
			asked++;
			return says;
		};
	};
	AnswerRoute w = answer_route(ReturnPath{ 5, 2 }, set, due(true));
	CHECK(w.to == 2 && w.wrapped && !w.others && asked == 0);
	w = answer_route(ReturnPath{ 5, -1 }, set, due(true));
	CHECK(w.to == 5 && !w.wrapped && w.others && asked == 1);
	w = answer_route(ReturnPath{ 5, 5 }, set, due(true));
	CHECK(w.to == 5 && !w.wrapped && w.others && asked == 2);
	w = answer_route(ReturnPath{ 5, -1 }, set, due(false));
	CHECK(w.to == 5 && !w.others && asked == 3);
	set.relay = false;	// relay off: straight back, even to a question that came through a node
	w = answer_route(ReturnPath{ 5, 2 }, set, due(true));
	CHECK(w.to == 5 && !w.wrapped && w.others && asked == 4);
}
