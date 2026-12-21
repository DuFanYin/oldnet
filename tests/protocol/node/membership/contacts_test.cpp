// Tests of what a node heard from the others (protocol/node/membership/contacts.h).
#include "tests/protocol/harness.h"

using namespace protocol;

// Whether a node is alive is an explicit state the events change, as asking it shows: heard from, alive; silent, alive
// as it was last heard; asked a question and not heard from since for failure_timeout_ms as an event begins (judge),
// failed, the time counted from its first question since it was last heard from; heard again, alive. Its version grows
// as it changes, only then; a node never heard from is not alive, and asking it changes nothing
TEST(alive_by_events)
{
	const Layout layout = ring_layout(2, 2, 8, 2);
	const Settings set = settings_for_tests();
	Contacts k(layout, set);
	const uint64_t T = ms_ns(set.failure_timeout_ms);
	CHECK(!k.alive(3) && k.version() == 0);
	k.heard_from(ReturnPath{ 3, -1 }, true, 1 * S);
	CHECK(k.alive(3) && k.version() == 1);
	k.heard_from(ReturnPath{ 3, -1 }, true, 2 * S);	// heard again while alive: no change
	k.judge(2 * S + 10 * T);			// silent long, not asked: alive
	CHECK(k.alive(3) && k.version() == 1);
	k.asked(3, true, 50 * S);
	k.asked(3, false, 51 * S);			// the first question counts
	k.judge(50 * S + T);
	CHECK(k.alive(3) && k.version() == 1);
	k.judge(50 * S + T + 1);
	CHECK(!k.alive(3) && k.version() == 2 && !k.alive(5));
	k.judge(60 * S);				// nothing more is due
	CHECK(k.version() == 2);
	k.asked(5, true, 61 * S);			// never heard from: asking it changes nothing
	k.judge(61 * S + T + 1);
	CHECK(!k.alive(5) && k.version() == 2);
	k.heard_from(ReturnPath{ 3, 4 }, false, 70 * S);	// passed on by node 4: heard all the same
	CHECK(k.alive(3) && k.version() == 3 && !k.alive(4));
	k.asked(3, true, 71 * S);			// answered within the time: alive
	k.heard_from(ReturnPath{ 3, -1 }, true, 71 * S + T);
	k.judge(71 * S + T + 1);
	CHECK(k.alive(3) && k.version() == 3);
}

// The nodes to ask for their records (probes_due): of those it sent a message directly in the last poll period, and its
// shard's, each silent two poll periods with no question pending; and each asked a question a poll period ago or more,
// not heard from since, whose record it has not asked for since. Its record asked for is a question (the caller's, as
// RecordExchange::ask asks it)
TEST(probes_due)
{
	const Layout layout = ring_layout(2, 2, 8, 2);
	const Settings set = settings_for_tests();
	Contacts k(layout, set);
	using V = std::vector<int>;
	auto due = [&](uint64_t t) {	// the probes due at t, asked for
		const V v = k.probes_due({ 2 }, t);	// node 2 of its shard
		for (int x : v)
			k.asked(x, true, t);
		return v;
	};
	for (int x : { 1, 2, 3, 5 })
		k.heard_from(ReturnPath{ x, -1 }, true, 1 * S);
	k.sent_to(1, 2 * S);			// it sends to node 1 (pushes, say)
	CHECK(due(2 * S).empty());		// heard a period ago
	k.sent_to(1, 3 * S);
	CHECK(due(3 * S) == V({ 1, 2 }));	// silent two periods: node 1 it sends to, node 2 of its shard; not node 3
	CHECK(due(3 * S + 1).empty());		// their questions pending
	k.asked(5, true, 4 * S);		// node 5 asked for a value
	CHECK(due(5 * S - 1).empty());
	CHECK(due(5 * S) == V({ 5 }));		// unanswered a poll period: its record asked for, once
	CHECK(due(6 * S).empty());
	k.heard_from(ReturnPath{ 1, -1 }, true, 6 * S);	// node 1 answers
	k.sent_to(1, 7 * S);
	CHECK(due(7 * S).empty());
	CHECK(due(8 * S) == V({ 1 }));		// silent two periods again
	k.heard_from(ReturnPath{ 1, -1 }, true, 8 * S + 1);
	CHECK(due(20 * S).empty());		// sent nothing since 7 s: not asked
}
