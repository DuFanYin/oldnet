// Tests of PeerRecords (protocol/membership/peer_records.h): when an endpoint is fresh, unresponsive or timed out; how
// an unanswered ask is repeated; what a datagram without an echo, or with an echo of another incarnation, counts for.
// Also of CandidateChoice and PeerRecords::next_candidate together, as a node uses them to pick whom to ask for a
// value.
#include "protocol/membership/peer_records.h"

#include "protocol/membership/candidate_choice.h"
#include "tests/check.h"

using namespace protocol;

namespace {

// the failure timeout, the time an answer takes, the refresh interval
const uint64_t failure_timeout = 4000, answer_time = 50, refresh_interval = 1000;
// no tick: an answer takes the trip there and back
const Timing timing{ 0, refresh_interval, failure_timeout };
const Link link{ answer_time / 2, 20 };

Datagram datagram_from(int32_t node, uint64_t stamp, uint64_t echo, int32_t kv_cache_step)
{
	Datagram datagram;
	datagram.sender = node;
	datagram.stamp = Stamp{ Incarnation{ 1, 5 }, stamp };
	datagram.echo = Stamp{ Incarnation{}, echo };
	datagram.node_record.shard = 2;
	datagram.lane.record.kv_cache_step = kv_cache_step;
	return datagram;
}

int32_t kv_cache_step_of(const PeerRecord &peer) { return peer.lane.record.kv_cache_step; }

// What a test takes a candidate for, and the node to ask, picked in the order a node uses (Fetcher::ask_value). A node
// that holds the value comes before any that will make it; of those, one that makes it soon before one that makes it
// later. A counterpart that has said nothing counts as soon. With none of these, it is the next candidate in rotation.
enum Role { nothing, producer, soon_producer, holder };
struct Target {
	int32_t node = -1;
	Role role = nothing;
};
template <class RoleOf> Target ask_target(const PeerRecords &peer_records, const std::vector<int32_t> &nodes,
	uint64_t now, RoleOf role_of, int32_t last_asked, uint32_t rotation_offset, int32_t counterpart = no_node)
{
	CandidateChoice holders(last_asked, counterpart);
	CandidateChoice choice(last_asked, counterpart);
	for (int32_t node : nodes) {
		Role role = nothing;
		if (const PeerRecord *peer = peer_records.find_fresh_and_responsive(node, now))
			role = role_of(node, *peer);
		else if (node == counterpart && !peer_records.is_unresponsive(node, now))
			role = soon_producer;
		(role == holder ? holders : choice).add(node, role);
	}
	for (const ChosenCandidate &chosen : { holders.choose(rotation_offset), choice.choose(rotation_offset) })
		if (chosen.node != no_node)
			return { .node = chosen.node, .role = (Role)chosen.preference };
	return { .node = peer_records.next_candidate(nodes, now, rotation_offset, last_asked) };
}

// For datagrams whose arrival time the test does not read. (peer_records_report_what_a_datagram_changed reads what they
// change.)
const uint64_t any_time = 0;

}  // namespace

// The requester a node last reported on comes from its latest datagram, like what it says of itself. A datagram that
// comes late, older by its echo or its stamp, changes nothing; nor does one that reports on no request.
TEST(peer_records_keep_the_requester_last_reported_on)
{
	PeerRecords peer_records(timing, link, 10);
	const auto says = [&](uint64_t stamp, uint64_t echo, int32_t requester) {
		Datagram datagram = datagram_from(5, stamp, echo, 4);
		if (requester >= 0)
			datagram.request_reports = { RequestReport{ RequestId{ requester, 1 }, 0 },
				RequestReport{ RequestId{ 99, 1 }, 0 } };
		peer_records.record_datagram(datagram, any_time);
		return peer_records.records_by_node.at(5).last_reported_requester;
	};
	CHECK(says(100, 0, 20) == 20);  // before any echo: a hint, the latest by its stamp
	CHECK(says(90, 0, 21) == 20);
	CHECK(says(400, 300, 22) == 22 && says(401, 300, 23) == 23);
	CHECK(says(390, 250, 24) == 23 && says(399, 300, 24) == 23 && says(500, 0, 24) == 23);
	CHECK(says(402, 300, -1) == 23 && says(403, 301, 25) == 25);
}

TEST(peer_records_judge_by_echoes_and_unanswered_asks)
{
	PeerRecords peer_records(timing, link, 10);  // ten nodes
	CHECK(!peer_records.is_fresh(5, 10));
	CHECK(!peer_records.has_timed_out(5, 10));
	CHECK(!peer_records.is_unresponsive(5, 10));
	CHECK(!peer_records.has_heard_from(5));
	CHECK(peer_records.echo_to(5) == Stamp{});
	CHECK(peer_records.is_ask_due(5, 10));
	// Before it echoes anything: kept as a hint, neither fresh nor timed out.
	CHECK(!peer_records.record_datagram(datagram_from(5, 100, 0, 3), any_time));
	CHECK(!peer_records.is_fresh(5, 110));
	CHECK(peer_records.has_heard_from(5));
	CHECK(peer_records.echo_to(5) == (Stamp{ Incarnation{ 1, 5 }, 100 }));
	CHECK(kv_cache_step_of(peer_records.records_by_node.at(5)) == 3);
	// Asked, and no answer: unresponsive after a few times what an answer takes, timed out after the failure
	// timeout.
	peer_records.record_ask(5, 200);
	CHECK(!peer_records.is_unresponsive(5, 200 + 4 * answer_time) &&
		peer_records.is_unresponsive(5, 201 + 4 * answer_time));
	CHECK(!peer_records.has_timed_out(5, 200 + failure_timeout) &&
		peer_records.has_timed_out(5, 201 + failure_timeout));
	// It echoes stamp 300, sent after the ask: the ask is answered, and it is fresh until 300 + failure_timeout.
	CHECK(peer_records.record_datagram(datagram_from(5, 400, 300, 4), any_time));
	CHECK(peer_records.records_by_node.at(5).unanswered_since == 0 && !peer_records.is_unresponsive(5, 9000) &&
		!peer_records.has_timed_out(5, 9000));
	CHECK(peer_records.is_fresh(5, 300 + failure_timeout) && !peer_records.is_fresh(5, 301 + failure_timeout) &&
		kv_cache_step_of(*peer_records.find_fresh(5, 350)) == 4);
	// An older datagram (a lower echo, or the same echo and an older stamp) does not replace it.
	CHECK(!peer_records.record_datagram(datagram_from(5, 390, 250, 2), any_time) &&
		!peer_records.record_datagram(datagram_from(5, 399, 300, 2), any_time) &&
		kv_cache_step_of(peer_records.records_by_node.at(5)) == 4);
	CHECK(peer_records.record_datagram(datagram_from(5, 401, 300, 5), any_time) &&
		kv_cache_step_of(peer_records.records_by_node.at(5)) == 5 &&
		peer_records.echo_to(5) == (Stamp{ Incarnation{ 1, 5 }, 401 }));
	// Asked again while fresh: from then on it is judged by this ask. An echo of a stamp before the ask does not
	// answer it. Of two asks, an echo between them leaves the later one unanswered and keeps the repeat count, so a
	// late answer does not bring back the shortest interval.
	peer_records.record_ask(5, 1000);
	CHECK(peer_records.record_datagram(datagram_from(5, 402, 900, 6), any_time) &&
		peer_records.records_by_node.at(5).unanswered_since == 1000);
	peer_records.record_ask(5, 1500);
	CHECK(peer_records.records_by_node.at(5).unanswered_since == 1000 &&
		peer_records.records_by_node.at(5).unanswered_repeats == 1);
	CHECK(peer_records.record_datagram(datagram_from(5, 403, 1200, 6), any_time) &&
		peer_records.records_by_node.at(5).unanswered_since == 1500 &&
		peer_records.records_by_node.at(5).unanswered_repeats == 1);
	CHECK(!peer_records.has_timed_out(5, 1500 + failure_timeout) &&
		peer_records.has_timed_out(5, 1501 + failure_timeout));
	CHECK(peer_records.record_datagram(datagram_from(5, 9000, 8800, 6), any_time));
	CHECK(peer_records.records_by_node.at(5).unanswered_since == 0);
	CHECK(peer_records.is_fresh(5, 9000));
	CHECK(!peer_records.has_timed_out(5, 9000));
}

// An unanswered ask is repeated, twice as long after each, until the node has timed out. From then on it is asked when
// its turn comes (is_ask_due), at most a timeout apart. One that answered is due a refresh interval after it was asked.
// A fresh node that does not answer becomes unresponsive: no value is asked of it by what it said.
TEST(peer_records_repeat_an_unanswered_ask_with_backoff)
{
	PeerRecords peer_records(timing, link, 10);
	std::vector<uint64_t> repeated_at;
	peer_records.record_ask(3, 1000);
	for (uint64_t now = 1000; now <= 9000; now += 25)
		for (int32_t node : peer_records.due_retries(now)) {
			CHECK(node == 3);
			repeated_at.push_back(now);
			peer_records.record_ask(node, now);
		}
	CHECK(repeated_at == (std::vector<uint64_t>{ 1050, 1150, 1350, 1750, 2550, 4150 }));
	CHECK(!peer_records.has_timed_out(3, 1000 + failure_timeout));
	CHECK(peer_records.has_timed_out(3, 1001 + failure_timeout));
	CHECK(!peer_records.is_ask_due(3, 7349));
	CHECK(peer_records.is_ask_due(3, 7350));

	peer_records.record_ask(4, 1000);
	CHECK(peer_records.record_datagram(datagram_from(4, 1, 1000, 0), any_time));
	for (uint64_t now = 1000; now <= 9000; now += 25)
		CHECK(peer_records.due_retries(now).empty());
	CHECK(!peer_records.is_ask_due(4, 999 + refresh_interval));
	CHECK(peer_records.is_ask_due(4, 1000 + refresh_interval));
	CHECK(peer_records.is_ask_due(6, 1000));

	peer_records.record_ask(4, 2000);
	CHECK(peer_records.find_fresh(4, 2001 + 4 * answer_time));
	CHECK(peer_records.is_unresponsive(4, 2001 + 4 * answer_time));
	CHECK(!peer_records.find_fresh_and_responsive(4, 2001 + 4 * answer_time));
	CHECK(peer_records.find_fresh_and_responsive(4, 2000 + 4 * answer_time));
}

// A timed-out node that answers in the same incarnation was cut off, not stopped: the nodes that timed out meanwhile
// are then as never asked (void_timeouts). One that answers in a new incarnation tells nothing of the others; nor does
// one that answers within the timeout.
TEST(peer_records_void_the_timeouts_of_a_cut)
{
	for (bool restarted : { false, true }) {
		PeerRecords peer_records(timing, link, 10);
		for (int32_t node : { 1, 2, 3 }) {
			peer_records.record_ask(node, 100);
			CHECK(peer_records.record_datagram(datagram_from(node, 10, 100, 0), any_time));
		}
		// a requester, heard without an echo
		peer_records.record_datagram(datagram_from(12, 5, 0, 0), any_time);
		peer_records.start_timeout(12, 900);
		for (int32_t node : { 1, 2, 3 })
			peer_records.record_ask(node, 1000);
		CHECK(peer_records.record_datagram(datagram_from(3, 20, 1000, 0), any_time));
		const uint64_t now = 1001 + failure_timeout;
		CHECK(peer_records.has_timed_out(1, now));
		CHECK(peer_records.has_timed_out(2, now));
		CHECK(!peer_records.has_timed_out(3, now));
		CHECK(peer_records.has_timed_out(12, now));
		Datagram datagram = datagram_from(1, 20, 1000, 0);
		if (restarted)
			datagram.stamp.incarnation = Incarnation{ 2, 5 };
		// within the timeout
		CHECK(!peer_records.find_connected_until(datagram, now - 1));
		// it echoes a stamp before the ask: no answer to it
		CHECK(!peer_records.find_connected_until(datagram_from(1, 20, 900, 0), now));
		// node 3 has not timed out
		CHECK(!peer_records.find_connected_until(datagram_from(3, 30, 1000, 0), now));
		CHECK(peer_records.find_connected_until(datagram, now).has_value() == !restarted);
		if (restarted)
			continue;
		// its last echo before this: until then the network was not cut
		CHECK(peer_records.find_connected_until(datagram, now) == 100u);
		CHECK(peer_records.record_datagram(datagram, any_time));
		// node 1 has answered; the requester is no node
		CHECK(peer_records.void_timeouts(now, 100) == (std::vector<int32_t>{ 2 }));
		CHECK(!peer_records.has_timed_out(1, now));
		CHECK(!peer_records.has_timed_out(2, now));
		CHECK(peer_records.records_by_node.at(2).unanswered_since == 0);
		CHECK(peer_records.is_ask_due(2, now));
		CHECK(peer_records.has_timed_out(12, now));
		peer_records.record_ask(2, now);  // asked anew, it has its whole timeout again
		CHECK(!peer_records.has_timed_out(2, now + failure_timeout) &&
			peer_records.has_timed_out(2, now + failure_timeout + 1));
	}
}

// A node that had timed out before the cut stays so. Node 4 does not answer from 500 on. Node 1 still answers an ask
// more than a timeout later, so the cut had no part in node 4's silence. Then nodes 1 and 2 time out, and node 1 is
// heard again in the same incarnation: node 2 is as never asked, node 4 stays timed out.
TEST(peer_records_keep_a_timeout_from_before_the_cut)
{
	PeerRecords peer_records(timing, link, 10);
	for (int32_t node : { 1, 2, 4 }) {
		peer_records.record_ask(node, 100);
		CHECK(peer_records.record_datagram(datagram_from(node, 10, 100, 0), any_time));
	}
	peer_records.record_ask(4, 500);
	peer_records.record_ask(1, 500 + failure_timeout + 500);
	CHECK(peer_records.record_datagram(datagram_from(1, 20, 500 + failure_timeout + 500, 0), any_time));
	for (int32_t node : { 1, 2 })
		peer_records.record_ask(node, 500 + failure_timeout + 700);
	const uint64_t now = 500 + failure_timeout + 701 + failure_timeout;
	CHECK(peer_records.has_timed_out(1, now) && peer_records.has_timed_out(2, now) &&
		peer_records.has_timed_out(4, now));
	const Datagram datagram = datagram_from(1, 30, 500 + failure_timeout + 700, 0);
	const std::optional<uint64_t> until = peer_records.find_connected_until(datagram, now);
	CHECK(until == 500 + failure_timeout + 500);
	CHECK(peer_records.record_datagram(datagram, any_time));
	CHECK(peer_records.void_timeouts(now, *until) == (std::vector<int32_t>{ 2 }));
	CHECK(!peer_records.has_timed_out(1, now));
	CHECK(!peer_records.has_timed_out(2, now));
	CHECK(peer_records.has_timed_out(4, now));
	CHECK(peer_records.records_by_node.at(4).unanswered_since == 500);
}

// A requester is not asked. Once it is not fresh, it times out unless it speaks again.
TEST(peer_records_forget_a_silent_requester)
{
	PeerRecords peer_records(timing, link, 10);
	CHECK(peer_records.record_datagram(datagram_from(12, 5, 100, 0), any_time));
	peer_records.start_timeout(12, 100 + failure_timeout);  // still fresh: no timeout starts
	CHECK(peer_records.records_by_node.at(12).unanswered_since == 0);
	peer_records.start_timeout(12, 101 + failure_timeout);
	peer_records.start_timeout(12, 500 + failure_timeout);  // one runs already, from the first call
	CHECK(peer_records.records_by_node.at(12).unanswered_since == 101 + failure_timeout &&
		!peer_records.has_timed_out(12, 101 + 2 * failure_timeout) &&
		peer_records.has_timed_out(12, 102 + 2 * failure_timeout));
	CHECK(peer_records.record_datagram(datagram_from(12, 6, 200 + failure_timeout, 0), any_time) &&
		peer_records.records_by_node.at(12).unanswered_since == 0 &&
		peer_records.is_fresh(12, 102 + 2 * failure_timeout));
	// Requesters that have timed out are forgotten, and returned so that others can drop what they keep of them.
	// One that was asked and never answered leaves no repeat behind, which would look for its erased record.
	peer_records.record_ask(12, 300 + failure_timeout);
	peer_records.record_ask(13, 300 + failure_timeout);
	CHECK(peer_records.due_retries(300 + failure_timeout + answer_time) == (std::vector<int32_t>{ 12, 13 }) &&
		peer_records.has_timed_out(12, 301 + 2 * failure_timeout) &&
		peer_records.has_timed_out(13, 301 + 2 * failure_timeout));
	const std::vector<int32_t> forgotten = peer_records.forget_timed_out_requesters(301 + 2 * failure_timeout);
	CHECK(!peer_records.records_by_node.count(12) && !peer_records.records_by_node.count(13) &&
		forgotten == (std::vector<int32_t>{ 12, 13 }));
	CHECK(peer_records.due_retries(301 + 2 * failure_timeout).empty());
}

// Incarnations. Node 5 restarts, its clock back near its start: the stamps of its new incarnation are the later ones,
// and are echoed back to it. An echo counts only in this endpoint's own incarnation. It does not with a lower number,
// nor with the same number and another nonce (a process before its storage was wiped).
TEST(peer_records_ignore_an_echo_of_another_incarnation)
{
	PeerRecords peer_records(timing, link, 10);  // ten nodes
	peer_records.incarnation = Incarnation{ 2, 7 };
	Datagram datagram = datagram_from(5, 9000, 0, 3);
	peer_records.record_datagram(datagram, any_time);
	datagram = datagram_from(5, 50, 0, 4);
	datagram.stamp.incarnation = Incarnation{ 2, 1 };
	peer_records.record_datagram(datagram, any_time);
	CHECK(peer_records.echo_to(5) == (Stamp{ Incarnation{ 2, 1 }, 50 }) &&
		kv_cache_step_of(peer_records.records_by_node.at(5)) == 4);
	datagram = datagram_from(5, 9500, 0, 9);  // of its earlier incarnation, and late
	peer_records.record_datagram(datagram, any_time);
	CHECK(peer_records.echo_to(5) == (Stamp{ Incarnation{ 2, 1 }, 50 }) &&
		kv_cache_step_of(peer_records.records_by_node.at(5)) == 4);
	for (Incarnation other : { Incarnation{ 1, 7 }, Incarnation{ 2, 8 } }) {
		datagram = datagram_from(5, 60, 300, 5);
		datagram.stamp.incarnation = Incarnation{ 2, 1 };
		datagram.echo.incarnation = other;
		peer_records.clear_foreign_echo(datagram);
		CHECK(datagram.echo == Stamp{} && !peer_records.record_datagram(datagram, any_time) &&
			!peer_records.is_fresh(5, 400));
	}
	datagram = datagram_from(5, 61, 300, 6);
	datagram.stamp.incarnation = Incarnation{ 2, 1 };
	datagram.echo.incarnation = Incarnation{ 2, 7 };
	peer_records.clear_foreign_echo(datagram);
	CHECK(datagram.echo == (Stamp{ Incarnation{ 2, 7 }, 300 }));
	CHECK(peer_records.record_datagram(datagram, any_time));
	CHECK(peer_records.is_fresh(5, 400));
	CHECK(kv_cache_step_of(peer_records.records_by_node.at(5)) == 6);
}

// The node a value is asked of: one that answers and holds it (here: KV cache step 9 or more), else one that makes it
// (5 to 8). Among those: the node asked last, else the counterpart, else the one at index `rotation_offset`. With
// neither known, the candidates in the value's own rotation, whatever each said and whatever else each was asked.
TEST(peer_records_choose_a_holder_then_a_producer_then_in_rotation)
{
	const uint64_t now = 10000;
	PeerRecords peer_records(timing, link, 10);
	auto role_of = [](int32_t, const PeerRecord &peer) {
		const int32_t step = kv_cache_step_of(peer);
		return step >= 9 ? holder : step >= 5 ? producer : nothing;
	};
	auto target_at = [&](uint64_t time, const std::vector<int32_t> &candidates, int32_t last_asked,
				 uint32_t rotation_offset) {
		return ask_target(peer_records, candidates, time, role_of, last_asked, rotation_offset);
	};
	auto target = [&](const std::vector<int32_t> &candidates, int32_t last_asked, uint32_t rotation_offset) {
		return target_at(now, candidates, last_asked, rotation_offset);
	};
	auto answers = [&](int32_t node, int32_t kv_cache_step, uint64_t time) {
		peer_records.record_ask(node, time);
		CHECK(peer_records.record_datagram(datagram_from(node, 1, time, kv_cache_step), any_time));
	};
	answers(1, 2, now - 10);                                // neither
	peer_records.record_ask(2, now - failure_timeout - 1);  // timed out
	answers(4, 6, now - 10);                                // makes it
	answers(5, 7, now - 10);                                // makes it
	answers(6, 9, now - 300);                               // holds it
	answers(7, 9, now - 10);                                // holds it
	CHECK(peer_records.has_timed_out(2, now) && !peer_records.is_fresh(3, now) &&
		!peer_records.has_timed_out(3, now));
	const std::vector<int32_t> all{ 1, 2, 3, 4, 5, 6, 7 }, no_holder{ 1, 2, 3, 4, 5 }, neither{ 1, 2, 3 };
	// A holder before a producer. Among several, the one at `rotation_offset`; the one asked last stays while it is
	// one of them.
	Target chosen = target(all, -1, 0);
	CHECK(chosen.node == 6);
	CHECK(chosen.role == holder);
	CHECK(target(all, -1, 1).node == 7);
	CHECK(target(all, -1, 2).node == 6);
	CHECK(target(all, 7, 0).node == 7 && target(all, 7, 2).node == 7 && target(all, 4, 0).node == 6);
	// The counterpart while it is among them, whatever `rotation_offset` is; the node asked last before it.
	auto target_with_counterpart = [&](const std::vector<int32_t> &candidates, int32_t last_asked,
					       uint32_t rotation_offset, int32_t counterpart) {
		return ask_target(peer_records, candidates, now, role_of, last_asked, rotation_offset, counterpart);
	};
	CHECK(target_with_counterpart(all, -1, 0, 7).node == 7 && target_with_counterpart(all, -1, 1, 6).node == 6 &&
		target_with_counterpart(all, 6, 1, 7).node == 6);
	// The counterpart only makes it, does not answer, or is no candidate: a holder, by `rotation_offset`.
	CHECK(target_with_counterpart(all, -1, 1, 4).node == 7 && target_with_counterpart(all, -1, 0, 2).node == 6 &&
		target_with_counterpart(all, -1, 1, 99).node == 7);
	// not heard: before a producer, not before a holder
	CHECK(target_with_counterpart(all, -1, 0, 3).node == 6 &&
		target_with_counterpart(no_holder, -1, 0, 3).node == 3);
	// No holder: a producer, by `rotation_offset`; the one asked last stays, and the counterpart goes before
	// `rotation_offset`.
	chosen = target(no_holder, -1, 0);
	CHECK(chosen.node == 4);
	CHECK(chosen.role == producer);
	CHECK(target(no_holder, -1, 1).node == 5);
	CHECK(target(no_holder, 4, 1).node == 4);
	CHECK(target_with_counterpart(no_holder, -1, 0, 5).node == 5);
	// A holder that does not answer is not asked by what it said: another holder is, or a producer.
	peer_records.record_ask(6, now - 4 * answer_time - 1);
	CHECK(peer_records.is_fresh(6, now) && target(all, 6, 0).node == 7 && target({ 1, 4, 6 }, 6, 0).node == 4);
	// Neither known: the candidates in rotation, first the one at `rotation_offset`, then each time the one after
	// the node asked last. One that has timed out too: asking is how it is heard again. If the node asked last is
	// no longer a candidate, from `rotation_offset` again.
	chosen = target(neither, -1, 0);
	CHECK(chosen.node == 1);
	CHECK(chosen.role == nothing);
	CHECK(target(neither, -1, 1).node == 2);
	CHECK(target(neither, -1, 2).node == 3);
	CHECK(target(neither, -1, 3).node == 1);
	CHECK(target(neither, 1, 0).node == 2);
	CHECK(target(neither, 2, 0).node == 3);
	CHECK(target(neither, 3, 0).node == 1);
	CHECK(target(neither, 7, 2).node == 3);
	CHECK(target({ 1 }, 1, 0).node == 1 && target({}, -1, 0).node == -1);
	// The rotation is the value's own: a candidate just asked for something else, answered or not, is asked for
	// this value all the same.
	peer_records.record_ask(3, now);
	answers(1, 2, now);
	CHECK(target(neither, 2, 0).node == 3);
	CHECK(target(neither, 3, 0).node == 1);
	CHECK(target({ 1 }, 1, 0).node == 1);
	CHECK(target({ 3 }, 3, 0).node == 3);
	// Whether a node is unresponsive does not depend on the value: such a node is skipped until an ask to it is
	// due, twice as long after each, and the one after it is asked.
	peer_records.record_ask(2, now);
	CHECK(target(neither, 1, 0).node == 3 && target({ 2 }, -1, 0).node == -1);
	CHECK(target_at(now + 2 * answer_time - 1, neither, 1, 0).node == 3 &&
		target_at(now + 2 * answer_time, neither, 1, 0).node == 2);
	// A node never heard has its turn like any other.
	CHECK(target({ 1, 2, 3, 8 }, 3, 0).node == 8 && target({ 1, 2, 3, 8 }, 8, 0).node == 1);
	CHECK(target({ 1, 3 }, -1, 0).node == 1);
}

// A holder before a producer, and a producer that makes the value soon before one that makes it later. The node asked
// last stays only while no candidate is preferred to it.
TEST(peer_records_choose_a_soon_producer_before_a_later_one)
{
	const uint64_t now = 10000;
	PeerRecords peer_records(timing, link, 10);
	auto role_of = [](int32_t, const PeerRecord &peer) {
		const int32_t step = kv_cache_step_of(peer);
		return step >= 9 ? holder : step >= 7 ? soon_producer : step >= 5 ? producer : nothing;
	};
	auto target = [&](const std::vector<int32_t> &candidates, int32_t last_asked, uint32_t rotation_offset,
			      int32_t counterpart) {
		return ask_target(peer_records, candidates, now, role_of, last_asked, rotation_offset, counterpart);
	};
	for (const auto &[node, kv_cache_step] :
		std::vector<std::pair<int32_t, int32_t>>{ { 1, 9 }, { 2, 7 }, { 3, 5 }, { 4, 7 } }) {
		peer_records.record_ask(node, now - 10);
		CHECK(peer_records.record_datagram(datagram_from(node, 1, now - 10, kv_cache_step), any_time));
	}
	const std::vector<int32_t> all{ 1, 2, 3, 4 }, producers{ 2, 3, 4 };
	// The holder, although the counterpart or the node asked last will make the value soon.
	Target chosen = target(all, 4, 0, 2);
	CHECK(chosen.node == 1 && chosen.role == holder && target(all, -1, 1, 4).node == 1);
	// No holder: of those that make it soon, the node asked last, else the counterpart; not one that makes it
	// later.
	chosen = target(producers, -1, 0, 2);
	CHECK(chosen.node == 2);
	CHECK(chosen.role == soon_producer);
	CHECK(target(producers, 4, 0, 2).node == 4);
	CHECK(target(producers, -1, 1, -1).node == 4);
	CHECK(target(producers, 3, 0, 3).node == 2 && target(producers, 3, 1, 3).node == 4);
	chosen = target({ 3 }, -1, 0, -1);
	CHECK(chosen.node == 3 && chosen.role == producer && target({ 3 }, 3, 5, -1).node == 3);
}

// A counterpart that has said nothing will make the value soon by the layout. It is asked before the producers that
// were heard, until it is unresponsive or says how far it is. A holder comes before it, as before any producer.
TEST(peer_records_choose_an_unheard_counterpart_as_a_soon_producer)
{
	const uint64_t now = 10000;
	PeerRecords peer_records(timing, link, 10);
	auto role_of = [](int32_t, const PeerRecord &peer) {
		const int32_t step = kv_cache_step_of(peer);
		return step >= 9 ? holder : step >= 7 ? soon_producer : step >= 5 ? producer : nothing;
	};
	auto target = [&](uint64_t time, int32_t last_asked, int32_t counterpart) {
		return ask_target(peer_records, { 1, 2, 3 }, time, role_of, last_asked, 0, counterpart);
	};
	peer_records.record_ask(1, now - 10);
	// node 1 makes it soon; 2 and 3 were not heard
	CHECK(peer_records.record_datagram(datagram_from(1, 1, now - 10, 7), any_time));
	Target chosen = target(now, -1, 2);
	CHECK(chosen.node == 2);
	CHECK(chosen.role == soon_producer);
	CHECK(target(now, -1, 3).node == 3);
	CHECK(target(now, -1, -1).node == 1);
	// asked last; not a candidate
	CHECK(target(now, 1, 2).node == 1 && ask_target(peer_records, { 1, 3 }, now, role_of, -1, 0, 2).node == 1);
	// Asked, it stays the choice while an answer may come. Once it is unresponsive, the other is asked.
	peer_records.record_ask(2, now);
	CHECK(target(now + 4 * answer_time, 2, 2).node == 2 && target(now + 4 * answer_time + 1, 2, 2).node == 1 &&
		target(now + failure_timeout - 20, -1, 2).node == 1);
	// It answers, and what it says counts. It makes the value later: the other is asked. Soon: it is asked before
	// the other.
	CHECK(peer_records.record_datagram(datagram_from(2, 1, now, 5), any_time));
	CHECK(target(now + 20, 2, 2).node == 1 && target(now + 20, -1, 2).node == 1);
	CHECK(peer_records.record_datagram(datagram_from(2, 2, now, 7), any_time));
	chosen = target(now + 20, 2, 2);
	CHECK(chosen.node == 2 && chosen.role == soon_producer && target(now + 20, -1, 2).node == 2);
	// A node that holds the value comes before the counterpart, heard or not.
	peer_records.record_ask(3, now);
	CHECK(peer_records.record_datagram(datagram_from(3, 1, now, 9), any_time));
	chosen = target(now + 20, 2, 2);
	CHECK(chosen.node == 3 && chosen.role == holder &&
		ask_target(peer_records, { 1, 3 }, now + 20, role_of, -1, 0, 2).node == 3);
}

// With no holder or producer known, every candidate is asked once per round, even if one of them answers at once each
// time and the others have not answered yet.
TEST(peer_records_rotate_through_every_candidate)
{
	PeerRecords peer_records(timing, link, 10);
	auto no_role = [](int32_t, const PeerRecord &) { return nothing; };
	std::vector<int32_t> asked;
	for (uint64_t now = 1000; now < 1000 + 6 * answer_time; now += answer_time) {
		const int32_t node =
			ask_target(peer_records, { 1, 2, 3 }, now, no_role, asked.empty() ? -1 : asked.back(), 0).node;
		CHECK(node >= 0);
		asked.push_back(node);
		peer_records.record_ask(node, now);
		if (node == 1)
			CHECK(peer_records.record_datagram(datagram_from(1, now, now, 0), any_time));
	}
	CHECK(asked == (std::vector<int32_t>{ 1, 2, 3, 1, 2, 3 }));
}

// What a node says of its lane is as old as the echo it came with, like what it says of itself. For a request that it
// does not compute, it counts as not started. A requester says its own request, and how far its tokens are.
TEST(peer_records_date_a_lane_record_by_its_echo)
{
	PeerRecords peer_records(timing, link, 3);
	const RequestId computed{ 7, 1 }, other{ 8, 1 };
	Datagram datagram = datagram_from(1, 100, 50, 3);
	datagram.lane.request = computed;
	peer_records.record_ask(1, 50);
	CHECK(peer_records.record_datagram(datagram, any_time));
	CHECK(peer_records.find_fresh_lane_record(1, computed, 100)->kv_cache_step == 3);
	CHECK(peer_records.find_fresh_lane_record(1, other, 100) == &not_started_record);
	CHECK(!peer_records.find_fresh_lane_record(2, computed, 100));
	CHECK(peer_records.find_fresh_lane_record(1, computed, 50 + failure_timeout) &&
		!peer_records.find_fresh_lane_record(1, computed, 51 + failure_timeout));
	datagram = datagram_from(7, 10, 4000, 0);
	datagram.lane.request = computed;
	datagram.lane.record.first_missing_token_step = 6;
	CHECK(peer_records.record_datagram(datagram, any_time) &&
		peer_records.find_fresh(7, 4100)->lane.request == computed &&
		peer_records.find_fresh(7, 4100)->lane.record.first_missing_token_step == 6);
}

// An endpoint that said it has a value may be asked for it, with an echo or without, until it leaves an ask unanswered
// and becomes unresponsive.
TEST(peer_records_allow_an_ask_until_the_node_is_unresponsive)
{
	PeerRecords peer_records(timing, link, 3);
	CHECK(!peer_records.can_be_asked(1, 100) && !peer_records.can_be_asked(7, 100));
	for (const int32_t node : { 1, 7 }) {
		peer_records.record_datagram(datagram_from(node, 100, 0, 0), 100);  // it echoes nothing yet
		CHECK(peer_records.can_be_asked(node, 200) && !peer_records.is_fresh(node, 200));
		peer_records.record_ask(node, 200);
		const uint64_t unresponsive_at = 200 + timing.unresponsive_after(link);
		CHECK(peer_records.can_be_asked(node, unresponsive_at) &&
			!peer_records.can_be_asked(node, unresponsive_at + 1));
		CHECK(peer_records.record_datagram(datagram_from(node, unresponsive_at, 200, 0), unresponsive_at + 1) &&
			peer_records.can_be_asked(node, unresponsive_at + 2));
	}
}

// What a datagram changes, compared with what was believed (RecordChange).
TEST(peer_records_report_what_a_datagram_changed)
{
	PeerRecords peer_records(timing, link, 10);
	auto on_shard_3 = [](uint64_t stamp, uint64_t echo) {
		Datagram datagram = datagram_from(5, stamp, echo, 4);
		datagram.node_record.shard = 3;
		return datagram;
	};
	// Without an echo it is only a hint. Nothing was believed before, so all it says is a change.
	RecordChange change = peer_records.record_datagram(datagram_from(5, 100, 0, 3), 150);
	CHECK(!change);
	CHECK(change.node_changed);
	CHECK(change.lane_changed);
	CHECK(!change.responsiveness_changed);
	CHECK(!change.has_restarted);
	// With an echo it is believed, and the node is responsive.
	change = peer_records.record_datagram(datagram_from(5, 200, 180, 3), 220);
	CHECK(change);
	CHECK(change.node_changed);
	CHECK(change.lane_changed);
	CHECK(change.responsiveness_changed);
	CHECK(!change.has_restarted);
	// The same words later: believed, and no change.
	change = peer_records.record_datagram(datagram_from(5, 300, 280, 3), 320);
	CHECK(change);
	CHECK(!change.node_changed);
	CHECK(!change.lane_changed);
	CHECK(!change.responsiveness_changed);
	// Its KV cache moved on: its lane changed, nothing of itself.
	change = peer_records.record_datagram(datagram_from(5, 400, 380, 4), 420);
	CHECK(change);
	CHECK(!change.node_changed);
	CHECK(change.lane_changed);
	CHECK(!change.responsiveness_changed);
	// On another shard, with the same lane.
	Datagram datagram = on_shard_3(500, 480);
	change = peer_records.record_datagram(datagram, 520);
	CHECK(change && change.node_changed && !change.lane_changed);
	// The same again, later: no change. One older than the record changes nothing.
	datagram = on_shard_3(600, 580);
	change = peer_records.record_datagram(datagram, 620);
	CHECK(change && !change.node_changed && !change.lane_changed);
	change = peer_records.record_datagram(datagram_from(5, 550, 500, 9), 630);
	CHECK(!change);
	CHECK(!change.node_changed);
	CHECK(!change.lane_changed);
	CHECK(!change.responsiveness_changed);
	CHECK(kv_cache_step_of(peer_records.records_by_node.at(5)) == 4);
	// No longer fresh, then heard with the same words: believed again, which is a change.
	CHECK(!peer_records.is_fresh(5, 580 + failure_timeout + 100));
	change = peer_records.record_datagram(on_shard_3(700, 580 + failure_timeout + 80), 580 + failure_timeout + 100);
	CHECK(change);
	CHECK(change.node_changed);
	CHECK(change.lane_changed);
	CHECK(change.responsiveness_changed);
	// Unresponsive, then it answers: nothing it says has changed.
	const uint64_t asked = 580 + failure_timeout + 120, later = asked + timing.unresponsive_after(link) + 1;
	peer_records.record_ask(5, asked);
	CHECK(peer_records.is_unresponsive(5, later) && !peer_records.find_fresh_and_responsive(5, later));
	change = peer_records.record_datagram(on_shard_3(800, asked), later);
	CHECK(change);
	CHECK(!change.node_changed);
	CHECK(!change.lane_changed);
	CHECK(change.responsiveness_changed);
	CHECK(peer_records.find_fresh_and_responsive(5, later));
	// It is in a later incarnation.
	datagram = on_shard_3(1, asked + 10);
	datagram.stamp.incarnation = Incarnation{ 2, 5 };
	change = peer_records.record_datagram(datagram, later + 10);
	CHECK(change.has_restarted &&
		!peer_records.record_datagram(on_shard_3(2, asked + 20), later + 20).has_restarted);
}
