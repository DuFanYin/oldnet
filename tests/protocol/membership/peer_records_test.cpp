// Tests of PeerRecords (protocol/membership/peer_records.h), and of CandidateChoice together with
// PeerRecords::next_candidate.
#include "protocol/membership/peer_records.h"

#include "protocol/membership/candidate_choice.h"
#include "tests/check.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

const uint64_t failure_timeout = 4000, answer_time = 50, refresh_interval = 1000;
// no tick: an answer takes the one-way delay there and back
const Timing timing{ ns(0), ns(refresh_interval), ns(failure_timeout) };
const Link link{ ns(answer_time / 2), 20 };

Datagram datagram_from(int32_t node, uint64_t stamp, uint64_t echo, int32_t kv_cache_step)
{
	Datagram datagram;
	datagram.sender = node;
	datagram.stamp = Stamp{ Incarnation{ 1, 5 }, at(stamp) };
	datagram.echo = Stamp{ Incarnation{}, at(echo) };
	datagram.node_record.shard = 2;
	datagram.lane.record.kv_cache_step = kv_cache_step;
	return datagram;
}

int32_t kv_cache_step_of(const PeerRecord &peer) { return peer.lane.record.kv_cache_step; }

// What a test takes a candidate for. ask_target prefers a holder, then a node that produces the value soon, then one
// that produces it later. A counterpart that has said nothing counts as producing it soon. With none of these it is the
// next candidate in rotation.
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
		if (const PeerRecord *peer = peer_records.find_fresh_and_responsive(node, at(now)))
			role = role_of(node, *peer);
		else if (node == counterpart && !peer_records.is_unresponsive(node, at(now)))
			role = soon_producer;
		(role == holder ? holders : choice).add(node, role);
	}
	for (const ChosenCandidate &chosen : { holders.choose(rotation_offset), choice.choose(rotation_offset) })
		if (chosen.node != no_node)
			return { .node = chosen.node, .role = static_cast<Role>(chosen.preference) };
	return { .node = peer_records.next_candidate(nodes, at(now), rotation_offset, last_asked) };
}

// For datagrams whose arrival time the test does not read.
const uint64_t any_time = 0;

}  // namespace

// A datagram that comes late, older by its echo or its stamp, changes nothing; nor does one that reports on no request.
TEST(peer_records_keep_the_requester_last_reported_on)
{
	PeerRecords peer_records(timing, link, 10);
	const auto says = [&](uint64_t stamp, uint64_t echo, int32_t requester) {
		Datagram datagram = datagram_from(5, stamp, echo, 4);
		if (requester >= 0)
			datagram.request_reports = { RequestReport{ RequestId{ requester, 1 }, 0 },
				RequestReport{ RequestId{ 99, 1 }, 0 } };
		peer_records.record_datagram(datagram, at(any_time));
		return peer_records.records().at(5).last_reported_requester;
	};
	CHECK(says(100, 0, 20) == 20);  // before any echo: a hint, the latest by its stamp
	CHECK(says(90, 0, 21) == 20);
	CHECK(says(400, 300, 22) == 22 && says(401, 300, 23) == 23);
	CHECK(says(390, 250, 24) == 23 && says(399, 300, 24) == 23 && says(500, 0, 24) == 23);
	CHECK(says(402, 300, -1) == 23 && says(403, 301, 25) == 25);
}

static Stamp echo_of(const PeerRecords &peer_records, int32_t endpoint)
{
	Datagram datagram;
	peer_records.put_echo(datagram, endpoint, at(any_time));
	return datagram.echo;
}

TEST(peer_records_judge_by_echoes_and_unanswered_asks)
{
	PeerRecords peer_records(timing, link, 10);  // ten nodes
	CHECK(!peer_records.find_fresh(5, at(10)));
	CHECK(!peer_records.has_timed_out(5, at(10)));
	CHECK(!peer_records.is_unresponsive(5, at(10)));
	CHECK(!peer_records.has_heard_from(5));
	CHECK(echo_of(peer_records, 5) == Stamp{});
	CHECK(peer_records.is_ask_due(5, at(10)));
	// Before it echoes anything: kept as a hint, neither fresh nor timed out.
	CHECK(!peer_records.record_datagram(datagram_from(5, 100, 0, 3), at(any_time)));
	CHECK(!peer_records.find_fresh(5, at(110)));
	CHECK(peer_records.has_heard_from(5));
	CHECK(echo_of(peer_records, 5) == (Stamp{ Incarnation{ 1, 5 }, at(100) }));
	CHECK(kv_cache_step_of(peer_records.records().at(5)) == 3);
	peer_records.record_ask(5, at(200));
	CHECK(!peer_records.is_unresponsive(5, at(200 + 4 * answer_time)) &&
		peer_records.is_unresponsive(5, at(201 + 4 * answer_time)));
	CHECK(!peer_records.has_timed_out(5, at(200 + failure_timeout)) &&
		peer_records.has_timed_out(5, at(201 + failure_timeout)));
	// It echoes stamp 300, sent after the ask: the ask is answered, and it is fresh until 300 + failure_timeout.
	CHECK(peer_records.record_datagram(datagram_from(5, 400, 300, 4), at(any_time)));
	CHECK(peer_records.records().at(5).ask.unanswered_since == no_time &&
		!peer_records.is_unresponsive(5, at(9000)) && !peer_records.has_timed_out(5, at(9000)));
	CHECK(peer_records.find_fresh(5, at(300 + failure_timeout)) &&
		!peer_records.find_fresh(5, at(301 + failure_timeout)) &&
		kv_cache_step_of(*peer_records.find_fresh(5, at(350))) == 4);
	// An older datagram (a lower echo, or the same echo and an older stamp) does not replace it.
	CHECK(!peer_records.record_datagram(datagram_from(5, 390, 250, 2), at(any_time)) &&
		!peer_records.record_datagram(datagram_from(5, 399, 300, 2), at(any_time)) &&
		kv_cache_step_of(peer_records.records().at(5)) == 4);
	CHECK(peer_records.record_datagram(datagram_from(5, 401, 300, 5), at(any_time)) &&
		kv_cache_step_of(peer_records.records().at(5)) == 5 &&
		echo_of(peer_records, 5) == (Stamp{ Incarnation{ 1, 5 }, at(401) }));
	// Asked again while fresh, it is judged by this ask. An echo between two asks leaves the later one unanswered.
	// Its repeats are counted anew: the endpoint was heard.
	peer_records.record_ask(5, at(1000));
	CHECK(peer_records.record_datagram(datagram_from(5, 402, 900, 6), at(any_time)) &&
		peer_records.records().at(5).ask.unanswered_since == at(1000));
	peer_records.record_ask(5, at(1500));
	CHECK(peer_records.records().at(5).ask.unanswered_since == at(1000) &&
		peer_records.records().at(5).ask.unanswered_repeats == 1);
	CHECK(peer_records.record_datagram(datagram_from(5, 403, 1200, 6), at(any_time)) &&
		peer_records.records().at(5).ask.unanswered_since == at(1500) &&
		peer_records.records().at(5).ask.unanswered_repeats == 0);
	CHECK(!peer_records.has_timed_out(5, at(1500 + failure_timeout)) &&
		peer_records.has_timed_out(5, at(1501 + failure_timeout)));
	CHECK(peer_records.record_datagram(datagram_from(5, 9000, 8800, 6), at(any_time)));
	CHECK(peer_records.records().at(5).ask.unanswered_since == no_time);
	CHECK(peer_records.find_fresh(5, at(9000)));
	CHECK(!peer_records.has_timed_out(5, at(9000)));
}

// Once the node has timed out, update_due_retries() does not return it, but an ask to it is still due from time to time
// (is_ask_due).
TEST(peer_records_repeat_an_unanswered_ask_with_backoff)
{
	PeerRecords peer_records(timing, link, 10);
	std::vector<uint64_t> repeated_at;
	peer_records.record_ask(3, at(1000));
	for (uint64_t now = 1000; now <= 9000; now += 25)
		for (int32_t node : peer_records.update_due_retries(at(now))) {
			CHECK(node == 3);
			repeated_at.push_back(now);
			peer_records.record_ask(node, at(now));
		}
	// The interval doubles to a refresh interval at the most.
	CHECK(repeated_at == (std::vector<uint64_t>{ 1050, 1150, 1350, 1750, 2550, 3550, 4550 }));
	CHECK(!peer_records.has_timed_out(3, at(1000 + failure_timeout)));
	CHECK(peer_records.has_timed_out(3, at(1001 + failure_timeout)));
	CHECK(!peer_records.is_ask_due(3, at(4549 + refresh_interval)));
	CHECK(peer_records.is_ask_due(3, at(4550 + refresh_interval)));

	peer_records.record_ask(4, at(1000));
	CHECK(peer_records.record_datagram(datagram_from(4, 1, 1000, 0), at(any_time)));
	for (uint64_t now = 1000; now <= 9000; now += 25)
		CHECK(peer_records.update_due_retries(at(now)).empty());
	CHECK(!peer_records.is_ask_due(4, at(999 + refresh_interval)));
	CHECK(peer_records.is_ask_due(4, at(1000 + refresh_interval)));
	CHECK(peer_records.is_ask_due(6, at(1000)));

	peer_records.record_ask(4, at(2000));
	CHECK(peer_records.find_fresh(4, at(2001 + 4 * answer_time)));
	CHECK(peer_records.is_unresponsive(4, at(2001 + 4 * answer_time)));
	CHECK(!peer_records.find_fresh_and_responsive(4, at(2001 + 4 * answer_time)));
	CHECK(peer_records.find_fresh_and_responsive(4, at(2000 + 4 * answer_time)));
}

// Node 5 leaves an ask unanswered, and the ask is repeated at longer and longer intervals. At 1400 a datagram of it
// comes that answers none of the asks: it was sent before they reached it, or they were lost. The node is there, so
// the ask is repeated a retry interval after the last one, and the intervals grow from the shortest again. It still
// owes the answer: it stays unresponsive, and times out a failure timeout after the first ask.
TEST(peer_records_repeat_an_ask_at_the_shortest_interval_once_the_endpoint_is_heard)
{
	PeerRecords peer_records(timing, link, 10);
	std::vector<uint64_t> repeated_at;
	peer_records.record_ask(5, at(1000));
	for (uint64_t now = 1000; now <= 3000; now += 25) {
		if (now == 1400)
			CHECK(!peer_records.record_datagram(datagram_from(5, 1390, 0, 0), at(now)));
		for (int32_t node : peer_records.update_due_retries(at(now))) {
			CHECK(node == 5);
			repeated_at.push_back(now);
			peer_records.record_ask(node, at(now));
		}
	}
	CHECK(repeated_at == (std::vector<uint64_t>{ 1050, 1150, 1350, 1400, 1500, 1700, 2100, 2900 }));
	CHECK(peer_records.is_unresponsive(5, at(1401)) && !peer_records.has_timed_out(5, at(1000 + failure_timeout)));
	CHECK(peer_records.has_timed_out(5, at(1001 + failure_timeout)));

	// An answer to the first asks alone does the same for the ask that is still open.
	peer_records.record_ask(6, at(1000));
	peer_records.record_ask(6, at(1050));
	peer_records.record_ask(6, at(1150));
	CHECK(!peer_records.is_ask_due(6, at(1349)));
	CHECK(peer_records.record_datagram(datagram_from(6, 1160, 1050, 0), at(1170)));
	CHECK(!peer_records.is_ask_due(6, at(1199)) && peer_records.is_ask_due(6, at(1200)));
	CHECK(peer_records.update_due_retries(at(1200)) == std::vector<int32_t>{ 6 });
}

// A timed-out node that answers in the same incarnation was cut off, not stopped. One that answers in a later
// incarnation tells nothing of the other nodes.
TEST(peer_records_void_the_timeouts_of_a_cut)
{
	for (bool restarted : { false, true }) {
		PeerRecords peer_records(timing, link, 10);
		for (int32_t node : { 1, 2, 3 }) {
			peer_records.record_ask(node, at(100));
			CHECK(peer_records.record_datagram(datagram_from(node, 10, 100, 0), at(any_time)));
		}
		// a requester, heard without an echo
		peer_records.record_datagram(datagram_from(12, 5, 0, 0), at(any_time));
		peer_records.start_timeout(12, at(900));
		for (int32_t node : { 1, 2, 3 })
			peer_records.record_ask(node, at(1000));
		CHECK(peer_records.record_datagram(datagram_from(3, 20, 1000, 0), at(any_time)));
		const uint64_t now = 1001 + failure_timeout;
		CHECK(peer_records.has_timed_out(1, at(now)));
		CHECK(peer_records.has_timed_out(2, at(now)));
		CHECK(!peer_records.has_timed_out(3, at(now)));
		CHECK(peer_records.has_timed_out(12, at(now)));
		Datagram datagram = datagram_from(1, 20, 1000, 0);
		if (restarted)
			datagram.stamp.incarnation = Incarnation{ 2, 5 };
		// within the timeout
		CHECK(!peer_records.find_connected_until(datagram, at(now - 1)));
		// it echoes a stamp before the ask: no answer to it
		CHECK(!peer_records.find_connected_until(datagram_from(1, 20, 900, 0), at(now)));
		// node 3 has not timed out
		CHECK(!peer_records.find_connected_until(datagram_from(3, 30, 1000, 0), at(now)));
		CHECK(peer_records.find_connected_until(datagram, at(now)).has_value() == !restarted);
		if (restarted)
			continue;
		// its last echo before this: until then the network was not cut
		CHECK(peer_records.find_connected_until(datagram, at(now)) == at(100u));
		CHECK(peer_records.record_datagram(datagram, at(any_time)));
		// node 1 has answered; the requester is no node
		CHECK(peer_records.void_timeouts(at(now), at(100)) == (std::vector<int32_t>{ 2 }));
		CHECK(!peer_records.has_timed_out(1, at(now)));
		CHECK(!peer_records.has_timed_out(2, at(now)));
		CHECK(peer_records.records().at(2).ask.unanswered_since == no_time);
		CHECK(peer_records.is_ask_due(2, at(now)));
		CHECK(peer_records.has_timed_out(12, at(now)));
		peer_records.record_ask(2, at(now));  // asked anew, it has its whole timeout again
		CHECK(!peer_records.has_timed_out(2, at(now + failure_timeout)) &&
			peer_records.has_timed_out(2, at(now + failure_timeout + 1)));
	}
}

// A node that had timed out before the cut stays so. Node 4 does not answer from 500 on. Node 1 still answers an ask
// more than a timeout later, so the cut had no part in node 4's silence. Then nodes 1 and 2 time out, and node 1 is
// heard again in the same incarnation: node 2 is as never asked, node 4 stays timed out.
TEST(peer_records_keep_a_timeout_from_before_the_cut)
{
	PeerRecords peer_records(timing, link, 10);
	for (int32_t node : { 1, 2, 4 }) {
		peer_records.record_ask(node, at(100));
		CHECK(peer_records.record_datagram(datagram_from(node, 10, 100, 0), at(any_time)));
	}
	peer_records.record_ask(4, at(500));
	peer_records.record_ask(1, at(500 + failure_timeout + 500));
	CHECK(peer_records.record_datagram(datagram_from(1, 20, 500 + failure_timeout + 500, 0), at(any_time)));
	for (int32_t node : { 1, 2 })
		peer_records.record_ask(node, at(500 + failure_timeout + 700));
	const uint64_t now = 500 + failure_timeout + 701 + failure_timeout;
	CHECK(peer_records.has_timed_out(1, at(now)) && peer_records.has_timed_out(2, at(now)) &&
		peer_records.has_timed_out(4, at(now)));
	const Datagram datagram = datagram_from(1, 30, 500 + failure_timeout + 700, 0);
	const std::optional<Time> until = peer_records.find_connected_until(datagram, at(now));
	CHECK(until == at(500 + failure_timeout + 500));
	CHECK(peer_records.record_datagram(datagram, at(any_time)));
	CHECK(peer_records.void_timeouts(at(now), *until) == (std::vector<int32_t>{ 2 }));
	CHECK(!peer_records.has_timed_out(1, at(now)));
	CHECK(!peer_records.has_timed_out(2, at(now)));
	CHECK(peer_records.has_timed_out(4, at(now)));
	CHECK(peer_records.records().at(4).ask.unanswered_since == at(500));
}

// A requester that is not fresh times out unless it speaks again.
TEST(peer_records_forget_a_silent_requester)
{
	PeerRecords peer_records(timing, link, 10);
	CHECK(peer_records.record_datagram(datagram_from(12, 5, 100, 0), at(any_time)));
	peer_records.start_timeout(12, at(100 + failure_timeout));  // still fresh: no timeout starts
	CHECK(peer_records.records().at(12).ask.unanswered_since == no_time);
	peer_records.start_timeout(12, at(101 + failure_timeout));
	peer_records.start_timeout(12, at(500 + failure_timeout));  // one runs already, from the first call
	CHECK(peer_records.records().at(12).ask.unanswered_since == at(101 + failure_timeout) &&
		!peer_records.has_timed_out(12, at(101 + 2 * failure_timeout)) &&
		peer_records.has_timed_out(12, at(102 + 2 * failure_timeout)));
	CHECK(peer_records.record_datagram(datagram_from(12, 6, 200 + failure_timeout, 0), at(any_time)) &&
		peer_records.records().at(12).ask.unanswered_since == no_time &&
		peer_records.find_fresh(12, at(102 + 2 * failure_timeout)));
	// A requester that was asked and never answered leaves no repeat behind, which would look for its erased
	// record.
	peer_records.record_ask(12, at(300 + failure_timeout));
	peer_records.record_ask(13, at(300 + failure_timeout));
	CHECK(peer_records.update_due_retries(at(300 + failure_timeout + answer_time)) ==
			(std::vector<int32_t>{ 12, 13 }) &&
		peer_records.has_timed_out(12, at(301 + 2 * failure_timeout)) &&
		peer_records.has_timed_out(13, at(301 + 2 * failure_timeout)));
	const std::vector<int32_t> forgotten = peer_records.forget_timed_out_requesters(at(301 + 2 * failure_timeout));
	CHECK(!peer_records.records().count(12) && !peer_records.records().count(13) &&
		forgotten == (std::vector<int32_t>{ 12, 13 }));
	CHECK(peer_records.update_due_retries(at(301 + 2 * failure_timeout)).empty());
}

// Node 5 restarts, its clock back near its start: the stamps of its later incarnation are the later ones, and are
// echoed back to it. An echo of another incarnation of this endpoint does not count, neither with a lower number nor
// with the same number and another nonce (a process before its storage was wiped).
TEST(peer_records_ignore_an_echo_of_another_incarnation)
{
	PeerRecords peer_records(timing, link, 10);  // ten nodes
	peer_records.start_process(no_time, Incarnation{ 2, 7 });
	Datagram datagram = datagram_from(5, 9000, 0, 3);
	peer_records.record_datagram(datagram, at(any_time));
	datagram = datagram_from(5, 50, 0, 4);
	datagram.stamp.incarnation = Incarnation{ 2, 1 };
	peer_records.record_datagram(datagram, at(any_time));
	CHECK(echo_of(peer_records, 5) == (Stamp{ Incarnation{ 2, 1 }, at(50) }) &&
		kv_cache_step_of(peer_records.records().at(5)) == 4);
	datagram = datagram_from(5, 9500, 0, 9);  // of its earlier incarnation, and late
	peer_records.record_datagram(datagram, at(any_time));
	CHECK(echo_of(peer_records, 5) == (Stamp{ Incarnation{ 2, 1 }, at(50) }) &&
		kv_cache_step_of(peer_records.records().at(5)) == 4);
	for (Incarnation other : { Incarnation{ 1, 7 }, Incarnation{ 2, 8 } }) {
		datagram = datagram_from(5, 60, 300, 5);
		datagram.stamp.incarnation = Incarnation{ 2, 1 };
		datagram.echo.incarnation = other;
		peer_records.clear_foreign_echo(datagram);
		CHECK(datagram.echo == Stamp{} && !peer_records.record_datagram(datagram, at(any_time)) &&
			!peer_records.find_fresh(5, at(400)));
	}
	datagram = datagram_from(5, 61, 300, 6);
	datagram.stamp.incarnation = Incarnation{ 2, 1 };
	datagram.echo.incarnation = Incarnation{ 2, 7 };
	peer_records.clear_foreign_echo(datagram);
	CHECK(datagram.echo == (Stamp{ Incarnation{ 2, 7 }, at(300) }));
	CHECK(peer_records.record_datagram(datagram, at(any_time)));
	CHECK(peer_records.find_fresh(5, at(400)));
	CHECK(kv_cache_step_of(peer_records.records().at(5)) == 6);
}

// What node 5 said in its earlier incarnation says nothing of what it has now. The first word of the later one
// replaces it, though it echoes nothing yet: until it echoes, nothing of node 5 is believed.
TEST(peer_records_replace_the_record_of_an_earlier_incarnation_at_once)
{
	PeerRecords peer_records(timing, link, 10);
	CHECK(peer_records.record_datagram(datagram_from(5, 400, 300, 4), at(any_time)));
	CHECK(peer_records.find_fresh(5, at(350)) && peer_records.find_answer_after(5, at(200)));
	Datagram restarted = datagram_from(5, 20, 0, -1);
	restarted.stamp.incarnation = Incarnation{ 2, 5 };
	const RecordChange change = peer_records.record_datagram(restarted, at(any_time));
	CHECK(!change && change.has_restarted && change.lane_changed && change.responsiveness_changed);
	CHECK(kv_cache_step_of(peer_records.records().at(5)) == -1);
	CHECK(!peer_records.find_fresh(5, at(350)) && !peer_records.find_answer_after(5, at(200)));
	// a word of the earlier incarnation that comes late, with a later echo
	CHECK(!peer_records.record_datagram(datagram_from(5, 410, 340, 5), at(any_time)) &&
		kv_cache_step_of(peer_records.records().at(5)) == -1);
	// It echoes: believed again, by what it says now.
	restarted = datagram_from(5, 30, 360, 0);
	restarted.stamp.incarnation = Incarnation{ 2, 5 };
	CHECK(peer_records.record_datagram(restarted, at(any_time)));
	CHECK(kv_cache_step_of(*peer_records.find_fresh(5, at(370))) == 0 &&
		peer_records.find_answer_after(5, at(200)));
}

// Here a node holds the value from KV cache step 9 on, and produces it from step 5 on.
TEST(peer_records_choose_a_holder_then_a_producer_then_in_rotation)
{
	const uint64_t now = 10000;
	PeerRecords peer_records(timing, link, 10);
	auto role_of = [](int32_t, const PeerRecord &peer) {
		const int32_t step = kv_cache_step_of(peer);
		if (step >= 9)
			return holder;
		return step >= 5 ? producer : nothing;
	};
	auto target_at = [&](uint64_t time, const std::vector<int32_t> &candidates, int32_t last_asked,
				 uint32_t rotation_offset) {
		return ask_target(peer_records, candidates, time, role_of, last_asked, rotation_offset);
	};
	auto target = [&](const std::vector<int32_t> &candidates, int32_t last_asked, uint32_t rotation_offset) {
		return target_at(now, candidates, last_asked, rotation_offset);
	};
	auto answers = [&](int32_t node, int32_t kv_cache_step, uint64_t time) {
		peer_records.record_ask(node, at(time));
		CHECK(peer_records.record_datagram(datagram_from(node, 1, time, kv_cache_step), at(any_time)));
	};
	answers(1, 2, now - 10);                                    // neither
	peer_records.record_ask(2, at(now - failure_timeout - 1));  // timed out
	answers(4, 6, now - 10);                                    // produces it
	answers(5, 7, now - 10);                                    // produces it
	answers(6, 9, now - 300);                                   // holds it
	answers(7, 9, now - 10);                                    // holds it
	CHECK(peer_records.has_timed_out(2, at(now)) && !peer_records.find_fresh(3, at(now)) &&
		!peer_records.has_timed_out(3, at(now)));
	const std::vector<int32_t> all{ 1, 2, 3, 4, 5, 6, 7 }, no_holder{ 1, 2, 3, 4, 5 }, neither{ 1, 2, 3 };
	// Among several holders, the one at `rotation_offset`; the one asked last stays while it is one of them.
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
	// The counterpart only produces it, does not answer, or is no candidate: a holder, by `rotation_offset`.
	CHECK(target_with_counterpart(all, -1, 1, 4).node == 7 && target_with_counterpart(all, -1, 0, 2).node == 6 &&
		target_with_counterpart(all, -1, 1, 99).node == 7);
	// not heard: before a producer, not before a holder
	CHECK(target_with_counterpart(all, -1, 0, 3).node == 6 &&
		target_with_counterpart(no_holder, -1, 0, 3).node == 3);
	// No holder: the same among the producers.
	chosen = target(no_holder, -1, 0);
	CHECK(chosen.node == 4);
	CHECK(chosen.role == producer);
	CHECK(target(no_holder, -1, 1).node == 5);
	CHECK(target(no_holder, 4, 1).node == 4);
	CHECK(target_with_counterpart(no_holder, -1, 0, 5).node == 5);
	// A holder that does not answer is not asked by what it said: another holder is, or a producer.
	peer_records.record_ask(6, at(now - 4 * answer_time - 1));
	CHECK(peer_records.find_fresh(6, at(now)) && target(all, 6, 0).node == 7 &&
		target({ 1, 4, 6 }, 6, 0).node == 4);
	// Neither known: the candidates in rotation. One that has timed out too: asking is how it is heard again. If
	// the node asked last is no candidate, the rotation starts at `rotation_offset`.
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
	peer_records.record_ask(3, at(now));
	answers(1, 2, now);
	CHECK(target(neither, 2, 0).node == 3);
	CHECK(target(neither, 3, 0).node == 1);
	CHECK(target({ 1 }, 1, 0).node == 1);
	CHECK(target({ 3 }, 3, 0).node == 3);
	// Whether a node is unresponsive does not depend on the value: such a node is skipped until an ask to it is
	// due, twice as long after each, and the one after it is asked.
	peer_records.record_ask(2, at(now));
	CHECK(target(neither, 1, 0).node == 3 && target({ 2 }, -1, 0).node == -1);
	CHECK(target_at(now + 2 * answer_time - 1, neither, 1, 0).node == 3 &&
		target_at(now + 2 * answer_time, neither, 1, 0).node == 2);
	// A node never heard has its turn like any other.
	CHECK(target({ 1, 2, 3, 8 }, 3, 0).node == 8 && target({ 1, 2, 3, 8 }, 8, 0).node == 1);
	CHECK(target({ 1, 3 }, -1, 0).node == 1);
}

// The node asked last stays only while no candidate is preferred to it.
TEST(peer_records_choose_a_soon_producer_before_a_later_one)
{
	const uint64_t now = 10000;
	PeerRecords peer_records(timing, link, 10);
	auto role_of = [](int32_t, const PeerRecord &peer) {
		const int32_t step = kv_cache_step_of(peer);
		if (step >= 9)
			return holder;
		if (step >= 7)
			return soon_producer;
		return step >= 5 ? producer : nothing;
	};
	auto target = [&](const std::vector<int32_t> &candidates, int32_t last_asked, uint32_t rotation_offset,
			      int32_t counterpart) {
		return ask_target(peer_records, candidates, now, role_of, last_asked, rotation_offset, counterpart);
	};
	for (const auto &[node, kv_cache_step] :
		std::vector<std::pair<int32_t, int32_t>>{ { 1, 9 }, { 2, 7 }, { 3, 5 }, { 4, 7 } }) {
		peer_records.record_ask(node, at(now - 10));
		CHECK(peer_records.record_datagram(datagram_from(node, 1, now - 10, kv_cache_step), at(any_time)));
	}
	const std::vector<int32_t> all{ 1, 2, 3, 4 }, producers{ 2, 3, 4 };
	// The holder, although the counterpart or the node asked last will produce the value soon.
	Target chosen = target(all, 4, 0, 2);
	CHECK(chosen.node == 1 && chosen.role == holder && target(all, -1, 1, 4).node == 1);
	// No holder: of those that produce it soon, the node asked last, else the counterpart; not one that produces it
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

// A counterpart that has said nothing is taken to produce the value soon, until it is unresponsive or says how far it
// is.
TEST(peer_records_choose_an_unheard_counterpart_as_a_soon_producer)
{
	const uint64_t now = 10000;
	PeerRecords peer_records(timing, link, 10);
	auto role_of = [](int32_t, const PeerRecord &peer) {
		const int32_t step = kv_cache_step_of(peer);
		if (step >= 9)
			return holder;
		if (step >= 7)
			return soon_producer;
		return step >= 5 ? producer : nothing;
	};
	auto target = [&](uint64_t time, int32_t last_asked, int32_t counterpart) {
		return ask_target(peer_records, { 1, 2, 3 }, time, role_of, last_asked, 0, counterpart);
	};
	peer_records.record_ask(1, at(now - 10));
	// node 1 produces it soon; 2 and 3 were not heard
	CHECK(peer_records.record_datagram(datagram_from(1, 1, now - 10, 7), at(any_time)));
	Target chosen = target(now, -1, 2);
	CHECK(chosen.node == 2);
	CHECK(chosen.role == soon_producer);
	CHECK(target(now, -1, 3).node == 3);
	CHECK(target(now, -1, -1).node == 1);
	// asked last; not a candidate
	CHECK(target(now, 1, 2).node == 1 && ask_target(peer_records, { 1, 3 }, now, role_of, -1, 0, 2).node == 1);
	// Asked, it stays the choice while an answer may come. Once it is unresponsive, the other is asked.
	peer_records.record_ask(2, at(now));
	CHECK(target(now + 4 * answer_time, 2, 2).node == 2 && target(now + 4 * answer_time + 1, 2, 2).node == 1 &&
		target(now + failure_timeout - 20, -1, 2).node == 1);
	// It answers, and what it says counts. It produces the value later: the other is asked. Soon: it is asked
	// before the other.
	CHECK(peer_records.record_datagram(datagram_from(2, 1, now, 5), at(any_time)));
	CHECK(target(now + 20, 2, 2).node == 1 && target(now + 20, -1, 2).node == 1);
	CHECK(peer_records.record_datagram(datagram_from(2, 2, now, 7), at(any_time)));
	chosen = target(now + 20, 2, 2);
	CHECK(chosen.node == 2 && chosen.role == soon_producer && target(now + 20, -1, 2).node == 2);
	// A node that holds the value comes before the counterpart, heard or not.
	peer_records.record_ask(3, at(now));
	CHECK(peer_records.record_datagram(datagram_from(3, 1, now, 9), at(any_time)));
	chosen = target(now + 20, 2, 2);
	CHECK(chosen.node == 3 && chosen.role == holder &&
		ask_target(peer_records, { 1, 3 }, now + 20, role_of, -1, 0, 2).node == 3);
}

// Node 1 answers each ask at once, the others none: each is still asked once per round.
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
		peer_records.record_ask(node, at(now));
		if (node == 1)
			CHECK(peer_records.record_datagram(datagram_from(1, now, now, 0), at(any_time)));
	}
	CHECK(asked == (std::vector<int32_t>{ 1, 2, 3, 1, 2, 3 }));
}

// A requester's record is of its own request, and says how far its tokens are.
TEST(peer_records_date_a_lane_record_by_its_echo)
{
	PeerRecords peer_records(timing, link, 3);
	const RequestId computed{ 7, 1 }, other{ 8, 1 };
	Datagram datagram = datagram_from(1, 100, 50, 3);
	datagram.lane.request = computed;
	peer_records.record_ask(1, at(50));
	CHECK(peer_records.record_datagram(datagram, at(any_time)));
	CHECK(peer_records.find_fresh_lane_record(1, computed, at(100))->kv_cache_step == 3);
	CHECK(peer_records.find_fresh_lane_record(1, other, at(100)) == &not_started_record);
	CHECK(!peer_records.find_fresh_lane_record(2, computed, at(100)));
	CHECK(peer_records.find_fresh_lane_record(1, computed, at(50 + failure_timeout)) &&
		!peer_records.find_fresh_lane_record(1, computed, at(51 + failure_timeout)));
	datagram = datagram_from(7, 10, 4000, 0);
	datagram.lane.request = computed;
	datagram.lane.record.first_missing_token_step = 6;
	CHECK(peer_records.record_datagram(datagram, at(any_time)) &&
		peer_records.find_fresh(7, at(4100))->lane.request == computed &&
		peer_records.find_fresh(7, at(4100))->lane.record.first_missing_token_step == 6);
}

// The node need not have echoed anything.
TEST(peer_records_allow_an_ask_until_the_node_is_unresponsive)
{
	PeerRecords peer_records(timing, link, 3);
	CHECK(!peer_records.can_be_asked(1, at(100)) && !peer_records.can_be_asked(7, at(100)));
	for (const int32_t node : { 1, 7 }) {
		peer_records.record_datagram(datagram_from(node, 100, 0, 0), at(100));  // it echoes nothing yet
		CHECK(peer_records.can_be_asked(node, at(200)) && !peer_records.find_fresh(node, at(200)));
		peer_records.record_ask(node, at(200));
		const uint64_t unresponsive_at = (at(200) + timing.unresponsive_after(link)).ns();
		CHECK(peer_records.can_be_asked(node, at(unresponsive_at)) &&
			!peer_records.can_be_asked(node, at(unresponsive_at + 1)));
		CHECK(peer_records.record_datagram(
			      datagram_from(node, unresponsive_at, 200, 0), at(unresponsive_at + 1)) &&
			peer_records.can_be_asked(node, at(unresponsive_at + 2)));
	}
}

// Node 4 does not answer its ask, node 5 does: nothing changes for node 5 at the moment at which node 4 becomes
// unresponsive. A failure timeout after the ask node 4 has timed out, and node 5 is no longer fresh.
TEST(peer_records_report_a_change_by_time_only_when_the_record_changes)
{
	PeerRecords peer_records(timing, link, 8);
	peer_records.record_ask(4, at(200));
	peer_records.record_ask(5, at(200));
	peer_records.record_datagram(datagram_from(5, 230, 200, 0), at(250));
	const uint64_t unresponsive_at = (at(200) + timing.unresponsive_after(link)).ns() + 1;
	CHECK(peer_records.take_time_changes(at(unresponsive_at - 1)).empty());
	CHECK(peer_records.take_time_changes(at(unresponsive_at)) == std::vector<int32_t>{ 4 });
	CHECK(peer_records.take_time_changes(at(200 + failure_timeout)).empty());
	CHECK(peer_records.take_time_changes(at(201 + failure_timeout)) == (std::vector<int32_t>{ 4, 5 }));
	CHECK(peer_records.take_time_changes(at(9000)).empty());
}

TEST(peer_records_report_what_a_datagram_changed)
{
	PeerRecords peer_records(timing, link, 10);
	auto on_shard_3 = [](uint64_t stamp, uint64_t echo) {
		Datagram datagram = datagram_from(5, stamp, echo, 4);
		datagram.node_record.shard = 3;
		return datagram;
	};
	// Without an echo it is only a hint. Nothing was believed before, so all it says is a change.
	RecordChange change = peer_records.record_datagram(datagram_from(5, 100, 0, 3), at(150));
	CHECK(!change);
	CHECK(change.node_changed);
	CHECK(change.lane_changed);
	CHECK(!change.responsiveness_changed);
	CHECK(!change.has_restarted);
	// With an echo it is believed, and the node is responsive.
	change = peer_records.record_datagram(datagram_from(5, 200, 180, 3), at(220));
	CHECK(change);
	CHECK(change.node_changed);
	CHECK(change.lane_changed);
	CHECK(change.responsiveness_changed);
	CHECK(!change.has_restarted);
	// The same words later: believed, and no change.
	change = peer_records.record_datagram(datagram_from(5, 300, 280, 3), at(320));
	CHECK(change);
	CHECK(!change.node_changed);
	CHECK(!change.lane_changed);
	CHECK(!change.responsiveness_changed);
	// Its KV cache moved on: its lane changed, nothing of itself.
	change = peer_records.record_datagram(datagram_from(5, 400, 380, 4), at(420));
	CHECK(change);
	CHECK(!change.node_changed);
	CHECK(change.lane_changed);
	CHECK(!change.responsiveness_changed);
	// On another shard, with the same lane.
	Datagram datagram = on_shard_3(500, 480);
	change = peer_records.record_datagram(datagram, at(520));
	CHECK(change && change.node_changed && !change.lane_changed);
	// The same again, later: no change. One older than the record changes nothing.
	datagram = on_shard_3(600, 580);
	change = peer_records.record_datagram(datagram, at(620));
	CHECK(change && !change.node_changed && !change.lane_changed);
	change = peer_records.record_datagram(datagram_from(5, 550, 500, 9), at(630));
	CHECK(!change);
	CHECK(!change.node_changed);
	CHECK(!change.lane_changed);
	CHECK(!change.responsiveness_changed);
	CHECK(kv_cache_step_of(peer_records.records().at(5)) == 4);
	// No longer fresh, then heard with the same words: believed again, which is a change.
	CHECK(!peer_records.find_fresh(5, at(580 + failure_timeout + 100)));
	change = peer_records.record_datagram(
		on_shard_3(700, 580 + failure_timeout + 80), at(580 + failure_timeout + 100));
	CHECK(change);
	CHECK(change.node_changed);
	CHECK(change.lane_changed);
	CHECK(change.responsiveness_changed);
	// Unresponsive, then it answers: nothing it says has changed.
	const uint64_t asked = 580 + failure_timeout + 120, later = asked + timing.unresponsive_after(link).ns() + 1;
	peer_records.record_ask(5, at(asked));
	CHECK(peer_records.is_unresponsive(5, at(later)) && !peer_records.find_fresh_and_responsive(5, at(later)));
	change = peer_records.record_datagram(on_shard_3(800, asked), at(later));
	CHECK(change);
	CHECK(!change.node_changed);
	CHECK(!change.lane_changed);
	CHECK(change.responsiveness_changed);
	CHECK(peer_records.find_fresh_and_responsive(5, at(later)));
	// It is in a later incarnation.
	datagram = on_shard_3(1, asked + 10);
	datagram.stamp.incarnation = Incarnation{ 2, 5 };
	change = peer_records.record_datagram(datagram, at(later + 10));
	CHECK(change.has_restarted &&
		!peer_records.record_datagram(on_shard_3(2, asked + 20), at(later + 20)).has_restarted);
}

// A datagram that waited 30 ms at this endpoint came that long before it was read. Said 100 ms after it was read, while
// the last one read had waited 20 ms: what came in the 110 ms after it has been read. A time too long for the
// datagram's field is cut short.
TEST(peer_records_say_until_when_an_endpoint_was_read)
{
	PeerRecords peer_records(timing, link, 10);
	const auto read_past_ms = [&](Time now) {
		Datagram datagram;
		peer_records.put_echo(datagram, 5, now);
		return static_cast<int>(datagram.read_past_echo_ms);
	};
	const Time heard_at = Time::from_s(5);
	CHECK_EQ(read_past_ms(heard_at), 0, "it was never heard");
	peer_records.set_reading_lag(Duration::from_ms(30));
	peer_records.record_datagram(datagram_from(5, 100, 0, 3), heard_at);
	CHECK_EQ(read_past_ms(heard_at), 0);
	peer_records.set_reading_lag(Duration::from_ms(20));
	CHECK_EQ(read_past_ms(heard_at + Duration::from_ms(100)), 110);
	peer_records.record_datagram(datagram_from(5, 99, 0, 3), heard_at + Duration::from_ms(100));
	CHECK_EQ(read_past_ms(heard_at + Duration::from_ms(100)), 110, "one said earlier is not echoed");
	CHECK_EQ(read_past_ms(heard_at + Duration::from_s(65.5)), 65510);
	CHECK_EQ(read_past_ms(heard_at + Duration::from_s(1000)), 65535);

	Datagram datagram;
	datagram.read_past_echo_ms = 7;
	CHECK(read_through(datagram) == no_time);
	datagram.echo.time = at(100);
	CHECK(read_through(datagram) == at(100) + Duration::from_ms(7));
}

// By then its sender has repeated what it asked for. One that is a little late only is not.
TEST(peer_records_tell_a_datagram_that_a_later_one_supersedes)
{
	PeerRecords peer_records(timing, link, 10);
	const uint64_t retry_interval = timing.retry_interval(link).ns();
	const Datagram early = datagram_from(5, 100, 0, 3);
	CHECK(!peer_records.is_superseded(early));
	peer_records.record_datagram(datagram_from(5, 99 + retry_interval, 0, 3), at(any_time));
	CHECK(!peer_records.is_superseded(early));
	peer_records.record_datagram(datagram_from(5, 100 + retry_interval, 0, 3), at(any_time));
	CHECK(peer_records.is_superseded(early));
	Datagram of_next_process = early;
	of_next_process.stamp.incarnation.number++;
	CHECK(!peer_records.is_superseded(of_next_process));
}
