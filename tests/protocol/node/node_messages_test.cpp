// Tests of one node (protocol/node/node.h): what it hears and says besides values. It ignores a datagram that names
// what the layout does not have. It takes requests in from requesters, and reports requests to requesters and nodes. It
// keeps its entry in the roster and gossips.
#include <algorithm>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/node/node.h"
#include "tests/check.h"
#include "tests/protocol/node/harness.h"

using namespace node_tests;

// A datagram that gives the node's own number as its sender, or a number that no endpoint has, is ignored. It is
// ignored even if it echoes a later incarnation of this node, which would mean that the node's storage was wiped. The
// same word from another node does mean that, and the node takes the incarnation after it.
TEST(node_ignores_datagrams_from_itself_and_from_unknown_senders)
{
	OneNode fixture;
	const Incarnation incarnation = fixture.node.membership().peer_records.incarnation;
	const Stamp later_stamp{ .incarnation = { .number = incarnation.number + 4, .nonce = 9 }, .time = fixture.now };
	const uint64_t before = fixture.node.counts().datagrams_in;
	for (int sender : { fixture.node.env.id, -1 }) {
		fixture.hear({ .node = sender, .shard = 0, .echo = later_stamp });
		CHECK(fixture.node.membership().peer_records.incarnation == incarnation,
			std::format("said by {}", sender));
		CHECK(fixture.node.counts().datagrams_in == before);
	}
	fixture.hear({ .node = 2, .shard = 0, .echo = later_stamp });
	CHECK(fixture.node.membership().peer_records.incarnation.number == incarnation.number + 5);
	CHECK(fixture.node.counts().datagrams_in == before + 1);
}

// A datagram that names a value the layout does not have comes from no node of the group. It is ignored as a whole.
TEST(node_ignores_datagrams_that_name_what_the_layout_does_not_have)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 0 });
	const RequestId request_a{ 9, 1 };
	const uint64_t before = fixture.node.counts().datagrams_in;
	const auto is_heard = [&] {
		return fixture.node.counts().datagrams_in != before ||
			fixture.node.request_headers().has_ended({ request_a.requester, 0 });
	};
	const ValueName past_the_slices = slice_name(sum_name(request_a, 0, 0, 0), 2);
	set_computed_request(fixture.last_node_message, request_a);
	for (const ValueName &name : { past_the_slices, table_rows_name(request_a, 0, -7),
		     partial_sum_name(request_a, 4, head_allreduce, 0) }) {
		fixture.hear_asks({ Ask{ name } });
		CHECK(!is_heard(), name.str());
	}
	fixture.receive_piece(fixture.last_node, make_piece(past_the_slices, Bytes(8, 'x'), 0));
	CHECK(!is_heard() && fixture.node.counts().pieces_in == 0);

	// So is one that names a shard past the layout's four: the shard its sender is on, a shard its storage holds
	// besides, or a shard in a roster entry (the one the node is on, one it holds besides, one it left).
	const auto is_heard_with = [&](const std::function<void(Datagram &)> &change) {
		const Datagram unchanged = fixture.last_node_message;
		change(fixture.last_node_message);
		fixture.hear_last_node();
		fixture.last_node_message = unchanged;
		return is_heard();
	};
	const auto is_entry_heard = [&](int32_t shard, std::optional<int32_t> extra_shard,
					    const std::vector<int32_t> &former_shards) {
		RosterEntry entry{ .node = 5,
			.incarnation = { 1, 7 },
			.version = 1,
			.shard = shard,
			.storage_diff = {},
			.former_shards = former_shards };
		if (extra_shard)
			entry.storage_diff.add_extra(*extra_shard);
		return is_heard_with([&](Datagram &datagram) { datagram.roster_entries = { entry }; });
	};
	CHECK(!is_heard_with([](Datagram &datagram) { datagram.node_record.shard = 4; }));
	CHECK(!is_heard_with([](Datagram &datagram) { datagram.node_record.storage_diff.add_extra(4); }));
	// A byte more than the layout has shards for.
	CHECK(!is_heard_with([](Datagram &datagram) { datagram.node_record.storage_diff.extra_weights = { 1, 0 }; }));
	CHECK(!is_entry_heard(4, {}, {}));
	CHECK(!is_entry_heard(1, 4, {}));
	CHECK(!is_entry_heard(1, {}, { 0, 4 }));
	CHECK(is_entry_heard(1, 3, { 0, 3 }));
	CHECK(fixture.node.counts().datagrams_in != before &&
		fixture.node.request_headers().has_ended({ request_a.requester, 0 }));
}

// ---- a requester and its request

// A requester may go to any node. The node asks the requester for the request itself, and computes it. It tells the
// requester what it has of the request only once its storage has written it, and the same for the request's end. Once
// it has heard another node, it also says which number comes after all it knows of.
TEST(node_fetches_a_request_and_reports_to_its_requester_what_is_written)
{
	OneNode fixture;
	const Request full_request_a = short_request({ 5, 1 }), full_request_b = short_request({ 6, 1 }, 22);
	const RequestId request_a = full_request_a.id, request_b = full_request_b.id;
	// The requester says that it wants a request computed, or that it has all of it, or it sends the request
	// itself.
	const auto hear_requester = [&](const RequestReport &report, const RequestId &id) {
		Datagram datagram = fixture.make_datagram({ .node = id.requester,
			.is_loaded = false,
			.request_reports = { report },
			.wants_answer = true,
			.echo = Stamp{} });
		datagram.lane.request = id;
		fixture.net.sent.clear();
		fixture.receive(datagram);
	};
	const auto hear_wants = [&](const RequestId &id) {
		hear_requester({ .request = id, .held_token_count = 0 }, id);
		fixture.finish_header_reads();
	};
	const auto hear_has_all = [&](const RequestId &id) {
		hear_requester(ended_report(id), id);
		fixture.finish_header_reads();
	};
	const auto hear_request = [&](const Request &request) {
		hear_requester({ .request = request.id, .held_token_count = 0 }, request.id);
		fixture.receive_piece(
			request.id.requester, make_piece(request_name(request.id), encode_request(request), 0));
		fixture.finish_header_reads();
	};
	const auto hear_node_3 = [&](const std::vector<RequestReport> &requests, uint32_t next_request_number) {
		fixture.hear({ .node = 3,
			.shard = 1,
			.is_loaded = false,
			.request_reports = requests,
			.next_request_number = next_request_number });
		fixture.finish_header_reads();
	};
	struct ReportToRequester {
		RequestReport of_its_own;
		uint32_t next;  // the number after those there are
		bool operator==(const ReportToRequester &) const = default;
	};
	const auto last_report_to = [&](int requester) {  // what it was told last
		std::optional<ReportToRequester> last;
		for (const Sent &datagram : fixture.net.sent)
			if (datagram.to == requester && !datagram.request_reports.empty())
				last = ReportToRequester{ .of_its_own = datagram.request_reports.front(),
					.next = datagram.lowest_free_request_number };
		return last;
	};
	hear_wants(request_a);
	CHECK(fixture.net.asked(5, request_name(request_a)));
	CHECK(last_report_to(5) ==
		(ReportToRequester{ .of_its_own = { { 5, 0 } }, .next = 0 }));  // nor does it know the numbers yet
	fixture.finish_writes();
	hear_request(full_request_a);
	CHECK(fixture.lane.request() == request_a);
	CHECK(last_report_to(5) == (ReportToRequester{ .of_its_own = { request_a }, .next = 0 }));  // not written yet
	fixture.finish_writes();
	hear_node_3({}, 7);
	hear_wants(request_a);
	CHECK(last_report_to(5) == (ReportToRequester{ .of_its_own = { request_a, 0 }, .next = 7 }));
	// another requester's request of the same number comes after it
	hear_wants(request_b);
	hear_request(full_request_b);
	CHECK(fixture.node.request_headers().queued().size() == 2 && fixture.lane.request() == request_a);
	// the requester has every token
	hear_has_all(request_a);
	CHECK(fixture.node.request_headers().has_ended(request_a) && fixture.lane.request() == request_b);
	CHECK(last_report_to(5) == (ReportToRequester{ .of_its_own = { request_a }, .next = 7 }));
	fixture.finish_writes();
	hear_has_all(request_a);
	CHECK(last_report_to(5) == (ReportToRequester{ .of_its_own = ended_report(request_a), .next = 7 }));
	hear_node_3({ { request_a, 0 } }, 2);
	CHECK(fixture.node.request_headers().has_ended(request_a) && fixture.lane.request() == request_b);
}

// A requester's next request says that those before it ended. So does its word that it has every token. The lane is
// done with such a request at once, and nothing of it is kept.
TEST(node_ends_a_request_when_its_requester_says_so)
{
	const RequestId request_a{ 5, 1 }, next_request{ 5, 2 };
	for (const bool has_every_token : { true, false }) {
		OneNode fixture;
		fixture.begin_request(short_request(request_a));
		fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
		fixture.finish_writes();
		CHECK(fixture.lane.run_number() == 1);
		const RequestReport report = has_every_token
			? ended_report(request_a)
			: RequestReport{ .request = next_request, .held_token_count = 0 };
		Datagram datagram = fixture.make_datagram(
			{ .node = 5, .is_loaded = false, .request_reports = { report }, .echo = Stamp{} });
		datagram.lane.request = has_every_token ? request_a : next_request;
		fixture.receive(datagram);
		CHECK(!fixture.lane.request() && fixture.node.request_headers().has_ended(request_a) &&
			fixture.lane.run_number() == 0 && fixture.node.memory_bytes() == 0);
		CHECK(fixture.storage.headers_dropped == std::vector<RequestId>{ request_a });
		const LogId log{ request_a, 1 };
		CHECK(fixture.storage.logs_dropped == std::vector<LogId>{ log } && !fixture.node.logs().find(log));
		// reported again by a node that has not heard: it stays ended
		fixture.hear_last_node();
		CHECK(fixture.node.request_headers().has_ended(request_a) && fixture.lane.run_number() == 0);
	}
}

// ---- which requests it reports

namespace {

// Node 1 with three requests in its storage, and no value of theirs. It computes b, which has the smallest number.
struct ThreeRequests : OneNode {
	const RequestId request_a{ 100, 3 }, request_b{ 101, 1 }, request_c{ 102, 5 };

	ThreeRequests()
		: OneNode({ .logs = { empty_log({ 100, 3 }), empty_log({ 101, 1 }), empty_log({ 102, 5 }) } })
	{
		CHECK(lane.request() == request_b);
	}

private:
	static StoredLog empty_log(const RequestId &id) { return { .id = { .request = id, .stage = 1 }, .names = {} }; }
};

}  // namespace

// A node reports its other requests to each node in turn, and keeps the turn with its record of that node. While it has
// neither heard nor asked that node it has no such record. So its first two datagrams to a node report the first
// request in turn, and from then on each reports the next. There are three requests, and the node computes b: the turn
// goes between a and c.
TEST(node_reports_its_other_requests_to_each_node_in_turn)
{
	ThreeRequests fixture;
	for (int k = 0; k < 200; k++)  // it asks and gossips, and nobody answers
		fixture.tick();
	// by receiver: the requester that each datagram reports first
	std::map<int, std::vector<int32_t>> in_turn;
	for (const Sent &datagram : fixture.net.sent)
		if (!datagram.piece && !datagram.request_reports.empty())
			in_turn[datagram.to].push_back(datagram.request_reports.front().request.requester);
	int reported_thrice = 0;
	for (const auto &[to, reported] : in_turn) {
		for (size_t index = 0; index < reported.size(); index++) {
			const int32_t expected =
				index < 2 || index % 2 == 1 ? fixture.request_a.requester : fixture.request_c.requester;
			CHECK(reported[index] == expected, std::format("to node {}, datagram {}", to, index));
		}
		reported_thrice += reported.size() >= 3;
	}
	CHECK(reported_thrice >= 1);
}

// A node reports three requests at most, each once: always the one it computes, one of the others in turn, and what
// became of the one that the receiver computes or reported last. What is new comes first. A piece carries no report,
// and a requester is told only of its own request.
TEST(node_reports_at_most_three_requests_and_news_first)
{
	ThreeRequests fixture;
	const RequestId request_e{ 103, 9 };  // the node knows nothing of it
	Datagram asks;  // what the asker says besides: the request it computes, and the one it reports
	const auto reports_to = [&](int node) {  // the requests it reports to the given node, which asks
		Datagram datagram = fixture.make_datagram({ .node = node, .is_loaded = false, .wants_answer = true });
		datagram.lane.request = asks.lane.request;
		datagram.request_reports = asks.request_reports;
		fixture.net.sent.clear();
		fixture.receive(datagram);
		for (const Sent &sent : fixture.net.sent)
			if (sent.to == node && !sent.request_reports.empty())
				return sent.request_reports;
		return std::vector<RequestReport>{};
	};
	const auto is_reported_once = [](const std::vector<RequestReport> &reports, const RequestId &id) {
		const auto is_it = [&](const RequestReport &report) { return report.request == id; };
		return std::count_if(reports.begin(), reports.end(), is_it) == 1;
	};
	const auto report_of_e = [&](const std::vector<RequestReport> &reports) {  // the one of e's requester
		for (const RequestReport &report : reports)
			if (report.request.requester == request_e.requester)
				return report;
		return RequestReport{};
	};
	std::set<RequestId> in_turn;
	for (int k = 0; k < 2; k++) {
		const std::vector<RequestReport> reports = reports_to(3);
		CHECK(reports.size() == 2 && is_reported_once(reports, fixture.request_b) &&
			reports.front().held_token_count == 0);
		in_turn.insert(reports.front().request);
	}
	CHECK(in_turn == (std::set<RequestId>{ fixture.request_a, fixture.request_c }));
	const RequestId first = *in_turn.begin();
	// (each node has its own turn)
	CHECK(reports_to(2).front().request == first || reports_to(2).front().request == first);

	// Node 3 reports e, which this node knows nothing of. The answer gives only what is written.
	asks.request_reports = { { request_e, 0 } };
	CHECK(report_of_e(reports_to(3)) == (RequestReport{ { request_e.requester, 0 } }));
	fixture.finish_writes();
	CHECK(report_of_e(reports_to(3)) == RequestReport{ request_e });
	const auto hear_requester_at = [&](uint32_t number) {  // node 4 says that e's requester is at this number
		fixture.hear({ .node = 4,
			.is_loaded = false,
			.request_reports = { { { request_e.requester, number } } },
			.echo = Stamp{} });
		fixture.finish_writes();
	};
	const auto a_while = [&] {  // what was new has been told
		for (int k = 0; k < 3; k++)
			fixture.advance(fixture.node.env.timing.refresh_interval);
	};
	// e ended here: a node that reports it is told so, whatever the turn
	hear_requester_at(request_e.number + 1);
	a_while();
	asks.lane.request = first;
	for (int k = 0; k < 2; k++)
		CHECK(is_reported_once(reports_to(3), first));
	asks.lane.request = {};
	const std::vector<RequestReport> reports = reports_to(3);
	CHECK(reports.size() == 3 && reports.back() == ended_report(request_e));
	// What is new comes first to every node for a refresh interval, and is in no turn after that.
	hear_requester_at(request_e.number + 2);
	fixture.tick();
	asks.request_reports.clear();
	for (int node : { 2, 3 })
		CHECK(reports_to(node).front().request.requester == request_e.requester);
	a_while();
	for (int k = 0; k < 3; k++)
		CHECK(report_of_e(reports_to(2)) == RequestReport{});
	const std::vector<RequestReport> to_a_requester = reports_to(fixture.request_a.requester);
	CHECK(to_a_requester.size() == 1 && to_a_requester.front().request == fixture.request_a);
}

// ---- its entry in the roster, and gossip

// A node has no entry in the roster while it is as the layout has it. After it moved it has one, and tells it to those
// who answer it. It gossips with every other node in turn, one each gossip interval, even with those of the other
// stage, which it has no other reason to ask. If another node has an entry of this node with an incarnation not earlier
// than its own, its storage was wiped, and it takes the incarnation after that. Node 3 of five is on shard 1 with node
// 1, which says so before node 3 moves.
TEST(node_gossips_with_every_node_and_tells_its_roster_entry_after_a_move)
{
	OneNode fixture({ .id = 3 });
	const Roster &roster = fixture.node.membership().roster;
	// The last node speaks, having heard the last datagram sent to it.
	const auto hear_and_echo = [&](bool wants_answer) {
		if (const auto last = fixture.net.last_stamps.find(fixture.last_node);
			last != fixture.net.last_stamps.end())
			fixture.last_node_message.echo = last->second;
		fixture.last_node_message.wants_answer = wants_answer;
		fixture.hear_last_node();
	};
	hear_and_echo(true);
	CHECK(!roster.find_entry(3) && roster.digest() == 0);
	CHECK(fixture.net.sent.back().to == fixture.last_node && fixture.net.sent.back().roster_digest == 0);
	std::set<int> gossiped_with;
	for (int tick = 0; tick < 5 * 40; tick++) {  // five refresh intervals of ticks; the last node speaks in each
		for (const Sent &datagram : fixture.sent_after(fixture.node.tick_ns()))
			if (datagram.wants_answer && datagram.asks.empty())
				gossiped_with.insert(datagram.to);
		if (tick % 40 == 0)
			hear_and_echo(false);
	}
	CHECK(gossiped_with.count(0) && gossiped_with.count(1) && gossiped_with.count(2) && !gossiped_with.count(3));

	// Shard 0 is vacant: the node moves there. Its entry says so, and the last node is told.
	fixture.hear_presence(1, 1);
	fixture.net.sent.clear();
	fixture.fail_nodes({ 0, 2 });
	// (What node 1 said before does not let it leave: node 1 is asked.)
	CHECK(fixture.node.current_shard() == 1 && fixture.net.asked_about_itself(1));
	fixture.hear_presence(1, 1);
	CHECK(fixture.node.current_shard() == 0 && roster.find_entry(3));
	const RosterEntry own = *roster.find_entry(3);
	CHECK(own.shard == 0 && own.version == 1 && own.incarnation == (Incarnation{ 1, 1 }));
	CHECK(std::any_of(fixture.net.sent.begin(), fixture.net.sent.end(), [&](const Sent &datagram) {
		return datagram.to == fixture.last_node &&
			std::find(datagram.roster_entries.begin(), datagram.roster_entries.end(), own) !=
			datagram.roster_entries.end();
	}));
	hear_and_echo(true);
	CHECK(fixture.net.sent.back().to == fixture.last_node &&
		fixture.net.sent.back().roster_digest == roster.digest());

	// the last node has an entry of incarnation 5: this node's storage was wiped since
	fixture.last_node_message.roster_entries = { RosterEntry{ .node = 3,
		.incarnation = { 5, 9 },
		.version = 3,
		.shard = 1,
		.storage_diff = {},
		.former_shards = {} } };
	hear_and_echo(false);
	const Incarnation after{ .number = 6, .nonce = 1 };
	CHECK(fixture.node.membership().peer_records.incarnation == after);
	CHECK(roster.find_entry(3)->incarnation == after && roster.find_entry(3)->shard == 0);
}
