// Tests of RequestReporter: the news, and the turns with each node.
#include <memory>
#include <optional>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/request_reporter.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Store : NodeStorage {  // a storage that ignores everything
	void append_log(const LogId &, const ValueName &, std::shared_ptr<const std::vector<char>>) override {}
	void drop_log(const LogId &) override {}
	void write_mark(const RequestMark &) override {}
	void read_log(const LogId &, const ValueName &, bool) override {}
	std::vector<StoredLog> stored_logs() const override { return {}; }
	std::vector<RequestMark> stored_marks() const override { return {}; }
};

// Headers that have the request itself of each of these requesters, and no token.
struct HeldRequests {
	Store store;
	Logs logs;
	std::vector<ValueName> came;
	RequestHeaders headers{ logs, store, 2048, came };
	explicit HeldRequests(std::initializer_list<int32_t> requesters)
	{
		for (int32_t requester : requesters) {
			const RequestId request{ requester, 1 };
			const RequestReport reports[] = { { request, 0 } };
			headers.merge_reports(1, reports, 0, [](int32_t) { return true; });
			headers.store_value(request_name(request), encode_request(Request{ request, 3, 8, { 5 } }));
		}
	}
};

const uint64_t refresh_interval = 100;

// The first requester that is reported to a node (no_node: none). has_record: this node has a record of that node.
int32_t first_reported_requester(
	RequestReporter &reporter, int32_t node, bool has_record, int32_t own_requester, const RequestHeaders &headers)
{
	const std::optional<RequestReporter::PeerRequests> peer_requests =
		has_record ? std::optional(RequestReporter::PeerRequests{}) : std::nullopt;
	const RequestReporter::Reports reports = reporter.make_reports(node, peer_requests, own_requester, headers);
	return reports.request_reports.empty() ? no_node : reports.request_reports[0].request.requester;
}
// The current news. With headers of no request there is nothing else to report.
int32_t current_news(RequestReporter &reporter)
{
	static const HeldRequests empty{};
	return first_reported_requester(reporter, 2, false, no_node, empty.headers);
}

}  // namespace

// A requester whose mark was written is the news once, for a refresh interval, in the order the marks were written. A
// second mark before that does not queue it again. When there is no news, the next one starts at the next update.
TEST(request_reporter_reports_each_news_for_one_refresh_interval)
{
	RequestReporter reporter(4);
	reporter.update_news(0, refresh_interval);
	CHECK(current_news(reporter) == -1);
	reporter.add_news(21), reporter.add_news(22), reporter.add_news(21);
	CHECK(current_news(reporter) == -1);
	reporter.update_news(10, refresh_interval);
	CHECK(current_news(reporter) == 21);
	reporter.update_news(109, refresh_interval);
	CHECK(current_news(reporter) == 21);
	reporter.add_news(21);  // it is the news again, after the other
	reporter.update_news(110, refresh_interval);
	CHECK(current_news(reporter) == 22);
	reporter.update_news(210, refresh_interval);
	CHECK(current_news(reporter) == 21);
	reporter.update_news(310, refresh_interval);
	CHECK(current_news(reporter) == -1);
	reporter.add_news(23);
	reporter.update_news(311, refresh_interval);  // there was no news: it starts at once
	CHECK(current_news(reporter) == 23);
}

// A node that this node has a record of is told of the requesters in turn, in the headers' order, separately from other
// nodes. The requester whose request this node computes is skipped. An unknown node is told of the first one each time,
// and nothing is remembered.
TEST(request_reporter_takes_requesters_in_turn_for_each_known_node)
{
	HeldRequests held{ 20, 21, 22 };
	RequestReporter reporter(4);
	const auto requesters_in_turn = [&](int32_t node, bool has_record, int32_t own_requester, int count) {
		std::vector<int32_t> requesters;
		for (int i = 0; i < count; i++)
			requesters.push_back(
				first_reported_requester(reporter, node, has_record, own_requester, held.headers));
		return requesters;
	};
	CHECK(requesters_in_turn(2, false, -1, 3) == (std::vector<int32_t>{ 20, 20, 20 }));
	CHECK(requesters_in_turn(2, true, -1, 4) == (std::vector<int32_t>{ 20, 21, 22, 20 }));
	CHECK(requesters_in_turn(3, true, -1, 2) == (std::vector<int32_t>{ 20, 21 }));  // node 3 has its own turn
	CHECK(requesters_in_turn(2, false, -1, 1) == (std::vector<int32_t>{ 20 }) &&
		requesters_in_turn(2, true, -1, 1) == (std::vector<int32_t>{ 21 }));
	CHECK(requesters_in_turn(3, true, 22, 3) == (std::vector<int32_t>{ 20, 21, 20 }));
	CHECK(requesters_in_turn(1, false, 20, 2) == (std::vector<int32_t>{ 21, 21 }));
	const HeldRequests empty{};
	CHECK(first_reported_requester(reporter, 2, true, -1, empty.headers) == -1);
}

// Every node is told the news instead of the requester in its turn, and the turn stays where it was. If the news is the
// requester whose request this node computes, which is reported anyway, the turn goes on.
TEST(request_reporter_reports_news_without_using_up_a_turn)
{
	HeldRequests held{ 20, 21, 22 };
	RequestReporter reporter(4);
	CHECK(first_reported_requester(reporter, 2, true, -1, held.headers) == 20);
	reporter.add_news(22);
	reporter.update_news(0, refresh_interval);
	CHECK(first_reported_requester(reporter, 2, true, -1, held.headers) == 22 &&
		first_reported_requester(reporter, 3, false, 20, held.headers) == 22);
	CHECK(first_reported_requester(reporter, 2, true, 22, held.headers) ==
		21);  // the news is its own requester: the turn goes on
	reporter.update_news(refresh_interval, refresh_interval);
	CHECK(first_reported_requester(reporter, 2, true, -1, held.headers) == 22 &&
		first_reported_requester(reporter, 2, true, -1, held.headers) == 20);
}

// A node is told of the requester in its turn, of the one this node computes for, and of the one that node computes
// for; if that one is reported already or there is none, of the one that node last reported. Each requester comes once.
// An unknown node is told of the first one each time. A requester is told of its own request, and of the highest number
// only after a node was heard.
TEST(request_reporter_reports_the_turn_its_own_and_the_peers_requester)
{
	const HeldRequests held{ 20, 21, 22 };
	const int32_t first = held.headers.next_requester(-1), second = held.headers.next_requester(first),
		      third = held.headers.next_requester(second);
	CHECK(first >= 0 && second != first && third != first && third != second);
	const auto requesters_of = [](const RequestReporter::Reports &reports) {
		std::vector<int32_t> requesters;
		for (const RequestReport &report : reports.request_reports)
			requesters.push_back(report.request.requester);
		return requesters;
	};
	const auto is_equal = [](std::vector<int32_t> actual, std::vector<int32_t> expected) {
		return actual == expected;
	};
	{
		RequestReporter reporter(4);
		CHECK(is_equal(requesters_of(reporter.make_reports(2, std::nullopt, -1, held.headers)), { first }) &&
			is_equal(requesters_of(reporter.make_reports(2, std::nullopt, -1, held.headers)), { first }));
		const RequestReporter::Reports reports =
			reporter.make_reports(2, RequestReporter::PeerRequests{}, -1, held.headers);
		CHECK(is_equal(requesters_of(reports), { first }) &&
			reports.lowest_free_request_number == held.headers.lowest_free_request_number() &&
			reports.request_reports[0] == held.headers.report_for(first));
		// the turn with this node goes on
		CHECK(is_equal(
			requesters_of(reporter.make_reports(2, RequestReporter::PeerRequests{}, -1, held.headers)),
			{ second }));
	}
	{
		RequestReporter reporter(4);  // the turn skips its own requester, which is reported anyway
		CHECK(is_equal(
			requesters_of(reporter.make_reports(2, RequestReporter::PeerRequests{}, first, held.headers)),
			{ second, first }));
	}
	{
		RequestReporter reporter(4);  // the third one: whom that node computes for, else whom it last reported
		CHECK(is_equal(requesters_of(reporter.make_reports(
				       2, RequestReporter::PeerRequests{ third, second }, first, held.headers)),
			{ second, first, third }));
		CHECK(is_equal(requesters_of(reporter.make_reports(
				       3, RequestReporter::PeerRequests{ second, third }, first, held.headers)),
			{ second, first, third }));
		CHECK(is_equal(requesters_of(reporter.make_reports(
				       1, RequestReporter::PeerRequests{ -1, third }, first, held.headers)),
			{ second, first, third }));
		CHECK(is_equal(requesters_of(reporter.make_reports(
				       0, RequestReporter::PeerRequests{ first, second }, first, held.headers)),
			{ second, first }));
	}
	RequestReporter reporter(4);
	const RequestReporter::Reports before_heard = reporter.make_reports(21, std::nullopt, first, held.headers);
	CHECK(is_equal(requesters_of(before_heard), { 21 }) && before_heard.lowest_free_request_number == 0);
	reporter.record_node_heard();
	CHECK(reporter.make_reports(21, std::nullopt, first, held.headers).lowest_free_request_number ==
			held.headers.lowest_free_request_number() &&
		held.headers.lowest_free_request_number() != 0);
	// an unknown requester: its name alone, with number 0
	CHECK(is_equal(requesters_of(reporter.make_reports(99, std::nullopt, first, held.headers)), { 99 }));
}
