// Tests of what a node has said of the requests (protocol/serving/told.h): the news, and the turns with each node.
#include <memory>
#include <optional>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/told.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Store : NodeStorage {	// a storage that is asked and does nothing
	void log_put(const LogId &, const Name &, std::shared_ptr<const std::vector<char>>) override {}
	void log_drop(const LogId &) override {}
	void mark_put(const RequestMark &) override {}
	void log_read(const LogId &, const Name &, bool) override {}
	std::vector<StoredLog> logs_held() const override { return {}; }
	std::vector<RequestMark> marks_held() const override { return {}; }
};

// headers with the requests of these requesters here, each to compute
struct Here {
	Store store;
	Logs logs;
	std::vector<Name> came;
	Headers headers{ logs, store, 2048, came };
	explicit Here(std::initializer_list<int32_t> requesters)
	{
		for (int32_t q : requesters) {
			const RequestId r{ q, 1 };
			const Headers::Said said[] = { { r, 0 } };
			headers.hear(1, said, 0, [](int32_t) { return true; });
			headers.put(request_name(r), encode_request(Request{ r, 3, 8, { 5 } }));
		}
	}
};

const uint64_t poll = 100;

}	// namespace

// A requester whose mark was written is the news once, for a poll period, the first written first; written again before
// it was said, still once. With no news the next written is news at the next tick
TEST(told_news_once_each_a_poll_period)
{
	Told t(4);
	t.tick(0, poll);
	CHECK(t.news() == -1);
	t.mark_written(21), t.mark_written(22), t.mark_written(21);
	CHECK(t.news() == -1);
	t.tick(10, poll);
	CHECK(t.news() == 21);
	t.tick(109, poll);
	CHECK(t.news() == 21);
	t.mark_written(21);	// (said already: news again, after the other)
	t.tick(110, poll);
	CHECK(t.news() == 22);
	t.tick(210, poll);
	CHECK(t.news() == 21);
	t.tick(310, poll);
	CHECK(t.news() == -1);
	t.mark_written(23);
	t.tick(311, poll);	// (none was said: at once)
	CHECK(t.news() == 23);
}

// To a node it keeps an entry of, each time the next requester in the headers' order, round them all, a turn of its own
// with each node; the one whose request it computes is passed over. To a node it keeps no entry of, the first each time,
// and nothing is remembered
TEST(told_turns_with_each_node_it_knows)
{
	Here h{ 20, 21, 22 };
	Told t(4);
	const auto turns = [&](int32_t to, bool known, int32_t mine, int k) {
		std::vector<int32_t> out;
		for (int i = 0; i < k; i++)
			out.push_back(t.turn(to, known, mine, h.headers));
		return out;
	};
	CHECK(turns(2, false, -1, 3) == (std::vector<int32_t>{ 20, 20, 20 }));
	CHECK(turns(2, true, -1, 4) == (std::vector<int32_t>{ 20, 21, 22, 20 }));
	CHECK(turns(3, true, -1, 2) == (std::vector<int32_t>{ 20, 21 }));	// (its own turn with node 3)
	CHECK(turns(2, false, -1, 1) == (std::vector<int32_t>{ 20 }) && turns(2, true, -1, 1) == (std::vector<int32_t>{ 21 }));
	CHECK(turns(3, true, 22, 3) == (std::vector<int32_t>{ 20, 21, 20 }));
	CHECK(turns(1, false, 20, 2) == (std::vector<int32_t>{ 21, 21 }));
	const Here none{};
	CHECK(t.turn(2, true, -1, none.headers) == -1);
}

// The news is spoken of to every node in place of its turn, which stays where it was; unless the news is the one whose
// request it computes, spoken of anyway
TEST(told_news_in_place_of_a_turn)
{
	Here h{ 20, 21, 22 };
	Told t(4);
	CHECK(t.turn(2, true, -1, h.headers) == 20);
	t.mark_written(22);
	t.tick(0, poll);
	CHECK(t.turn(2, true, -1, h.headers) == 22 && t.turn(3, false, 20, h.headers) == 22);
	CHECK(t.turn(2, true, 22, h.headers) == 21);	// (the news is its own: the turn goes on)
	t.tick(poll, poll);
	CHECK(t.turn(2, true, -1, h.headers) == 22 && t.turn(2, true, -1, h.headers) == 20);
}

TEST(told_heard_a_node)
{
	Told t(4);
	CHECK(!t.heard_a_node());
	t.heard_node();
	CHECK(t.heard_a_node());
}

// What it says of the requests to a node: the one in its turn, the one it computes, and the one that node computes, or,
// if that is said already or the node computes none, the one that node spoke of in its turn last; each requester once.
// Of a node it keeps no word of, the first each time. To a requester: of its own, and how far the numbers are only once
// a node was heard
TEST(told_says_which_requests)
{
	const Here h{ 20, 21, 22 };
	const int32_t first = h.headers.after(-1), second = h.headers.after(first), third = h.headers.after(second);
	CHECK(first >= 0 && second != first && third != first && third != second);
	const auto of = [](const Told::Says &s) {
		std::vector<int32_t> out;
		for (const Headers::Said &x : s.requests)
			out.push_back(x.request.requester);
		return out;
	};
	const auto is = [](std::vector<int32_t> a, std::vector<int32_t> b) { return a == b; };
	{
		Told t(4);
		CHECK(is(of(t.says(2, std::nullopt, -1, h.headers)), { first }) && is(of(t.says(2, std::nullopt, -1, h.headers)), { first }));
		const Told::Says s = t.says(2, Told::Theirs{}, -1, h.headers);
		CHECK(is(of(s), { first }) && s.next == h.headers.next() && s.requests[0] == h.headers.said(first));
		CHECK(is(of(t.says(2, Told::Theirs{}, -1, h.headers)), { second }));	// (the turn with it goes on)
	}
	{
		Told t(4);	// the turn passes over its own, which is said anyway
		CHECK(is(of(t.says(2, Told::Theirs{}, first, h.headers)), { second, first }));
	}
	{
		Told t(4);	// the one that node computes; said already, or none: the one it spoke of last
		CHECK(is(of(t.says(2, Told::Theirs{ third, second }, first, h.headers)), { second, first, third }));
		CHECK(is(of(t.says(3, Told::Theirs{ second, third }, first, h.headers)), { second, first, third }));
		CHECK(is(of(t.says(1, Told::Theirs{ -1, third }, first, h.headers)), { second, first, third }));
		CHECK(is(of(t.says(0, Told::Theirs{ first, second }, first, h.headers)), { second, first }));
	}
	Told t(4);
	const Told::Says before = t.says(21, std::nullopt, first, h.headers);
	CHECK(is(of(before), { 21 }) && before.next == 0);
	t.heard_node();
	CHECK(t.says(21, std::nullopt, first, h.headers).next == h.headers.next() && h.headers.next() != 0);
	CHECK(is(of(t.says(99, std::nullopt, first, h.headers)), { 99 }));	// (one never heard of: its name alone, number 0)
}
