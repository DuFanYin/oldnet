// Tests of RequestHeaders: each of its rules on one or two nodes; a node that stops before each write of its storage;
// and nodes that hear, compute, stop and end requests at random.
#include <algorithm>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/base/cached.h"
#include "protocol/base/formats.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/request_reporter.h"
#include "tests/check.h"
#include "tests/protocol/null_storage.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

using Bytes = SharedBytes;

// A storage that does one write at a time, in the order asked, when the test says so.
struct Storage : tests::NullStorage {
	struct Ask {
		enum class What { value, drop, mark } what;
		LogId log;
		ValueName name;
		Bytes bytes;
		RequestMark mark;
	};
	std::deque<Ask> asked;
	std::map<LogId, std::map<ValueName, Bytes>> logs;  // written ones only
	RequestMarks marks;
	std::vector<ValueName> read;

	void append_log(const LogId &id, const ValueName &name, Bytes bytes, StorageTier) override
	{
		asked.push_back({ Ask::What::value, id, name, std::move(bytes), {} });
	}
	void drop_log(const LogId &id) override
	{
		std::erase_if(asked, [&](const Ask &operation) {
			return operation.what == Ask::What::value && operation.log == id;
		});
		asked.push_back({ Ask::What::drop, id, {}, {}, {} });
	}
	void write_mark(const RequestMark &mark) override { asked.push_back({ Ask::What::mark, {}, {}, {}, mark }); }
	void read_log(const LogId &, const ValueName &name, StorageTier) override { read.push_back(name); }
	Bytes value(const LogId &id, const ValueName &name) const  // written or not
	{
		if (const auto log = logs.find(id); log != logs.end() && log->second.count(name))
			return log->second.at(name);
		const auto found = std::find_if(asked.begin(), asked.end(), [&](const Ask &operation) {
			return operation.what == Ask::What::value && operation.log == id && operation.name == name;
		});
		return found == asked.end() ? nullptr : found->bytes;
	}
	std::vector<StoredLog> stored_logs() const override
	{
		std::vector<StoredLog> stored;
		for (const auto &[id, values] : logs) {
			StoredLog &log = stored.emplace_back(StoredLog{ id, {} });
			for (const auto &[name, bytes] : values)
				log.names.push_back(name);
		}
		return stored;
	}
	std::vector<RequestMark> stored_marks() const override { return marks.latest_marks(); }
};

constexpr int n_gen = 3;
RequestId request_of(int32_t requester, uint32_t number) { return RequestId{ 100 + requester, number }; }
// A prompt of one step, so the tokens are of steps 0 to 2.
std::vector<char> body(const RequestId &request) { return encode_request(Request{ request, n_gen, 8, { 5, 6, 7 } }); }
int32_t token_of(const RequestId &request, int32_t step)
{
	return request.requester * 100 + static_cast<int32_t>(request.number) * 10 + step;
}
std::vector<char> token_bytes(int32_t token)
{
	std::vector<char> bytes;
	append_int(bytes, token);
	return bytes;
}

// Headers without any request: with them, a reporter can report nothing but the news.
const RequestHeaders &no_headers()
{
	static Storage storage;
	static Logs logs;
	static std::vector<ValueName> arrived_values;
	static const RequestHeaders empty(logs, storage, 2048, arrived_values);
	return empty;
}

struct Node {
	Storage storage;
	std::unique_ptr<Logs> logs;
	std::unique_ptr<RequestHeaders> headers;
	std::vector<ValueName> arrived_values;  // the names that came into memory, until taken
	RequestReporter reporter{ 8 };          // used for its news alone
	uint64_t news_update_count = 0;
	int32_t take_news()
	{
		reporter.update_news(at(++news_update_count), ns(1));
		const RequestReporter::Reports reports = reporter.make_reports(1, std::nullopt, no_node, no_headers());
		return reports.request_reports.empty() ? no_node : reports.request_reports[0].request.requester;
	}

	Node() { start(); }
	void start()  // starts the process on what the storage has written
	{
		storage.asked.clear();
		logs = std::make_unique<Logs>();
		arrived_values.clear();
		headers = std::make_unique<RequestHeaders>(*logs, storage, 2048, arrived_values);
		storage.read.clear();
		logs->restore(storage.stored_logs());
		headers->restore(storage.stored_marks(), storage.stored_logs());
	}
	// Whether the request itself is here and every token of it is written.
	bool has_every_token(const RequestId &request) const
	{
		return headers->is_in_storage(request_name(request)) && !headers->is_unfinished(request);
	}
	bool write()  // does the storage's next write (false: there is none)
	{
		if (storage.asked.empty())
			return false;
		const Storage::Ask operation = storage.asked.front();
		storage.asked.pop_front();
		switch (operation.what) {
		case Storage::Ask::What::value:
			storage.logs[operation.log].emplace(operation.name, operation.bytes);
			headers->record_token_written(operation.log, operation.name);
			break;
		case Storage::Ask::What::drop:
			storage.logs.erase(operation.log);
			break;
		case Storage::Ask::What::mark:
			storage.marks.put(operation.mark);
			if (headers->record_mark_written(operation.mark) !=
				RequestHeaders::MarkEffect::unknown_requester)
				reporter.add_news(operation.mark.request.requester);
			break;
		}
		return true;
	}
	void write_all()
	{
		while (write()) {
		}
	}
	void receive_reports(std::initializer_list<RequestReport> reports, uint32_t lowest_free_number = 0,
		int32_t sender = 1, const std::set<int32_t> &live_nodes = { 1, 2, 3 })
	{
		headers->merge_reports(sender, std::span(reports.begin(), reports.size()), lowest_free_number, true,
			[&](int32_t node) { return live_nodes.count(node) > 0; });
	}
	// Hears of the request, then the request itself arrives, and all of it is written.
	void receive_request(const RequestId &request)
	{
		receive_reports({ { request, 0 } });
		put_request(request);
		write_all();
	}
	bool put_request(const RequestId &request) { return headers->put_value(request_name(request), body(request)); }
	bool put_token(const RequestId &request, int32_t step)
	{
		return headers->put_value(token_name(request, step), token_bytes(token_of(request, step)));
	}
	void load_request(const RequestId &request)
	{
		headers->load_request(request);
		finish_reads();
	}
	void finish_reads()
	{
		for (const ValueName &name : std::exchange(storage.read, {}))
			if (const Bytes bytes = storage.value(header_log_id(name.request), name))
				CHECK(headers->finish_read(name, true, *bytes));
	}
	void produce_token(const RequestId &request)  // puts a value in the log of stage 1, and produces the next token
	{
		const int32_t step = headers->consecutive_token_count(request);
		logs->put({ request, 1 }, sum_name(request, 1, 0, step), std::make_shared<const std::vector<char>>(4),
			storage);
		put_token(request, step);
	}
	bool has_log(const RequestId &request) const { return logs->find({ request, 1 }) != nullptr; }
	// The request to compute, without a KV cache to keep.
	RequestId first_request(const std::set<int32_t> &live_nodes = {}) const
	{
		return choose_request({}, 0, live_nodes);
	}
	// The same at `now`, with a KV cache of `current` and a wait of 10.
	RequestId choose_request(
		const std::optional<RequestId> &current, uint64_t now, const std::set<int32_t> &live_nodes) const
	{
		return headers
			->choose_request(
				[&](int32_t node) { return live_nodes.count(node) > 0; }, current, at(now), ns(10))
			.value_or(RequestId{});
	}
	RequestReport own_report(const RequestId &request) const { return headers->report_for(request.requester); }
	bool stores_header(const RequestId &request) const { return storage.logs.count(header_log_id(request)) > 0; }
};

const RequestId a1 = request_of(0, 1), a2 = request_of(0, 2), a3 = request_of(0, 3), b1 = request_of(1, 1),
		c1 = request_of(2, 1);
// What a requester says when the request has ended: its next number, for which there is no request.
RequestReport report_of_end(const RequestId &request) { return { { request.requester, request.number + 1 } }; }
// The name alone: whoever says this does not have the request itself.
RequestReport report_of_name(const RequestId &request) { return { request }; }
using Queue = std::set<RequestId, RequestOrder>;

}  // namespace

TEST(request_headers_do_not_compute_a_request_known_only_by_name)
{
	Node node;
	CHECK(node.own_report(a2) == RequestReport({ { a2.requester, 0 } }));
	node.receive_reports({ { a2, 0 } });
	node.write_all();
	CHECK(!node.first_request() && node.headers->queued().empty() && node.own_report(a2) == report_of_name(a2) &&
		!node.headers->first_missing_token_step(a2));
	CHECK(node.headers->is_behind({ a2, 0 }) && !node.headers->is_behind(report_of_name(a2)) &&
		!node.headers->is_behind({ a3, 0 }));
	node.load_request(a2);
	CHECK(!node.headers->put_value(request_name(a2), body(a1)) && !node.put_request(b1) && !node.put_token(a2, 0) &&
		!node.headers->loaded_request(a2));
	CHECK(node.put_request(a2) && !node.put_request(a2));
	// it is not computed before its mark is written
	CHECK(!node.first_request() && !node.headers->is_behind({ a2, 0 }) && node.headers->is_behind({ a2, 1 }));
	node.write_all();
	CHECK(node.first_request() == a2 && node.own_report(a2) == RequestReport({ a2, 0 }));
	CHECK(node.headers->loaded_request(a2) && node.headers->loaded_request(a2)->request.prompt.size() == 3 &&
		node.headers->loaded_request(a2)->steps.step_count() == n_gen);
}

TEST(request_headers_report_only_what_is_written)
{
	Node node;
	node.receive_reports({ { a1, 0 } });
	node.put_request(a1);
	CHECK(!node.first_request() && node.own_report(a1) == RequestReport({ { a1.requester, 0 } }));
	node.write();  // the mark with the number alone
	CHECK(node.own_report(a1) == report_of_name(a1));
	node.write();  // the request itself
	CHECK(!node.first_request() && node.own_report(a1) == report_of_name(a1));
	node.write_all();  // the mark that says it is here: from now on the request is queued
	CHECK(node.first_request() == a1 && node.own_report(a1) == RequestReport({ a1, 0 }));
	node.receive_reports({ report_of_end(a1) });
	CHECK(!node.first_request() && node.own_report(a1) == report_of_name(a1));
	node.write_all();
	CHECK(node.own_report(a1) == report_of_end(a1));
}

// A request that comes before the current one is computed instead. The other keeps its header and its tokens, and is
// next.
TEST(request_headers_order_the_queue_by_number_then_requester)
{
	Node node;
	node.receive_request(a2);
	node.produce_token(a2);
	node.write_all();
	node.receive_request(c1);
	CHECK(node.first_request() == c1);
	node.receive_request(b1);
	CHECK(node.first_request() == b1 && node.headers->queued() == (Queue{ a2, c1, b1 }) &&
		*node.headers->queued().rbegin() == a2);
	for (int i = 0; i < n_gen; i++)
		node.produce_token(b1);
	CHECK(node.first_request() == c1);
	for (int i = 0; i < n_gen; i++)
		node.produce_token(c1);
	node.write_all();
	node.load_request(a2);
	CHECK(node.first_request() == a2 && node.headers->consecutive_token_count(a2) == 1 &&
		node.headers->loaded_request(a2)->tokens == (std::map<int32_t, int32_t>{ { 0, token_of(a2, 0) } }) &&
		node.has_log(a2));
	node.receive_request(request_of(3, 1));
	CHECK(node.first_request() == request_of(3, 1));
}

// Even before the later request itself arrives. The mark is put first, then the earlier header and logs are dropped.
TEST(request_headers_end_a_requesters_earlier_requests_on_a_higher_number)
{
	Node node;
	node.receive_request(a1);
	node.produce_token(a1);
	node.write_all();
	node.receive_reports({ { a3, 0 } });
	CHECK(!node.first_request() && !node.has_log(a1) && !node.headers->is_in_storage(request_name(a1)));
	CHECK(node.storage.asked.front().what == Storage::Ask::What::mark &&
		node.storage.asked.front().mark == (RequestMark{ a3, 0, 0 }));
	node.write_all();
	CHECK(node.own_report(a1) == report_of_name(a3) && !node.stores_header(a1) &&
		!node.storage.logs.count({ a1, 1 }));
	node.receive_reports({ { a2, 0 }, { a1, 0 } });
	CHECK(!node.first_request() && node.storage.asked.empty() && !node.headers->is_behind({ a1, 0 }) &&
		!node.headers->is_behind({ a2, 0 }) && node.headers->is_behind({ a3, 0 }) && !node.put_request(a2));
	// a requester that has every token says its next number, for which there is no request
	node.receive_request(b1);
	CHECK(node.first_request() == b1);
	node.receive_reports({ report_of_end(b1) });
	CHECK(!node.first_request() && !node.headers->is_in_storage(request_name(b1)) &&
		node.headers->held_request_count() == 0);
}

// A log can also belong to a request that the node has never heard of. No header is dropped, because there is none.
TEST(request_headers_drop_the_logs_of_ended_requests_known_only_by_name)
{
	Node node;
	node.receive_reports({ { a1, 0 } });
	const auto value = std::make_shared<const std::vector<char>>(4);
	node.logs->put({ a1, 1 }, sum_name(a1, 1, 0, 0), value, node.storage);
	node.logs->put({ a2, 2 }, sum_name(a2, 2, 0, 0), value, node.storage);
	node.logs->put({ b1, 1 }, sum_name(b1, 1, 0, 0), value, node.storage);
	node.write_all();
	CHECK(node.has_log(a1) && node.storage.logs.count({ a2, 2 }) && node.headers->drop_version() == 0);
	node.receive_reports({ { a3, 0 } });
	CHECK(!node.has_log(a1) && !node.logs->find({ a2, 2 }) && node.has_log(b1) &&
		node.headers->drop_version() == 0);
	CHECK(node.storage.asked.front().what == Storage::Ask::What::mark &&
		node.storage.asked.front().mark == (RequestMark{ a3, 0, 0 }));
	node.write_all();
	CHECK(!node.storage.logs.count({ a1, 1 }) && !node.storage.logs.count({ a2, 2 }) &&
		node.storage.logs.count({ b1, 1 }));
}

// It is passed on, survives a restart, and a late report does not bring the request back.
TEST(request_headers_remember_the_end_of_a_request_for_every_requester)
{
	Node node, late_node;
	const int requester_count = 200;
	for (int requester = 0; requester < requester_count; requester++) {
		node.receive_request(request_of(requester, 1));
		node.receive_reports({ report_of_end(request_of(requester, 1)) });
		node.write_all();
	}
	CHECK(node.storage.logs.empty() &&
		node.storage.marks.latest_marks().size() == static_cast<size_t>(requester_count));
	for (const bool restarted : { false, true }) {
		if (restarted)
			node.start();
		for (int requester = 0; requester < requester_count; requester++) {
			const RequestId request = request_of(requester, 1);
			node.receive_request(request);
			CHECK(!node.first_request() && node.own_report(request) == report_of_end(request),
				std::format("requester {}", requester));
			late_node.receive_request(request);
			late_node.write_all();
			late_node.receive_reports({ node.own_report(request) });
			CHECK(!late_node.first_request());
		}
	}
}

// What another node said is forgotten when the process ends.
TEST(request_headers_lowest_free_request_number_is_past_every_number_heard)
{
	Node node;
	CHECK(node.headers->lowest_free_request_number() == 1);
	node.receive_reports({}, 6);
	node.receive_request(a1);
	CHECK(node.headers->lowest_free_request_number() == 6);
	node.receive_reports({ { request_of(1, 12), 0 } });
	CHECK(node.headers->lowest_free_request_number() == 13);
	node.write_all();
	node.receive_reports({}, 20);
	CHECK(node.headers->lowest_free_request_number() == 20 && node.storage.asked.empty());
	node.start();
	CHECK(node.headers->lowest_free_request_number() == 13 && node.first_request() == a1);
}

// A request leaves the queue earlier, when every token is held. Its header can be read from the storage until the
// request ends.
TEST(request_headers_drop_the_logs_once_every_token_is_written)
{
	Node node;
	node.receive_request(a1);
	CHECK(node.put_token(a1, 1));  // the tokens come in any order
	CHECK(node.headers->consecutive_token_count(a1) == 0 && node.headers->first_missing_token_step(a1) == 0 &&
		!node.put_token(a1, 1) && !node.put_token(a1, n_gen));
	CHECK(!node.headers->put_value(token_name(a1, 0), std::vector<char>(3)));
	node.produce_token(a1);
	CHECK(node.headers->consecutive_token_count(a1) == 2 && node.headers->first_missing_token_step(a1) == 2 &&
		node.first_request() == a1);
	node.write_all();
	node.produce_token(a1);
	// it reports only the tokens that are written
	CHECK(!node.first_request() && node.has_log(a1) && !node.has_every_token(a1) &&
		node.own_report(a1) == RequestReport({ a1, 2 }));
	node.write_all();
	CHECK(!node.has_log(a1) && !node.storage.logs.count({ a1, 1 }) && node.stores_header(a1) &&
		node.has_every_token(a1));
	CHECK(node.own_report(a1) == RequestReport({ a1, n_gen }));
	node.start();
	CHECK(node.has_every_token(a1));
	for (const ValueName &name : { request_name(a1), token_name(a1, 0), token_name(a1, 2) }) {
		CHECK(node.headers->is_in_storage(name) && !node.headers->find_value(name) &&
			node.headers->start_read(name, StorageTier::others) &&
			node.headers->start_read(name, StorageTier::others));
		CHECK(node.storage.read == std::vector<ValueName>{ name });  // one read for both calls
		node.finish_reads();
	}
	// a value that is held and could not be read
	CHECK(!node.headers->is_in_storage(token_name(a1, n_gen)) &&
		!node.headers->start_read(token_name(a1, n_gen), StorageTier::others) &&
		!node.headers->finish_read(token_name(a1, 0), false, {}));
	node.receive_request(a1);
	CHECK(node.own_report(a1) == RequestReport({ a1, n_gen }) && !node.first_request() && !node.put_request(a1));
	node.receive_reports({ report_of_end(a1) });
	node.write_all();
	CHECK(!node.stores_header(a1) && !node.headers->is_in_storage(request_name(a1)) && !node.has_every_token(a1) &&
		node.headers->finish_read(token_name(a1, 0), false, {}));
}

// A token of another request goes to the storage alone, and still counts. When that request is computed, everything the
// storage has of it is read, and what arrives meanwhile is kept.
TEST(request_headers_hold_only_the_computed_request_in_memory)
{
	Node node;
	node.receive_request(a1);
	node.load_request(a1);
	node.produce_token(a1);
	node.write_all();
	const uint64_t bytes_of_one = node.headers->memory_bytes();
	CHECK(bytes_of_one > body(a1).size() && bytes_of_one <= RequestHeaders::max_memory_bytes(8, 0));
	for (int requester = 1; requester < 400; requester++) {
		node.receive_request(request_of(requester, 1));
		CHECK(node.headers->memory_bytes() == bytes_of_one);
	}
	node.write_all();
	// one header each, and the one log
	CHECK(node.headers->queued().size() == 400 && node.storage.logs.size() == 401);
	CHECK(node.put_token(b1, 1) && node.put_token(b1, 0) && !node.headers->find_value(token_name(b1, 0)) &&
		node.headers->memory_bytes() == bytes_of_one);
	CHECK(node.headers->consecutive_token_count(b1) == 2 &&
		ChangeList::take(node.arrived_values) ==
			(std::vector<ValueName>{ request_name(a1), token_name(a1, 0) }));
	node.write_all();
	node.headers->load_request(b1);
	CHECK(!node.headers->loaded_request(b1) && !node.headers->loaded_request(a1) &&
		!node.headers->find_value(request_name(a1)) && node.headers->memory_bytes() == 0);
	CHECK(node.storage.read.size() == 3 && node.put_token(b1, 2) && node.headers->find_value(token_name(b1, 2)));
	node.finish_reads();
	CHECK(node.headers->loaded_request(b1) && node.headers->loaded_request(b1)->tokens.size() == 3 &&
		read_int(*node.headers->find_value(token_name(b1, 1)), 0) == token_of(b1, 1));
	CHECK(ChangeList::take(node.arrived_values).size() == 4 && ChangeList::take(node.arrived_values).empty());
	node.receive_reports({ report_of_end(b1) });
	CHECK(!node.headers->loaded_request(b1) && node.headers->memory_bytes() == 0);
}

// The turns go round the requesters whose request is here, by requester. When a request ends, the turns of the others
// go on. A request known only by name has no turn.
TEST(request_headers_report_news_once_and_requesters_in_turn)
{
	Node node;
	CHECK(node.take_news() == -1 && node.headers->next_requester(-1) == -1);
	node.receive_request(c1);
	for (int i = 0; i < n_gen; i++)
		node.produce_token(c1);
	const RequestId d1 = request_of(3, 1);
	node.receive_request(d1);
	node.receive_request(b1);
	node.write_all();
	const auto news = [&](int count) {
		std::vector<int32_t> requesters;
		for (int i = 0; i < count; i++)
			requesters.push_back(node.take_news() - 100);
		return requesters;
	};
	const auto requesters_in_turn = [&](int32_t last, int count) {
		std::vector<int32_t> requesters;
		for (int i = 0; i < count; i++)
			requesters.push_back((last = node.headers->next_requester(last)) - 100);
		return requesters;
	};
	CHECK(news(4) == (std::vector<int32_t>{ 2, 3, 1, -101 }));
	// a node that was told of none yet can start anywhere
	CHECK(requesters_in_turn(-1, 6) == (std::vector<int32_t>{ 1, 2, 3, 1, 2, 3 }));
	node.receive_reports({ report_of_end(b1), { a2, 0 } });
	node.write_all();
	CHECK(news(3) == (std::vector<int32_t>{ 1, 0, -101 }) && node.own_report(a2) == report_of_name(a2));
	CHECK(requesters_in_turn(b1.requester, 4) == (std::vector<int32_t>{ 2, 3, 2, 3 }));
	node.receive_reports({ report_of_end(c1), report_of_end(d1) });
	node.write_all();
	CHECK(requesters_in_turn(d1.requester, 1) == std::vector<int32_t>{ -101 });
}

// Requester 1's request is complete. Those of requesters 2 and 3 are completed and begun anew by turns, each just after
// the node told of it. Requester 1 still has its turn: a turn goes by the requester, not by whether its tokens are
// written.
TEST(request_headers_pass_no_requester_over_while_others_finish_and_begin_requests)
{
	Node node;
	uint32_t number[] = { 0, 1, 1, 1 };
	const auto finish = [&](int requester) {
		const RequestId request = request_of(requester, number[requester]);
		while (node.headers->consecutive_token_count(request) < n_gen)
			node.produce_token(request);
		node.write_all();
	};
	for (int requester : { 1, 2, 3 })
		node.receive_request(request_of(requester, 1));
	finish(1);
	finish(2);
	int32_t last = request_of(3, 1).requester;  // (the node told of requester 3 last)
	std::vector<int32_t> told;
	for (int round = 0; round < 4; round++) {
		const int finishing = round % 2 == 0 ? 3 : 2, beginning = 5 - finishing;
		finish(finishing);
		node.receive_request(request_of(beginning, ++number[beginning]));
		told.push_back((last = node.headers->next_requester(last)) - 100);
	}
	CHECK(told == (std::vector<int32_t>{ 1, 2, 3, 1 }));
}

// After the restart, what the node said is still true, a request that it says is here is here, and no header or log is
// left of a request that it does not hold. It then reaches the same end.
TEST(request_headers_are_consistent_after_a_stop_at_any_write)
{
	// a1 is computed whole, with one token of b1 beside it; then b1 ends and a2 comes. Stops before write `stop`
	// (-1: never). Returns how many writes there were.
	const auto run = [](int stop) {
		Node node;
		int writes = 0;
		const auto write_all = [&] {
			for (; !node.storage.asked.empty() && writes != stop; writes++)
				node.write();
			if (writes++ != stop)
				return writes--;
			const RequestReport a_report = node.own_report(a1), b_report = node.own_report(b1);
			node.start();
			for (const RequestReport &report_before : { a_report, b_report }) {
				const RequestReport report_after =
					node.headers->report_for(report_before.request.requester);
				CHECK(report_after.request == report_before.request &&
						(report_before.held_token_count < 0 ||
							report_after.held_token_count >= 0),
					std::format("stopped at write {}", stop));
				CHECK(report_after.held_token_count < 0 || node.stores_header(report_after.request),
					std::format("stopped at write {}", stop));
			}
			node.write_all();
			for (const auto &[id, values] : node.storage.logs)
				CHECK(node.headers->is_in_storage(request_name(id.request)),
					std::format("stopped at write {}: a log of stage {}", stop, id.stage));
			return writes;
		};
		const auto receive = [&](const RequestId &request) {  // nothing of it written yet
			node.receive_reports({ { request, 0 } });
			node.put_request(request);
		};
		receive(a1);
		write_all();
		receive(a1);  // it may not have been written
		receive(b1);
		while (node.headers->consecutive_token_count(a1) < n_gen)
			node.produce_token(a1);
		node.produce_token(b1);
		write_all();
		node.receive_reports({ report_of_end(b1) });
		receive(a2);
		write_all();
		// the others say it again
		receive(a1);
		node.receive_reports({ report_of_end(b1) });
		receive(a2);
		node.write_all();
		CHECK(node.first_request() == a2 && node.own_report(b1) == report_of_end(b1) &&
			node.own_report(a2) == RequestReport({ a2, 0 }));
		CHECK(node.storage.logs.size() == 1 && node.stores_header(a2),
			std::format("stopped at write {}", stop));
		return writes;
	};
	const int writes = run(-1);
	CHECK(writes > 15);
	for (int stop = 0; stop < writes; stop++)
		run(stop);
}

// A higher number came in between, and the request was dropped before it was written. A node restarted at that point
// says that the request itself is not here, and takes it when it comes.
TEST(request_headers_restore_a_mark_whose_request_was_not_written)
{
	Node node;
	node.receive_reports({ { a1, 0 } });
	node.put_request(a1);
	node.receive_reports({ { a2, 0 } });
	CHECK(node.write() && node.write() &&
		node.storage.marks.latest_marks() == (std::vector<RequestMark>{ { a1, 0, n_gen } }) &&
		!node.stores_header(a1));
	node.start();
	CHECK(node.own_report(a1) == report_of_name(a1) && !node.first_request() &&
		!node.headers->is_in_storage(request_name(a1)));
	CHECK(node.put_request(a1) && !node.first_request());
	node.write_all();
	CHECK(node.first_request() == a1 && node.own_report(a1) == RequestReport({ a1, 0 }));
}

// It is computed again once that node has failed or says otherwise, whether the report came before the request itself
// or after it.
TEST(request_headers_skip_a_request_complete_on_a_live_node)
{
	for (const bool is_reported_first : { false, true }) {
		Node node;
		node.receive_request(b1);
		if (is_reported_first)
			node.receive_reports({ { a1, n_gen } }, 0, 2);
		node.receive_request(a1);
		if (!is_reported_first) {
			CHECK(node.first_request({ 1, 2, 3 }) == a1);
			node.receive_reports({ { a1, n_gen } }, 0, 2);
		}
		node.receive_reports({ { a1, 1 } }, 0, 3);  // another node has fewer tokens: node 2 still has them all
		CHECK(node.first_request({ 1, 2, 3 }) == b1 && node.first_request({ 1, 3 }) == a1);
		node.receive_reports(
			{ { { a1.requester, 0 } } }, 0, 2);  // node 2 lost its storage and has no token now
		CHECK(node.first_request({ 1, 2, 3 }) == a1 && node.headers->queued().size() == 2);
		node.receive_reports({ { a1, n_gen } }, 0, 3);
		CHECK(node.first_request({ 1, 2, 3 }) == b1);
		node.receive_reports({ { a2, 0 } }, 0, 2);  // the requester's next request: no node has any token of it
		node.receive_request(a2);
		CHECK(node.first_request({ 1, 2, 3 }) == b1 && node.headers->queued() == (Queue{ b1, a2 }) &&
			node.first_request({ 1, 2, 3 }) != a2);
	}
}

// Two nodes say that a request is complete, and the live one counts, whichever spoke last. If it fails and the other
// comes back, that one counts once it says so again. With both live, the one that said so last still counts after the
// other says otherwise.
TEST(request_headers_count_a_complete_report_only_while_its_node_is_alive)
{
	Node node;
	node.receive_request(b1);
	node.receive_request(a1);
	node.receive_reports({ { a1, n_gen } }, 0, 2, { 1, 2 });
	node.receive_reports({ { a1, n_gen } }, 0, 3, { 1, 2 });
	CHECK(node.first_request({ 1, 2 }) == b1);
	CHECK(node.first_request({ 1, 3 }) == a1);
	node.receive_reports({ { a1, n_gen } }, 0, 3, { 1, 3 });
	CHECK(node.first_request({ 1, 3 }) == b1);
	node.receive_reports({ { a1, n_gen } }, 0, 2);
	node.receive_reports({ { a1, 1 } }, 0, 3);
	CHECK(node.first_request({ 1, 2, 3 }) == b1);
	// both have failed when they say it: the last one counts once it is live
	Node second_node;
	second_node.receive_request(b1);
	second_node.receive_request(a1);
	second_node.receive_reports({ { a1, n_gen } }, 0, 2, { 1 });
	second_node.receive_reports({ { a1, n_gen } }, 0, 3, { 1 });
	CHECK(second_node.first_request({ 1 }) == a1 && second_node.first_request({ 1, 3 }) == b1);
}

// The wait runs from when the request itself came, or from when the last such report stopped counting. Without a KV
// cache to keep, the node switches at once.
TEST(request_headers_keep_the_kv_cache_until_no_node_reported_complete_for_the_wait)
{
	const std::set<int32_t> all_nodes{ 1, 2, 3 }, all_but_node_2{ 1, 3 };
	Node node;
	node.receive_request(b1);
	node.receive_reports({ { a1, 0 } });  // its name alone: the wait does not start
	CHECK(node.choose_request(b1, 50, all_nodes) == b1);
	node.put_request(a1);
	node.write_all();
	CHECK(node.choose_request(b1, 100, all_nodes) == b1 && node.choose_request(b1, 109, all_nodes) == b1);
	CHECK(node.choose_request(b1, 110, all_nodes) == a1);
	// node 2 says it until it fails: the wait runs from the last call at which node 2 was live
	node.receive_reports({ { a1, n_gen } }, 0, 2);
	CHECK(node.choose_request(b1, 200, all_nodes) == b1 && node.choose_request(b1, 250, all_nodes) == b1);
	CHECK(node.choose_request(b1, 255, all_but_node_2) == b1 && node.choose_request(b1, 259, all_but_node_2) == b1);
	CHECK(node.choose_request(b1, 260, all_but_node_2) == a1);

	// there is nothing to keep: no KV cache, or one of a request that is itself complete on another node
	Node without_kv_cache;
	without_kv_cache.receive_request(b1);
	without_kv_cache.receive_request(a1);
	CHECK(without_kv_cache.choose_request({}, 100, all_nodes) == a1);
	Node complete_elsewhere;
	complete_elsewhere.receive_request(b1);
	complete_elsewhere.receive_reports({ { b1, n_gen } }, 0, 2);
	complete_elsewhere.receive_request(a1);
	CHECK(complete_elsewhere.choose_request(b1, 100, all_nodes) == a1);

	// Two earlier requests come one after the other. The one whose wait is over is returned, although the other is
	// before it.
	Node two_before;
	two_before.receive_request(c1);
	two_before.receive_request(b1);
	CHECK(two_before.choose_request(c1, 100, all_nodes) == c1);
	two_before.receive_request(a1);
	CHECK(two_before.choose_request(c1, 105, all_nodes) == c1 &&
		two_before.choose_request(c1, 110, all_nodes) == b1);
	// the requester's next request has a wait of its own
	CHECK(two_before.choose_request(c1, 115, all_nodes) == a1);
	two_before.receive_reports({ report_of_end(b1) });
	two_before.receive_reports({ { a2, 0 } });
	two_before.put_request(a2);
	two_before.receive_request(request_of(2, 5));
	CHECK(two_before.choose_request(request_of(2, 5), 200, all_nodes) == request_of(2, 5));
}

// Four nodes and three requesters with up to three requests each, at random. In the end no node holds anything of an
// ended request, and every other request is complete. Meanwhile no ended request comes back.
TEST(request_headers_agree_after_random_events_and_faults)
{
	for (uint32_t seed = 1; seed <= 300; seed++) {
		std::mt19937 rng(seed);
		const auto pick = [&](int bound) { return static_cast<int>(rng() % static_cast<uint32_t>(bound)); };
		std::vector<Node> nodes(4);
		struct Asker {
			RequestId request;  // its current request
			int asked = 1;
			bool has_all = false;
			RequestReport own_report() const
			{
				return has_all ? report_of_end(request) : RequestReport{ request, 0 };
			}
			bool has_ended(const RequestId &request_id) const
			{
				return request_id.number < own_report().request.number;
			}
		};
		std::vector<Asker> requesters{ { a1 }, { b1 }, { c1 } };
		// `to` hears what `from` says of three requesters: that of the request it computes, the one in its
		// turn, and the one `to` last reported.
		std::map<Node *, int32_t> last_reported;
		std::map<std::pair<Node *, Node *>, int32_t> last;  // whom one node last reported to another
		const auto report_to = [&](Node &to, Node &from) {
			std::vector<RequestReport> reports;
			for (const int32_t requester :
				{ from.first_request().requester, last_reported[&from], last_reported[&to] })
				if (requester > 0)
					reports.push_back(from.headers->report_for(requester));
			to.headers->merge_reports(static_cast<int32_t>(&from - nodes.data()), reports,
				from.headers->lowest_free_request_number(), true, [](int32_t) { return true; });
			for (const RequestReport &report : reports)
				if (to.headers->is_behind(report) &&
					from.headers->is_in_storage(request_name(report.request)))
					to.put_request(report.request);
			if (const RequestId request = to.first_request()) {
				// it takes the next token too
				const int32_t token_step = to.headers->consecutive_token_count(request);
				if (from.headers->is_in_storage(token_name(request, token_step)))
					to.put_token(request, token_step);
			}
		};
		const auto exchange_reports = [&](Node &first, Node &second) {
			for (const auto &[speaker, listener] :
				{ std::pair{ &first, &second }, std::pair{ &second, &first } })
				if ((last_reported[speaker] = speaker->take_news()) < 0)
					last_reported[speaker] = last[{ speaker, listener }] =
						speaker->headers->next_requester(last[{ speaker, listener }]);
			report_to(first, second);
			report_to(second, first);
		};
		// The requester speaks to the node, and gives it the request.
		const auto speak_to_node = [&](const Asker &requester, Node &node) {
			node.receive_reports({ requester.own_report() }, 0, requester.request.requester);
			if (!requester.has_all)
				node.put_request(requester.request);
		};
		const auto act = [&] {
			Node &node = nodes[static_cast<size_t>(pick(4))];
			Asker &requester = requesters[static_cast<size_t>(pick(3))];
			switch (pick(12)) {
			case 0:
			case 1:
			case 2:
			case 3:
				if (Node &other = nodes[static_cast<size_t>(pick(4))]; &other != &node)
					exchange_reports(node, other);
				break;
			case 4:
			case 5:
				for (int i = pick(6); i > 0; i--)
					node.write();
				break;
			case 6:
				if (node.first_request())
					node.produce_token(node.first_request());
				break;
			case 7:
				speak_to_node(requester, node);
				break;
			case 8:
			case 9:
				node.start();
				break;
			case 10:
				requester.has_all = requester.has_all ||
					node.headers->consecutive_token_count(requester.request) == n_gen;
				break;
			case 11:
				// the requester's next request, numbered by what this node says
				if (requester.asked < 3 && pick(4) == 0) {
					requester.request.number = std::max(node.headers->lowest_free_request_number(),
						requester.own_report().request.number + 1);
					requester.asked++;
					requester.has_all = false;
				}
				break;
			}
			// A node never queues a request that has ended by what it has written.
			for (const Node &any_node : nodes)
				for (const RequestId &request : any_node.headers->queued())
					CHECK(request.number >=
							any_node.headers->report_for(request.requester).request.number,
						std::format("seed {}: {} is back", seed, request.str()));
		};
		for (int i = 0; i < 400; i++)
			act();
		// No more faults. Every requester keeps speaking, until every node knows.
		for (int round = 0; round < 200; round++) {
			for (const Asker &requester : requesters)
				speak_to_node(requester, nodes[0]);
			for (size_t first = 0; first < 4; first++)
				for (size_t second = first + 1; second < 4; second++)
					exchange_reports(nodes[first], nodes[second]);
			for (Node &node : nodes) {
				if (node.first_request() && pick(2))
					node.produce_token(node.first_request());
				node.write_all();
			}
		}
		for (Node &node : nodes) {
			CHECK(!node.first_request() &&
					node.headers->lowest_free_request_number() ==
						nodes[0].headers->lowest_free_request_number(),
				std::format("seed {}", seed));
			for (const Asker &requester : requesters) {
				const RequestReport report = node.own_report(requester.request);
				// of an ended request, a node may know the name alone
				CHECK(requester.has_all ? report.held_token_count < 0
							: report == RequestReport({ requester.request, n_gen }),
					std::format("seed {}: {}, all {}: node {} says {} {}", seed,
						requester.request.str(), requester.has_all, &node - nodes.data(),
						report.request.str(), report.held_token_count));
				for (const auto &[id, values] : node.storage.logs)
					CHECK(is_header_log(id) &&
							(id.request.requester != requester.request.requester ||
								!requester.has_ended(id.request)),
						std::format("seed {}: a log of {} is left", seed, id.request.str()));
			}
		}
	}
}
