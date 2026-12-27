// Tests of a node's headers (protocol/serving/headers.h): each rule of spec/2-decisions/queue that is theirs, on one or
// two nodes by hand; then a node stopped at each write of its storage, and nodes that hear, compute, stop and end
// requests at random.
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
#include "protocol/serving/headers.h"
#include "protocol/serving/told.h"
#include "protocol/transport/datagram.h"
#include "tests/check.h"

using namespace protocol;
using Said = Headers::Said;

namespace {

using Bytes = std::shared_ptr<const std::vector<char>>;

// A storage that writes one thing at a time, in the order asked, when it is told to
struct Store : NodeStorage {
	struct Ask {
		enum class What { value, drop, mark } what;
		LogId log;
		Name name;
		Bytes bytes;
		RequestMark mark;
	};
	std::deque<Ask> asked;
	std::map<LogId, std::map<Name, Bytes>> logs;	// written
	RequestMarks marks;
	std::vector<Name> read;

	void log_put(const LogId &id, const Name &n, Bytes b) override { asked.push_back({ Ask::What::value, id, n, std::move(b), {} }); }
	void log_drop(const LogId &id) override
	{
		std::erase_if(asked, [&](const Ask &a) { return a.what == Ask::What::value && a.log == id; });
		asked.push_back({ Ask::What::drop, id, {}, {}, {} });
	}
	void mark_put(const RequestMark &m) override { asked.push_back({ Ask::What::mark, {}, {}, {}, m }); }
	void log_read(const LogId &, const Name &n, bool) override { read.push_back(n); }
	Bytes value(const LogId &id, const Name &n) const	// written, or not yet
	{
		if (const auto l = logs.find(id); l != logs.end() && l->second.count(n))
			return l->second.at(n);
		const auto a = std::find_if(asked.begin(), asked.end(), [&](const Ask &x) { return x.what == Ask::What::value && x.log == id && x.name == n; });
		return a == asked.end() ? nullptr : a->bytes;
	}
	std::vector<StoredLog> logs_held() const override
	{
		std::vector<StoredLog> out;
		for (const auto &[id, values] : logs) {
			StoredLog &l = out.emplace_back(StoredLog{ id, {} });
			for (const auto &[n, b] : values)
				l.names.push_back(n);
		}
		return out;
	}
	std::vector<RequestMark> marks_held() const override { return marks.last(); }
};

constexpr int n_gen = 3;
RequestId request_of(int32_t requester, uint32_t number) { return RequestId{ 100 + requester, number }; }
std::vector<char> body(const RequestId &r) { return encode_request(Request{ r, n_gen, 8, { 5, 6, 7 } }); }	// a prompt of one step: tokens of steps 0 .. 2
int32_t token_of(const RequestId &r, int32_t step) { return r.requester * 100 + (int32_t)r.number * 10 + step; }
std::vector<char> token_bytes(int32_t token)
{
	std::vector<char> b;
	put_int(b, token);
	return b;
}

struct Node {
	Store store;
	std::unique_ptr<Logs> logs;
	std::unique_ptr<Headers> headers;
	std::vector<Name> came;		// what came into the headers' memory, until taken
	Told told{ 8 };			// what it said of them; its news, one a call
	uint64_t told_at = 0;
	int32_t news()
	{
		told.tick(++told_at, 1);
		return told.news();
	}

	Node() { start(); }
	void start()	// its process, on what its storage has written
	{
		store.asked.clear();
		logs = std::make_unique<Logs>();
		came.clear();
		headers = std::make_unique<Headers>(*logs, store, 2048, came);
		store.read.clear();
		logs->found(store.logs_held());
		headers->found(store.marks_held(), store.logs_held());
	}
	bool write()	// the next thing asked of its storage (false: none)
	{
		if (store.asked.empty())
			return false;
		const Store::Ask a = store.asked.front();
		store.asked.pop_front();
		switch (a.what) {
		case Store::Ask::What::value:
			store.logs[a.log].emplace(a.name, a.bytes);
			headers->wrote(a.log, a.name);
			break;
		case Store::Ask::What::drop:
			store.logs.erase(a.log);
			break;
		case Store::Ask::What::mark:
			store.marks.put(a.mark);
			if (headers->wrote(a.mark))
				told.mark_written(a.mark.request.requester);
			break;
		}
		return true;
	}
	void write_all()
	{
		while (write()) {
		}
	}
	// (there: the nodes there, as for first)
	void hear(std::initializer_list<Said> said, uint32_t next = 0, int32_t from = 1, const std::set<int32_t> &there = { 1, 2, 3 })
	{
		headers->hear(from, std::span(said.begin(), said.size()), next, [&](int32_t x) { return there.count(x) > 0; });
	}
	void hold(const RequestId &r)	// heard of, and the request itself comes
	{
		hear({ { r, 0 } });
		put(r);
	}
	bool put(const RequestId &r) { return headers->put(request_name(r), body(r)); }		// the request itself
	bool token(const RequestId &r, int32_t step) { return headers->put(token_name(r, step), token_bytes(token_of(r, step))); }
	// it computes r: what its storage has of it is read, all there is
	void computes(const RequestId &r)
	{
		headers->compute(r);
		reads();
	}
	void reads()
	{
		for (const Name &name : std::exchange(store.read, {}))
			if (const Bytes b = store.value(header_log(name.request), name))
				CHECK(headers->read_done(name, true, *b));
	}
	void make(const RequestId &r)	// a value of its log of stage 1, and its next token
	{
		const int32_t step = headers->tokens(r);
		logs->put({ r, 1 }, sum_name(r, 1, 0, step), std::make_shared<const std::vector<char>>(4), store);
		token(r, step);
	}
	bool has_log(const RequestId &r) const { return logs->find({ r, 1 }) != nullptr; }
	// the first of its queue, whoever says it has every token (there: the nodes there, by which one that such a node has is
	// not to be computed)
	RequestId first(const std::set<int32_t> &there = {}) const { return first_past({}, 0, there); }
	// ... at `now`, with a KV cache of `kept`: one before that is gone to once none there said for ten that it has it whole
	RequestId first_past(const std::optional<RequestId> &kept, uint64_t now, const std::set<int32_t> &there) const
	{
		return headers->first([&](int32_t x) { return there.count(x) > 0; }, kept, now, 10).value_or(RequestId{});
	}
	Said said(const RequestId &r) const { return headers->said(r.requester); }
	bool stores_header(const RequestId &r) const { return store.logs.count(header_log(r)) > 0; }
};

const RequestId a1 = request_of(0, 1), a2 = request_of(0, 2), a3 = request_of(0, 3), b1 = request_of(1, 1), c1 = request_of(2, 1);
Said ended(const RequestId &r) { return { { r.requester, r.number + 1 } }; }	// its requester's next number, of which there is no request
Said name_of(const RequestId &r) { return { r }; }				// ... of r: whoever says so has not the request itself
using Queue = std::set<RequestId, ByNumber>;

}	// namespace

// A name heard counts for nothing until the request itself is here: not to compute. It is said as it is: its number, and
// that the request itself is not here
TEST(header_name_counts_with_the_request_itself)
{
	Node n;
	CHECK(n.said(a2) == Said({ { a2.requester, 0 } }));
	n.hear({ { a2, 0 } });
	n.write_all();
	CHECK(!n.first() && n.headers->queued().empty() && n.said(a2) == name_of(a2) && n.headers->ended(a1));
	CHECK(n.headers->lacks({ a2, 0 }) && !n.headers->lacks(name_of(a2)) && !n.headers->lacks({ a3, 0 }));
	n.computes(a2);
	CHECK(!n.headers->put(request_name(a2), body(a1)) && !n.put(b1) && !n.token(a2, 0) && !n.headers->held(a2));
	CHECK(n.put(a2) && !n.put(a2));
	CHECK(n.first() == a2 && !n.headers->lacks({ a2, 0 }) && n.headers->lacks({ a2, 1 }));
	n.write_all();
	CHECK(n.said(a2) == Said({ a2, 0 }));
	CHECK(n.headers->held(a2) && n.headers->held(a2)->req.prompt.size() == 3 && n.headers->held(a2)->steps.L() == n_gen);
}

// What it says is what its storage has written, in the order put; what it computes is what it holds
TEST(header_says_what_is_written)
{
	Node n;
	n.hold(a1);
	CHECK(n.first() == a1 && n.said(a1) == Said({ { a1.requester, 0 } }));
	n.write();				// the mark of its name
	CHECK(n.said(a1) == name_of(a1));
	n.write();				// the request itself
	CHECK(n.said(a1) == name_of(a1));
	n.write_all();				// the mark that says it is here
	CHECK(n.said(a1) == Said({ a1, 0 }));
	n.hear({ ended(a1) });
	CHECK(!n.first() && n.said(a1) == name_of(a1));
	n.write_all();
	CHECK(n.said(a1) == ended(a1));
}

// The queue's first is of the smallest number, then of the smallest requester, on every node: one that comes before takes
// the place of the one computed, whose header stays, tokens and all, and is next
TEST(header_first_by_number_then_requester)
{
	Node n;
	n.hold(a2);
	n.make(a2);
	n.write_all();
	n.hold(c1);
	CHECK(n.first() == c1);
	n.hold(b1);
	CHECK(n.first() == b1 && n.headers->queued() == (Queue{ a2, c1, b1 }) && *n.headers->queued().rbegin() == a2);
	for (int i = 0; i < n_gen; i++)
		n.make(b1);
	CHECK(n.first() == c1);
	for (int i = 0; i < n_gen; i++)
		n.make(c1);
	n.write_all();
	n.computes(a2);
	CHECK(n.first() == a2 && n.headers->tokens(a2) == 1 && n.headers->held(a2)->tokens == (std::map<int32_t, int32_t>{ { 0, token_of(a2, 0) } }) && n.has_log(a2));
	n.hold(request_of(3, 1));
	CHECK(n.first() == request_of(3, 1));
}

// A requester's request says that those before it ended, as it is heard of, before the request itself comes: the header
// and the logs of the one before go, the mark written first. What is heard of an earlier one from then on is nothing
TEST(header_a_later_request_ends_those_before)
{
	Node n;
	n.hold(a1);
	n.make(a1);
	n.write_all();
	n.hear({ { a3, 0 } });
	CHECK(!n.first() && !n.has_log(a1) && !n.headers->holds(request_name(a1)));
	CHECK(n.store.asked.front().what == Store::Ask::What::mark && n.store.asked.front().mark == (RequestMark{ a3, 0, 0 }));
	n.write_all();
	CHECK(n.said(a1) == name_of(a3) && !n.stores_header(a1) && !n.store.logs.count({ a1, 1 }));
	n.hear({ { a2, 0 }, { a1, 0 } });
	CHECK(!n.first() && n.store.asked.empty() && n.headers->ended(a1) && n.headers->ended(a2) && !n.headers->ended(a3) && !n.put(a2));
	// a requester with every token says its next number: of that there is no request
	n.hold(b1);
	CHECK(n.first() == b1);
	n.hear({ ended(b1) });
	CHECK(!n.first() && n.headers->ended(b1) && n.headers->open() == 0);
}

// A node not of the last stage holds the values it made of a request it only heard named, and may hold those of one it
// never heard of: the requester's next, heard first, ends them all at once, the mark written first, and no header goes
TEST(header_a_later_request_ends_the_logs_of_those_named)
{
	Node n;
	n.hear({ { a1, 0 } });
	const auto value = std::make_shared<const std::vector<char>>(4);
	n.logs->put({ a1, 1 }, sum_name(a1, 1, 0, 0), value, n.store);
	n.logs->put({ a2, 2 }, sum_name(a2, 2, 0, 0), value, n.store);
	n.logs->put({ b1, 1 }, sum_name(b1, 1, 0, 0), value, n.store);
	n.write_all();
	CHECK(n.has_log(a1) && n.store.logs.count({ a2, 2 }) && n.headers->losses() == 0);
	n.hear({ { a3, 0 } });
	CHECK(!n.has_log(a1) && !n.logs->find({ a2, 2 }) && n.has_log(b1) && n.headers->losses() == 0);
	CHECK(n.store.asked.front().what == Store::Ask::What::mark && n.store.asked.front().mark == (RequestMark{ a3, 0, 0 }));
	n.write_all();
	CHECK(!n.store.logs.count({ a1, 1 }) && !n.store.logs.count({ a2, 2 }) && n.store.logs.count({ b1, 1 }));
}

// That a request ended is kept of every requester, however many come after, and told on: nothing heard late brings it back
TEST(header_ended_is_kept_of_every_requester)
{
	Node n, late;
	const int many = 200;
	for (int q = 0; q < many; q++) {
		n.hold(request_of(q, 1));
		n.hear({ ended(request_of(q, 1)) });
		n.write_all();
	}
	CHECK(n.store.logs.empty() && n.store.marks.last().size() == (size_t)many);
	CHECK(n.store.marks.lines() <= 2 * (size_t)many + 2, std::format("{} lines", n.store.marks.lines()));
	for (const bool restarted : { false, true }) {
		if (restarted)
			n.start();
		for (int q = 0; q < many; q++) {
			const RequestId r = request_of(q, 1);
			n.hold(r);
			CHECK(!n.first() && n.said(r) == ended(r), std::format("requester {}", q));
			late.hold(r);
			late.write_all();
			late.hear({ n.said(r) });
			CHECK(!late.first());
		}
	}
}

// One past the greatest number it knows of: of a request heard of, or that another says it knows; the latter it knows
// until its process ends
TEST(header_next_number)
{
	Node n;
	CHECK(n.headers->next() == 1);
	n.hear({}, 6);
	n.hold(a1);
	CHECK(n.headers->next() == 6);
	n.hear({ { request_of(1, 12), 0 } });
	CHECK(n.headers->next() == 13);
	n.write_all();
	n.hear({}, 20);
	CHECK(n.headers->next() == 20 && n.store.asked.empty());
	n.start();
	CHECK(n.headers->next() == 13 && n.first() == a1);
}

// Every token held, a request is queued no more; every token written, its logs go, and its header is the storage's to
// give, whole, until it ends
TEST(header_computed)
{
	Node n;
	n.hold(a1);
	CHECK(n.token(a1, 1));		// (they come in any order)
	CHECK(n.headers->tokens(a1) == 0 && n.headers->lacks_from(a1) == 0 && !n.token(a1, 1) && !n.token(a1, n_gen));
	CHECK(!n.headers->put(token_name(a1, 0), std::vector<char>(3)));
	n.make(a1);
	CHECK(n.headers->tokens(a1) == 2 && n.headers->lacks_from(a1) == 2 && n.first() == a1);
	n.write_all();
	n.make(a1);
	CHECK(!n.first() && n.has_log(a1) && !n.headers->computed(a1) && n.said(a1) == Said({ a1, 2 }));	// (it says those written)
	n.write_all();
	CHECK(!n.has_log(a1) && !n.store.logs.count({ a1, 1 }) && n.stores_header(a1) && n.headers->computed(a1));
	CHECK(n.said(a1) == Said({ a1, n_gen }));
	n.start();
	CHECK(n.headers->computed(a1));
	for (const Name &name : { request_name(a1), token_name(a1, 0), token_name(a1, 2) }) {
		CHECK(n.headers->holds(name) && !n.headers->value(name) && n.headers->read(name, false) && n.headers->read(name, false));
		CHECK(n.store.read == std::vector<Name>{ name });	// once
		n.reads();
	}
	// (one it holds and cannot read: such a storage is trusted no more)
	CHECK(!n.headers->holds(token_name(a1, n_gen)) && !n.headers->read(token_name(a1, n_gen), false) && !n.headers->read_done(token_name(a1, 0), false, {}));
	n.hold(a1);
	CHECK(n.said(a1) == Said({ a1, n_gen }) && !n.first() && !n.put(a1));
	n.hear({ ended(a1) });
	n.write_all();
	CHECK(!n.stores_header(a1) && !n.headers->holds(request_name(a1)) && !n.headers->computed(a1) && n.headers->read_done(token_name(a1, 0), false, {}));
}

// The bytes are the storage's: in memory are those of the one request computed, however many queue. Four hundred
// requesters' requests queue: the node holds the bytes of the one it computes and no more; a token of another goes to the
// storage alone, and counts; its turn come, what the storage has of it is read, and what comes meanwhile stays
TEST(header_memory_is_of_the_one_computed)
{
	Node n;
	n.hold(a1);
	n.computes(a1);
	n.make(a1);
	n.write_all();
	const uint64_t one = n.headers->held_bytes();
	CHECK(one > body(a1).size() && one <= Headers::held_most(8, 0));
	for (int q = 1; q < 400; q++) {
		n.hold(request_of(q, 1));
		CHECK(n.headers->held_bytes() == one);
	}
	n.write_all();
	CHECK(n.headers->queued().size() == 400 && n.store.logs.size() == 401);	// (a header each, and the log of the one)
	CHECK(n.token(b1, 1) && n.token(b1, 0) && !n.headers->value(token_name(b1, 0)) && n.headers->held_bytes() == one);
	CHECK(n.headers->tokens(b1) == 2 && Changes::take(n.came) == (std::vector<Name>{ request_name(a1), token_name(a1, 0) }));
	n.write_all();
	n.headers->compute(b1);
	CHECK(!n.headers->held(b1) && !n.headers->held(a1) && !n.headers->value(request_name(a1)) && n.headers->held_bytes() == 0);
	CHECK(n.store.read.size() == 3 && n.token(b1, 2) && n.headers->value(token_name(b1, 2)));
	n.reads();
	CHECK(n.headers->held(b1) && n.headers->held(b1)->tokens.size() == 3 && int_at(*n.headers->value(token_name(b1, 1)), 0) == token_of(b1, 1));
	CHECK(Changes::take(n.came).size() == 4 && Changes::take(n.came).empty());
	n.hear({ ended(b1) });
	CHECK(!n.headers->held(b1) && n.headers->held_bytes() == 0);
}

// What changed is spoken of once, as it was written. To each node every request that is here itself has its turn, those to
// compute, then those computed; one that ends meanwhile leaves the turns of the others, and one of which the name alone is
// here has none
TEST(header_turns)
{
	Node n;
	CHECK(n.news() == -1 && n.headers->after(-1) == -1);
	n.hold(c1);
	for (int i = 0; i < n_gen; i++)
		n.make(c1);
	const RequestId d1 = request_of(3, 1);
	n.hold(d1);
	n.hold(b1);
	n.write_all();
	const auto news = [&](int k) {
		std::vector<int32_t> out;
		for (int i = 0; i < k; i++)
			out.push_back(n.news() - 100);
		return out;
	};
	const auto turns = [&](int32_t last, int k) {
		std::vector<int32_t> out;
		for (int i = 0; i < k; i++)
			out.push_back((last = n.headers->after(last)) - 100);
		return out;
	};
	CHECK(news(4) == (std::vector<int32_t>{ 2, 3, 1, -101 }));
	CHECK(turns(-1, 6) == (std::vector<int32_t>{ 2, 1, 3, 2, 1, 3 }));	// (to one never spoken to, from anywhere)
	n.hear({ ended(b1), { a2, 0 } });
	n.write_all();
	CHECK(news(3) == (std::vector<int32_t>{ 1, 0, -101 }) && n.said(a2) == name_of(a2));
	CHECK(turns(b1.requester, 4) == (std::vector<int32_t>{ 2, 3, 2, 3 }));
	n.hear({ ended(c1), ended(d1) });
	n.write_all();
	CHECK(turns(d1.requester, 1) == std::vector<int32_t>{ -101 });
}

// Its process stops before any one of its storage's writes: what it said is so still, a request it says is here is, and no
// header or log is left of a request it does not hold. It goes on from there to the same end
TEST(header_stopped_at_any_write)
{
	// a1 is computed whole, a token of b1 beside it; then b1 ended, and a2 comes. How many writes were made
	const auto run = [](int stop) {
		Node n;
		int writes = 0;
		const auto write_all = [&] {
			for (; !n.store.asked.empty() && writes != stop; writes++)
				n.write();
			if (writes++ != stop)
				return writes--;
			const Said a = n.said(a1), b = n.said(b1);
			n.start();
			for (const Said &was : { a, b }) {
				const Said now = n.headers->said(was.request.requester);
				CHECK(now.request == was.request && (was.tokens < 0 || now.tokens >= 0), std::format("stopped at write {}", stop));
				CHECK(now.tokens < 0 || n.stores_header(now.request), std::format("stopped at write {}", stop));
			}
			n.write_all();
			for (const auto &[id, values] : n.store.logs)
				CHECK(n.headers->holds(request_name(id.request)), std::format("stopped at write {}: a log of stage {}", stop, id.stage));
			return writes;
		};
		n.hold(a1);
		write_all();
		n.hold(a1), n.hold(b1);				// (and here: a1 may have gone unwritten)
		while (n.headers->tokens(a1) < n_gen)
			n.make(a1);
		n.make(b1);
		write_all();
		n.hear({ ended(b1) });
		n.hold(a2);
		write_all();
		n.hold(a1), n.hear({ ended(b1) }), n.hold(a2);	// (the others say it again)
		n.write_all();
		CHECK(n.first() == a2 && n.said(b1) == ended(b1) && n.said(a2) == Said({ a2, 0 }));
		CHECK(n.store.logs.size() == 1 && n.stores_header(a2), std::format("stopped at write {}", stop));
		return writes;
	};
	const int writes = run(-1);
	CHECK(writes > 15);
	for (int stop = 0; stop < writes; stop++)
		run(stop);
}

// The mark that says a request is here is written, and the request itself is not: a greater number came between, and what
// was not written yet of the request went. Stopped there, the node says of it that the request itself is not here, as it
// is; it holds it once it comes
TEST(header_marked_but_not_written)
{
	Node n;
	n.hold(a1);
	n.hear({ { a2, 0 } });
	CHECK(n.write() && n.write() && n.store.marks.last() == (std::vector<RequestMark>{ { a1, 0, n_gen } }) &&!n.stores_header(a1));
	n.start();
	CHECK(n.said(a1) == name_of(a1) && !n.first() && !n.headers->holds(request_name(a1)));
	CHECK(n.put(a1) && n.first() == a1);
	n.write_all();
	CHECK(n.said(a1) == Said({ a1, 0 }));
}

// A request that a node there says it has every token of is not to be computed: the next is. It is again once that node is
// gone, or says otherwise; and whether it was said before the request itself came or after makes no difference
TEST(header_whole_elsewhere_is_not_computed)
{
	for (const bool before : { false, true }) {
		Node n;
		n.hold(b1);
		if (before)
			n.hear({ { a1, n_gen } }, 0, 2);
		n.hold(a1);
		if (!before) {
			CHECK(n.first({ 1, 2, 3 }) == a1);
			n.hear({ { a1, n_gen } }, 0, 2);
		}
		n.hear({ { a1, 1 } }, 0, 3);		// (another has fewer: node 2 has them all the same)
		CHECK(n.first({ 1, 2, 3 }) == b1 && n.first({ 1, 3 }) == a1);
		n.hear({ { { a1.requester, 0 } } }, 0, 2);	// it lost its storage: it has none of them
		CHECK(n.first({ 1, 2, 3 }) == a1 && n.headers->queued().size() == 2);
		n.hear({ { a1, n_gen } }, 0, 3);
		CHECK(n.first({ 1, 2, 3 }) == b1);
		n.hear({ { a2, 0 } }, 0, 2);		// the requester's next: of that one nobody has any
		n.hold(a2);
		CHECK(n.first({ 1, 2, 3 }) == b1 && n.headers->queued() == (Queue{ b1, a2 }) && n.first({ 1, 2, 3 }) != a2);
	}
}

// Two nodes say they have every token of a request, one there and one gone: it is not to be computed, whichever said it
// last; and once the first is gone and the other there, by a word of that one. Both there, it is not though the first
// says otherwise since
TEST(header_whole_at_one_there_and_one_gone)
{
	Node n;
	n.hold(b1);
	n.hold(a1);
	n.hear({ { a1, n_gen } }, 0, 2, { 1, 2 });
	n.hear({ { a1, n_gen } }, 0, 3, { 1, 2 });
	CHECK(n.first({ 1, 2 }) == b1);
	CHECK(n.first({ 1, 3 }) == a1);
	n.hear({ { a1, n_gen } }, 0, 3, { 1, 3 });
	CHECK(n.first({ 1, 3 }) == b1);
	n.hear({ { a1, n_gen } }, 0, 2);
	n.hear({ { a1, 1 } }, 0, 3);
	CHECK(n.first({ 1, 2, 3 }) == b1);
	// both gone as they say it: the last stands, so that it counts once that one is there
	Node m;
	m.hold(b1);
	m.hold(a1);
	m.hear({ { a1, n_gen } }, 0, 2, { 1 });
	m.hear({ { a1, n_gen } }, 0, 3, { 1 });
	CHECK(m.first({ 1 }) == a1 && m.first({ 1, 3 }) == b1);
}

// With a KV cache of a request to be computed, one before it is gone to once none there said for a while that it has every
// token of that one: since the request itself came, or since the last that said so counts no more. With none, at once
TEST(header_a_kv_cache_is_kept_until_none_said_whole_for_a_while)
{
	const std::set<int32_t> all{ 1, 2, 3 }, but_2{ 1, 3 };
	Node n;
	n.hold(b1);
	n.hear({ { a1, 0 } });			// (its name alone: the while does not run)
	CHECK(n.first_past(b1, 50, all) == b1);
	n.put(a1);
	CHECK(n.first_past(b1, 100, all) == b1 && n.first_past(b1, 109, all) == b1);
	CHECK(n.first_past(b1, 110, all) == a1);
	// said by node 2 until it is gone: the while runs from the last look at which it was there
	n.hear({ { a1, n_gen } }, 0, 2);
	CHECK(n.first_past(b1, 200, all) == b1 && n.first_past(b1, 250, all) == b1);
	CHECK(n.first_past(b1, 255, but_2) == b1 && n.first_past(b1, 259, but_2) == b1);
	CHECK(n.first_past(b1, 260, but_2) == a1);

	// no KV cache, or one of a request that is whole elsewhere itself: there is none to keep
	Node m;
	m.hold(b1);
	m.hold(a1);
	CHECK(m.first_past({}, 100, all) == a1);
	Node k;
	k.hold(b1);
	k.hear({ { b1, n_gen } }, 0, 2);
	k.hold(a1);
	CHECK(k.first_past(b1, 100, all) == a1);

	// two come before it, one after the other: the one that stood its while is gone to, though the other is before it
	Node two;
	two.hold(c1);
	two.hold(b1);
	CHECK(two.first_past(c1, 100, all) == c1);
	two.hold(a1);
	CHECK(two.first_past(c1, 105, all) == c1 && two.first_past(c1, 110, all) == b1);
	// the requester's next is another request: its while is its own
	CHECK(two.first_past(c1, 115, all) == a1);
	two.hear({ ended(b1) });
	two.hear({ { a2, 0 } });
	two.put(a2);
	two.hold(request_of(2, 5));
	CHECK(two.first_past(request_of(2, 5), 200, all) == request_of(2, 5));
}

// Four nodes and three requesters of up to three requests each: a requester comes to any node, any two hear one another,
// all make tokens, processes stop, requesters end or go on to their next. At rest every node has the same queue, a request
// that ended is held by none, and one that did not is computed; nothing ended comes back meanwhile
TEST(headers_at_random)
{
	for (uint32_t seed = 1; seed <= 300; seed++) {
		std::mt19937 rng(seed);
		const auto pick = [&](int n) { return (int)(rng() % (uint32_t)n); };
		std::vector<Node> nodes(4);
		struct Asker {
			RequestId r;		// the request it asks
			int asked = 1;
			bool has_all = false;
			Said says() const { return has_all ? ended(r) : Said{ r, 0 }; }
			bool over(const RequestId &x) const { return x.number < says().request.number; }
		};
		std::vector<Asker> askers{ { a1 }, { b1 }, { c1 } };
		// `to` hears what `from` says of the request it computes, of the requester whose turn it is, and of the one `to`
		// spoke of last
		std::map<Node *, int32_t> turn;
		std::map<std::pair<Node *, Node *>, int32_t> last;	// whom one spoke of to another before
		const auto speak = [&](Node &to, Node &from) {
			std::vector<Said> said;
			for (const int32_t q : { from.first().requester, turn[&from], turn[&to] })
				if (q > 0)
					said.push_back(from.headers->said(q));
			to.headers->hear((int32_t)(&from - nodes.data()), said, from.headers->next(), [](int32_t) { return true; });
			for (const Said &s : said)
				if (to.headers->lacks(s) && from.headers->holds(request_name(s.request)))	// (read off its storage)
					to.put(s.request);
			if (const RequestId r = to.first()) {	// its next token
				const int32_t have = to.headers->tokens(r);
				if (from.headers->holds(token_name(r, have)))
					to.token(r, have);
			}
		};
		const auto meet = [&](Node &a, Node &b) {
			for (const auto &[x, y] : { std::pair{ &a, &b }, std::pair{ &b, &a } })
				if ((turn[x] = x->news()) < 0)
					turn[x] = last[{ x, y }] = x->headers->after(last[{ x, y }]);
			speak(a, b), speak(b, a);
		};
		const auto comes_to = [&](const Asker &q, Node &n) {	// the requester speaks to it, and gives it the request
			n.hear({ q.says() }, 0, q.r.requester);
			if (!q.has_all)
				n.put(q.r);
		};
		const auto act = [&] {
			Node &n = nodes[(size_t)pick(4)];
			Asker &q = askers[(size_t)pick(3)];
			switch (pick(12)) {
			case 0: case 1: case 2: case 3:
				if (Node &m = nodes[(size_t)pick(4)]; &m != &n)
					meet(n, m);
				break;
			case 4: case 5:
				for (int i = pick(6); i > 0; i--)
					n.write();
				break;
			case 6:
				if (n.first())
					n.make(n.first());
				break;
			case 7:
				comes_to(q, n);
				break;
			case 8: case 9:
				n.start();
				break;
			case 10:
				q.has_all = q.has_all || n.headers->tokens(q.r) == n_gen;
				break;
			case 11:
				if (q.asked < 3 && pick(4) == 0) {	// its next, named by what this node says
					q.r.number = std::max(n.headers->next(), q.says().request.number + 1);
					q.asked++;
					q.has_all = false;
				}
				break;
			}
			// what a node let go of as ended, or never held, it does not take up again: it queues nothing ended
			// that it has written so
			for (const Node &x : nodes)
				for (const RequestId &r : x.headers->queued())
					CHECK(r.number >= x.headers->said(r.requester).request.number, std::format("seed {}: {} is back", seed, r.str()));
		};
		for (int i = 0; i < 400; i++)
			act();
		// no fault more, and every requester says what it wants, or has, until every node knows
		for (int round = 0; round < 200; round++) {
			for (const Asker &q : askers)
				comes_to(q, nodes[0]);
			for (size_t x = 0; x < 4; x++)
				for (size_t y = x + 1; y < 4; y++)
					meet(nodes[x], nodes[y]);
			for (Node &n : nodes) {
				if (n.first() && pick(2))
					n.make(n.first());
				n.write_all();
			}
		}
		for (Node &n : nodes) {
			CHECK(!n.first() && n.headers->next() == nodes[0].headers->next(), std::format("seed {}", seed));
			for (const Asker &q : askers) {
				const Said s = n.said(q.r);
				// (of one that ended a node may have heard the name alone, and holds nothing by it)
				CHECK(q.has_all ? s.tokens < 0 : s == Said({ q.r, n_gen }), std::format("seed {}: {}, all {}: node {} says {} {}", seed, q.r.str(), q.has_all, &n - nodes.data(), s.request.str(), s.tokens));
				for (const auto &[id, values] : n.store.logs)
					CHECK(of_header(id) && (id.request.requester != q.r.requester || !q.over(id.request)), std::format("seed {}: a log of {} is left", seed, id.request.str()));
			}
		}
	}
}
