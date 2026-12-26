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
#include <span>
#include <utility>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/serving/headers.h"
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

	Node() { start(); }
	void start()	// its process, on what its storage has written
	{
		store.asked.clear();
		logs = std::make_unique<Logs>();
		headers = std::make_unique<Headers>(*logs, store, 2048);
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
			headers->wrote(a.mark);
			break;
		}
		return true;
	}
	void write_all()
	{
		while (write()) {
		}
	}
	void hear(std::initializer_list<Said> said, uint32_t top = 0) { headers->hear(std::span(said.begin(), said.size()), top); }
	void hold(const RequestId &r, uint32_t epoch)	// its row, and the request itself
	{
		hear({ { r, epoch, false, 0 } });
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
		logs->of({ r, 1 }).put(sum_name(r, 1, 0, step), std::make_shared<const std::vector<char>>(4), store);
		token(r, step);
	}
	bool has_log(const RequestId &r) const { return logs->find({ r, 1 }) != nullptr; }
	RequestId first() const { return headers->first() ? headers->first()->request : RequestId{}; }
	Said said(const RequestId &r) const { return headers->said(r.requester); }
	bool stores_header(const RequestId &r) const { return store.logs.count(header_log(r)) > 0; }
};

const RequestId a1 = request_of(0, 1), a2 = request_of(0, 2), a3 = request_of(0, 3), b1 = request_of(1, 1), c1 = request_of(2, 1);
Said ended_through(const RequestId &r, uint32_t number) { return { { r.requester, number }, 0, true, 0 }; }

}	// namespace

// A row heard counts for nothing until the request itself is here: not to compute, and not to say. It is asked for
TEST(header_row_counts_with_the_request_itself)
{
	Node n;
	n.hear({ { a2, 4, false, 0 } });
	n.write_all();
	CHECK(!n.headers->first() && n.headers->queued().empty() && n.headers->lacking() == std::vector<RequestId>{ a2 });
	CHECK(n.said(a2) == ended_through(a2, 1));		// ... but that the one before ended
	n.computes(a2);
	CHECK(!n.headers->put(request_name(a2), body(a1)) && !n.put(b1) && !n.token(a2, 0) && !n.headers->held(a2));
	CHECK(n.put(a2) && !n.put(a2));
	CHECK(n.first() == a2 && n.headers->lacking().empty());
	n.write_all();
	CHECK(n.said(a2) == Said({ a2, 4, false, 0 }));
	CHECK(n.headers->held(a2) && n.headers->held(a2)->req.prompt.size() == 3 && n.headers->held(a2)->steps.L() == n_gen);
}

// What it says is what its storage has written, in the order put; what it computes is what it holds
TEST(header_says_what_is_written)
{
	Node n;
	n.hold(a1, 4);
	CHECK(n.first() == a1 && n.said(a1) == ended_through(a1, 0) && n.headers->said_top() == 0);
	n.write();				// the request itself
	CHECK(n.said(a1) == ended_through(a1, 0));
	n.write_all();				// its mark
	CHECK(n.said(a1) == Said({ a1, 4, false, 0 }) && n.headers->said_top() == 4);
	n.hear({ ended_through(a1, 1) });
	CHECK(!n.headers->first() && n.said(a1) == Said({ a1, 4, false, 0 }));
	n.write_all();
	CHECK(n.said(a1) == ended_through(a1, 1));
}

// Two rows of one request join to the smaller epoch, in whichever order they come
TEST(header_rows_join_to_the_smaller_epoch)
{
	for (const auto &[x, y] : { std::pair{ 4u, 7u }, std::pair{ 7u, 4u } }) {
		Node n;
		n.hold(a1, x);
		n.write_all();
		n.hear({ { a1, y, false, 0 } });
		n.write_all();
		CHECK(n.headers->first() == (Admission{ 4, a1 }) && n.said(a1).epoch == 4);
		n.start();
		CHECK(n.headers->first() == (Admission{ 4, a1 }) && n.headers->top() == 7);
	}
}

// The queue's first is of the smallest epoch, then of the smallest name, on every node: a row that comes before takes
// the place of the one computed, whose header stays, tokens and all, and is next. One below the row of a request
// computed is no less queued
TEST(header_first_by_epoch_then_name)
{
	Node n;
	n.hold(c1, 5);
	n.make(c1);
	n.write_all();
	n.hold(b1, 5);
	CHECK(n.first() == b1);
	n.hold(a1, 6);
	CHECK(n.first() == b1);
	CHECK(n.headers->queued() == (std::vector<Admission>{ { 5, b1 }, { 5, c1 }, { 6, a1 } }));
	for (int i = 0; i < n_gen; i++)
		n.make(b1);
	n.write_all();
	n.computes(c1);
	CHECK(n.first() == c1 && n.headers->tokens(c1) == 1 && n.headers->held(c1)->tokens == (std::map<int32_t, int32_t>{ { 0, token_of(c1, 0) } }) && n.has_log(c1));
	n.make(c1), n.make(c1);
	CHECK(n.first() == a1);
	n.write_all();
	n.hold(request_of(3, 1), 2);			// c1 and b1 computed, of greater epochs
	CHECK(n.first() == request_of(3, 1));
}

// A requester's request says that those before it ended, as it is heard of, before the request itself comes: the header
// and the logs of the one before go, the mark written first. What is heard of an earlier one from then on is nothing
TEST(header_a_later_request_ends_those_before)
{
	Node n;
	n.hold(a1, 1);
	n.make(a1);
	n.write_all();
	n.hear({ { a3, 9, false, 0 } });
	CHECK(!n.headers->first() && !n.has_log(a1) && !n.headers->holds(request_name(a1)));
	CHECK(n.store.asked.front().what == Store::Ask::What::mark && n.store.asked.front().mark == (RequestMark{ a2, 0, true, 9 }));
	n.write_all();
	CHECK(n.said(a1) == ended_through(a1, 2) && !n.stores_header(a1) && !n.store.logs.count({ a1, 1 }));
	n.hear({ { a2, 1, false, 0 }, { a1, 1, false, 0 } });
	CHECK(!n.headers->first() && n.store.asked.empty() && n.headers->lacking() == std::vector<RequestId>{ a3 });
	// a requester's own word says as much, and no row
	n.headers->hear_requester(b1, false);
	CHECK(n.headers->wants(b1) && n.headers->lacking().size() == 1);
	n.hold(b1, 10);
	n.headers->hear_requester(b1, true);
	CHECK(!n.headers->first() && !n.headers->wants(b1));
}

// That a request ended is kept of every requester, however many come after, and told on: no row heard late brings it back
TEST(header_ended_is_kept_of_every_requester)
{
	Node n, late;
	const int many = 200;
	for (int q = 0; q < many; q++) {
		n.hold(request_of(q, 1), (uint32_t)q + 1);
		n.hear({ ended_through(request_of(q, 1), 1) });
		n.write_all();
	}
	CHECK(n.store.logs.empty() && n.store.marks.last().size() == (size_t)many + 1);	// (one of the greatest epoch alone)
	CHECK(n.store.marks.lines() <= 2 * (size_t)many + 2, std::format("{} lines", n.store.marks.lines()));
	for (const bool restarted : { false, true }) {
		if (restarted)
			n.start();
		for (int q = 0; q < many; q++) {
			const RequestId r = request_of(q, 1);
			n.hold(r, 1);
			CHECK(!n.headers->first() && n.said(r) == ended_through(r, 1), std::format("requester {}", q));
			late.hold(r, 1);
			late.write_all();
			late.hear({ n.said(r) });
			CHECK(!late.headers->first());
		}
	}
}

// A row given is of the epoch after the greatest seen, heard of in a row, ended or alone, and kept through a restart
TEST(header_gives_the_next_epoch)
{
	Node n;
	CHECK(n.headers->give(a1) == 0);
	n.headers->hear_requester(a1, false);
	CHECK(n.headers->wants(a1) && n.headers->give(a1) == 0);	// the request itself is not here
	CHECK(n.put(a1) && !n.headers->wants(a1) && !n.headers->first() && n.store.asked.size() == 1);	// (it is put, and no mark)
	n.hear({}, 6);
	CHECK(n.headers->give(a1) == 7 && n.headers->give(a1) == 0 && n.first() == a1);
	n.hear({ { b1, 12, false, 0 } });
	n.hear({ ended_through(b1, 1) });
	n.write_all();
	n.hear({}, 20);
	CHECK(n.headers->said_top() == 12);
	n.write_all();
	CHECK(n.headers->said_top() == 20);
	n.start();
	CHECK(n.headers->said_top() == 20 && n.first() == a1);
	n.headers->hear_requester(c1, false);
	n.put(c1);
	CHECK(n.headers->give(c1) == 21);
}

// Every token held, a request is queued no more; every token written, its logs go, and its header is the storage's to
// give, whole, until it ends
TEST(header_computed)
{
	Node n;
	n.hold(a1, 1);
	CHECK(n.token(a1, 1));		// (they come in any order)
	CHECK(n.headers->tokens(a1) == 0 && n.headers->lacks_from(a1) == 0 && !n.token(a1, 1) && !n.token(a1, n_gen));
	CHECK(!n.headers->put(token_name(a1, 0), std::vector<char>(3)));
	n.make(a1);
	CHECK(n.headers->tokens(a1) == 2 && n.headers->lacks_from(a1) == 2 && n.first() == a1);
	n.write_all();
	n.make(a1);
	CHECK(!n.headers->first() && n.has_log(a1) && !n.headers->computed(a1));
	n.write_all();
	CHECK(!n.has_log(a1) && !n.store.logs.count({ a1, 1 }) && n.stores_header(a1) && n.headers->computed(a1));
	CHECK(n.said(a1) == Said({ a1, 1, false, n_gen }));
	n.start();
	CHECK(n.headers->computed(a1));
	for (const Name &name : { request_name(a1), token_name(a1, 0), token_name(a1, 2) }) {
		CHECK(n.headers->holds(name) && !n.headers->value(name) && n.headers->read(name, false) && n.headers->read(name, false));
		CHECK(n.store.read == std::vector<Name>{ name });	// once
		n.reads();
	}
	// (one it holds and cannot read: such a storage is trusted no more)
	CHECK(!n.headers->holds(token_name(a1, n_gen)) && !n.headers->read(token_name(a1, n_gen), false) && !n.headers->read_done(token_name(a1, 0), false, {}));
	CHECK(n.said(a1) == Said({ a1, 1, false, n_gen }) && !n.headers->first() && !n.put(a1));
	n.hold(a1, 1);
	CHECK(!n.headers->first());
	n.hear({ ended_through(a1, 1) });
	n.write_all();
	CHECK(!n.stores_header(a1) && !n.headers->holds(request_name(a1)) && !n.headers->computed(a1) && n.headers->read_done(token_name(a1, 0), false, {}));
}

// The bytes are the storage's: in memory are those of the one request computed, however many queue. Four hundred
// requesters' requests queue: the node holds the bytes of the one it computes and no more; a token of another goes to the
// storage alone, and counts; its turn come, what the storage has of it is read, and what comes meanwhile stays
TEST(header_memory_is_of_the_one_computed)
{
	Node n;
	n.hold(a1, 1);
	n.computes(a1);
	n.make(a1);
	n.write_all();
	const uint64_t one = n.headers->held_bytes();
	CHECK(one > body(a1).size() && one <= Headers::held_most(8, 0));
	for (int q = 1; q < 400; q++) {
		n.hold(request_of(q, 1), (uint32_t)q + 1);
		CHECK(n.headers->held_bytes() == one);
	}
	n.write_all();
	CHECK(n.headers->queued().size() == 400 && n.store.logs.size() == 401);	// (a header each, and the log of the one)
	CHECK(n.token(b1, 1) && n.token(b1, 0) && !n.headers->value(token_name(b1, 0)) && n.headers->held_bytes() == one);
	CHECK(n.headers->tokens(b1) == 2 && n.headers->take_came() == (std::vector<Name>{ request_name(a1), token_name(a1, 0) }));
	n.write_all();
	n.headers->compute(b1);
	CHECK(!n.headers->held(b1) && !n.headers->held(a1) && !n.headers->value(request_name(a1)) && n.headers->held_bytes() == 0);
	CHECK(n.store.read.size() == 3 && n.token(b1, 2) && n.headers->value(token_name(b1, 2)));
	n.reads();
	CHECK(n.headers->held(b1) && n.headers->held(b1)->tokens.size() == 3 && int_at(*n.headers->value(token_name(b1, 1)), 0) == token_of(b1, 1));
	CHECK(n.headers->take_came().size() == 4 && n.headers->take_came().empty());
	n.hear({ ended_through(b1, 1) });
	CHECK(!n.headers->held(b1) && n.headers->held_bytes() == 0);
}

// What changed is spoken of once, as it was written. To each node every request not ended has its turn, those to compute,
// those computed, and one whose request itself has not come; one that ends meanwhile leaves the turns of the others
TEST(header_turns)
{
	Node n;
	CHECK(n.headers->news() == -1 && n.headers->after(-1) == -1);
	n.hold(c1, 2);
	for (int i = 0; i < n_gen; i++)
		n.make(c1);
	const RequestId d1 = request_of(3, 1);
	n.hold(d1, 4);
	n.hold(b1, 3);
	n.write_all();
	const auto news = [&](int k) {
		std::vector<int32_t> out;
		for (int i = 0; i < k; i++)
			out.push_back(n.headers->news() - 100);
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
	n.hear({ ended_through(b1, 1), { a2, 9, false, 0 } });
	n.write_all();
	CHECK(news(3) == (std::vector<int32_t>{ 1, 0, -101 }) && n.said(a2) == ended_through(a2, 1));
	CHECK(turns(b1.requester, 6) == (std::vector<int32_t>{ 2, 0, 3, 2, 0, 3 }));
	n.hear({ ended_through(a2, 2), ended_through(c1, 1), ended_through(d1, 1) });
	n.write_all();
	CHECK(turns(d1.requester, 1) == std::vector<int32_t>{ -101 });
}

// Its process stops before any one of its storage's writes: what it said is so still, a row in the storage has the
// request itself there, and no header or log is left of a request it does not hold. It goes on from there to the same end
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
			const uint32_t top = n.headers->said_top();
			n.start();
			const auto still = [&](const Said &was) {
				const Said now = n.headers->said(was.request.requester);
				return now.request == was.request && now.epoch == was.epoch && now.ended == was.ended;
			};
			CHECK(still(a) && still(b) && n.headers->said_top() == top && n.headers->lacking().empty(), std::format("stopped at write {}", stop));
			n.write_all();
			for (const auto &[id, values] : n.store.logs)
				CHECK(n.headers->holds(request_name(id.request)), std::format("stopped at write {}: a log of stage {}", stop, id.stage));
			return writes;
		};
		n.hold(a1, 1);
		write_all();
		n.hold(a1, 1), n.hold(b1, 2);			// (and here: a1 may have gone unwritten)
		while (n.headers->tokens(a1) < n_gen)
			n.make(a1);
		n.make(b1);
		write_all();
		n.hear({ ended_through(b1, 1), { a2, 3, false, 0 } }, 5);
		n.put(a2);
		write_all();
		n.hold(a1, 1), n.hold(b1, 2), n.hold(a2, 3), n.hear({}, 5);	// (the others say it again)
		n.write_all();
		CHECK(n.headers->first() == (Admission{ 3, a2 }) && n.said(b1) == ended_through(b1, 1) && n.headers->said_top() == 5);
		CHECK(n.store.logs.size() == 1 && n.stores_header(a2), std::format("stopped at write {}", stop));
		return writes;
	};
	const int writes = run(-1);
	CHECK(writes > 15);
	for (int stop = 0; stop < writes; stop++)
		run(stop);
}

// Four nodes and three requesters of up to three requests each: any node gives a row, any two hear one another, all make
// tokens, processes stop, requesters end or go on to their next. At rest every node has the same queue and the same
// ends, a request its requester ended is held by none, and one not ended is computed; nothing ended comes back meanwhile
TEST(headers_at_random)
{
	for (uint32_t seed = 1; seed <= 300; seed++) {
		std::mt19937 rng(seed);
		const auto pick = [&](int n) { return (int)(rng() % (uint32_t)n); };
		std::vector<Node> nodes(4);
		std::vector<uint32_t> wants(3, 1);	// by requester: the request it wants
		std::vector<bool> has_all(3);
		// `to` hears what `from` says of the request it computes, of the requester whose turn it is, and of the one `to`
		// spoke of last
		std::map<Node *, int32_t> turn;
		std::map<std::pair<Node *, Node *>, int32_t> last;	// whom one spoke of to another before
		const auto speak = [&](Node &to, Node &from) {
			std::vector<Said> said;
			const std::optional<Admission> f = from.headers->first();
			for (const int32_t q : { f ? f->request.requester : -1, turn[&from], turn[&to] })
				if (q > 0)
					said.push_back(from.headers->said(q));
			to.headers->hear(said, from.headers->said_top());
			for (const RequestId &r : to.headers->lacking())
				if (from.headers->holds(request_name(r)))	// (read off its storage)
					to.put(r);
			if (const auto r = to.headers->first()) {	// its next token
				const int32_t have = to.headers->tokens(r->request);
				if (from.headers->holds(token_name(r->request, have)))
					to.token(r->request, have);
			}
		};
		const auto meet = [&](Node &a, Node &b) {
			for (const auto &[x, y] : { std::pair{ &a, &b }, std::pair{ &b, &a } })
				if ((turn[x] = x->headers->news()) < 0)
					turn[x] = last[{ x, y }] = x->headers->after(last[{ x, y }]);
			speak(a, b), speak(b, a);
		};
		const auto ended = [&](const RequestId &r) {
			const size_t q = (size_t)r.requester - 100;
			return r.number < wants[q] || (r.number == wants[q] && has_all[q]);
		};
		const auto act = [&](bool faults) {
			Node &n = nodes[(size_t)pick(4)];
			const int q = pick(3);
			const RequestId r = request_of(q, wants[(size_t)q]);
			switch (pick(faults ? 12 : 8)) {
			case 0: case 1: case 2: case 3:
				if (Node &m = nodes[(size_t)pick(4)]; &m != &n)
					meet(n, m);
				break;
			case 4: case 5:
				for (int i = pick(6); i > 0; i--)
					n.write();
				break;
			case 6:
				if (n.headers->first())
					n.make(n.headers->first()->request);
				break;
			case 7:			// the requester speaks to it, and is given a row
				n.headers->hear_requester(r, has_all[(size_t)q]);
				if (n.headers->wants(r))
					n.put(r);
				n.headers->give(r);
				break;
			case 8: case 9:
				n.start();
				break;
			case 10:
				if (n.headers->tokens(r) == n_gen)
					has_all[(size_t)q] = true;
				break;
			case 11:
				if (wants[(size_t)q] < 3 && pick(4) == 0) {
					wants[(size_t)q]++;
					has_all[(size_t)q] = false;
				}
				break;
			}
			// what a node let go of as ended, or never held, it does not take up again: it queues nothing ended
			// that it has written so
			for (const Node &x : nodes)
				for (const Admission &a : x.headers->queued())
					CHECK(a.request.number > x.headers->said(a.request.requester).request.number || !x.headers->said(a.request.requester).ended,
					      std::format("seed {}: {} is back", seed, a.request.str()));
		};
		for (int i = 0; i < 400; i++)
			act(true);
		// no fault more, and every requester says what it wants, or has, until every node knows
		for (int round = 0; round < 200; round++) {
			for (int q = 0; q < 3; q++) {
				const RequestId r = request_of(q, wants[(size_t)q]);
				Node &n = nodes[0];
				n.headers->hear_requester(r, has_all[(size_t)q]);
				if (n.headers->wants(r))
					n.put(r);
				n.headers->give(r);
			}
			for (size_t x = 0; x < 4; x++)
				for (size_t y = x + 1; y < 4; y++)
					meet(nodes[x], nodes[y]);
			for (Node &n : nodes) {
				if (n.headers->first() && pick(2))
					n.make(n.headers->first()->request);
				n.write_all();
			}
		}
		for (Node &n : nodes) {
			CHECK(!n.headers->first() && n.headers->lacking().empty(), std::format("seed {}", seed));
			for (int q = 0; q < 3; q++) {
				const RequestId r = request_of(q, wants[(size_t)q]);
				const Said s = n.said(r);
				CHECK(ended(r) ? s == ended_through(r, r.number) || s.request.number < r.number : s.request == r && s.tokens == n_gen && s.epoch == nodes[0].said(r).epoch,
				      std::format("seed {}: requester {}'s request {}", seed, q, r.number));
			}
			for (const auto &[id, values] : n.store.logs)
				CHECK(of_header(id) && !ended(id.request), std::format("seed {}: a log of {} is left", seed, id.request.str()));
			CHECK(n.headers->said_top() == nodes[0].headers->said_top());
		}
	}
}
