// Tests of a step's rows of the tables: pulled of a node that holds them, on a node that does not, and given
// (protocol/node/delivery/table_rows.h)
#include "tests/protocol/harness.h"

using namespace protocol;

namespace {

// 2 stages of one shard, 4 nodes each storing its home (node n: shard n mod 2). Node `at`, of the other stage, has its
// own shard's weights in its storage too (pulled once) and is put on it: it holds none of that stage's tables (its
// storage holds them only with a shard of the stage by the layout: Layout::holds_tables), which the stage's two other
// nodes hold. Its records say the holders it hears are there
struct Moved {
	Layout layout = ring_layout(2, 1, 4, 1);
	Settings set = settings_for_tests();
	FakeIo io;
	std::unique_ptr<TestNode> n;
	int g;				// the stage it is put on, which reads tables
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	Request q;

	explicit Moved(int g_ = 0, std::vector<int> holders = {}) : g(g_)
	{
		layout.table_stages = { g };
		const int at = 1 - g;	// of the other stage
		if (holders.empty())
			holders = { g, g + 2 };
		n = std::make_unique<TestNode>(layout, default_link, set, at, io);
		n->start(1 * S, 1, { 0, 1 });
		n->loaded(1 * S + 1, n->assignment().load_epoch(), true);
		for (int x : holders)
			heard(x);
		n->message(next(), assign_msg(g, n->assignment().version(), layout.N, {}));
		n->loaded(next(), n->assignment().load_epoch(), true);
		q.n_gen = 4;
		q.chunk_len = set.chunk_len;	// 8: three chunks, then the tokens generated
		for (int i = 0; i < 20; i++)
			q.prompt.push_back(100 + i);
		q.tokens = { 70, 71 };		// the first two generated, which the coordinator has
	}
	uint64_t next() { return t = std::max(t, io.now) + 1; }
	void heard(int x)	// node x's record: on its home shard, ready
	{
		NodeRecord r;
		r.shard = x % 2;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		n->message(next(), record_msg(r, x));
	}
	void request() { n->message(next(), request_msg(q, make_attempt(1, -1), 8)); }
	void tick(uint64_t at)
	{
		t = std::max(t, at);
		n->tick(next());
	}
	const NodeRequest &c() const { return n->requests().at(1).request; }
	// the rows asked since the last look: to whom, and what
	std::vector<std::pair<int, RowsAsk>> asks()
	{
		io.settle();
		std::vector<std::pair<int, RowsAsk>> out;
		for (const auto &[x, m] : io.sent())
			if (m.h.type == MsgKind::rows_ask) {
				RowsAsk a;
				CHECK(decode(m, a) && m.h.request_id == 1);
				out.push_back({ x, std::move(a) });
			}
		io.forget_sent();
		return out;
	}
	// step i's rows from node x, in pieces (those w wants)
	void rows(int x, int32_t i, const std::vector<char> &bytes, const PullItem *w = nullptr)
	{
		Msg h = make_msg(MsgKind::rows, 1, 0, 0, 0);
		encode(h.h, BulkHeader{ ValueName{ v_rows, 0, g, i } });
		h.h.src = x;
		for (Msg &p : pieces_of(h.h, bytes, default_link.piece_max(), w))
			n->message(next(), std::move(p));
	}
	void none(int x, int32_t i, int32_t why, uint32_t wait_ms = 0)
	{
		Msg m = make_msg(MsgKind::rows, 1, 0, 0, 0);
		encode(m, NotGiven{ ValueName{ v_rows, 0, g, i }, why, wait_ms });
		m.h.src = x;
		n->message(next(), std::move(m));
	}
};

PullItem first_pieces(int32_t i, int count, int k)	// pieces [0, k) of step i's rows, of count
{
	PullItem w;
	w.name = ValueName{ v_rows, 0, 0, i };
	w.how = PullMode::these;
	w.count = (uint16_t)count;
	w.pieces.assign((size_t)(k + 7) / 8, 0);
	for (int j = 0; j < k; j++)
		w.pieces[(size_t)j / 8] |= (uint8_t)(1u << (j % 8));
	return w;
}

}	// namespace

// A node on a stage that reads tables it does not hold begins a step with its rows, had of a node that holds them: asked
// of one of them with the step's tokens and the tokens before them its rows are of (ComputeSide::rows_history: two;
// from the prompt's start, none; past the prompt, those generated), the step not begun until they are whole, then begun
// with them
TEST(rows_with_the_step)
{
	Moved p;
	p.request();
	auto token_at = [&](int32_t at) { return at < 20 ? p.q.prompt[(size_t)at] : p.q.tokens[(size_t)(at - 20)]; };
	for (int32_t i = 0; i < 5; i++) {	// three chunks, two tokens
		const auto a = p.asks();
		const int32_t pos = p.c().shape().pos(i), T = p.c().shape().T(i);
		std::vector<int32_t> want;
		for (int32_t at = std::max(0, pos - 2); at < pos + T; at++)
			want.push_back(token_at(at));
		std::string seen;
		for (const auto &[x, w] : a)
			seen += std::format(" to {}, step {}, T {}, {} tokens", x, w.what.name.step, w.T, w.tokens.size());
		CHECK(p.io.jobs.size() == (size_t)i && a.size() == 1 && (a[0].first == 0 || a[0].first == 2), std::format("step {}:{}", i, seen));
		CHECK(a[0].second.what.name == (ValueName{ v_rows, 0, 0, i }) && a[0].second.what.how == PullMode::all && a[0].second.T == T &&
		      a[0].second.tokens == want);
		const std::vector<char> rows(3000, (char)('a' + i));
		p.rows(a[0].first, i, rows);
		CHECK(p.io.jobs.size() == (size_t)i + 1 && p.io.job_rows.back() == rows && p.n->counts().rows_pulled == (uint64_t)i + 1);
		step_done(*p.n, p.next(), 1, p.c().kv_cache().version(), i);
		p.n->message(p.next(), poll_msg(1, make_attempt(1, -1), -1, i, {}, p.layout.coordinator_of(0)));	// the last stage as far
	}
}

// The generated tokens before a step that its rows are of are the node's to hold, and no input of the protocol's: a node
// that took a KV cache further on (catching up) never had the tokens of the steps it passed as inputs, and a push of
// one may not come. The step waits for them, asked as its input is, and its rows are asked once they are here. The node,
// waiting for step 3's input (token 2), takes node 2's KV cache after step 4 and is given token 4: step 5's rows are of
// tokens 2 and 3 besides
TEST(rows_history_asked)
{
	Moved p;
	p.q.tokens.clear();	// the request alone: no token generated yet
	p.request();
	for (int32_t i = 0; i < 3; i++) {	// the prompt's three chunks
		const auto a = p.asks();
		CHECK(a.size() == 1 && a[0].second.what.name.step == i);
		p.rows(a[0].first, i, std::vector<char>(3000, (char)('a' + i)));
		step_done(*p.n, p.next(), 1, p.c().kv_cache().version(), i);
		p.n->message(p.next(), poll_msg(1, make_attempt(1, -1), -1, i, {}, p.layout.coordinator_of(0)));	// the last stage as far
	}
	CHECK(p.io.jobs.size() == 3 && p.c().kv_cache().done() == 2);
	NodeRecord r;	// node 2, of its shard, has done step 4
	r.shard = 0;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = ++p.counter;
	r.requests = { RequestStatus{ 1, make_attempt(1, -1), 4, true } };
	p.n->message(p.next(), record_msg(r, 2));
	p.tick(p.c().kv_cache().went_on_at() + ms_ns(p.set.poll_ms));
	p.io.settle();
	int asked = 0;
	for (const auto &[x, m] : p.io.sent())
		asked += m.h.type == MsgKind::kv_cache_ask && x == 2;
	CHECK(asked == 1, std::format("waits for {} values; the KV cache asked {} times", p.c().wait().values().size(), asked));
	p.n->message(p.next(), kv_cache_from(2, 0, make_attempt(1, -1), 4, Snapshot{ 3, p.c().shape().last(), 22, {} }));
	CHECK(p.c().kv_cache().done() == 4);
	auto token = [&](int32_t step, int32_t value) {	// of the last stage's node 3
		Msg m = make_msg(MsgKind::value, 1, 0, step, 1);
		name_value(m.h, ValueName{ v_token, 0, 0, step });
		m.h.attempt = make_attempt(1, -1);
		m.h.aux2 = 1;
		m.h.src = 3;
		m.data.resize(4);
		memcpy(m.data.data(), &value, 4);
		p.n->message(p.next(), std::move(m));
	};
	p.n->message(p.next(), poll_msg(1, make_attempt(1, -1), -1, 4, {}, p.layout.coordinator_of(0)));
	token(4, 74);
	p.io.forget_sent();
	p.tick(p.t + ms_ns(p.set.poll_ms));
	p.io.settle();
	std::set<int32_t> pulled;
	for (const auto &[x, m] : p.io.sent()) {
		std::vector<ValueName> names;
		if (m.h.type == MsgKind::pull && pulled_names(m, names))
			for (const ValueName &nm : names)
				if (nm.kind == v_token)
					pulled.insert(nm.step);
	}
	CHECK(p.asks().empty() && p.io.jobs.size() == 3 && p.c().wait().waits_for(ValueName{ v_token, 0, 0, 2 }) &&
	      p.c().wait().waits_for(ValueName{ v_token, 0, 0, 3 }) && pulled.count(2) && pulled.count(3),
	      std::format("jobs {}, waits for {} values, tokens pulled {}", p.io.jobs.size(), p.c().wait().values().size(), pulled.size()));
	token(2, 72);
	token(3, 73);
	const auto a = p.asks();
	CHECK(a.size() == 1 && a[0].second.what.name == (ValueName{ v_rows, 0, 0, 5 }) && a[0].second.tokens == (std::vector<int32_t>{ 72, 73, 74 }));
	p.rows(a[0].first, 5, std::vector<char>(3000, 'f'));
	CHECK(p.io.jobs.size() == 4);
	CHECK(!p.io.logged("WRONG"));
}

// A holder that gives none (it does not hold the tables) has the rows asked of the next at once; one that sends nothing
// for ask_after_ms from the ask, or from the time it told it gives them in its turn, has them asked of the next (once
// every one was, the first again); one that sent some of them, then nothing for missing_timeout_ms and its answer's time,
// is asked the rest, by piece
TEST(rows_asked_of_another)
{
	Moved p;
	p.request();
	auto a = p.asks();
	CHECK(a.size() == 1);
	const int first = a[0].first, other = first == 0 ? 2 : 0;
	p.none(first, 0, not_stored);
	a = p.asks();
	CHECK(a.size() == 1 && a[0].first == other && a[0].second.what.how == PullMode::all);
	p.none(other, 0, queued, 2000);	// in its turn, in about 2 s: waited for, not asked of another meanwhile
	const uint64_t told = p.t + ms_ns(2000);
	p.tick(p.t + ms_ns(p.set.ask_after_ms) + 1);
	CHECK(p.asks().empty());
	p.tick(told + ms_ns(p.set.ask_after_ms) + 1);
	a = p.asks();
	CHECK(a.size() == 1 && a[0].first == first);
	const std::vector<char> rows(5000, 'r');
	const int count = (int)pieces_in(rows.size(), default_link.piece_max());
	const PullItem two = first_pieces(0, count, 2);
	p.rows(first, 0, rows, &two);
	p.tick(p.t + ms_ns(p.set.missing_timeout_ms) + 2 * ms_ns(p.set.trip_ms) + 1);
	a = p.asks();
	CHECK(a.size() == 1 && a[0].first == first && a[0].second.what.how == PullMode::these && !a[0].second.what.wants(1) &&
	      a[0].second.what.wants(2) && a[0].second.what.wants(count - 1) && p.io.jobs.empty());
	p.rows(first, 0, rows, &a[0].second.what);
	CHECK(p.io.jobs.size() == 1 && p.io.job_rows.back() == rows);
}

// No node that holds the tables is there: none is asked, and after failure_timeout_ms the node goes back to its home
// shard, as when a load fails (the shard cannot be computed here). Its coordinator polls meanwhile (silent, the node
// could take its role over: node 3, on its home shard, is there by what it heard of it)
TEST(rows_not_had)
{
	Moved p(0, { 3 });	// a node of the other stage heard; none of those that hold the tables
	p.request();
	CHECK(p.asks().empty() && p.io.jobs.empty() && p.n->assignment().shard() == 0);
	p.tick(p.t + ms_ns(p.set.failure_timeout_ms) / 2);
	const uint64_t then = p.t + ms_ns(p.set.failure_timeout_ms) + 1;
	p.t = then - 2;
	p.n->message(p.next(), poll_msg(1, make_attempt(1, -1), -1, -1, {}, p.layout.N));	// device 0's coordinator
	p.tick(then);
	CHECK(p.n->assignment().shard() == 1 && p.io.logged("could not load shard 0"),
	      std::format("on shard {} at {} ns, ready {:d}, the load failed {:d}", p.n->assignment().shard(), p.t, p.n->assignment().ready(),
			  p.io.logged("could not load shard 0")));
}

// On a stage after the first, a step's input (what the stage before handed on, which carries its tokens) is left where it
// is while the step's rows are not here: it is taken as the step begins, with them
TEST(rows_input_stays)
{
	Moved p(1);	// node 0 on stage 1, which reads tables (nodes 1 and 3 hold them)
	FakeIo io2;	// node 2, of stage 0, computes step 0 and hands it on
	TestNode a(p.layout, default_link, p.set, 2, io2);
	a.start(1 * S, 1, p.layout.stores[2]);
	a.loaded(1 * S + 1, a.assignment().load_epoch(), true);
	NodeRecord r0;	// node 0's record: ready on shard 1, whose nodes take what stage 0 hands on
	r0.shard = 1;
	r0.ready = true;
	r0.version = 1u << 20;
	r0.counter = 1;
	a.message(p.next(), record_msg(r0, 0));
	a.message(p.next(), request_msg(p.q, make_attempt(1, -1), 8));
	p.request();
	CHECK(io2.jobs.size() == 1 && p.io.jobs.empty());
	const NodeRequest &ca = a.requests().at(1).request;
	step_done(a, p.next(), 1, ca.kv_cache().version(), 0);
	io2.settle();
	const ValueName in = *ValueRoles(p.layout, 1).handed_in(0);
	std::optional<Msg> v;
	for (const auto &[x, m] : io2.sent())
		if (m.h.type == MsgKind::value && name_of(m.h) == in)
			v = m;
	CHECK(v.has_value());
	p.n->message(p.next(), Msg(*v));
	const auto asked = p.asks();
	CHECK(asked.size() == 1 && asked[0].second.what.name == (ValueName{ v_rows, 0, 1, 0 }) && p.io.jobs.empty() &&
	      p.c().values().has(in));
	const std::vector<char> rows(2000, 'r');
	p.rows(asked[0].first, 0, rows);
	CHECK(p.io.jobs.size() == 1 && p.io.job_rows.back() == rows && !p.c().values().has(in));
}

// Giving: a step's rows asked of a node that holds the tables of that stage (by the layout) are read of its storage
// (NodeStorage::rows_read: the step's, with their history), at most rows_reads_most at once; one more asked waits its
// turn, told so (queued), and is read as soon as a read ends, not asked again; rows of a stage whose tables it does not
// hold, word that it holds none (not_stored). Read, they are given in pieces, those asked
TEST(rows_given)
{
	Layout layout = ring_layout(2, 1, 4, 1);	// stage 0 reads the tables: node 0 holds them
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode g(layout, default_link, set, 0, io);
	g.start(1 * S, 1, layout.stores[0]);
	g.loaded(1 * S + 1, g.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	const int count = 3;
	const std::vector<char> rows(2 * (size_t)default_link.piece_max() + 10, 'r');
	auto ask = [&](int from, int stage, int32_t i, const PullItem *w = nullptr) {
		RowsAsk a;
		a.what.name = ValueName{ v_rows, 0, stage, i };
		a.what.how = PullMode::all;
		if (w)
			a.what = *w;
		a.T = 1;
		a.tokens = { 7, 8, 9 };
		Msg m = make_msg(MsgKind::rows_ask, 1, 0, 0, 0);
		encode(m, a);
		m.h.src = from;
		g.message(t = std::max(t, io.now) + 1, std::move(m));
	};
	const PullItem two = first_pieces(4, count, 2);
	ask(1, 0, 4, &two);
	ask(3, 0, 5);
	ask(1, 0, 6);	// a third: its turn waited for
	ask(1, 1, 4);	// of stage 1, whose tables it does not hold
	CHECK(io.rows_reads.size() == 2 && std::get<0>(io.rows_reads[0]) == 1 && std::get<1>(io.rows_reads[0]) == 0 &&
	      std::get<2>(io.rows_reads[0]) == 4 && std::get<3>(io.rows_reads[0]) == 1 &&
	      std::get<4>(io.rows_reads[0]) == (std::vector<int32_t>{ 7, 8, 9 }));
	io.settle();
	std::map<std::pair<int, int>, int32_t> why;	// by (stage, step): the word given
	for (const auto &[x, m] : io.sent())
		if (NotGiven none; m.h.type == MsgKind::rows && decode(m, none))
			why[{ none.name.at, none.name.step }] = none.why;
	CHECK(why == (std::map<std::pair<int, int>, int32_t>{ { { 0, 6 }, queued }, { { 1, 4 }, not_stored } }));
	io.forget_sent();
	g.rows_read_done(t = std::max(t, io.now) + 1, 1, 0, 4, true, std::vector<char>(rows));
	io.settle();
	std::set<int> given;
	for (const auto &[x, m] : io.sent())
		if (m.h.type == MsgKind::rows && !m.data.empty()) {
			CHECK(x == 1 && bulk_header(m.h).name == (ValueName{ v_rows, 0, 0, 4 }) && (int)(m.h.part >> 16) == count);
			given.insert((int)(m.h.part & 0xffff));
		}
	CHECK(given == (std::set<int>{ 0, 1 }) && g.counts().rows_read == 1);
	CHECK(io.rows_reads.size() == 3 && std::get<2>(io.rows_reads.back()) == 6);	// one read ended: the one waiting read
}
