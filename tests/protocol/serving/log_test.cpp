// Tests of a request's logs (protocol/serving/log.h): which values a stage's log holds, the one list of a log (put,
// how far it is put, dropped), and a node's logs.
#include <algorithm>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/reduce.h"
#include "protocol/serving/log.h"
#include "protocol/serving/logs_exchange.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 }, r2{ 9, 2 };

// what a log asked of its storage
struct Store : NodeStorage {
	std::vector<std::pair<LogId, Name>> put, read;
	std::vector<LogId> dropped;
	void log_put(const LogId &id, const Name &n, std::shared_ptr<const std::vector<char>>) override { put.emplace_back(id, n); }
	void log_read(const LogId &id, const Name &n, bool) override { read.emplace_back(id, n); }
	void log_drop(const LogId &id) override { dropped.push_back(id); }
};

std::shared_ptr<const std::vector<char>> bytes(char c) { return std::make_shared<const std::vector<char>>(4, c); }

// three stages of three shards; a step waits at two all-reduces on stage 0, one on stage 1, none on stage 2 but the head's
Terms terms_on(const Layout &l)
{
	Terms t;
	t.model = ModelShape(l.G);
	const int rounds[] = { 2, 1, 0 };
	for (int g = 0; g < l.G; g++) {
		t.model.stages[(size_t)g].allreduces.resize((size_t)rounds[g]);
		t.model.stages[(size_t)g].shard_bytes = t.range_bytes;
		t.model.stages[(size_t)g].tables_bytes = l.reads_tables(g) ? t.range_bytes : 0;
	}
	return t;
}

}	// namespace

// A stage's log holds what its steps take of others and what they make: of stage 0 a node that takes its rows, the sums
// of its two all-reduces, what it hands on and its own part of the handoff; of stage 1 what stage 0 hands on and its
// handoff's sum besides; of the last stage, at a step that gives a token, the head's sum, and what it hands on to the
// head. Never the request, a token, a part of another all-reduce or of another shard, a slice; nor a value of another stage
TEST(log_holds_a_steps_values)
{
	const Layout three = block_layout(3, 3, 22, 3);
	const Graph g(three, terms_on(three));
	const RequestSteps steps(20, 8, 4);	// 3 prompt steps (M = 3), 6 steps in all; tokens from step 2 on
	CHECK(logged_of(three, 1, g.recipe(r1, steps, 1, 21, {}, 1)) ==
	      (std::vector<Name>{ rows_name(r1, 0, 1), sum_name(r1, 0, 0, 1), sum_name(r1, 0, 1, 1), handed_name(r1, 0, 1), part_name(r1, 1, handoff_round, 1) }));
	CHECK(logged_of(three, 1, g.recipe(r1, steps, 1, 1, {}, 3)).size() == 4);	// its own tables; the token it begins with
	CHECK(logged_of(three, 4, g.recipe(r1, steps, 4, 4, {}, 1)) ==
	      (std::vector<Name>{ handed_name(r1, 0, 1), sum_name(r1, 0, handoff_round, 1), sum_name(r1, 1, 0, 1), handed_name(r1, 1, 1),
				  part_name(r1, 4, handoff_round, 1) }));
	CHECK(logged_of(three, 7, g.recipe(r1, steps, 7, 7, {}, 1)) == (std::vector<Name>{ handed_name(r1, 1, 1), sum_name(r1, 1, handoff_round, 1) }));
	CHECK(logged_of(three, 7, g.recipe(r1, steps, 7, 7, {}, 2)) ==
	      (std::vector<Name>{ handed_name(r1, 1, 2), sum_name(r1, 1, handoff_round, 2), sum_name(r1, 2, head_round, 2), handed_name(r1, 2, 2) }));
	for (const Name &n : { request_name(r1), token_name(r1, 2), part_name(r1, 1, 0, 1), part_name(r1, 2, handoff_round, 1), slice_name(sum_name(r1, 0, 0, 1), 1),
			       slice_name(part_name(r1, 1, handoff_round, 1), 1), handed_name(r1, 1, 1), sum_name(r1, 0, handoff_round, 1),
			       sum_name(r1, 1, 0, 1), rows_name(r1, 1, 1) })
		CHECK(!logged(three, 1, n), n.str());
}

// What a record says a node holds of its stage's log (Graph::holds: by logged, of a name alone) is what the log is put
// (logged_of: of the step's recipe, which its reach counts): of the names any node's step takes, waits for or gives,
// each that logged says is a shard's log's is in that shard's recipe of the step. The tables' rows aside, which no
// record says are held. On each shard, at a step of the prompt and at one that gives a token; with shards that hand on
// to the next stage and add the head's parts, and with one shard a stage
TEST(log_holds_no_more_than_the_recipes_give)
{
	for (const Layout &l : { block_layout(3, 3, 22, 3), block_layout(3, 1, 5, 1) }) {
		const Graph g(l, terms_on(l));
		const RequestSteps steps(20, 8, 4);
		for (int32_t i : { 0, 1, 2, 4 }) {
			std::set<Name> used;	// by any node, on any shard, at step i
			std::map<int32_t, std::vector<Name>> put;	// by shard: what its log is put
			for (int32_t q = 0; q < l.S; q++) {
				const Recipe r = g.recipe(r1, steps, q, l.N - 1, {}, i);	// (a node that takes its rows of another)
				for (const std::optional<Name> &n : { r.input, r.rows })
					if (n)
						used.insert(*n);
				for (const Round &a : r.rounds) {
					used.insert(a.sum);
					used.insert(a.parts.begin(), a.parts.end());
					used.insert(a.gathered.begin(), a.gathered.end());
				}
				used.insert(r.gives.begin(), r.gives.end());
				put[q] = logged_of(l, q, r);
			}
			CHECK(used.size() > (size_t)l.S);
			for (int32_t q = 0; q < l.S; q++)
				for (const Name &n : used)
					if (n.kind != Kind::rows && logged(l, q, n))
						CHECK(std::find(put[q].begin(), put[q].end(), n) != put[q].end(), std::format("shard {} step {}: {}", q, i, n.str()));
		}
	}
}

// A value put is put to the storage once, whatever comes again, and is the log's from then, written or not; through a
// step once every step's values from the first on are put, a step at a time; found as the process starts; dropped whole
TEST(log_lists_what_is_put)
{
	Store store;
	const LogId id{ r1, 1 };
	Log log(id);
	const Name a0 = handed_name(r1, 0, 0), b0 = sum_name(r1, 1, 0, 0), a1 = handed_name(r1, 0, 1), b1 = sum_name(r1, 1, 0, 1);
	const Cell cell{ {}, [&](int32_t i) -> std::optional<std::vector<Name>> {
				if (i > 1)
					return std::nullopt;
				return std::vector<Name>{ handed_name(r1, 0, i), sum_name(r1, 1, 0, i) };
			} };
	log.put(a0, bytes('a'), store);
	log.put(a0, bytes('a'), store);
	CHECK(store.put.size() == 1 && store.put[0].first == id && store.put[0].second == a0);
	CHECK(log.puts(a0) && log.has(a0) && log.to(4, cell).shared == EMPTY && log.putting_bytes() == 4);
	log.put(b0, bytes('b'), store);
	CHECK(log.to(4, cell).shared == 0 && log.putting_bytes() == 8);	// put, though not written
	log.wrote(a0);
	CHECK(log.has(a0) && !log.puts(a0) && log.putting_bytes() == 4);
	log.put(a0, bytes('a'), store);		// written: not again
	log.wrote(b1);				// not put by this list: nothing
	CHECK(store.put.size() == 2 && !log.has(b1) && log.putting_bytes() == 4);
	log.put(b1, bytes('d'), store);
	CHECK(log.to(4, cell).shared == 0);		// step 1 lacks a1
	log.put(a1, bytes('c'), store);
	CHECK(log.to(4, cell).shared == 1 && log.has(a0) && log.has(b1));
	log.drop(store);
	CHECK(store.dropped == std::vector<LogId>{ id } && !log.has(a0) && log.putting().empty() && log.to(4, cell).shared == EMPTY);
	Log again(id);
	again.found({ a0, b0, a1 });
	CHECK(again.has(a1) && !again.has(b1) && again.to(4, cell).shared == 0);
	again.put(b0, bytes('b'), store);
	CHECK(store.put.size() == 4);
}

// What the log is past it holds by the steps' cells as they were: a name a step's cell had not is not held, whatever
// step comes after. A shard's own part of the handoff is held of that shard alone: a node on another shard of the
// stage since holds none of its own of the steps before
TEST(log_holds_by_the_cells_as_they_were)
{
	Store store;
	Log log(LogId{ r1, 0 });
	bool rows = true;	// the cell of step i (of 0..3) on shard q: what it hands on, its own part of the handoff, and its rows while it takes them
	int32_t q = 1;
	const auto names = [&](int32_t i) -> std::optional<std::vector<Name>> {
		if (i > 3)
			return std::nullopt;
		std::vector<Name> out{ handed_name(r1, 0, i), part_name(r1, q, handoff_round, i) };
		if (rows)
			out.push_back(rows_name(r1, 0, i));
		return out;
	};
	const auto cell = [&] { return Cell{ { q, rows }, names }; };
	for (int32_t i = 0; i < 2; i++)
		for (const Name &n : *names(i))
			log.put(n, bytes('a'), store);
	CHECK(log.to(1, cell()) == (LogTo{ 1, 1 }));		// step 2 lacks what it hands on, its part and its rows
	rows = false;	// its storage holds the tables from step 2 on
	for (int32_t i = 2; i < 4; i++)
		for (const Name &n : *names(i))
			log.put(n, bytes('a'), store);
	CHECK(log.to(1, cell()) == (LogTo{ 3, 3 }) && log.has(rows_name(r1, 0, 1)) && !log.has(rows_name(r1, 0, 2)) && !log.has(rows_name(r1, 0, 3)));
	q = 2;	// on shard 2: none of shard 2's parts
	CHECK(log.to(2, cell()) == (LogTo{ 3, EMPTY }) && !log.has(part_name(r1, 2, handoff_round, 0)) && log.has(part_name(r1, 1, handoff_round, 0)));
	CHECK(log.shards() == std::vector<int32_t>{ 1 });
	q = 1;
	CHECK(log.to(1, cell()) == (LogTo{ 3, 3 }));
}

// What a stage's nodes log alike and a shard's parts are counted each for itself: a log filled of its stage's says how
// far it is filled, no part of its own there yet; the parts come as the steps are computed, the first missing the
// last counted; and neither waits for the other
TEST(log_counts_the_shared_and_the_parts_apart)
{
	Store store;
	Log log(LogId{ r1, 0 });
	const Cell cell{ {}, [&](int32_t i) -> std::optional<std::vector<Name>> {
				return i > 5 ? std::nullopt : std::optional(std::vector<Name>{ handed_name(r1, 0, i), part_name(r1, 1, handoff_round, i) });
			} };
	for (int32_t i = 0; i < 4; i++)
		log.put(handed_name(r1, 0, i), bytes('a'), store);
	CHECK(log.to(1, cell) == (LogTo{ 3, EMPTY }));
	log.put(part_name(r1, 1, handoff_round, 1), bytes('a'), store);
	CHECK(log.to(1, cell) == (LogTo{ 3, EMPTY }));
	log.put(part_name(r1, 1, handoff_round, 0), bytes('a'), store);
	CHECK(log.to(1, cell) == (LogTo{ 3, 1 }) && log.to(0, cell) == (LogTo{ 3, EMPTY }));
	for (int32_t i = 2; i < 5; i++)
		log.put(part_name(r1, 1, handoff_round, i), bytes('a'), store);
	CHECK(log.to(1, cell) == (LogTo{ 3, 4 }));
}

// A name a step was found to lack is waited for as the step's cell was then: of another cell, one with no rows to take, the
// step may be whole without it
TEST(log_looks_again_once_the_cell_is_another)
{
	Store store;
	Log log(LogId{ r1, 0 });
	const auto cell = [&](bool rows) {
		return Cell{ { 0, rows }, [rows](int32_t i) -> std::optional<std::vector<Name>> {
				    if (i > 0)
					    return std::nullopt;
				    return rows ? std::vector<Name>{ rows_name(r1, 0, i), handed_name(r1, 0, i) } : std::vector<Name>{ handed_name(r1, 0, i) };
			    } };
	};
	log.put(handed_name(r1, 0, 0), bytes('a'), store);
	CHECK(log.to(0, cell(true)).shared == EMPTY && log.to(0, cell(true)).shared == EMPTY);
	CHECK(log.to(0, cell(false)).shared == 0);
}

// How far a log is put is asked at the cost of the steps it moves on, however long the request: of a stage that hands
// nothing on, with no part of a shard's own at any step, no step past the first not put is looked at; and that one not
// again until what it was found to lack is put
TEST(log_moves_on_a_step_at_a_time)
{
	Store store;
	Log log(LogId{ r1, 2 });
	int asked = 0;
	const Cell cell{ {}, [&](int32_t i) -> std::optional<std::vector<Name>> {
				asked++;
				return i < 2000 ? std::optional(std::vector<Name>{ handed_name(r1, 1, i) }) : std::nullopt;
			} };
	CHECK(log.to(7, cell).shared == EMPTY && asked <= 2);
	log.put(handed_name(r1, 1, 0), bytes('a'), store);
	log.put(handed_name(r1, 1, 1), bytes('a'), store);
	asked = 0;
	CHECK(log.to(7, cell).shared == 1 && asked <= 3, std::format("{} cells asked", asked));	// (the two steps, and the next)
	asked = 0;
	log.put(handed_name(r1, 1, 3), bytes('a'), store);
	CHECK(log.to(7, cell).shared == 1 && asked == 0);
	log.put(handed_name(r1, 1, 2), bytes('a'), store);
	CHECK(log.to(7, cell).shared == 3);
}

// A node's logs: found as the process starts, or begun as a value comes to be held; a lane told their request is over
// drops each of its stages' and no other request's. The log a value is in, written or being written, of any stage; the
// bytes put and not written, of all of them. A value read off the storage once at a time, and none that no log holds.
// One its log holds that could not be read is said so, and the log is as it was (what becomes of the storage is the
// node's to say); one not read of a log dropped meanwhile is nothing
TEST(logs_of_a_node)
{
	Store store;
	Logs logs;
	logs.found({ StoredLog{ LogId{ r1, 0 }, { handed_name(r1, 0, 0) } }, StoredLog{ LogId{ r1, 2 }, {} }, StoredLog{ LogId{ r2, 1 }, {} } });
	CHECK(logs.all().size() == 3 && logs.find(LogId{ r1, 0 }) && logs.find(LogId{ r1, 0 })->has(handed_name(r1, 0, 0)) && !logs.find(LogId{ r1, 1 }));
	CHECK(!logs.find(LogId{ r1, 0 })->empty() && logs.find(LogId{ r1, 0 })->shards().empty() && logs.find(LogId{ r1, 2 })->empty());
	logs.of(LogId{ r1, 1 }).put(handed_name(r1, 0, 1), bytes('x'), store);
	logs.of(LogId{ r2, 1 }).put(handed_name(r2, 0, 1), bytes('y'), store);
	CHECK(logs.all().size() == 4 && logs.putting_bytes() == 8);
	// the one a value came to last first; one that comes again to an earlier one makes it the first
	CHECK(logs.latest().size() == 4 && logs.latest()[0] == logs.find(LogId{ r2, 1 }) && logs.latest()[1] == logs.find(LogId{ r1, 1 }));
	logs.of(LogId{ r1, 0 }).put(handed_name(r1, 0, 0), bytes('z'), store);
	CHECK(logs.latest()[0] == logs.find(LogId{ r1, 0 }) && logs.latest()[1] == logs.find(LogId{ r2, 1 }) && logs.putting_bytes() == 8);
	CHECK(logs.holder(handed_name(r1, 0, 0)) == logs.find(LogId{ r1, 0 }) && logs.holder(handed_name(r1, 0, 1)) == logs.find(LogId{ r1, 1 }));
	CHECK(!logs.holder(handed_name(r1, 0, 2)) && !logs.holder(handed_name(r2, 0, 0)));
	logs.find(LogId{ r1, 1 })->wrote(handed_name(r1, 0, 1));
	CHECK(logs.putting_bytes() == 4 && logs.holder(handed_name(r1, 0, 1)) == logs.find(LogId{ r1, 1 }));
	// read: once at a time; again once the storage answered; never what no log holds
	CHECK(logs.read(handed_name(r1, 0, 0), false, store) && logs.read(handed_name(r1, 0, 0), true, store) && logs.reads(handed_name(r1, 0, 0)));
	CHECK(!logs.read(handed_name(r1, 0, 2), false, store) && !logs.reads(handed_name(r1, 0, 2)));
	CHECK(store.read == (std::vector<std::pair<LogId, Name>>{ { LogId{ r1, 0 }, handed_name(r1, 0, 0) } }));
	CHECK(logs.read_done(LogId{ r1, 0 }, handed_name(r1, 0, 0), true));
	CHECK(!logs.reads(handed_name(r1, 0, 0)) && logs.read(handed_name(r1, 0, 0), false, store) && store.read.size() == 2 && logs.losses() == 0);
	// not read, of what its log holds: said so, the log as it was
	CHECK(!logs.read_done(LogId{ r1, 0 }, handed_name(r1, 0, 0), false));
	CHECK(!logs.reads(handed_name(r1, 0, 0)) && logs.holder(handed_name(r1, 0, 0)) && logs.losses() == 0);
	CHECK(logs.read(handed_name(r1, 0, 0), false, store) && store.read.size() == 3);
	logs.over(r1, store);
	CHECK(logs.all().size() == 1 && logs.find(LogId{ r2, 1 }) && store.dropped == (std::vector<LogId>{ LogId{ r1, 0 }, LogId{ r1, 1 }, LogId{ r1, 2 } }) && logs.losses() == 3);
	// ... of a log dropped while it was read: nothing
	CHECK(logs.read_done(LogId{ r1, 0 }, handed_name(r1, 0, 0), false));
}

// A slice asked of a node's logs is given of the whole its log holds: held as the whole is, the whole read once for every
// slice asked, and each cut of it (Graph::cut), the slices together the whole. The whole is held as long as pieces of a
// slice cut of it wait, and goes with the last of them. A whole not read: no slice is made of it. Stage 0 of three shards,
// an all-reduce that adds 8 bytes a token
TEST(logs_give_a_slice_of_the_whole)
{
	const Layout three = block_layout(3, 3, 22, 3);
	Terms t = terms_on(three);
	t.model.stages[0].allreduces[0] = AllreduceBytes{ 0, 8 };
	const Graph g(three, t);
	const Timing times;
	Store store;
	Logs logs;
	const Name whole = sum_name(r1, 0, 0, 1);
	const std::vector<char> sum{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
	logs.of(LogId{ r1, 0 }).put(whole, std::make_shared<const std::vector<char>>(sum), store);
	Headers headers(logs, store, 2048);
	LogsExchange x(logs, headers, g, t, times, store);
	CHECK(x.stores(slice_name(whole, 1)) && x.will_have(slice_name(whole, 0)) && x.stores(whole) && !x.holds(whole));
	CHECK(!x.stores(slice_name(sum_name(r1, 0, 0, 2), 1)) && !x.stores(slice_name(sum_name(r1, 0, 1, 1), 1)));
	for (int k = 0; k < 2; k++)
		CHECK(x.read_for(slice_name(whole, k), Class::step, 0));
	x.read(0);
	x.read(0);
	CHECK(store.read == (std::vector<std::pair<LogId, Name>>{ { LogId{ r1, 0 }, whole } }));
	x.read_done(whole, true, std::vector<char>(sum), 0);
	CHECK(logs.read_done(LogId{ r1, 0 }, whole, true));
	{
		std::vector<Values::Bytes> cut;
		for (int k = 0; k < 3; k++) {
			cut.push_back(x.to_give(slice_name(whole, k), Class::step));
			CHECK(cut.back() && *cut.back() == *g.cut(slice_name(whole, k), sum));
			x.gave(slice_name(whole, k), Class::step, 0);
		}
		CHECK(join_slices({ cut[0].get(), cut[1].get(), cut[2].get() }, 0) == sum);
		cut.resize(1);
		x.read(s_ns(1));
		CHECK(x.holds(whole) && x.held_bytes() == sum.size());
	}
	x.read(s_ns(1) + times.read_kept(t.link));
	CHECK(x.holds(whole));	// (held a while, for a piece lost)
	x.read(s_ns(2));
	CHECK(!x.holds(whole) && x.held_bytes() == 0);
	// the whole not read: no slice is made of it
	x.read_for(slice_name(whole, 2), Class::step, s_ns(2));
	x.read(s_ns(2));
	CHECK(store.read.size() == 2 && !logs.read_done(LogId{ r1, 0 }, whole, false));
	x.read_done(whole, false, {}, s_ns(2));
	CHECK(!x.to_give(slice_name(whole, 2), Class::step) && !x.to_give(whole, Class::step));
}

// The steps of a log of which a value is not written yet, those before one: a step goes once each of its values is
TEST(log_counts_the_steps_not_written)
{
	Store store;
	Logs logs;
	Log &log = logs.of(LogId{ r1, 1 });
	CHECK(log.steps_unwritten(9) == 0);
	log.put(handed_name(r1, 0, 0), bytes('a'), store);
	log.put(sum_name(r1, 1, 0, 0), bytes('b'), store);
	log.put(handed_name(r1, 0, 1), bytes('c'), store);
	log.put(handed_name(r1, 0, 5), bytes('d'), store);	// filled ahead
	CHECK(log.steps_unwritten(2) == 2 && log.steps_unwritten(1) == 1 && log.steps_unwritten(0) == 0 && log.steps_unwritten(6) == 3);
	log.wrote(handed_name(r1, 0, 0));
	CHECK(log.steps_unwritten(2) == 2);
	log.wrote(sum_name(r1, 1, 0, 0));
	CHECK(log.steps_unwritten(2) == 1);
}

// What a node reads of its logs for others is bounded, however many ask: of what is wanted for one thing as many bytes as
// two ranges of the weights, read or held, and the rest wait, those asked first the first, whatever their names
TEST(logs_read_for_others_within_a_bound)
{
	const Layout two = block_layout(2, 1, 5, 1);
	const Terms t = terms_on(two);
	const Graph g(two, t);
	const Timing times;
	Store store;
	Logs logs;
	const auto name = [](int32_t i) { return handed_name(r1, 0, i); };
	const size_t large = times.window(t.link);		// as large as a window of a value
	for (int32_t i = 0; i < 12; i++)
		logs.of(LogId{ r1, 0 }).put(name(i), std::make_shared<const std::vector<char>>(large, 'x'), store);
	Headers headers(logs, store, 2048);
	LogsExchange x(logs, headers, g, t, times, store);
	const std::vector<int32_t> asked{ 9, 2, 11, 5, 0, 8, 1, 3, 10, 4 };
	uint64_t now = s_ns(1), most = 0;
	size_t came = 0;
	for (int k = 0; k < 100 && came < asked.size(); k++, now += times.tick) {
		for (size_t i = came; i < asked.size(); i++)	// (each asked for until it has it)
			CHECK(x.read_for(name(asked[i]), Class::bulk, now));
		x.read(now);
		most = std::max(most, x.held_bytes());
		for (; came < store.read.size(); came++) {
			const Name n = store.read[came].second;
			CHECK(n == name(asked[came]));
			logs.read_done(LogId{ r1, 0 }, n, true);
			x.read_done(n, true, std::vector<char>(large, 'x'), now);
			x.gave(n, Class::bulk, now);
		}
		most = std::max(most, x.held_bytes());
	}
	CHECK(came == asked.size() && most >= 4 * large && most <= 3 * (t.range_bytes + value_held), std::format("{} came, {} held", came, most));
}
