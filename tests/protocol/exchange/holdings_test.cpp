// Tests of where a value is on a node for one that asks it (protocol/exchange/holdings.h): what the run gives of its
// memory; what the logs and headers in storage hold and give once read; and which of the holdings a name is asked of.
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"
#include "protocol/exchange/holdings.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

namespace {

const RequestId other{ 6, 1 };	// a request the fixture's lane does not compute

Values::Bytes bytes_of(size_t n) { return std::make_shared<const std::vector<char>>(n, 'v'); }

// n is read of the storage for askers of a class
void read_for(Reads &reads, const OneLane &w, const Name &n, Class of, const Values::Bytes &b)
{
	reads.ask(n, of, 100);
	reads.next(100, w.env.times, w.env.terms.link, [](const Name &, Class) { return true; });
	reads.came(n, b, 100);
}

}	// namespace

// With no run it gives nothing. Of the request its lane computes: the request itself, of its header; a value in the
// run's memory, its bytes shared and not copied; and nothing of a value it does not hold
TEST(holdings_run_gives_what_is_in_its_memory)
{
	OneLane w;
	const Name handed = handed_name(w.r, 0, 1);
	CHECK(!run_gives(w.lane, w.headers, handed) && !run_gives(w.lane, w.headers, request_name(w.r)));
	w.begins();
	w.has_request();
	CHECK(!run_gives(w.lane, w.headers, handed) && run_gives(w.lane, w.headers, request_name(w.r)));
	w.lane.put(handed, encode_handed({ 7 }, std::vector<char>{ 'h' }));
	const Values::Bytes b = run_gives(w.lane, w.headers, handed);
	CHECK(b && b == w.lane.run->values.share(handed) && !run_gives(w.lane, w.headers, handed_name(w.r, 0, 2)));
}

// A value a log holds, or a header, is in the storage; read, it is given to the askers of the class it was read for
TEST(holdings_logs_give_what_was_read)
{
	OneLane w;
	const Name n = handed_name(other, 0, 2);
	CHECK(!log_stores(w.logs, w.headers, n) && !log_stores(w.logs, w.headers, request_name(w.r)));
	w.logs.put(LogId{ other, 0 }, n, bytes_of(8), w.store);
	w.begins();
	w.has_request();
	CHECK(log_stores(w.logs, w.headers, n) && !log_stores(w.logs, w.headers, handed_name(other, 0, 3)) && log_stores(w.logs, w.headers, request_name(w.r)));
	std::vector<Name> came;
	Reads reads(1024, came);
	CHECK(!log_gives(reads, w.env.graph, n, Class::step));
	const Values::Bytes b = bytes_of(8);
	read_for(reads, w, n, Class::step, b);
	CHECK(log_gives(reads, w.env.graph, n, Class::step) == b && !log_gives(reads, w.env.graph, n, Class::bulk));
}

// A slice of a part or a sum a log holds whole is in the storage as the whole is, and given of the whole read: cut of
// it (Graph::cut), the slices together the whole. The whole is held as long as a slice cut of it is, and a while after
// (for a piece lost). A whole that could not be read: no slice is made of it. Stage 0 of three shards, an all-reduce
// that adds 8 bytes a token
TEST(holdings_logs_give_a_slice_of_the_whole)
{
	const Layout three = block_layout(3, 3, 22, 3);
	Terms t;
	t.model = ModelShape(three.G);
	t.model.stages[0].allreduces = { AllreduceBytes{ 0, 8 }, AllreduceBytes{} };
	t.model.stages[1].allreduces.resize(1);
	const Graph g(three, t);
	const Timing times;
	lane_fixture::Store store;
	Logs logs;
	const Name whole = sum_name(other, 0, 0, 1);
	const std::vector<char> sum{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
	logs.put(LogId{ other, 0 }, whole, std::make_shared<const std::vector<char>>(sum), store);
	std::vector<Name> in_memory, came;
	Headers headers(logs, store, 2048, in_memory);
	Reads reads(t.range_bytes, came);
	const auto next = [&](uint64_t now) { reads.next(now, times, t.link, [&](const Name &n, Class) { return logs.read(n, false, store) || headers.read(n, false); }); };
	CHECK(log_stores(logs, headers, slice_name(whole, 1)) && log_stores(logs, headers, whole) && !reads.held(whole));
	CHECK(!log_stores(logs, headers, slice_name(sum_name(other, 0, 0, 2), 1)) && !log_stores(logs, headers, slice_name(sum_name(other, 0, 1, 1), 1)));
	reads.ask(whole, Class::step, 0);
	next(0);
	next(0);
	CHECK(store.log_reads == (std::vector<std::pair<LogId, Name>>{ { LogId{ other, 0 }, whole } }));
	reads.came(whole, std::make_shared<const std::vector<char>>(sum), 0);
	CHECK(logs.read_done(LogId{ other, 0 }, whole, true));
	{
		std::vector<Values::Bytes> cut;
		for (int k = 0; k < 3; k++) {
			cut.push_back(log_gives(reads, g, slice_name(whole, k), Class::step));
			CHECK(cut.back() && *cut.back() == *g.cut(slice_name(whole, k), sum));
			reads.gave(whole, Class::step, 0);
		}
		CHECK(join_slices({ cut[0].get(), cut[1].get(), cut[2].get() }, 0) == sum);
		cut.resize(1);
		next(s_ns(1));
		CHECK(reads.held(whole) && reads.bytes() == sum.size());
	}
	next(s_ns(1) + times.read_kept(t.link));
	CHECK(reads.held(whole));
	next(s_ns(2));
	CHECK(!reads.held(whole) && reads.bytes() == 0);
	reads.ask(whole, Class::step, s_ns(2));
	next(s_ns(2));
	CHECK(store.log_reads.size() == 2 && !logs.read_done(LogId{ other, 0 }, whole, false));
	reads.failed(whole);
	CHECK(!log_gives(reads, g, slice_name(whole, 2), Class::step) && !log_gives(reads, g, whole, Class::step));
}

// A name of no request is asked of the weights, if it is of what a storage holds. One of a request: of the run, if the
// lane computes the request and holds the value; else of the logs and headers, if one holds it or it is read of them
// already; else of the run, if the lane computes the request; else of nothing here
TEST(holdings_a_name_is_asked_of_one_holding)
{
	OneLane w;
	std::vector<Name> came;
	Reads reads(1024, came);
	const auto of = [&](const Name &n) { return holding_of(n, w.lane, w.headers, w.logs, reads); };
	const Name mine = handed_name(w.r, 0, 1), logged = handed_name(other, 0, 2), read = handed_name(other, 0, 4);
	CHECK(of(weights_name(0, 3)) == Holding::weights && of(tables_name(0, 1)) == Holding::weights);
	CHECK(!of(mine) && !of(logged) && !of(read));
	w.logs.put(LogId{ other, 0 }, logged, bytes_of(8), w.store);
	read_for(reads, w, read, Class::step, bytes_of(8));
	CHECK(of(logged) == Holding::logs && of(read) == Holding::logs && !of(handed_name(other, 0, 3)));
	w.begins();
	w.has_request();
	CHECK(of(mine) == Holding::run && of(request_name(w.r)) == Holding::run && of(logged) == Holding::logs && !of(handed_name(other, 0, 3)));
	w.logs.put(LogId{ w.r, 0 }, mine, bytes_of(8), w.store);	// (its log holds it, and its run's memory does not)
	CHECK(of(mine) == Holding::logs);
	w.lane.put(mine, encode_handed({ 7 }, std::vector<char>{ 'h' }));
	CHECK(of(mine) == Holding::run);
}

// A piece that comes is a holding's to take by its name: of no request, the weights'; the request itself or a token
// its headers hold not, the headers'; of the request the lane computes, held neither by the run nor by its header, the
// run's. A token the run waits for is both the headers' and the run's
TEST(holdings_which_takes_a_piece)
{
	OneLane w;
	const auto who = [&](const Name &n) {
		std::vector<Holding> out;
		for (Holding h : { Holding::weights, Holding::logs, Holding::run })
			if (takes(h, n, w.lane, w.headers))
				out.push_back(h);
		return out;
	};
	const Name handed = handed_name(w.r, 0, 1), token = token_name(w.r, 1);
	CHECK(who(weights_name(0, 0)) == std::vector<Holding>{ Holding::weights } && who(tables_name(0, 0)) == std::vector<Holding>{ Holding::weights });
	CHECK(who(handed).empty() && who(request_name(w.r)) == std::vector<Holding>{ Holding::logs });	// (no run)
	w.begins();
	CHECK(who(handed) == std::vector<Holding>{ Holding::run } && who(handed_name(other, 0, 1)).empty());
	CHECK(who(request_name(w.r)) == (std::vector<Holding>{ Holding::logs, Holding::run }) && who(token) == (std::vector<Holding>{ Holding::logs, Holding::run }));
	CHECK(who(token_name(other, 1)) == std::vector<Holding>{ Holding::logs });
	w.has_request();
	CHECK(who(request_name(w.r)).empty());	// (its header has it)
	w.lane.put(handed, encode_handed({ 7 }, std::vector<char>{ 'h' }));
	CHECK(who(handed).empty());
}
