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

// what node 0 of the lane fixture holds for others
struct Held : OneLane {
	const Placement placement{ env.graph };
	Holdings holdings{ env, lane, headers, logs, res, placement, store, changes };
	explicit Held(Terms t = terms_on(block_layout(2, 1, 5, 1)), Layout l = block_layout(2, 1, 5, 1)) : OneLane(0, std::move(t), std::move(l)) {}
	bool stores(const Name &n) const { return holdings.stores(Holding::logs, n); }
	Values::Bytes read(const Name &n, Class of = Class::step) const { return holdings.gives(Holding::logs, n, of); }
	// a value its logs hold is asked for as of this class, and read
	void reads(const Name &n, Class of)
	{
		holdings.start(Holding::logs, n, 3, of, 100);
		holdings.read(100);
		holdings.log_read(n, true, std::vector<char>(8, 'v'), 100);
	}
};

}	// namespace

// With no run it gives nothing. Of the request its lane computes: the request itself, of its header; a value in the
// run's memory, its bytes shared and not copied; and nothing of a value it does not hold
TEST(holdings_run_gives_what_is_in_its_memory)
{
	Held w;
	const Name handed = handed_name(w.r, 0, 1);
	CHECK(!w.holdings.gives(Holding::run, handed, Class::step) && !w.holdings.gives(Holding::run, request_name(w.r), Class::step));
	w.begins();
	w.has_request();
	CHECK(!w.holdings.gives(Holding::run, handed, Class::step) && w.holdings.gives(Holding::run, request_name(w.r), Class::step));
	w.lane.put(handed, encode_handed({ 7 }, std::vector<char>{ 'h' }));
	const Values::Bytes b = w.holdings.gives(Holding::run, handed, Class::step);
	CHECK(b && b == w.lane.run()->values.share(handed) && !w.holdings.gives(Holding::run, handed_name(w.r, 0, 2), Class::step));
}

// A value a log holds, or a header, is in the storage; read, it is given to the askers of the class it was read for
TEST(holdings_logs_give_what_was_read)
{
	Held w;
	const Name n = handed_name(other, 0, 2);
	CHECK(!w.stores(n) && !w.stores(request_name(w.r)));
	w.logs.put(LogId{ other, 0 }, n, bytes_of(8), w.store);
	w.begins();
	w.has_request();
	CHECK(w.stores(n) && !w.stores(handed_name(other, 0, 3)) && w.stores(request_name(w.r)));
	CHECK(!w.read(n));
	w.reads(n, Class::step);
	CHECK(w.read(n) && *w.read(n) == *bytes_of(8) && w.read(n) == w.read(n) && !w.read(n, Class::bulk));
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
	Held w(t, three);
	const Graph &g = w.env.graph;
	const Reads &reads = w.holdings.log_reads();
	const Name whole = sum_name(other, 0, 0, 1);
	const std::vector<char> sum{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
	w.logs.put(LogId{ other, 0 }, whole, std::make_shared<const std::vector<char>>(sum), w.store);
	CHECK(w.stores(slice_name(whole, 1)) && w.stores(whole) && !reads.held(whole));
	CHECK(!w.stores(slice_name(sum_name(other, 0, 0, 2), 1)) && !w.stores(slice_name(sum_name(other, 0, 1, 1), 1)));
	w.holdings.start(Holding::logs, slice_name(whole, 1), 3, Class::step, 0);
	w.holdings.read(0);
	w.holdings.read(0);
	CHECK(w.store.log_reads == (std::vector<std::pair<LogId, Name>>{ { LogId{ other, 0 }, whole } }));
	w.holdings.log_read(whole, true, std::vector<char>(sum), 0);
	CHECK(w.logs.read_done(LogId{ other, 0 }, whole, true));
	{
		std::vector<Values::Bytes> cut;
		for (int k = 0; k < 3; k++) {
			cut.push_back(w.read(slice_name(whole, k)));
			CHECK(cut.back() && *cut.back() == *g.cut(slice_name(whole, k), sum));
			w.holdings.gave(Holding::logs, slice_name(whole, k), 3, Class::step, 0);
		}
		CHECK(join_slices({ cut[0].get(), cut[1].get(), cut[2].get() }, 0) == sum);
		cut.resize(1);
		w.holdings.read(s_ns(1));
		CHECK(reads.held(whole) && reads.bytes() == sum.size());
	}
	w.holdings.read(s_ns(1) + w.env.times.read_kept(t.link));
	CHECK(reads.held(whole));
	w.holdings.read(s_ns(2));
	CHECK(!reads.held(whole) && reads.bytes() == 0);
	w.holdings.start(Holding::logs, whole, 3, Class::step, s_ns(2));
	w.holdings.read(s_ns(2));
	CHECK(w.store.log_reads.size() == 2 && !w.logs.read_done(LogId{ other, 0 }, whole, false));
	w.holdings.log_read(whole, false, {}, s_ns(2));
	CHECK(!w.read(slice_name(whole, 2)) && !w.read(whole));
}

// A name of no request is asked of the weights, if it is of what a storage holds. One of a request: of the run, if the
// lane computes the request and holds the value; else of the logs and headers, if one holds it or it is read of them
// already; else of the run, if the lane computes the request; else of nothing here
TEST(holdings_a_name_is_asked_of_one_holding)
{
	Held w;
	const RequestId over{ 7, 1 };	// one whose log goes while a value of it is read for another
	const auto of = [&](const Name &n) { return w.holdings.of(n); };
	const Name mine = handed_name(w.r, 0, 1), logged = handed_name(other, 0, 2), read = handed_name(over, 0, 4);
	CHECK(of(weights_name(0, 3)) == Holding::weights && of(tables_name(0, 1)) == Holding::weights);
	CHECK(!of(mine) && !of(logged) && !of(read));
	w.logs.put(LogId{ other, 0 }, logged, bytes_of(8), w.store);
	w.logs.put(LogId{ over, 0 }, read, bytes_of(8), w.store);
	w.reads(read, Class::step);
	w.logs.over(over, w.store);
	CHECK(of(logged) == Holding::logs && of(read) == Holding::logs && !of(handed_name(other, 0, 3)));
	w.begins();
	w.has_request();
	CHECK(of(mine) == Holding::run && of(request_name(w.r)) == Holding::run && of(logged) == Holding::logs && !of(handed_name(other, 0, 3)));
	w.logs.put(LogId{ w.r, 0 }, mine, bytes_of(8), w.store);	// (its log holds it, and its run's memory does not)
	CHECK(of(mine) == Holding::logs);
	w.lane.put(mine, encode_handed({ 7 }, std::vector<char>{ 'h' }));
	CHECK(of(mine) == Holding::run);
}
