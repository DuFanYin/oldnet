// Tests of where a node serves (protocol/serving/residence.h): what its storage is to hold by the layout and lacks,
// pulled one whole at a time in its order: its shard's weights, the rest of the shards the layout has it hold in their
// order, then the tables, its shard's stage's first.
#include <set>
#include <vector>

#include "protocol/serving/residence.h"
#include "tests/check.h"

using namespace protocol;

namespace {

// what a node's storage was told it holds whole
struct Store : NodeStorage {
	std::vector<Name> wholes;
	void stored(const Name &whole) override { wholes.push_back(whole); }
};

// each shard's weights and each stage's tables a range
Terms terms_on(const Layout &l)
{
	Terms t;
	t.model = ModelShape(l.G);
	for (int g = 0; g < l.G; g++) {
		t.model.stages[(size_t)g].shard_bytes = t.range_bytes;
		t.model.stages[(size_t)g].tables_bytes = l.reads_tables(g) ? t.range_bytes : 0;
	}
	return t;
}

// what it pulls, whole by whole (the one under way first), each written as soon as it is asked for, until it pulls
// nothing more
std::vector<Name> pulls(Residence &res, Store &st)
{
	std::vector<Name> out;
	for (int i = 0; i < 64 && (res.pulled() || res.pull()); i++) {
		out.push_back(res.pulled()->unit);
		for (const Name &r : res.lacked(64)) {
			res.put(r, std::vector<char>(8), st);
			res.written(r, st);
		}
	}
	return out;
}

}	// namespace

// A node on its home, its storage wiped: its shard, then the rest of its block, then its stage's tables, as the layout
// has it
TEST(residence_pulls_its_block)
{
	const Layout l = block_layout(3, 3, 22, 3);	// a block a stage: node 0 stores shards 0, 1 and 2, and stage 0's tables
	const Terms t = terms_on(l);
	Store st;
	const Env env_res{ 0, l, t, Timing{}, 0 };
	Residence res(env_res);
	res.moves_to(0);
	CHECK(pulls(res, st) == (std::vector<Name>{ weights_name(0, 0), weights_name(1, 0), weights_name(2, 0), tables_name(0, 0) }));
	CHECK(res.stored() == (std::set<int32_t>{ 0, 1, 2 }) && res.tables() == std::set<int32_t>{ 0 } && res.said() == OffLayout{} &&
	      st.wholes.size() == 4 && !res.pull());
	// a storage that holds what the layout has it hold pulls nothing
	const Env env_whole{ 0, l, t, Timing{}, 0 };
	Residence whole(env_whole);
	whole.moves_to(0);
	whole.found({ 0, 1, 2 }, { 0 });
	CHECK(!whole.pull() && !whole.pulled());
}

// A block over two stages that both read tables: the other shards in their order before any tables, its stage's tables
// before the other stage's; on no shard, the shards and then the tables in their order;
// a shard it is sent to goes first, and the one it was pulling begins again
TEST(residence_pull_order)
{
	Layout l = block_layout(3, 2, 6, 3);	// blocks of three: node 2 (home 2, of stage 1) stores shards 0, 1 and 2
	l.table_stages = { 0, 1 };		// ... and stage 0's tables and stage 1's
	const Terms t = terms_on(l);
	Store st;
	const Env env_on{ 2, l, t, Timing{}, 0 };
	Residence on(env_on);
	on.moves_to(2);
	CHECK(pulls(on, st) ==
	      (std::vector<Name>{ weights_name(2, 0), weights_name(0, 0), weights_name(1, 0), tables_name(1, 0), tables_name(0, 0) }));
	CHECK(on.said() == OffLayout{});
	const Env env_none{ 2, l, t, Timing{}, 0 };
	Residence none(env_none);	// (on no shard)
	CHECK(pulls(none, st) ==
	      (std::vector<Name>{ weights_name(0, 0), weights_name(1, 0), weights_name(2, 0), tables_name(0, 0), tables_name(1, 0) }));
	// sent to shard 1 as it pulls shard 0: shard 1 first, then shard 0 again from its start, shard 2, and the tables,
	// shard 1's stage's first
	const Env env_sent{ 2, l, t, Timing{}, 0 };
	Residence sent(env_sent);
	CHECK(sent.pull() && sent.pulled()->unit == weights_name(0, 0));
	sent.moves_to(1);
	CHECK(sent.pull() && sent.pulled()->unit == weights_name(1, 0) && sent.lacked(64).size() == 1);
	CHECK(pulls(sent, st) ==
	      (std::vector<Name>{ weights_name(1, 0), weights_name(0, 0), weights_name(2, 0), tables_name(0, 0), tables_name(1, 0) }));
}

// What came of what it pulls and is not yet written: below the most that wait (Residence::unwritten_most, two), a
// range that comes makes room for a new one; past it, one that comes leaves the window
// where it was (no new range asked for, none on its way let go of), and one written lets it grow by one
TEST(residence_asks_no_new_range_while_ranges_wait_to_be_written)
{
	const Layout l = block_layout(1, 1, 2, 1);
	Terms t = terms_on(l);
	t.model.stages[0].shard_bytes = 10 * t.range_bytes;	// ten ranges
	const Env env_res{ 0, l, t, Timing{}, 0 };
	Residence res(env_res);
	res.moves_to(0);
	Store st;
	CHECK(res.pull() && res.pulled()->unit == weights_name(0, 0));
	const auto range = [](int32_t r) {
		Name n = weights_name(0, 0);
		n.step = r;
		return n;
	};
	const auto lacked = [&] {
		std::vector<int32_t> out;
		for (const Name &n : res.lacked(4))
			out.push_back(n.step);
		return out;
	};
	CHECK(lacked() == (std::vector<int32_t>{ 0, 1, 2, 3 }));
	res.put(range(0), std::vector<char>(8), st);	// one waits to be written: a new one asked for
	CHECK(lacked() == (std::vector<int32_t>{ 1, 2, 3, 4 }));
	res.put(range(1), std::vector<char>(8), st);	// two: none new
	CHECK(lacked() == (std::vector<int32_t>{ 2, 3, 4 }));
	res.put(range(3), std::vector<char>(8), st);
	CHECK(lacked() == (std::vector<int32_t>{ 2, 4 }));
	res.written(range(0), st);	// one written: one new
	CHECK(lacked() == (std::vector<int32_t>{ 2, 4, 5 }));
}
