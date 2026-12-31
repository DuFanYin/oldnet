// Tests of where a value is on a node that is asked for it (protocol/exchange/local_values.h).
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"
#include "protocol/exchange/local_values.h"
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using lane_fixture::OneLane;

namespace {

const RequestId other_request{ 6, 1 };  // a request the lane does not compute

SharedBytes make_bytes(size_t n) { return share(std::vector<char>(n, 'v')); }

// Node 0 of the lane fixture, with what it holds for others.
struct LocalValuesNode : OneLane {
	NodeRecord node_record;
	LocalValues local_values{ env, node_record, lane, headers, logs, hosted_shard, stored_objects, storage,
		env.config.range_bytes, changes };
	explicit LocalValuesNode(GroupConfig used_config = make_group_config(make_block_layout(2, 1, 5, 1)),
		Layout used_layout = make_block_layout(2, 1, 5, 1))
		: OneLane(0, std::move(used_config), std::move(used_layout))
	{
	}
	bool stores(const ValueName &name) const { return local_values.is_in_storage(LocalPlace::logs, name); }
	SharedBytes find_read(const ValueName &name, Priority priority = Priority::step) const
	{
		return local_values.find_bytes(LocalPlace::logs, name, priority);
	}
	// A value in its logs is asked for at this priority, and read.
	void read_for(const ValueName &name, Priority priority)
	{
		local_values.record_ask(LocalPlace::logs, name, 3, priority, at(100));
		local_values.start_reads(at(100));
		local_values.finish_log_read(name, true, std::vector<char>(8, 'v'), at(100));
	}
};

}  // namespace

TEST(local_values_the_run_shares_the_bytes_in_its_memory)
{
	LocalValuesNode fixture;
	const ValueName stage_output = stage_output_name(fixture.request, 0, 1);
	CHECK(!fixture.local_values.find_bytes(LocalPlace::run, stage_output, Priority::step) &&
		!fixture.local_values.find_bytes(LocalPlace::run, request_name(fixture.request), Priority::step));
	fixture.begin_request();
	fixture.put_request();
	CHECK(!fixture.local_values.find_bytes(LocalPlace::run, stage_output, Priority::step) &&
		fixture.local_values.find_bytes(LocalPlace::run, request_name(fixture.request), Priority::step));
	fixture.lane.run()->put_value(stage_output, encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
	const SharedBytes bytes = fixture.local_values.find_bytes(LocalPlace::run, stage_output, Priority::step);
	CHECK(bytes && bytes == fixture.lane.run()->values().share_bytes(stage_output) &&
		!fixture.local_values.find_bytes(
			LocalPlace::run, stage_output_name(fixture.request, 0, 2), Priority::step));
}

TEST(local_values_a_logged_value_is_given_to_the_priority_it_was_read_for)
{
	LocalValuesNode fixture;
	const ValueName name = stage_output_name(other_request, 0, 2);
	CHECK(!fixture.stores(name) && !fixture.stores(request_name(fixture.request)));
	fixture.logs.put(LogId{ other_request, 0 }, name, make_bytes(8), fixture.storage);
	fixture.begin_request();
	fixture.put_request();
	CHECK(fixture.stores(name) && !fixture.stores(stage_output_name(other_request, 0, 3)) &&
		fixture.stores(request_name(fixture.request)));
	CHECK(!fixture.find_read(name));
	fixture.read_for(name, Priority::step);
	CHECK(fixture.find_read(name) && *fixture.find_read(name) == *make_bytes(8) &&
		fixture.find_read(name) == fixture.find_read(name) && !fixture.find_read(name, Priority::background));
}

// The whole is held while a slice cut from it is in use, and for a while after. If the whole cannot be read, there is
// no slice. Stage 0 has three shards and an all-reduce of 8 bytes a token.
TEST(local_values_slices_are_cut_from_one_read_of_the_whole)
{
	const Layout layout = make_block_layout(3, 3, 22, 3);
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	group_config.model.stages[0].allreduces = { AllreduceBytes{ 0, 8 }, AllreduceBytes{} };
	group_config.model.stages[1].allreduces.resize(1);
	LocalValuesNode fixture(group_config, layout);
	const Graph &graph = fixture.env.graph;
	const ValueName whole = sum_name(other_request, 0, 0, 1);
	const std::vector<char> sum{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
	fixture.logs.put(LogId{ other_request, 0 }, whole, share(std::vector<char>(sum)), fixture.storage);
	CHECK(fixture.stores(slice_name(whole, 1)) && fixture.stores(whole) && !fixture.find_read(whole));
	CHECK(!fixture.stores(slice_name(sum_name(other_request, 0, 0, 2), 1)) &&
		!fixture.stores(slice_name(sum_name(other_request, 0, 1, 1), 1)));
	fixture.local_values.record_ask(LocalPlace::logs, slice_name(whole, 1), 3, Priority::step, at(0));
	fixture.local_values.start_reads(at(0));
	fixture.local_values.start_reads(at(0));
	CHECK(fixture.storage.log_reads ==
		(std::vector<std::pair<LogId, ValueName>>{ { LogId{ other_request, 0 }, whole } }));
	fixture.local_values.finish_log_read(whole, true, std::vector<char>(sum), at(0));
	CHECK(fixture.logs.finish_read(LogId{ other_request, 0 }, whole, true));
	{
		std::vector<SharedBytes> slices;
		for (int rank = 0; rank < 3; rank++) {
			slices.push_back(fixture.find_read(slice_name(whole, rank)));
			CHECK(slices.back() && *slices.back() == *graph.cut_slice(slice_name(whole, rank), sum));
			fixture.local_values.record_provided(
				LocalPlace::logs, slice_name(whole, rank), 3, Priority::step, at(0));
		}
		CHECK(join_slices({ slices[0].get(), slices[1].get(), slices[2].get() }, 0) == sum);
		slices.resize(1);
		fixture.local_values.start_reads(at(common::s_to_ns(1)));
		CHECK(fixture.find_read(whole) && fixture.local_values.memory_bytes() == sum.size());
	}
	fixture.local_values.start_reads(
		at(common::s_to_ns(1)) + fixture.env.timing.peer_read_retention(group_config.link));
	CHECK(fixture.find_read(whole));
	fixture.local_values.start_reads(at(common::s_to_ns(2)));
	CHECK(!fixture.find_read(whole) && fixture.local_values.memory_bytes() == 0);
	fixture.local_values.record_ask(LocalPlace::logs, whole, 3, Priority::step, at(common::s_to_ns(2)));
	fixture.local_values.start_reads(at(common::s_to_ns(2)));
	CHECK(fixture.storage.log_reads.size() == 2 &&
		!fixture.logs.finish_read(LogId{ other_request, 0 }, whole, false));
	fixture.local_values.finish_log_read(whole, false, {}, at(common::s_to_ns(2)));
	CHECK(!fixture.find_read(slice_name(whole, 2)) && !fixture.find_read(whole));
}

// Without the tables, or for another request, the run has no table rows.
TEST(local_values_table_rows_are_read_once_and_held_like_a_logged_value)
{
	LocalValuesNode fixture;
	fixture.begin_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	LocalValues &local_values = fixture.local_values;
	const ValueName rows = table_rows_name(fixture.request, 0, 0),
			next_rows = table_rows_name(fixture.request, 0, 1);
	const auto is_in_storage = [&](const ValueName &name) {
		return local_values.is_in_storage(LocalPlace::run, name);
	};
	const auto find_bytes = [&](const ValueName &name) {
		return local_values.find_bytes(LocalPlace::run, name, Priority::step);
	};
	fixture.put_request();
	local_values.on_run_changed(&on_demand_values);
	fixture.node_record.shard = 0;
	fixture.node_record.storage_diff.missing_tables = 1;  // of stage 0
	CHECK(!is_in_storage(rows) && !local_values.will_hold(LocalPlace::run, rows));
	fixture.stored_objects.restore({}, { 0 });
	fixture.node_record.storage_diff.missing_tables = 0;
	CHECK(is_in_storage(rows) && !is_in_storage(next_rows) && local_values.will_hold(LocalPlace::run, next_rows) &&
		!is_in_storage(table_rows_name(other_request, 0, 0)));
	CHECK(local_values.find_local_place(rows) == LocalPlace::run &&
		local_values.find_local_place(next_rows) == LocalPlace::run);

	// two askers, one read, by the tokens of the request
	uint64_t now = common::s_to_ns(1);
	for (int32_t asker : { 3, 4 })
		local_values.record_ask(LocalPlace::run, rows, asker, Priority::step, at(now));
	local_values.start_reads(at(now));
	local_values.start_reads(at(now));
	const auto &request = fixture.lane.loaded_request()->steps;
	CHECK(fixture.storage.rows.size() == 1 && fixture.storage.rows[0].first == rows &&
		static_cast<int>(fixture.storage.rows[0].second.size()) == request.token_count(0));
	CHECK(!find_bytes(rows) && on_demand_values.all().empty());
	local_values.finish_rows_read(rows, std::vector<char>(8, 'r'), at(now));
	CHECK(find_bytes(rows) && *find_bytes(rows) == std::vector<char>(8, 'r') &&
		!local_values.find_bytes(LocalPlace::run, rows, Priority::background));
	CHECK(ChangeList::take(fixture.changes.logs_read_for_peers) == std::vector<ValueName>{ rows });
	// held for the retention after a piece was provided, then dropped
	local_values.record_provided(LocalPlace::run, rows, 3, Priority::step, at(now));
	const uint64_t retention = fixture.env.timing.peer_read_retention(fixture.env.config.link).ns();
	now += retention;
	local_values.start_reads(at(now));
	CHECK(find_bytes(rows));
	now += (2 * fixture.env.timing.tick_interval).ns();
	local_values.start_reads(at(now));
	CHECK(!find_bytes(rows) && local_values.memory_bytes() == 0 && is_in_storage(rows));

	// the next step's rows lack a token: noted, and read when it is here
	local_values.record_ask(LocalPlace::run, next_rows, 3, Priority::step, at(now));
	local_values.start_reads(at(now));
	CHECK(on_demand_values.all().contains(next_rows) && fixture.storage.rows.size() == 1);
	fixture.headers.put_value(token_name(fixture.request, 0), encode_token(5));
	now += common::s_to_ns(3);  // long after the ask: the node that left it does not repeat it
	local_values.start_reads(at(now));
	CHECK(!on_demand_values.all().contains(next_rows) && fixture.storage.rows.size() == 2 &&
		fixture.storage.rows[1].first == next_rows && fixture.storage.rows[1].second.back() == 5);
}

TEST(local_values_each_name_is_asked_of_one_local_place)
{
	LocalValuesNode fixture;
	// Its log is dropped while a value of it is read for another node.
	const RequestId dropped_request{ 7, 1 };
	const auto find_local_place = [&](const ValueName &name) {
		return fixture.local_values.find_local_place(name);
	};
	const ValueName own_value = stage_output_name(fixture.request, 0, 1),
			logged_value = stage_output_name(other_request, 0, 2),
			read_value = stage_output_name(dropped_request, 0, 4);
	CHECK(find_local_place(weights_name(0, 3)) == LocalPlace::stored_objects &&
		find_local_place(tables_name(0, 1)) == LocalPlace::stored_objects);
	CHECK(!find_local_place(own_value) && !find_local_place(logged_value) && !find_local_place(read_value));
	fixture.logs.put(LogId{ other_request, 0 }, logged_value, make_bytes(8), fixture.storage);
	fixture.logs.put(LogId{ dropped_request, 0 }, read_value, make_bytes(8), fixture.storage);
	fixture.read_for(read_value, Priority::step);
	fixture.logs.drop_logs_through(dropped_request, fixture.storage);
	CHECK(find_local_place(logged_value) == LocalPlace::logs && find_local_place(read_value) == LocalPlace::logs &&
		!find_local_place(stage_output_name(other_request, 0, 3)));
	// An ask would get what a log has in storage, and nothing that no local place has.
	const auto can_give = [&](const ValueName &name) {
		return fixture.local_values.can_give(name, Priority::step);
	};
	CHECK(can_give(logged_value) && !can_give(stage_output_name(other_request, 0, 3)));
	fixture.begin_request();
	fixture.put_request();
	CHECK(find_local_place(own_value) == LocalPlace::run &&
		find_local_place(request_name(fixture.request)) == LocalPlace::run &&
		find_local_place(logged_value) == LocalPlace::logs &&
		!find_local_place(stage_output_name(other_request, 0, 3)));
	// The run is to make the value and has not yet: an ask would not get it.
	CHECK(!can_give(own_value));
	// Its log has it, its run's memory does not.
	fixture.logs.put(LogId{ fixture.request, 0 }, own_value, make_bytes(8), fixture.storage);
	CHECK(find_local_place(own_value) == LocalPlace::logs && can_give(own_value));
	fixture.lane.run()->put_value(own_value, encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
	CHECK(find_local_place(own_value) == LocalPlace::run && can_give(own_value));
}
