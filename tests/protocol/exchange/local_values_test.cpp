// Tests of where a value is on a node that is asked for it (protocol/exchange/local_values.h).
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"
#include "protocol/exchange/local_values.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

namespace {

const RequestId other_request{ 6, 1 };  // a request the lane does not compute

RunValues::Bytes make_bytes(size_t n) { return std::make_shared<const std::vector<char>>(n, 'v'); }

// Node 0 of the lane fixture, with what it holds for others.
struct LocalValuesNode : OneLane {
	const Placement placement{ env.graph };
	LocalValues local_values{ env, lane, headers, logs, hosted_shard, placement, store, changes };
	explicit LocalValuesNode(GroupConfig group_config = make_group_config(make_block_layout(2, 1, 5, 1)),
		Layout layout = make_block_layout(2, 1, 5, 1))
		: OneLane(0, std::move(group_config), std::move(layout))
	{
	}
	bool stores(const ValueName &name) const { return local_values.is_in_storage(LocalStore::logs, name); }
	RunValues::Bytes find_read(const ValueName &name, Priority priority = Priority::step) const
	{
		return local_values.find_bytes(LocalStore::logs, name, priority);
	}
	// A value in its logs is asked for at this priority, and read.
	void read_for(const ValueName &name, Priority priority)
	{
		local_values.request_value(LocalStore::logs, name, 3, priority, 100);
		local_values.start_reads(100);
		local_values.finish_log_read(name, true, std::vector<char>(8, 'v'), 100);
	}
};

}  // namespace

// Without a run nothing is found. With one, the request itself and a value in the run's memory are, and the bytes are
// shared, not copied. A value the run does not hold is not found.
TEST(local_values_the_run_shares_the_bytes_in_its_memory)
{
	LocalValuesNode fixture;
	const ValueName stage_output = stage_output_name(fixture.request, 0, 1);
	CHECK(!fixture.local_values.find_bytes(LocalStore::run, stage_output, Priority::step) &&
		!fixture.local_values.find_bytes(LocalStore::run, request_name(fixture.request), Priority::step));
	fixture.begin_request();
	fixture.store_request();
	CHECK(!fixture.local_values.find_bytes(LocalStore::run, stage_output, Priority::step) &&
		fixture.local_values.find_bytes(LocalStore::run, request_name(fixture.request), Priority::step));
	fixture.lane.store_value(stage_output, encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
	const RunValues::Bytes bytes = fixture.local_values.find_bytes(LocalStore::run, stage_output, Priority::step);
	CHECK(bytes && bytes == fixture.lane.run()->values.share_bytes(stage_output) &&
		!fixture.local_values.find_bytes(
			LocalStore::run, stage_output_name(fixture.request, 0, 2), Priority::step));
}

// A value in a log or a header is in storage. Once read, it is given to askers of the priority it was read for.
TEST(local_values_a_logged_value_is_given_to_the_priority_it_was_read_for)
{
	LocalValuesNode fixture;
	const ValueName name = stage_output_name(other_request, 0, 2);
	CHECK(!fixture.stores(name) && !fixture.stores(request_name(fixture.request)));
	fixture.logs.put(LogId{ other_request, 0 }, name, make_bytes(8), fixture.store);
	fixture.begin_request();
	fixture.store_request();
	CHECK(fixture.stores(name) && !fixture.stores(stage_output_name(other_request, 0, 3)) &&
		fixture.stores(request_name(fixture.request)));
	CHECK(!fixture.find_read(name));
	fixture.read_for(name, Priority::step);
	CHECK(fixture.find_read(name) && *fixture.find_read(name) == *make_bytes(8) &&
		fixture.find_read(name) == fixture.find_read(name) && !fixture.find_read(name, Priority::background));
}

// A slice of a value that a log holds whole is in storage too. The whole is read once and each slice is cut from it
// (Graph::cut_slice); together the slices give the whole. The whole is held while a slice cut from it is in use, and
// for a while after. If the whole cannot be read, there is no slice. Stage 0 has three shards and an all-reduce of 8
// bytes a token.
TEST(local_values_slices_are_cut_from_one_read_of_the_whole)
{
	const Layout layout = make_block_layout(3, 3, 22, 3);
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	group_config.model.stages[0].allreduces = { AllreduceBytes{ 0, 8 }, AllreduceBytes{} };
	group_config.model.stages[1].allreduces.resize(1);
	LocalValuesNode fixture(group_config, layout);
	const Graph &graph = fixture.env.graph;
	const ReadsForPeers &log_reads = fixture.local_values.log_reads();
	const ValueName whole = sum_name(other_request, 0, 0, 1);
	const std::vector<char> sum{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
	fixture.logs.put(
		LogId{ other_request, 0 }, whole, std::make_shared<const std::vector<char>>(sum), fixture.store);
	CHECK(fixture.stores(slice_name(whole, 1)) && fixture.stores(whole) && !log_reads.has_bytes(whole));
	CHECK(!fixture.stores(slice_name(sum_name(other_request, 0, 0, 2), 1)) &&
		!fixture.stores(slice_name(sum_name(other_request, 0, 1, 1), 1)));
	fixture.local_values.request_value(LocalStore::logs, slice_name(whole, 1), 3, Priority::step, 0);
	fixture.local_values.start_reads(0);
	fixture.local_values.start_reads(0);
	CHECK(fixture.store.log_reads ==
		(std::vector<std::pair<LogId, ValueName>>{ { LogId{ other_request, 0 }, whole } }));
	fixture.local_values.finish_log_read(whole, true, std::vector<char>(sum), 0);
	CHECK(fixture.logs.finish_read(LogId{ other_request, 0 }, whole, true));
	{
		std::vector<RunValues::Bytes> slices;
		for (int rank = 0; rank < 3; rank++) {
			slices.push_back(fixture.find_read(slice_name(whole, rank)));
			CHECK(slices.back() && *slices.back() == *graph.cut_slice(slice_name(whole, rank), sum));
			fixture.local_values.record_provided(
				LocalStore::logs, slice_name(whole, rank), 3, Priority::step, 0);
		}
		CHECK(join_slices({ slices[0].get(), slices[1].get(), slices[2].get() }, 0) == sum);
		slices.resize(1);
		fixture.local_values.start_reads(s_to_ns(1));
		CHECK(log_reads.has_bytes(whole) && log_reads.memory_bytes() == sum.size());
	}
	fixture.local_values.start_reads(s_to_ns(1) + fixture.env.timing.peer_read_retention(group_config.link));
	CHECK(log_reads.has_bytes(whole));
	fixture.local_values.start_reads(s_to_ns(2));
	CHECK(!log_reads.has_bytes(whole) && log_reads.memory_bytes() == 0);
	fixture.local_values.request_value(LocalStore::logs, whole, 3, Priority::step, s_to_ns(2));
	fixture.local_values.start_reads(s_to_ns(2));
	CHECK(fixture.store.log_reads.size() == 2 &&
		!fixture.logs.finish_read(LogId{ other_request, 0 }, whole, false));
	fixture.local_values.finish_log_read(whole, false, {}, s_to_ns(2));
	CHECK(!fixture.find_read(slice_name(whole, 2)) && !fixture.find_read(whole));
}

// Which store a name is asked of, in the order LocalValues::find_store gives.
TEST(local_values_each_name_is_asked_of_one_store)
{
	LocalValuesNode fixture;
	// Its log is dropped while a value of it is read for another node.
	const RequestId dropped_request{ 7, 1 };
	const auto find_store = [&](const ValueName &name) { return fixture.local_values.find_store(name); };
	const ValueName own_value = stage_output_name(fixture.request, 0, 1),
			logged_value = stage_output_name(other_request, 0, 2),
			read_value = stage_output_name(dropped_request, 0, 4);
	CHECK(find_store(weights_name(0, 3)) == LocalStore::weights &&
		find_store(tables_name(0, 1)) == LocalStore::weights);
	CHECK(!find_store(own_value) && !find_store(logged_value) && !find_store(read_value));
	fixture.logs.put(LogId{ other_request, 0 }, logged_value, make_bytes(8), fixture.store);
	fixture.logs.put(LogId{ dropped_request, 0 }, read_value, make_bytes(8), fixture.store);
	fixture.read_for(read_value, Priority::step);
	fixture.logs.drop_logs_through(dropped_request, fixture.store);
	CHECK(find_store(logged_value) == LocalStore::logs && find_store(read_value) == LocalStore::logs &&
		!find_store(stage_output_name(other_request, 0, 3)));
	fixture.begin_request();
	fixture.store_request();
	CHECK(find_store(own_value) == LocalStore::run &&
		find_store(request_name(fixture.request)) == LocalStore::run &&
		find_store(logged_value) == LocalStore::logs && !find_store(stage_output_name(other_request, 0, 3)));
	// Its log has it, its run's memory does not.
	fixture.logs.put(LogId{ fixture.request, 0 }, own_value, make_bytes(8), fixture.store);
	CHECK(find_store(own_value) == LocalStore::logs);
	fixture.lane.store_value(own_value, encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
	CHECK(find_store(own_value) == LocalStore::run);
}
