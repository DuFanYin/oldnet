// Tests of Lane: values made for other nodes, values read from a log, and missing table rows.
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

// A value made for other nodes stays in memory for a timeout after it was made or last asked for; at exactly the
// timeout it is still there. A step's own value does not expire. Neither does a value made for others that the node's
// own step has taken since.
TEST(lane_keeps_a_value_made_for_others_for_a_timeout_after_the_last_ask)
{
	OneLane fixture;
	fixture.begin_request();
	fixture.store_request();
	OnDemandValues on_demand_values(fixture.lane, fixture.hosted_shard, fixture.compute);
	fixture.load_weights();
	const ValueName other = partial_sum_name(fixture.request, 0, head_allreduce, 0),
			head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			step = stage_output_name(fixture.request, 0, 1);
	const uint64_t timeout = 1000;
	const auto store_made = [&](const ValueName &name, uint64_t at) {
		CHECK(on_demand_values.finish_head(name.step, at) == name);
		fixture.lane.store_on_demand_value(name, std::vector<char>{ 'm' });
	};
	const auto drop_expired = [&](uint64_t now) {
		fixture.lane.drop_on_demand_values(on_demand_values.take_expired(now, timeout, fixture.verify));
	};
	store_made(other, 100);
	store_made(head, 100);
	fixture.lane.store_value(step, encode_stage_output({ 7 }, std::vector<char>{ 's' }));
	CHECK(fixture.lane.find_value(other) && fixture.lane.find_value(head) && fixture.lane.find_value(step));
	drop_expired(500);
	on_demand_values.record_ask(head, 3, 600);
	drop_expired(1100);
	CHECK(fixture.lane.find_value(other) && fixture.lane.find_value(head));
	drop_expired(1101);
	CHECK(!fixture.lane.find_value(other) && fixture.lane.find_value(head) && fixture.lane.find_value(step));
	drop_expired(1600);
	CHECK(fixture.lane.find_value(head));
	drop_expired(1601);
	CHECK(!fixture.lane.find_value(head) && fixture.lane.find_value(step));
	// a value that is made later has a timeout of its own
	store_made(other, 5000);
	drop_expired(6000);
	CHECK(fixture.lane.find_value(other));
	drop_expired(6001);
	CHECK(!fixture.lane.find_value(other) && fixture.lane.find_value(step));
	store_made(other, 7000);
	fixture.lane.store_value(other, { 't' });
	drop_expired(8001);
	CHECK(fixture.lane.find_value(other));
}

// A value read from a log is stored in memory only if a next step takes it from the log: it is of the lane's request,
// and of one of the next fetch_ahead_steps steps. A step that has all its inputs still waits while the storage is
// behind, and only then is the lane blocked by the storage.
TEST(lane_stores_a_value_read_from_a_log_only_if_a_next_step_takes_it)
{
	OneLane fixture(1);  // on the last stage, which takes stage 0's output
	fixture.begin_request();
	fixture.store_request();
	const std::vector<char> bytes = encode_stage_output({ 7 }, std::vector<char>{ 's' });
	const ValueName input = stage_output_name(fixture.request, 0, 0),
			other = stage_output_name(RequestId{ 6, 1 }, 0, 0);
	fixture.logs.put(
		LogId{ fixture.request, 1 }, input, std::make_shared<const std::vector<char>>(bytes), fixture.store);
	fixture.lane.store_logged_value(input, bytes);
	// there is no KV cache yet, so no step takes it
	CHECK(!fixture.lane.find_value(input) && !fixture.lane.is_blocked_by_storage());
	fixture.load_weights();
	CHECK(fixture.lane.advance() && fixture.lane.run()->kv_cache.last_step == before_first_step &&
		fixture.lane.can_replay(input));
	fixture.lane.store_logged_value(other, bytes);
	fixture.lane.store_logged_value(stage_output_name(fixture.request, 0, 1), bytes);  // no log holds it
	CHECK(!fixture.lane.find_value(other) && !fixture.lane.find_value(stage_output_name(fixture.request, 0, 1)));
	fixture.lane.store_logged_value(input, bytes);
	CHECK(fixture.lane.find_value(input) && *fixture.lane.find_value(input) == bytes &&
		!fixture.lane.is_blocked_by_storage());
	// Two steps of another request's log are not written yet. The next step has all its inputs and waits for them.
	const LogId other_log{ other.request, 1 };
	for (int32_t step = 0; step < max_unwritten_steps; step++)
		fixture.logs.put(other_log, stage_output_name(other.request, 0, step),
			std::make_shared<const std::vector<char>>(bytes), fixture.store);
	CHECK(!fixture.lane.advance() && !fixture.lane.run()->kv_cache.step && fixture.lane.is_blocked_by_storage() &&
		fixture.lane.storage_blocked_count() == 1);
	fixture.logs.find(other_log)->mark_written(other);
	CHECK(fixture.lane.advance() && fixture.lane.run()->kv_cache.step && !fixture.lane.is_blocked_by_storage());
}

// On a node without the tables, a backfilled step counts in the log's progress as soon as its shared values are here,
// though the log lacks the step's table rows.
TEST(lane_log_progress_counts_a_backfilled_step_without_its_table_rows)
{
	OneLane fixture;
	fixture.hosted_shard.restore({ 0 }, {});
	fixture.begin_request();
	fixture.store_request();
	CHECK(fixture.lane.step_inputs_outputs(0).table_rows == table_rows_name(fixture.request, 0, 0));
	fixture.lane.store_value(
		stage_output_name(fixture.request, 0, 0), encode_stage_output({ 7 }, std::vector<char>{ 's' }));
	CHECK(fixture.lane.log_progress().shared_through == 0);
}

// If the storage held no tables when the weights were loaded, the next step's table rows are missing until they are
// stored in memory. None are missing before there is a KV cache, or if the tables were there at the load.
TEST(lane_reports_missing_table_rows_until_they_are_stored)
{
	OneLane fixture;
	fixture.begin_request();
	fixture.store_request();
	fixture.load_weights();
	const ValueName rows = table_rows_name(fixture.request, 0, 0);
	CHECK(!fixture.lane.find_missing_rows());
	CHECK(fixture.lane.advance() && !fixture.lane.advance());
	CHECK(fixture.lane.find_missing_rows() == rows);
	// They are read from the node's own storage. Its log takes none: a replay reads them again.
	fixture.changes.run_value_puts.clear();
	fixture.lane.take_own_rows(rows, { 'r' });
	CHECK(!fixture.lane.find_missing_rows() && fixture.changes.run_value_puts.empty());
	const Log *log = fixture.logs.find(LogId{ fixture.request, 0 });
	CHECK(!log || !log->contains(rows));
	CHECK(fixture.lane.advance() && fixture.lane.run()->kv_cache.step && !fixture.lane.find_missing_rows());

	OneLane with_tables;
	with_tables.hosted_shard.restore({}, { 0 });
	with_tables.begin_request();
	with_tables.store_request();
	with_tables.load_weights();
	CHECK(with_tables.lane.advance() && !with_tables.lane.find_missing_rows());
}
