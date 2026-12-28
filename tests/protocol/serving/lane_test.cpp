// Tests of Lane: values produced for other nodes, values read from a log, and missing table rows.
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

// At exactly the timeout the value is still there. A step's own value does not expire. Neither does a value produced
// for others that the node's own step has stored since.
TEST(lane_keeps_a_value_produced_for_others_for_a_timeout_after_the_last_ask)
{
	OneLane fixture;
	fixture.begin_request();
	fixture.put_request();
	OnDemandValues on_demand_values(*fixture.lane.run(), fixture.hosted_shard, fixture.compute);
	fixture.load_weights();
	const ValueName other = partial_sum_name(fixture.request, 0, head_allreduce, 0),
			head = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			step = stage_output_name(fixture.request, 0, 1);
	const uint64_t timeout = 1000;
	const auto put_produced = [&](const ValueName &name, uint64_t at) {
		CHECK(on_demand_values.finish_head(name.step, at) == name);
		fixture.lane.run()->put_on_demand_value(name, std::vector<char>{ 'm' });
	};
	const auto drop_expired = [&](uint64_t now) {
		fixture.lane.run()->drop_on_demand_values(on_demand_values.take_expired(now, timeout, fixture.verify));
	};
	put_produced(other, 100);
	put_produced(head, 100);
	fixture.lane.run()->put_value(step, encode_stage_output({ 7 }, std::vector<char>{ 's' }));
	CHECK(fixture.lane.run()->find_value(other) && fixture.lane.run()->find_value(head) &&
		fixture.lane.run()->find_value(step));
	drop_expired(500);
	on_demand_values.record_ask(head, 3, 600);
	drop_expired(1100);
	CHECK(fixture.lane.run()->find_value(other) && fixture.lane.run()->find_value(head));
	drop_expired(1101);
	CHECK(!fixture.lane.run()->find_value(other) && fixture.lane.run()->find_value(head) &&
		fixture.lane.run()->find_value(step));
	drop_expired(1600);
	CHECK(fixture.lane.run()->find_value(head));
	drop_expired(1601);
	CHECK(!fixture.lane.run()->find_value(head) && fixture.lane.run()->find_value(step));
	// a value that is produced later has a timeout of its own
	put_produced(other, 5000);
	drop_expired(6000);
	CHECK(fixture.lane.run()->find_value(other));
	drop_expired(6001);
	CHECK(!fixture.lane.run()->find_value(other) && fixture.lane.run()->find_value(step));
	put_produced(other, 7000);
	fixture.lane.run()->put_value(other, { 't' });
	drop_expired(8001);
	CHECK(fixture.lane.run()->find_value(other));
}

// It is of the lane's request, and of one of the next fetch_ahead_steps steps. A step that has all its inputs still
// waits while the storage is behind, and only then is the lane blocked by the storage.
TEST(lane_puts_a_value_read_from_a_log_in_memory_only_if_a_next_step_takes_it)
{
	OneLane fixture(1);  // on the last stage, which takes stage 0's output
	fixture.begin_request();
	fixture.put_request();
	const std::vector<char> bytes = encode_stage_output({ 7 }, std::vector<char>{ 's' });
	const ValueName input = stage_output_name(fixture.request, 0, 0),
			other = stage_output_name(RequestId{ 6, 1 }, 0, 0);
	fixture.logs.put(
		LogId{ fixture.request, 1 }, input, std::make_shared<const std::vector<char>>(bytes), fixture.storage);
	fixture.lane.run()->put_logged_value(input, bytes);
	// there is no KV cache yet, so no step takes it
	CHECK(!fixture.lane.run()->find_value(input) && !fixture.lane.is_blocked_by_storage());
	fixture.load_weights();
	CHECK(fixture.lane.run()->advance() && fixture.lane.run()->kv_cache().last_step == before_first_step &&
		fixture.lane.run()->can_replay(input));
	fixture.lane.run()->put_logged_value(other, bytes);
	fixture.lane.run()->put_logged_value(stage_output_name(fixture.request, 0, 1), bytes);  // no log holds it
	CHECK(!fixture.lane.run()->find_value(other) &&
		!fixture.lane.run()->find_value(stage_output_name(fixture.request, 0, 1)));
	fixture.lane.run()->put_logged_value(input, bytes);
	CHECK(fixture.lane.run()->find_value(input) && *fixture.lane.run()->find_value(input) == bytes &&
		!fixture.lane.is_blocked_by_storage());
	// Two steps of another request's log are not written yet. The next step has all its inputs and waits for them.
	const LogId other_log{ other.request, 1 };
	for (int32_t step = 0; step < max_unwritten_steps; step++)
		fixture.logs.put(other_log, stage_output_name(other.request, 0, step),
			std::make_shared<const std::vector<char>>(bytes), fixture.storage);
	CHECK(!fixture.lane.run()->advance() && !fixture.lane.run()->kv_cache().step &&
		fixture.lane.is_blocked_by_storage() && fixture.lane.storage_blocked_count() == 1);
	fixture.logs.find(other_log)->record_written(other);
	CHECK(fixture.lane.run()->advance() && fixture.lane.run()->kv_cache().step &&
		!fixture.lane.is_blocked_by_storage());
}

TEST(lane_log_progress_counts_a_backfilled_step_without_its_table_rows)
{
	OneLane fixture;
	fixture.hosted_shard.restore({ 0 }, {});
	fixture.begin_request();
	fixture.put_request();
	CHECK(fixture.lane.run()->step_inputs_outputs(0).table_rows == table_rows_name(fixture.request, 0, 0));
	fixture.lane.run()->put_value(
		stage_output_name(fixture.request, 0, 0), encode_stage_output({ 7 }, std::vector<char>{ 's' }));
	CHECK(fixture.lane.run()->log_progress().shared_through == 0);
}

// None are missing before there is a KV cache, or if the storage held the tables when the weights were loaded.
TEST(lane_reports_missing_table_rows_until_they_are_in_memory)
{
	OneLane fixture;
	fixture.begin_request();
	fixture.put_request();
	fixture.load_weights();
	const ValueName rows = table_rows_name(fixture.request, 0, 0);
	CHECK(!fixture.lane.run()->find_missing_rows());
	CHECK(fixture.lane.run()->advance() && !fixture.lane.run()->advance());
	CHECK(fixture.lane.run()->find_missing_rows() == rows);
	// They are read from the node's own storage. Its log takes none: a replay reads them again.
	fixture.changes.run_value_puts.clear();
	fixture.lane.run()->take_own_rows(rows, { 'r' });
	CHECK(!fixture.lane.run()->find_missing_rows() && fixture.changes.run_value_puts.empty());
	const Log *log = fixture.logs.find(LogId{ fixture.request, 0 });
	CHECK(!log || !log->contains(rows));
	CHECK(fixture.lane.run()->advance() && fixture.lane.run()->kv_cache().step &&
		!fixture.lane.run()->find_missing_rows());

	OneLane with_tables;
	with_tables.hosted_shard.restore({}, { 0 });
	with_tables.begin_request();
	with_tables.put_request();
	with_tables.load_weights();
	CHECK(with_tables.lane.run()->advance() && !with_tables.lane.run()->find_missing_rows());
}
