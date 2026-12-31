// Tests of Lane: values produced for other nodes, values read from a log, and missing table rows.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using lane_fixture::OneLane;
using lane_fixture::snapshot_bytes;
using lane_fixture::SnapshotLane;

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
	const auto put_produced = [&](const ValueName &name, uint64_t when) {
		CHECK(on_demand_values.finish_head(name.step, at(when)) == name);
		fixture.lane.run()->put_on_demand_value(name, std::vector<char>{ 'm' });
	};
	const auto drop_expired = [&](uint64_t now) {
		fixture.lane.run()->drop_on_demand_values(
			on_demand_values.take_expired(at(now), ns(timeout), fixture.verify));
	};
	put_produced(other, 100);
	put_produced(head, 100);
	fixture.lane.run()->put_value(step, encode_stage_output({ 7 }, std::vector<char>{ 's' }));
	CHECK(fixture.lane.run()->find_value(other) && fixture.lane.run()->find_value(head) &&
		fixture.lane.run()->find_value(step));
	drop_expired(500);
	on_demand_values.record_ask(head, 3, at(600));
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
	fixture.logs.put(LogId{ fixture.request, 1 }, input, share(std::vector<char>(bytes)), fixture.storage);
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
		fixture.logs.put(other_log, stage_output_name(other.request, 0, step), share(std::vector<char>(bytes)),
			fixture.storage);
	CHECK(!fixture.lane.run()->advance() && !fixture.lane.run()->kv_cache().step() &&
		fixture.lane.is_blocked_by_storage() && fixture.lane.storage_blocked_count() == 1);
	fixture.logs.find(other_log)->record_written(other);
	CHECK(fixture.lane.run()->advance() && fixture.lane.run()->kv_cache().step() &&
		!fixture.lane.is_blocked_by_storage());
}

// A run backfills only as many steps as fit in memory beside those of its log that wait to be written, wherever these
// are. A snapshot to install needs the outputs of earlier steps, so the backfill goes back behind them.
TEST(lane_backfills_no_more_steps_when_the_backfill_goes_back)
{
	OneLane fixture(1);
	fixture.begin_request();
	fixture.headers.put_value(request_name(fixture.request),
		encode_request(Request{ .id = fixture.request, .n_gen = 40, .prompt = { 7 } }));
	constexpr int32_t peers_logged_through = 30;
	constexpr int max_steps = 5;
	const auto first_asked = [&] {
		const std::vector<ValueName> names =
			fixture.lane.run()->log_values_to_fetch(peers_logged_through, max_steps, false);
		return names.empty() ? no_step : names.front().step;
	};
	const LogId id{ fixture.request, 1 };
	const auto input = [&](int32_t step) { return stage_output_name(fixture.request, 0, step); };
	for (int32_t step = 0; step < 15; step++)
		fixture.lane.run()->put_value(input(step), encode_stage_output({ 7 }, std::vector<char>{ 's' }));
	CHECK(fixture.storage.appended.back().second == Priority::background);
	for (int32_t step = 0; step < 10; step++)
		fixture.logs.find(id)->record_written(input(step));
	CHECK_EQ(first_asked(), no_step);  // steps 10 to 14 are in memory
	fixture.stored_objects.start_pull(snapshot_name(fixture.request, 1, 8, 0), 10);
	CHECK_EQ(first_asked(), no_step);
	fixture.logs.find(id)->record_written(input(12));
	const std::vector<ValueName> names =
		fixture.lane.run()->log_values_to_fetch(peers_logged_through, max_steps, false);
	CHECK(!names.empty() && std::ranges::all_of(names, [](const ValueName &name) { return name.step == 0; }));
}

// The steps next to the KV cache are left to the run, which asks for their inputs ahead, but not while the request
// waits for this node: then what the logs have of them is backfilled first.
TEST(lane_backfills_the_steps_next_to_its_kv_cache_while_the_request_waits_for_it)
{
	OneLane fixture(1);
	fixture.load_weights();
	fixture.begin_request();
	fixture.put_request();
	CHECK(fixture.lane.run()->advance() && fixture.lane.run()->kv_cache().last_step == before_first_step);
	const auto first_asked = [&](bool is_waited_for) {
		const std::vector<ValueName> names = fixture.lane.run()->log_values_to_fetch(3, 5, is_waited_for);
		return names.empty() ? no_step : names.front().step;
	};
	CHECK_EQ(first_asked(false), before_first_step + fetch_ahead_steps + 1);
	CHECK_EQ(first_asked(true), 0);
}

TEST(lane_log_progress_counts_a_backfilled_step_without_its_table_rows)
{
	OneLane fixture;
	fixture.stored_objects.restore({ 0 }, {});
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
	CHECK(fixture.lane.run()->advance() && fixture.lane.run()->kv_cache().step() &&
		!fixture.lane.run()->find_missing_rows());

	OneLane with_tables;
	with_tables.stored_objects.restore({}, { 0 });
	with_tables.begin_request();
	with_tables.put_request();
	with_tables.load_weights();
	CHECK(with_tables.lane.run()->advance() && !with_tables.lane.run()->find_missing_rows());
}

// ---- snapshots of the KV cache

TEST(lane_installs_the_latest_snapshot_that_its_log_is_whole_through)
{
	SnapshotLane node;
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	node.stored_objects.record_stored(node.snapshot(0, 3), snapshot_bytes);
	for (int32_t step = 0; step <= 1; step++) {
		node.log_output(step);
		node.log_partial_sum(0, step);
	}
	node.advance();
	// the log is whole through step 1, not through step 3
	CHECK(node.compute.loaded_snapshots == std::vector{ node.snapshot(0, 1) });
	const RequestRun &run = *node.lane.run();
	CHECK(run.kv_cache().installing_step() == 1 && run.kv_cache().last_step == before_first_step);
	CHECK(!run.find_missing_rows(), "no step is next while the snapshot is being loaded");
	node.lane.run()->on_kv_cache_loaded(1, true);
	CHECK(run.kv_cache().last_step == 1 && run.kv_cache().installed_step == 1 && !run.kv_cache().installing_step());
	CHECK(run.find_missing_rows() && run.find_missing_rows()->step == 2, "the step after the snapshot is next");
	node.lane.update_record();
	CHECK_EQ(node.lane.record().kv_cache_step, 1);
}

// The step changes the KV cache, so the compute side is asked for nothing else of it until the step is done.
TEST(lane_installs_no_snapshot_while_a_step_is_being_computed)
{
	SnapshotLane node;
	node.advance();
	RequestRun &run = *node.lane.run();
	run.take_own_rows(run.find_missing_rows().value(), { 'r' });
	node.advance();
	CHECK(run.kv_cache().step() && run.kv_cache().step()->step == 0);
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	for (int32_t step = 0; step <= 1; step++) {
		node.log_output(step);
		node.log_partial_sum(0, step);
	}
	node.advance();
	CHECK(node.compute.loaded_snapshots.empty() && !run.kv_cache().installing_step());
	run.on_step_done(0, {});
	node.advance();
	CHECK(node.compute.loaded_snapshots == std::vector{ node.snapshot(0, 1) });
}

TEST(lane_installs_no_snapshot_past_the_shared_values_of_its_log)
{
	SnapshotLane node;
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	node.log_output(0);
	node.log_partial_sum(0, 0);
	node.log_partial_sum(0, 1);
	node.advance();
	CHECK(node.compute.loaded_snapshots.empty() && !node.lane.run()->kv_cache().installing_step(),
		"the log lacks the output of step 1");
	CHECK(node.lane.run()->find_missing_rows() && node.lane.run()->find_missing_rows()->step == 0,
		"the node computes from the first step instead");
}

TEST(lane_installs_no_snapshot_past_its_partial_sums_of_the_handoff)
{
	SnapshotLane node;
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	node.log_output(0);
	node.log_output(1);
	node.log_partial_sum(0, 0);
	node.log_partial_sum(1, 1);  // of another shard
	node.advance();
	CHECK(node.compute.loaded_snapshots.empty() && !node.lane.run()->kv_cache().installing_step(),
		"the log lacks the shard's partial sum of step 1");
}

// The last stage alone yields tokens. The token of a step that its KV cache includes can come from no step of this node
// any more, so its header must have it before.
TEST(lane_installs_no_snapshot_past_the_tokens_of_its_header_on_the_last_stage)
{
	const Layout layout = make_block_layout(2, 1, 5, 1);
	const ValueName snapshot = snapshot_name(RequestId{ 5, 1 }, 1, 1, 0);
	for (const int32_t last_token_step : { 0, 1 }) {
		OneLane node(1, lane_fixture::with_snapshots(layout), layout);  // on the last of two stages
		node.stored_objects.restore({ 1 }, {});
		node.stored_objects.record_stored(snapshot, snapshot_bytes);
		node.begin_request();
		node.put_request();
		node.load_weights();
		const SharedBytes bytes = share(std::vector<char>(8, char{ 1 }));
		for (int32_t step = 0; step <= 1; step++) {
			const LogId log{ node.request, 1 };
			node.logs.put(log, stage_output_name(node.request, 0, step), bytes, node.storage);
			node.logs.put(log, stage_output_name(node.request, 1, step), bytes, node.storage);
			node.logs.put(log, sum_name(node.request, 1, head_allreduce, step), bytes, node.storage);
		}
		for (int32_t step = 0; step <= last_token_step; step++)
			node.headers.put_value(token_name(node.request, step), encode_token(7));
		while (node.lane.run()->advance()) {
		}
		const bool has_every_token = last_token_step == 1;
		CHECK_EQ(node.compute.loaded_snapshots.size(), has_every_token ? 1u : 0u);
		CHECK_EQ(node.lane.run()->kv_cache().installing_step().has_value(), has_every_token);
	}
}

TEST(lane_goes_on_computing_when_a_snapshot_was_dropped_before_it_was_read)
{
	SnapshotLane node;
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	for (int32_t step = 0; step <= 1; step++) {
		node.log_output(step);
		node.log_partial_sum(0, step);
	}
	node.advance();
	node.stored_objects.drop_snapshot(node.snapshot(0, 1));
	node.lane.run()->on_kv_cache_loaded(1, false);
	node.advance();
	const RequestRun &run = *node.lane.run();
	CHECK(run.kv_cache().last_step == before_first_step && !run.kv_cache().installing_step());
	CHECK_EQ(node.compute.loaded_snapshots.size(), 1u);
	CHECK(run.find_missing_rows() && run.find_missing_rows()->step == 0);
}
