// Tests of the logs: which values a stage's log records, one log (Log), and the logs of a node (Logs).
#include <algorithm>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/reduce.h"
#include "protocol/serving/log.h"
#include "tests/check.h"
#include "tests/protocol/null_storage.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 }, r2{ 9, 2 };
const GroupConfig no_snapshots;
const GroupConfig with_snapshots = [] {
	GroupConfig group_config;
	group_config.snapshot_every = 2;
	return group_config;
}();

struct Storage : tests::NullStorage {
	std::vector<std::pair<LogId, ValueName>> put, read;
	std::vector<LogId> dropped;
	std::vector<Priority> put_priorities;  // of each value put
	void append_log(const LogId &id, const ValueName &name, SharedBytes, Priority priority) override
	{
		put.emplace_back(id, name);
		put_priorities.push_back(priority);
	}
	void read_log(const LogId &id, const ValueName &name, Priority) override { read.emplace_back(id, name); }
	void drop_log(const LogId &id) override { dropped.push_back(id); }
};

// checks: verifies, so it looks again at a step that would be skipped. skips: does not.
const Verifier checks(true, {}), skips(false, {});

// how many bytes were put and are not yet written
uint64_t putting_bytes(const Log &log)
{
	uint64_t total = 0;
	for (const auto &[name, size] : log.unwritten_values(LoggedFor::step))
		total += size;
	return total;
}
uint64_t putting_bytes(const Logs &logs)
{
	uint64_t total = 0;
	for (const auto &[id, log] : logs.all())
		total += putting_bytes(log);
	return total;
}

SharedBytes bytes(char fill) { return share(std::vector<char>(4, fill)); }

// Three stages of three shards. Besides the handoff and the head's all-reduce, a step waits at two all-reduces on stage
// 0, at one on stage 1 and at none on stage 2.
GroupConfig make_group_config(const Layout &layout)
{
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	const int allreduce_counts[] = { 2, 1, 0 };
	for (int32_t stage = 0; stage < layout.G; stage++) {
		group_config.model.stages[stage].allreduces.resize(static_cast<size_t>(allreduce_counts[stage]));
		group_config.model.stages[stage].weights_bytes = group_config.range_bytes;
		group_config.model.stages[stage].tables_bytes =
			layout.reads_tables(stage) ? group_config.range_bytes : 0;
	}
	return group_config;
}

}  // namespace

// - stage 0, on a node without the tables: the table rows, the sums of the two all-reduces, the stage's output, and the
//   shard's own partial sum of the handoff;
// - stage 1: also stage 0's output and the sum of its handoff, but no table rows;
// - the last stage, at a step that yields a token: also the head's sum, and the stage's output, which is the head's
//   input.
TEST(log_records_the_values_of_a_step_by_stage)
{
	const Layout layout = make_block_layout(3, 3, 22, 3);
	const Graph graph(layout, make_group_config(layout));
	const RequestSteps steps(20, 8, 4);  // 3 prompt steps, 6 steps in all; tokens from step 2 on
	CHECK(logged_values(layout, 1, graph.step_inputs_outputs(r1, steps, 1, 21, {}, 1)) ==
		(std::vector<ValueName>{ table_rows_name(r1, 0, 1), sum_name(r1, 0, 0, 1), sum_name(r1, 0, 1, 1),
			stage_output_name(r1, 0, 1), partial_sum_name(r1, 1, handoff_allreduce, 1) }));
	// this node stores the tables, and the step's input is a token
	CHECK(logged_values(layout, 1, graph.step_inputs_outputs(r1, steps, 1, 1, {}, 3)).size() == 4);
	CHECK(logged_values(layout, 4, graph.step_inputs_outputs(r1, steps, 4, 4, {}, 1)) ==
		(std::vector<ValueName>{ stage_output_name(r1, 0, 1), sum_name(r1, 0, handoff_allreduce, 1),
			sum_name(r1, 1, 0, 1), stage_output_name(r1, 1, 1),
			partial_sum_name(r1, 4, handoff_allreduce, 1) }));
	CHECK(logged_values(layout, 7, graph.step_inputs_outputs(r1, steps, 7, 7, {}, 1)) ==
		(std::vector<ValueName>{ stage_output_name(r1, 1, 1), sum_name(r1, 1, handoff_allreduce, 1) }));
	CHECK(logged_values(layout, 7, graph.step_inputs_outputs(r1, steps, 7, 7, {}, 2)) ==
		(std::vector<ValueName>{ stage_output_name(r1, 1, 2), sum_name(r1, 1, handoff_allreduce, 2),
			sum_name(r1, 2, head_allreduce, 2), stage_output_name(r1, 2, 2) }));
	for (const ValueName &name : { request_name(r1), token_name(r1, 2), partial_sum_name(r1, 1, 0, 1),
		     partial_sum_name(r1, 2, handoff_allreduce, 1), slice_name(sum_name(r1, 0, 0, 1), 1),
		     slice_name(partial_sum_name(r1, 1, handoff_allreduce, 1), 1), stage_output_name(r1, 1, 1),
		     sum_name(r1, 0, handoff_allreduce, 1), sum_name(r1, 1, 0, 1), table_rows_name(r1, 1, 1) })
		CHECK(!is_logged(layout, 1, name), name.str());
}

// is_logged, which Graph::holds uses, knows only the name. logged_values, which the log's progress uses, knows what the
// step takes and gives. The two must agree. Table rows are left out, because no record says that a log holds them.
TEST(log_records_every_value_that_is_logged_says_it_does)
{
	for (const Layout &layout : { make_block_layout(3, 3, 22, 3), make_block_layout(3, 1, 5, 1) }) {
		const Graph graph(layout, make_group_config(layout));
		const RequestSteps steps(20, 8, 4);
		for (int32_t step : { 0, 1, 2, 4 }) {
			std::set<ValueName> used_names;                    // by any node, on any shard, at this step
			std::map<int32_t, std::vector<ValueName>> logged;  // by shard: what its log records
			for (int32_t shard = 0; shard < layout.S; shard++) {
				// the last node takes its table rows from another node
				const StepInputsOutputs inputs_outputs =
					graph.step_inputs_outputs(r1, steps, shard, layout.N - 1, {}, step);
				for (const std::optional<ValueName> &name :
					{ inputs_outputs.input, inputs_outputs.table_rows })
					if (name)
						used_names.insert(*name);
				for (const Allreduce &allreduce : inputs_outputs.allreduces) {
					used_names.insert(allreduce.sum);
					used_names.insert(allreduce.partial_sums.begin(), allreduce.partial_sums.end());
					used_names.insert(allreduce.gathered_partial_sums.begin(),
						allreduce.gathered_partial_sums.end());
				}
				used_names.insert(inputs_outputs.outputs.begin(), inputs_outputs.outputs.end());
				logged[shard] = logged_values(layout, shard, inputs_outputs);
			}
			CHECK(used_names.size() > static_cast<size_t>(layout.S));
			for (int32_t shard = 0; shard < layout.S; shard++)
				for (const ValueName &name : used_names)
					if (name.kind != ValueKind::table_rows && is_logged(layout, shard, name))
						CHECK(std::find(logged[shard].begin(), logged[shard].end(), name) !=
								logged[shard].end(),
							std::format("shard {} step {}: {}", shard, step, name.str()));
		}
	}
}

TEST(log_holds_a_value_once_it_is_put_and_writes_it_once)
{
	Storage storage;
	const LogId id{ r1, 1 };
	Log log(id);
	const ValueName a0 = stage_output_name(r1, 0, 0), b0 = sum_name(r1, 1, 0, 0), a1 = stage_output_name(r1, 0, 1),
			b1 = sum_name(r1, 1, 0, 1);
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		if (step > 1)
			return std::nullopt;
		return std::vector<ValueName>{ stage_output_name(r1, 0, step), sum_name(r1, 1, 0, step) };
	} };
	log.append(a0, bytes('a'), storage);
	log.append(a0, bytes('a'), storage);
	CHECK(storage.put.size() == 1 && storage.put[0].first == id && storage.put[0].second == a0);
	CHECK(log.is_unwritten(a0) && log.contains(a0) &&
		log.update_progress(4, log_names, checks).shared_through == before_first_step &&
		putting_bytes(log) == 4);
	log.append(b0, bytes('b'), storage);
	// put is enough: it need not be written
	CHECK(log.update_progress(4, log_names, checks).shared_through == 0 && putting_bytes(log) == 8);
	log.record_written(a0);
	CHECK(log.contains(a0) && !log.is_unwritten(a0) && putting_bytes(log) == 4);
	log.append(a0, bytes('a'), storage);  // written already: not put again
	log.record_written(b1);               // never put: ignored
	CHECK(storage.put.size() == 2 && !log.contains(b1) && putting_bytes(log) == 4);
	log.append(b1, bytes('d'), storage);
	CHECK(log.update_progress(4, log_names, checks).shared_through == 0);  // step 1 lacks a1
	log.append(a1, bytes('c'), storage);
	CHECK(log.update_progress(4, log_names, checks).shared_through == 1 && log.contains(a0) && log.contains(b1));
	log.drop(storage);
	CHECK(storage.dropped == std::vector<LogId>{ id } && !log.contains(a0) &&
		log.unwritten_values(LoggedFor::step).empty() &&
		log.update_progress(4, log_names, checks).shared_through == before_first_step);
	Log restored(id);
	restored.restore({ a0, b0, a1 });
	CHECK(restored.contains(a1) && !restored.contains(b1) &&
		restored.update_progress(4, log_names, checks).shared_through == 0);
	restored.append(b0, bytes('b'), storage);
	CHECK(storage.put.size() == 4);
}

// A name that a passed step did not have is not held, whatever the later steps have. A partial sum of the handoff is
// held for its own shard alone.
TEST(log_keeps_the_names_a_passed_step_had)
{
	Storage storage;
	Log log(LogId{ r1, 0 });
	// What a step (0 to 3) puts in the log: table rows only while `rows` is true.
	bool rows = true;
	int32_t shard = 1;
	const auto names = [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		if (step > 3)
			return std::nullopt;
		std::vector<ValueName> step_names{ stage_output_name(r1, 0, step),
			partial_sum_name(r1, shard, handoff_allreduce, step) };
		if (rows)
			step_names.push_back(table_rows_name(r1, 0, step));
		return step_names;
	};
	const auto log_names = [&] { return LoggedNamesByStep{ { .shard = shard, .storage_version = rows }, names }; };
	for (int32_t step = 0; step < 2; step++)
		for (const ValueName &name : *names(step))
			log.append(name, bytes('a'), storage);
	// step 2 lacks all of its values
	CHECK(log.update_progress(1, log_names(), checks) == (LogProgress{ 1, 1 }));
	rows = false;  // the storage holds the tables from step 2 on
	for (int32_t step = 2; step < 4; step++)
		for (const ValueName &name : *names(step))
			log.append(name, bytes('a'), storage);
	CHECK(log.update_progress(1, log_names(), checks) == (LogProgress{ 3, 3 }) &&
		log.contains(table_rows_name(r1, 0, 1)) && !log.contains(table_rows_name(r1, 0, 2)) &&
		!log.contains(table_rows_name(r1, 0, 3)));
	shard = 2;  // on shard 2: no partial sum of it was put
	CHECK(log.update_progress(2, log_names(), checks) == (LogProgress{ 3, before_first_step }) &&
		!log.contains(partial_sum_name(r1, 2, handoff_allreduce, 0)) &&
		log.contains(partial_sum_name(r1, 1, handoff_allreduce, 0)));
	CHECK(log.partial_sum_shards() == std::vector<int32_t>{ 1 });
	shard = 1;
	CHECK(log.update_progress(1, log_names(), checks) == (LogProgress{ 3, 3 }));
}

// Neither count waits for the other. A backfilled log has only the shared values until the steps are computed. A gap
// ends a count.
TEST(log_counts_shared_values_and_partial_sums_separately)
{
	Storage storage;
	Log log(LogId{ r1, 0 });
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		return step > 5 ? std::nullopt
				: std::optional(std::vector<ValueName>{ stage_output_name(r1, 0, step),
					  partial_sum_name(r1, 1, handoff_allreduce, step) });
	} };
	for (int32_t step = 0; step < 4; step++)
		log.append(stage_output_name(r1, 0, step), bytes('a'), storage);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, before_first_step }));
	log.append(partial_sum_name(r1, 1, handoff_allreduce, 1), bytes('a'), storage);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, before_first_step }));
	log.append(partial_sum_name(r1, 1, handoff_allreduce, 0), bytes('a'), storage);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, 1 }) &&
		log.update_progress(0, log_names, checks) == (LogProgress{ 3, before_first_step }));
	for (int32_t step = 2; step < 5; step++)
		log.append(partial_sum_name(r1, 1, handoff_allreduce, step), bytes('a'), storage);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, 4 }));
}

TEST(log_checks_an_incomplete_step_again_when_its_names_change)
{
	Storage storage;
	Log log(LogId{ r1, 0 });
	const auto log_names = [&](bool with_sum) {
		return LoggedNamesByStep{ { .shard = 0, .storage_version = with_sum },
			[with_sum](int32_t step) -> std::optional<std::vector<ValueName>> {
			if (step > 0)
				return std::nullopt;
			return with_sum
				? std::vector<ValueName>{ sum_name(r1, 0, 0, step), stage_output_name(r1, 0, step) }
				: std::vector<ValueName>{ stage_output_name(r1, 0, step) };
		} };
	};
	log.append(stage_output_name(r1, 0, 0), bytes('a'), storage);
	CHECK(log.update_progress(0, log_names(true), checks).shared_through == before_first_step &&
		log.update_progress(0, log_names(true), checks).shared_through == before_first_step);
	CHECK(log.update_progress(0, log_names(false), checks).shared_through == 0);
}

// A backfilled log has no table rows and is complete all the same. The rows that the node's own steps took stay in the
// log for a replay, though a step before them has none.
TEST(log_progress_does_not_count_table_rows)
{
	Storage storage;
	Log log(LogId{ r1, 0 });
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		return step > 5 ? std::nullopt
				: std::optional(std::vector<ValueName>{
					  table_rows_name(r1, 0, step), stage_output_name(r1, 0, step) });
	} };
	for (int32_t step = 0; step < 4; step++)
		log.append(stage_output_name(r1, 0, step), bytes('a'), storage);
	CHECK(log.update_progress(1, log_names, checks).shared_through == 3 &&
		!log.contains(table_rows_name(r1, 0, 0)));
	for (int32_t step : { 0, 1, 3 }) {
		log.append(table_rows_name(r1, 0, step), bytes('r'), storage);
		CHECK(log.update_progress(1, log_names, checks).shared_through == 3 &&
			log.contains(table_rows_name(r1, 0, step)));
	}
	CHECK(!log.contains(table_rows_name(r1, 0, 2)));
	Log rows_only(LogId{ r1, 0 });
	rows_only.append(table_rows_name(r1, 0, 0), bytes('r'), storage);
	CHECK(rows_only.empty() && rows_only.update_progress(1, log_names, checks) == LogProgress{});
}

// At a stage without a handoff no step has a partial sum, and still no step past the first incomplete one is looked at.
TEST(log_progress_costs_only_the_steps_it_advances)
{
	Storage storage;
	Log log(LogId{ r1, 2 });
	int steps_asked = 0;
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		steps_asked++;
		return step < 2000 ? std::optional(std::vector<ValueName>{ stage_output_name(r1, 1, step) })
				   : std::nullopt;
	} };
	CHECK(log.update_progress(7, log_names, skips).shared_through == before_first_step && steps_asked <= 2);
	log.append(stage_output_name(r1, 1, 0), bytes('a'), storage);
	log.append(stage_output_name(r1, 1, 1), bytes('a'), storage);
	steps_asked = 0;
	// the two steps, and the next one
	CHECK(log.update_progress(7, log_names, skips).shared_through == 1 && steps_asked <= 3,
		std::format("{} steps asked", steps_asked));
	steps_asked = 0;
	log.append(stage_output_name(r1, 1, 3), bytes('a'), storage);
	CHECK(log.update_progress(7, log_names, skips).shared_through == 1 && steps_asked == 0);
	// when verifying, the step is looked at again and lacks the same value
	CHECK(log.update_progress(7, log_names, checks).shared_through == 1 && steps_asked == 1);
	steps_asked = 0;
	log.append(stage_output_name(r1, 1, 2), bytes('a'), storage);
	CHECK(log.update_progress(7, log_names, checks).shared_through == 3);
}

TEST(logs_are_restored_found_read_and_dropped_by_request)
{
	Storage storage;
	Logs logs;
	logs.restore({ StoredLog{ LogId{ r1, 0 }, { stage_output_name(r1, 0, 0) } }, StoredLog{ LogId{ r1, 2 }, {} },
		StoredLog{ LogId{ r2, 1 }, {} } });
	CHECK(logs.all().size() == 3 && logs.find(LogId{ r1, 0 }) &&
		logs.find(LogId{ r1, 0 })->contains(stage_output_name(r1, 0, 0)) && !logs.find(LogId{ r1, 1 }));
	CHECK(!logs.find(LogId{ r1, 0 })->empty() && logs.find(LogId{ r1, 0 })->partial_sum_shards().empty() &&
		logs.find(LogId{ r1, 2 })->empty());
	logs.put(LogId{ r1, 1 }, stage_output_name(r1, 0, 1), bytes('x'), storage);
	logs.put(LogId{ r2, 1 }, stage_output_name(r2, 0, 1), bytes('y'), storage);
	CHECK(logs.all().size() == 4 && putting_bytes(logs) == 8);
	// the last used log comes first, and putting a value again counts as a use
	CHECK(logs.by_last_use().size() == 4 && logs.by_last_use()[0] == logs.find(LogId{ r2, 1 }) &&
		logs.by_last_use()[1] == logs.find(LogId{ r1, 1 }));
	logs.put(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), bytes('z'), storage);
	CHECK(logs.by_last_use()[0] == logs.find(LogId{ r1, 0 }) &&
		logs.by_last_use()[1] == logs.find(LogId{ r2, 1 }) && putting_bytes(logs) == 8);
	CHECK(logs.find_log_with(stage_output_name(r1, 0, 0)) == logs.find(LogId{ r1, 0 }) &&
		logs.find_log_with(stage_output_name(r1, 0, 1)) == logs.find(LogId{ r1, 1 }));
	CHECK(!logs.find_log_with(stage_output_name(r1, 0, 2)) && !logs.find_log_with(stage_output_name(r2, 0, 0)));
	logs.find(LogId{ r1, 1 })->record_written(stage_output_name(r1, 0, 1));
	CHECK(putting_bytes(logs) == 4 && logs.find_log_with(stage_output_name(r1, 0, 1)) == logs.find(LogId{ r1, 1 }));
	// one read at a time; another one after the storage has answered; none for a value that no log holds
	CHECK(logs.start_read(stage_output_name(r1, 0, 0), Priority::step, storage) &&
		logs.start_read(stage_output_name(r1, 0, 0), Priority::background, storage) &&
		logs.is_reading(stage_output_name(r1, 0, 0), Priority::step));
	CHECK(!logs.start_read(stage_output_name(r1, 0, 2), Priority::background, storage) &&
		!logs.is_reading(stage_output_name(r1, 0, 2), Priority::extra_copy));
	CHECK(storage.read ==
		(std::vector<std::pair<LogId, ValueName>>{ { LogId{ r1, 0 }, stage_output_name(r1, 0, 0) } }));
	CHECK(logs.finish_read(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), true));
	CHECK(!logs.is_reading(stage_output_name(r1, 0, 0), Priority::extra_copy) &&
		logs.start_read(stage_output_name(r1, 0, 0), Priority::background, storage) &&
		storage.read.size() == 2 && logs.drop_version() == 0);
	// the read failed and the log holds the value: finish_read says so, and the log is as it was
	CHECK(!logs.finish_read(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), false));
	CHECK(!logs.is_reading(stage_output_name(r1, 0, 0), Priority::extra_copy) &&
		logs.find_log_with(stage_output_name(r1, 0, 0)) && logs.drop_version() == 0);
	CHECK(logs.start_read(stage_output_name(r1, 0, 0), Priority::background, storage) && storage.read.size() == 3);
	logs.drop_logs_through(r1, storage);
	CHECK(logs.all().size() == 1 && logs.find(LogId{ r2, 1 }) &&
		storage.dropped == (std::vector<LogId>{ LogId{ r1, 0 }, LogId{ r1, 1 }, LogId{ r1, 2 } }) &&
		logs.drop_version() == 3);
	// the log was dropped while the value was read: this does not matter
	CHECK(logs.finish_read(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), false));
}

// A node came from stage 0 to stage 1, which takes stage 0's outputs. They are in the log of stage 0: they count for
// stage 1 and are not written again. Then the node goes back, and an output that it got at stage 1 counts for stage 0.
TEST(logs_have_a_value_once_and_it_counts_at_both_stages_that_log_it)
{
	Storage storage;
	Logs logs;
	const LogId first{ r1, 0 }, second{ r1, 1 };
	const auto output = [](int32_t step) { return stage_output_name(r1, 0, step); };
	const auto sum = [](int32_t stage, int32_t step) { return sum_name(r1, stage, 0, step); };
	const auto shared_through = [&](const LogId &log) {
		const auto names = [&](int32_t step) -> LoggedNamesByStep::Names {
			if (step >= 4)
				return std::nullopt;
			return std::vector{ output(step), sum(log.stage, step) };
		};
		return logs.update_progress(log, log.stage, { { .shard = log.stage }, names }, checks).shared_through;
	};
	CHECK(shared_through(first) == before_first_step, "there is no log");
	for (int32_t step = 0; step < 2; step++) {
		logs.put(first, output(step), bytes('x'), storage);
		logs.put(first, sum(0, step), bytes('s'), storage);
	}
	logs.put(first, sum(0, 2), bytes('s'), storage);
	CHECK(shared_through(first) == 1);
	const uint64_t written_before = putting_bytes(logs);
	logs.put(second, output(0), bytes('x'), storage);
	CHECK(putting_bytes(logs) == written_before && logs.find_log_with(output(0)) == logs.find(first));
	logs.put(second, sum(1, 0), bytes('s'), storage);
	logs.put(second, sum(1, 1), bytes('s'), storage);
	CHECK(shared_through(second) == 1);
	CHECK(logs.find_log_with(output(1)) == logs.find(first),
		"a step passed by another log's value leaves it there");
	logs.put(second, output(2), bytes('x'), storage);
	CHECK(shared_through(second) == 1 && shared_through(first) == 2);
}

// The step computed next waits for what steps put, not for backfill.
TEST(log_counts_a_step_as_unwritten_until_all_its_values_are_written)
{
	Storage storage;
	Log log(LogId{ r1, 1 });
	CHECK(log.unwritten_steps().empty());
	log.append(stage_output_name(r1, 0, 0), bytes('a'), storage);
	log.append(sum_name(r1, 1, 0, 0), bytes('b'), storage);
	log.append(stage_output_name(r1, 0, 1), bytes('c'), storage);
	log.append(stage_output_name(r1, 0, 5), bytes('d'), storage, LoggedFor::backfill);
	CHECK(storage.put_priorities.front() == log_write_priority &&
		storage.put_priorities.back() == Priority::background);
	CHECK(log.unwritten_steps() == (std::set<int32_t>{ 0, 1, 5 }) &&
		log.unwritten_steps(LoggedFor::step) == (std::set<int32_t>{ 0, 1 }) &&
		log.is_unwritten(stage_output_name(r1, 0, 5)));
	log.record_written(stage_output_name(r1, 0, 0));
	CHECK(log.unwritten_steps(LoggedFor::step).size() == 2);
	log.record_written(sum_name(r1, 1, 0, 0));
	log.record_written(stage_output_name(r1, 0, 5));
	CHECK(log.unwritten_steps() == std::set<int32_t>{ 1 });
}

// A step of this node does not wait for a read that another node asked for, which the storage may do last. The first
// of the two to come ends the wait, and the other changes nothing.
TEST(logs_read_a_value_again_for_whoever_waits_at_a_higher_priority)
{
	Storage storage;
	Logs logs;
	const LogId id{ r1, 0 };
	const ValueName name = stage_output_name(r1, 0, 0);
	logs.put(id, name, bytes('a'), storage);
	CHECK(logs.start_read(name, Priority::background, storage) && !logs.is_reading(name, Priority::step));
	CHECK(logs.start_read(name, Priority::step, storage) && logs.is_reading(name, Priority::step));
	CHECK(logs.start_read(name, Priority::unpaired_step, storage) && storage.read.size() == 2);
	CHECK(logs.finish_read(id, name, true) && !logs.is_reading(name, Priority::extra_copy));
	CHECK(logs.finish_read(id, name, true));
}

// A log without partial sums gives its stage's first shard, unless the node is at home on that stage or on it now.
TEST(logs_give_the_former_shards_a_node_is_asked_for)
{
	const Layout layout = make_block_layout(3, 2, 12, 1);
	const int32_t node = 0, own_stage = layout.stage(layout.home_shard(node));
	const int stage_a = (own_stage + 1) % 3, stage_b = (own_stage + 2) % 3;
	const int32_t shard = layout.shard(stage_a, 1);
	Storage storage;
	Logs logs;
	CHECK(shards_with_logged_values(layout, no_snapshots, node, layout.home_shard(node), logs).empty() &&
		logs.count_unwritten_steps() == 0);
	logs.put(LogId{ r1, own_stage }, stage_output_name(r1, 0, 0), bytes('a'), storage);
	CHECK(shards_with_logged_values(layout, no_snapshots, node, layout.home_shard(node), logs).empty());
	logs.put(LogId{ r1, stage_b }, stage_output_name(r1, stage_b, 0), bytes('b'), storage);
	CHECK(shards_with_logged_values(layout, no_snapshots, node, layout.home_shard(node), logs) ==
		std::vector<int32_t>{ layout.shard(stage_b, 0) });
	logs.put(LogId{ r1, stage_a }, partial_sum_name(r1, shard, handoff_allreduce, 1), bytes('c'), storage);
	CHECK(shards_with_logged_values(layout, no_snapshots, node, layout.home_shard(node), logs) ==
		(std::vector<int32_t>{ shard, layout.shard(stage_b, 0) }));
	logs.put(LogId{ r1, stage_b }, stage_output_name(r1, 0, 1), bytes('d'), storage);  // now the last used
	CHECK(shards_with_logged_values(layout, no_snapshots, node, layout.home_shard(node), logs) ==
		(std::vector<int32_t>{ layout.shard(stage_b, 0), shard }));
	// the node is on that stage now
	CHECK(shards_with_logged_values(layout, no_snapshots, node, layout.shard(stage_b, 1), logs) ==
		std::vector<int32_t>{ shard });
	CHECK(shards_with_logged_values(layout, no_snapshots, node, -1, logs) ==
		(std::vector<int32_t>{ layout.shard(stage_b, 0), shard }));
	logs.restore({ StoredLog{ LogId{ r2, stage_b }, {} } });  // an empty log gives nothing
	CHECK(shards_with_logged_values(layout, no_snapshots, node, -1, logs) ==
		(std::vector<int32_t>{ layout.shard(stage_b, 0), shard }));
	CHECK(logs.count_unwritten_steps() == 4);  // one step of the first log, two of the second, one of the third
}

// How far a log has the values that a stage's nodes log alike, with what the log of the stage beside has of them. Of a
// log that came with snapshots alone the roster entry says nothing; it does once the node was on the stage, until its
// process restarts, and always of a stage that it stores no shard of.
TEST(logs_say_how_far_the_log_of_another_stage_is_whole)
{
	const Layout layout = make_block_layout(4, 2, 16, 4);
	CHECK(layout.assigned_shards_by_node[0] == (std::set<int32_t>{ 0, 1, 2, 3 }));
	Storage storage;
	Logs logs;
	const LoggedNamesByStep names{ .key = { .shard = 2 }, .names = [](int32_t step) -> LoggedNamesByStep::Names {
		if (step > 2)
			return std::nullopt;
		return std::vector{ stage_output_name(r1, 0, step), stage_output_name(r1, 1, step) };
	} };
	const auto through = [&] { return logs.shared_values_through(LogId{ r1, 1 }, names, checks); };
	for (int32_t step = 0; step <= 2; step++)
		logs.put(LogId{ r1, 0 }, stage_output_name(r1, 0, step), bytes('a'), storage);
	CHECK_EQ(through(), before_first_step);
	logs.put(LogId{ r1, 1 }, stage_output_name(r1, 1, 1), bytes('b'), storage, LoggedFor::snapshot);
	CHECK_EQ(through(), before_first_step);
	logs.put(LogId{ r1, 1 }, stage_output_name(r1, 1, 0), bytes('b'), storage, LoggedFor::snapshot);
	CHECK_EQ(through(), 1);
	CHECK(shards_with_logged_values(layout, with_snapshots, 0, 0, logs).empty());
	CHECK(shards_with_logged_values(layout, no_snapshots, 0, 0, logs) == std::vector<int32_t>{ 2 });
	const uint64_t version = logs.version(), held_version = logs.held_version();
	logs.put(LogId{ r1, 1 }, stage_output_name(r1, 1, 2), bytes('b'), storage, LoggedFor::backfill);
	CHECK(shards_with_logged_values(layout, with_snapshots, 0, 0, logs) == std::vector<int32_t>{ 2 });
	CHECK(logs.version() > version && logs.held_version() == held_version + 1);
	// what the logs hold changes with a value put, not with one put again
	logs.put(LogId{ r1, 1 }, stage_output_name(r1, 1, 2), bytes('b'), storage, LoggedFor::backfill);
	CHECK_EQ(logs.held_version(), held_version + 1);
	Logs restarted;
	restarted.restore({ StoredLog{ LogId{ r1, 1 }, { stage_output_name(r1, 1, 0) } },
		StoredLog{ LogId{ r1, 2 }, { stage_output_name(r1, 2, 0) } } });
	CHECK(shards_with_logged_values(layout, with_snapshots, 0, 0, restarted) == std::vector<int32_t>{ 4 });
}

// A partial sum pulled with a snapshot is in the log like any other: found, read, counted by its shard. It is no value
// of a step this node made: it is written with no step waiting and counts in no step that waits to be written. Of a
// shard that the layout has the node store, in a group that takes snapshots, the node does not say that its log holds
// it: whoever wants it asks the nodes that store the shard anyway. Of its home shard it says so: there it computed
// them, and a step that waits for one finds a node that left by this.
TEST(log_keeps_a_pulled_partial_sum_beside_the_values_of_its_steps)
{
	const Layout layout = make_block_layout(3, 2, 12, 2);
	CHECK(layout.assigned_shards_by_node[0] == (std::set<int32_t>{ 0, 1 }));
	Storage storage;
	Logs logs;
	const ValueName pulled = partial_sum_name(r1, 1, handoff_allreduce, 0);
	logs.put(LogId{ r1, 0 }, pulled, bytes('a'), storage, LoggedFor::snapshot);
	CHECK(storage.put_priorities == std::vector{ Priority::background });
	Log &log = *logs.find(LogId{ r1, 0 });
	CHECK(log.contains(pulled) && log.is_unwritten(pulled) && log.unwritten_values(LoggedFor::step).empty());
	CHECK(log.unwritten_values(LoggedFor::snapshot).size() == 1 && logs.count_unwritten_steps() == 0);
	CHECK_EQ(log.partial_sums_through(1, 4, checks), 0);
	CHECK_EQ(log.partial_sums_through(0, 4, checks), before_first_step);
	CHECK(shards_with_logged_values(layout, with_snapshots, 0, 0, logs).empty());
	CHECK(shards_with_logged_values(layout, no_snapshots, 0, 0, logs) == std::vector<int32_t>{ 1 });
	logs.put(LogId{ r1, 0 }, pulled, bytes('a'), storage, LoggedFor::snapshot);  // put before: not handed on again
	CHECK_EQ(storage.put.size(), 1u);
	log.record_written(pulled);
	CHECK(log.contains(pulled) && !log.is_unwritten(pulled) && log.unwritten_values(LoggedFor::snapshot).empty());
	// of a shard that the layout does not have it store, it says so as before
	const int32_t other = layout.shard(1, 1);
	logs.put(LogId{ r1, 1 }, partial_sum_name(r1, other, handoff_allreduce, 0), bytes('b'), storage);
	CHECK(shards_with_logged_values(layout, with_snapshots, 0, 0, logs) == std::vector<int32_t>{ other });
	CHECK(logs.count_unwritten_steps() == 1 && logs.count_unwritten_pulled_values() == 0);
	// those pulled that wait to be written are counted over the logs
	logs.put(LogId{ r1, 0 }, partial_sum_name(r1, 1, handoff_allreduce, 1), bytes('c'), storage,
		LoggedFor::snapshot);
	logs.put(LogId{ r1, 1 }, partial_sum_name(r1, other, handoff_allreduce, 1), bytes('d'), storage,
		LoggedFor::snapshot);
	CHECK(logs.count_unwritten_steps() == 1 && logs.count_unwritten_pulled_values() == 2);
	logs.put(LogId{ r1, 0 }, partial_sum_name(r1, 0, handoff_allreduce, 0), bytes('e'), storage);
	CHECK(shards_with_logged_values(layout, with_snapshots, 0, other, logs) == (std::vector<int32_t>{ 0, other }));
}
