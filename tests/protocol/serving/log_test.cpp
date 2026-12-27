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

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 }, r2{ 9, 2 };

// a storage that records what it is asked to do
struct Store : NodeStorage {
	std::vector<std::pair<LogId, ValueName>> put, read;
	std::vector<LogId> dropped;
	void append_log(const LogId &id, const ValueName &name, std::shared_ptr<const std::vector<char>>) override
	{
		put.emplace_back(id, name);
	}
	void read_log(const LogId &id, const ValueName &name, bool) override { read.emplace_back(id, name); }
	void drop_log(const LogId &id) override { dropped.push_back(id); }
};

// checks: verifies, so it looks again at a step that would be skipped. skips: does not.
const Verifier checks(true, {}), skips(false, {});

// how many bytes were put and are not yet written
uint64_t putting_bytes(const Log &log)
{
	uint64_t total = 0;
	for (const auto &[name, size] : log.unwritten_values())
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

std::shared_ptr<const std::vector<char>> bytes(char fill) { return std::make_shared<const std::vector<char>>(4, fill); }

// Three stages of three shards. Besides the handoff and the head's all-reduce, a step waits at two all-reduces on stage
// 0, at one on stage 1 and at none on stage 2.
GroupConfig make_group_config(const Layout &layout)
{
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	const int allreduce_counts[] = { 2, 1, 0 };
	for (int stage = 0; stage < layout.G; stage++) {
		group_config.model.stages[(size_t)stage].allreduces.resize((size_t)allreduce_counts[stage]);
		group_config.model.stages[(size_t)stage].weights_bytes = group_config.range_bytes;
		group_config.model.stages[(size_t)stage].tables_bytes =
			layout.reads_tables(stage) ? group_config.range_bytes : 0;
	}
	return group_config;
}

}  // namespace

// What a stage's log records of a step:
// - stage 0, on a node without the tables: the table rows, the sums of the two all-reduces, the stage's output, and the
//   shard's own partial sum of the handoff;
// - stage 1: also stage 0's output and the sum of its handoff;
// - the last stage, at a step that yields a token: also the head's sum, and the stage's output, which is the head's
//   input.
// Never the request itself, a token, any other partial sum, a slice, or a value of another stage.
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

// Graph::holds uses is_logged, which knows only the name. The log's progress uses logged_values, which knows what the
// step takes and gives. The two must agree: of all the names that a step uses on any node, each one that is_logged
// gives to a shard is among that shard's logged_values. Table rows are left out, because no record says that a log
// holds them. Checked for prompt steps and for steps that yield a token, with several shards per stage and with one.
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
			CHECK(used_names.size() > (size_t)layout.S);
			for (int32_t shard = 0; shard < layout.S; shard++)
				for (const ValueName &name : used_names)
					if (name.kind != ValueKind::table_rows && is_logged(layout, shard, name))
						CHECK(std::find(logged[shard].begin(), logged[shard].end(), name) !=
								logged[shard].end(),
							std::format("shard {} step {}: {}", shard, step, name.str()));
		}
	}
}

// A value is handed to the storage once, however often it is put. From then on the log holds it, written or not. The
// progress is the last step up to which every step's values were put. A log is restored at process start, and dropped
// whole.
TEST(log_holds_a_value_once_it_is_put_and_writes_it_once)
{
	Store store;
	const LogId id{ r1, 1 };
	Log log(id);
	const ValueName a0 = stage_output_name(r1, 0, 0), b0 = sum_name(r1, 1, 0, 0), a1 = stage_output_name(r1, 0, 1),
			b1 = sum_name(r1, 1, 0, 1);
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		if (step > 1)
			return std::nullopt;
		return std::vector<ValueName>{ stage_output_name(r1, 0, step), sum_name(r1, 1, 0, step) };
	} };
	log.append(a0, bytes('a'), store);
	log.append(a0, bytes('a'), store);
	CHECK(store.put.size() == 1 && store.put[0].first == id && store.put[0].second == a0);
	CHECK(log.is_unwritten(a0) && log.contains(a0) &&
		log.update_progress(4, log_names, checks).shared_through == before_first_step &&
		putting_bytes(log) == 4);
	log.append(b0, bytes('b'), store);
	// put is enough, it need not be written
	CHECK(log.update_progress(4, log_names, checks).shared_through == 0 && putting_bytes(log) == 8);
	log.mark_written(a0);
	CHECK(log.contains(a0) && !log.is_unwritten(a0) && putting_bytes(log) == 4);
	log.append(a0, bytes('a'), store);  // written already: not put again
	log.mark_written(b1);               // never put: ignored
	CHECK(store.put.size() == 2 && !log.contains(b1) && putting_bytes(log) == 4);
	log.append(b1, bytes('d'), store);
	CHECK(log.update_progress(4, log_names, checks).shared_through == 0);  // step 1 lacks a1
	log.append(a1, bytes('c'), store);
	CHECK(log.update_progress(4, log_names, checks).shared_through == 1 && log.contains(a0) && log.contains(b1));
	log.drop(store);
	CHECK(store.dropped == std::vector<LogId>{ id } && !log.contains(a0) && log.unwritten_values().empty() &&
		log.update_progress(4, log_names, checks).shared_through == before_first_step);
	Log restored(id);
	restored.restore({ a0, b0, a1 });
	CHECK(restored.contains(a1) && !restored.contains(b1) &&
		restored.update_progress(4, log_names, checks).shared_through == 0);
	restored.append(b0, bytes('b'), store);
	CHECK(store.put.size() == 4);
}

// The steps that the log has passed keep the names they had then: a name that a step did not have is not held, whatever
// the later steps have. A partial sum of the handoff is held for its own shard alone: a node that moved to another
// shard of the stage has none of the new shard's.
TEST(log_keeps_the_names_a_passed_step_had)
{
	Store store;
	Log log(LogId{ r1, 0 });
	// What a step (0 to 3) puts in the log on `shard`: the stage's output, the shard's partial sum of the
	// handoff, and its table rows while `rows` is true.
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
			log.append(name, bytes('a'), store);
	// step 2 lacks all of its values
	CHECK(log.update_progress(1, log_names(), checks) == (LogProgress{ 1, 1 }));
	rows = false;  // the storage holds the tables from step 2 on
	for (int32_t step = 2; step < 4; step++)
		for (const ValueName &name : *names(step))
			log.append(name, bytes('a'), store);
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

// The values that all nodes of the stage log alike and a shard's own partial sums are counted separately, and neither
// waits for the other. A backfilled log has the first kind alone until the steps are computed. A gap ends the count.
TEST(log_counts_shared_values_and_partial_sums_separately)
{
	Store store;
	Log log(LogId{ r1, 0 });
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		return step > 5 ? std::nullopt
				: std::optional(std::vector<ValueName>{ stage_output_name(r1, 0, step),
					  partial_sum_name(r1, 1, handoff_allreduce, step) });
	} };
	for (int32_t step = 0; step < 4; step++)
		log.append(stage_output_name(r1, 0, step), bytes('a'), store);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, before_first_step }));
	log.append(partial_sum_name(r1, 1, handoff_allreduce, 1), bytes('a'), store);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, before_first_step }));
	log.append(partial_sum_name(r1, 1, handoff_allreduce, 0), bytes('a'), store);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, 1 }) &&
		log.update_progress(0, log_names, checks) == (LogProgress{ 3, before_first_step }));
	for (int32_t step = 2; step < 5; step++)
		log.append(partial_sum_name(r1, 1, handoff_allreduce, step), bytes('a'), store);
	CHECK(log.update_progress(1, log_names, checks) == (LogProgress{ 3, 4 }));
}

// When the key changes, a step that lacked a value is looked at again: it may have other names now and be complete.
TEST(log_checks_an_incomplete_step_again_when_its_names_change)
{
	Store store;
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
	log.append(stage_output_name(r1, 0, 0), bytes('a'), store);
	CHECK(log.update_progress(0, log_names(true), checks).shared_through == before_first_step &&
		log.update_progress(0, log_names(true), checks).shared_through == before_first_step);
	CHECK(log.update_progress(0, log_names(false), checks).shared_through == 0);
}

// The progress does not count table rows. A backfilled log has none, and is complete all the same. The rows that the
// node's own steps take from others are put all the same, and stay in the log for a replay, though a step before them
// has none.
TEST(log_progress_does_not_count_table_rows)
{
	Store store;
	Log log(LogId{ r1, 0 });
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		return step > 5 ? std::nullopt
				: std::optional(std::vector<ValueName>{
					  table_rows_name(r1, 0, step), stage_output_name(r1, 0, step) });
	} };
	for (int32_t step = 0; step < 4; step++)
		log.append(stage_output_name(r1, 0, step), bytes('a'), store);
	CHECK(log.update_progress(1, log_names, checks).shared_through == 3 &&
		!log.contains(table_rows_name(r1, 0, 0)));
	for (int32_t step : { 0, 1, 3 }) {
		log.append(table_rows_name(r1, 0, step), bytes('r'), store);
		CHECK(log.update_progress(1, log_names, checks).shared_through == 3 &&
			log.contains(table_rows_name(r1, 0, step)));
	}
	CHECK(!log.contains(table_rows_name(r1, 0, 2)));
	Log rows_only(LogId{ r1, 0 });
	rows_only.append(table_rows_name(r1, 0, 0), bytes('r'), store);
	CHECK(rows_only.empty() && rows_only.update_progress(1, log_names, checks) == LogProgress{});
}

// Asking for the progress costs only the steps it advances, however long the request is. At a stage without a handoff
// there are no partial sums at any step; still no step past the first incomplete one is looked at. That one is looked
// at again only when the value it lacked is put.
TEST(log_progress_costs_only_the_steps_it_advances)
{
	Store store;
	Log log(LogId{ r1, 2 });
	int steps_asked = 0;
	const LoggedNamesByStep log_names{ {}, [&](int32_t step) -> std::optional<std::vector<ValueName>> {
		steps_asked++;
		return step < 2000 ? std::optional(std::vector<ValueName>{ stage_output_name(r1, 1, step) })
				   : std::nullopt;
	} };
	CHECK(log.update_progress(7, log_names, skips).shared_through == before_first_step && steps_asked <= 2);
	log.append(stage_output_name(r1, 1, 0), bytes('a'), store);
	log.append(stage_output_name(r1, 1, 1), bytes('a'), store);
	steps_asked = 0;
	// the two steps, and the next one
	CHECK(log.update_progress(7, log_names, skips).shared_through == 1 && steps_asked <= 3,
		std::format("{} steps asked", steps_asked));
	steps_asked = 0;
	log.append(stage_output_name(r1, 1, 3), bytes('a'), store);
	CHECK(log.update_progress(7, log_names, skips).shared_through == 1 && steps_asked == 0);
	// when verifying, the step is looked at again and lacks the same value
	CHECK(log.update_progress(7, log_names, checks).shared_through == 1 && steps_asked == 1);
	steps_asked = 0;
	log.append(stage_output_name(r1, 1, 2), bytes('a'), store);
	CHECK(log.update_progress(7, log_names, checks).shared_through == 3);
}

// The logs of a node. They are found at process start, or created when a first value is put. Dropping a request drops
// its logs at every stage and no other request's. A value is found in its log at any stage, written or not. It is read
// by one read at a time. A failed read of a value that its log still holds is reported and does not change the log. A
// failed read does not matter if the log was dropped meanwhile.
TEST(logs_are_restored_found_read_and_dropped_by_request)
{
	Store store;
	Logs logs;
	logs.restore({ StoredLog{ LogId{ r1, 0 }, { stage_output_name(r1, 0, 0) } }, StoredLog{ LogId{ r1, 2 }, {} },
		StoredLog{ LogId{ r2, 1 }, {} } });
	CHECK(logs.all().size() == 3 && logs.find(LogId{ r1, 0 }) &&
		logs.find(LogId{ r1, 0 })->contains(stage_output_name(r1, 0, 0)) && !logs.find(LogId{ r1, 1 }));
	CHECK(!logs.find(LogId{ r1, 0 })->empty() && logs.find(LogId{ r1, 0 })->partial_sum_shards().empty() &&
		logs.find(LogId{ r1, 2 })->empty());
	logs.put(LogId{ r1, 1 }, stage_output_name(r1, 0, 1), bytes('x'), store);
	logs.put(LogId{ r2, 1 }, stage_output_name(r2, 0, 1), bytes('y'), store);
	CHECK(logs.all().size() == 4 && putting_bytes(logs) == 8);
	// the last used log comes first, and putting a value again counts as a use
	CHECK(logs.by_last_use().size() == 4 && logs.by_last_use()[0] == logs.find(LogId{ r2, 1 }) &&
		logs.by_last_use()[1] == logs.find(LogId{ r1, 1 }));
	logs.put(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), bytes('z'), store);
	CHECK(logs.by_last_use()[0] == logs.find(LogId{ r1, 0 }) &&
		logs.by_last_use()[1] == logs.find(LogId{ r2, 1 }) && putting_bytes(logs) == 8);
	CHECK(logs.find_log_with(stage_output_name(r1, 0, 0)) == logs.find(LogId{ r1, 0 }) &&
		logs.find_log_with(stage_output_name(r1, 0, 1)) == logs.find(LogId{ r1, 1 }));
	CHECK(!logs.find_log_with(stage_output_name(r1, 0, 2)) && !logs.find_log_with(stage_output_name(r2, 0, 0)));
	logs.find(LogId{ r1, 1 })->mark_written(stage_output_name(r1, 0, 1));
	CHECK(putting_bytes(logs) == 4 && logs.find_log_with(stage_output_name(r1, 0, 1)) == logs.find(LogId{ r1, 1 }));
	// one read at a time; another one after the storage has answered; none for a value that no log holds
	CHECK(logs.start_read(stage_output_name(r1, 0, 0), false, store) &&
		logs.start_read(stage_output_name(r1, 0, 0), true, store) &&
		logs.is_reading(stage_output_name(r1, 0, 0)));
	CHECK(!logs.start_read(stage_output_name(r1, 0, 2), false, store) &&
		!logs.is_reading(stage_output_name(r1, 0, 2)));
	CHECK(store.read ==
		(std::vector<std::pair<LogId, ValueName>>{ { LogId{ r1, 0 }, stage_output_name(r1, 0, 0) } }));
	CHECK(logs.finish_read(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), true));
	CHECK(!logs.is_reading(stage_output_name(r1, 0, 0)) &&
		logs.start_read(stage_output_name(r1, 0, 0), false, store) && store.read.size() == 2 &&
		logs.drop_version() == 0);
	// the read failed and the log holds the value: finish_read says so, and the log is as it was
	CHECK(!logs.finish_read(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), false));
	CHECK(!logs.is_reading(stage_output_name(r1, 0, 0)) && logs.find_log_with(stage_output_name(r1, 0, 0)) &&
		logs.drop_version() == 0);
	CHECK(logs.start_read(stage_output_name(r1, 0, 0), false, store) && store.read.size() == 3);
	logs.drop_logs_through(r1, store);
	CHECK(logs.all().size() == 1 && logs.find(LogId{ r2, 1 }) &&
		store.dropped == (std::vector<LogId>{ LogId{ r1, 0 }, LogId{ r1, 1 }, LogId{ r1, 2 } }) &&
		logs.drop_version() == 3);
	// the log was dropped while the value was read: this does not matter
	CHECK(logs.finish_read(LogId{ r1, 0 }, stage_output_name(r1, 0, 0), false));
}

// The steps before a given one that have an unwritten value. A step counts until all its values are written.
TEST(log_counts_a_step_as_unwritten_until_all_its_values_are_written)
{
	Store store;
	Logs logs;
	Log log(LogId{ r1, 1 });
	CHECK(log.count_unwritten_steps(9) == 0);
	log.append(stage_output_name(r1, 0, 0), bytes('a'), store);
	log.append(sum_name(r1, 1, 0, 0), bytes('b'), store);
	log.append(stage_output_name(r1, 0, 1), bytes('c'), store);
	log.append(stage_output_name(r1, 0, 5), bytes('d'), store);  // backfilled ahead
	CHECK(log.count_unwritten_steps(2) == 2 && log.count_unwritten_steps(1) == 1 &&
		log.count_unwritten_steps(0) == 0 && log.count_unwritten_steps(6) == 3);
	log.mark_written(stage_output_name(r1, 0, 0));
	CHECK(log.count_unwritten_steps(2) == 2);
	log.mark_written(sum_name(r1, 1, 0, 0));
	CHECK(log.count_unwritten_steps(2) == 1);
}

// shards_with_logged_values: a log with partial sums of the handoff gives their shards. A log without any gives its
// stage's first shard, unless the node is at home on that stage or on it now. An empty log gives nothing. The most
// recently used log comes first. count_unwritten_steps counts over all logs.
TEST(logs_give_the_former_shards_a_node_is_asked_for)
{
	const Layout layout = make_block_layout(3, 2, 12, 1);
	const int32_t node = 0, own_stage = layout.stage(layout.home_shard(node));
	const int stage_a = (own_stage + 1) % 3, stage_b = (own_stage + 2) % 3;
	const int32_t shard = layout.shard(stage_a, 1);
	Store store;
	Logs logs;
	CHECK(shards_with_logged_values(layout, node, layout.home_shard(node), logs).empty() &&
		logs.count_unwritten_steps() == 0);
	logs.put(LogId{ r1, own_stage }, stage_output_name(r1, 0, 0), bytes('a'), store);
	CHECK(shards_with_logged_values(layout, node, layout.home_shard(node), logs).empty());
	logs.put(LogId{ r1, stage_b }, stage_output_name(r1, 0, 0), bytes('b'), store);
	CHECK(shards_with_logged_values(layout, node, layout.home_shard(node), logs) ==
		std::vector<int32_t>{ layout.shard(stage_b, 0) });
	logs.put(LogId{ r1, stage_a }, partial_sum_name(r1, shard, handoff_allreduce, 1), bytes('c'), store);
	CHECK(shards_with_logged_values(layout, node, layout.home_shard(node), logs) ==
		(std::vector<int32_t>{ shard, layout.shard(stage_b, 0) }));
	logs.put(LogId{ r1, stage_b }, stage_output_name(r1, 0, 1), bytes('d'), store);  // now the last used
	CHECK(shards_with_logged_values(layout, node, layout.home_shard(node), logs) ==
		(std::vector<int32_t>{ layout.shard(stage_b, 0), shard }));
	// the node is on that stage now
	CHECK(shards_with_logged_values(layout, node, layout.shard(stage_b, 1), logs) == std::vector<int32_t>{ shard });
	CHECK(shards_with_logged_values(layout, node, -1, logs) ==
		(std::vector<int32_t>{ layout.shard(stage_b, 0), shard }));
	logs.restore({ StoredLog{ LogId{ r2, stage_b }, {} } });  // an empty log gives nothing
	CHECK(shards_with_logged_values(layout, node, -1, logs) ==
		(std::vector<int32_t>{ layout.shard(stage_b, 0), shard }));
	CHECK(logs.count_unwritten_steps() == 4);  // one step of the first log, two of the second, one of the third
}
