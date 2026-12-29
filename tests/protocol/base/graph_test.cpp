// Tests of the graph (protocol/base/graph.h). Most use two stages of two shards on nine nodes (node n's home is n mod
// 4, so shard 0 has three), or three stages of three shards.
#include <algorithm>
#include <format>
#include <map>
#include <set>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/reduce.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = make_block_layout(2, 2, 9, 1);
const Layout three_stages = make_block_layout(3, 3, 22, 3);
const Layout one_shard_stages = make_block_layout(2, 1, 5, 1);  // one shard per stage: no handoff
const RequestId r1{ 9, 1 };
const RequestId r2{ 9, 2 };

// A configuration whose model has allreduce_counts[stage] all-reduces at a stage, besides the handoff and the head (no
// entry: none). Each shard's weights are `range_count` ranges, and so are the tables of a stage that reads any.
GroupConfig make_config(const Layout &of_layout, const std::vector<int> &allreduce_counts = {}, int range_count = 1)
{
	GroupConfig group_config;
	group_config.model = ModelShape(of_layout.G);
	for (size_t stage = 0; stage < allreduce_counts.size(); stage++)
		group_config.model.stages[static_cast<int32_t>(stage)].allreduces.resize(allreduce_counts[stage]);
	for (int32_t stage = 0; stage < of_layout.G; stage++) {
		group_config.model.stages[stage].weights_bytes =
			static_cast<uint64_t>(range_count) * group_config.range_bytes;
		group_config.model.stages[stage].tables_bytes = of_layout.reads_tables(stage)
			? static_cast<uint64_t>(range_count) * group_config.range_bytes
			: 0;
	}
	return group_config;
}

// The records of a node on `shard`: its KV cache is at step `kv_cache_step`, and it computes step `step`.
struct Records {
	NodeRecord node_record;
	LaneRecord lane_record;
};
Records records_on(int32_t shard, int32_t kv_cache_step, int32_t step = no_step)
{
	Records records;
	records.node_record.shard = shard;
	records.node_record.is_loaded = true;
	records.lane_record.kv_cache_step = kv_cache_step;
	records.lane_record.computing_step = step;
	return records;
}

// The partial sums of one stage of three shards, `first` being its first shard.
std::vector<ValueName> partial_sums_of_stage(int32_t first, uint8_t allreduce, int32_t step)
{
	return {
		partial_sum_name(r1, first, allreduce, step),
		partial_sum_name(r1, first + 1, allreduce, step),
		partial_sum_name(r1, first + 2, allreduce, step),
	};
}

}  // namespace

TEST(graph_candidates_follow_from_the_layout)
{
	const Graph graph(layout, make_config(layout));
	using OnShards = CandidatesOnShards;
	const Candidates stage_0{ .nodes = OnShards{ .producers = { { 0, 2 }, true } } };
	const Candidates stage_1{ .nodes = OnShards{ .producers = { { 2, 4 }, true } } };
	// a partial sum: its shard; a sum: the stage that sums it (the handoff's: the next stage); a slice: as its sum
	CHECK(graph.candidates(partial_sum_name(r1, 1, 3, 5)) ==
		(Candidates{ .nodes = OnShards{ .producers = { { 1, 2 }, true } } }));
	CHECK(graph.candidates(sum_name(r1, 0, 3, 5)) == stage_0);
	CHECK(graph.candidates(sum_name(r1, 0, handoff_allreduce, 5)) == stage_1);
	CHECK(graph.candidates(slice_name(sum_name(r1, 0, 3, 5), 1)) == stage_0);
	// a stage output: the stage that produces it, then the next stage, which takes it; nothing takes the last
	// stage's
	CHECK(graph.candidates(stage_output_name(r1, 0, 5)) ==
		(Candidates{ .nodes = OnShards{ .producers = { { 0, 2 }, true }, .consumers = { { 2, 4 }, false } } }));
	CHECK(graph.candidates(stage_output_name(r1, 1, 5)) == stage_1);
	// a token: the last stage produces it, stage 0 takes it, the requester has it; the request: every node and the
	// requester
	CHECK(graph.candidates(token_name(r1, 5)) ==
		(Candidates{ .nodes = OnShards{ .producers = { { 2, 4 }, true }, .consumers = { { 0, 2 }, false } },
			.requester = 9 }));
	CHECK(graph.candidates(request_name(r1)) ==
		(Candidates{ .nodes = OnShards{ .producers = { { 0, 4 }, false } }, .requester = 9 }));
	// a shard's weights; a stage's tables, and the same for its rows
	CHECK(graph.candidates(weights_name(1, 0)) == (Candidates{ .nodes = CandidatesStoringWeights{ 1 } }));
	CHECK(graph.candidates(tables_name(0, 0)) == (Candidates{ .nodes = CandidatesStoringTables{ 0 } }));
	CHECK(graph.candidates(table_rows_name(r1, 0, 3)) == (Candidates{ .nodes = CandidatesStoringTables{ 0 } }));
	// a stage's log: its shards and the nodes that left them; a stage that does not exist: none
	CHECK(graph.stage_log_candidates(1) == stage_1);
	CHECK(graph.stage_log_candidates(2) == Candidates{} && graph.stage_log_candidates(no_stage) == Candidates{});
}

TEST(graph_names_the_shard_that_produces_for_an_asker)
{
	const Graph graph(layout, make_config(layout));
	CHECK(graph.producer_shard_for(partial_sum_name(r1, 1, 3, 5), 2) == 1);
	CHECK(graph.producer_shard_for(stage_output_name(r1, 0, 5), 3) == 1);
	CHECK(graph.producer_shard_for(slice_name(sum_name(r1, 1, 3, 5), 1), 2) == 3);
	CHECK(graph.producer_shard_for(sum_name(r1, 1, 3, 5), 2) == no_shard);
	CHECK(graph.producer_shard_for(weights_name(1, 0), 1) == no_shard);
}

TEST(graph_every_stage_but_the_last_has_a_handoff)
{
	const Graph graph(layout, make_config(layout));
	CHECK(graph.stage_shards(1) == (std::vector<int32_t>{ 2, 3 }));
	CHECK(graph.has_handoff(0) && !graph.has_handoff(1));
	CHECK(graph.sum_stage(0, handoff_allreduce) == 1 && graph.sum_stage(0, 3) == 0);
	CHECK(!Graph(one_shard_stages, make_config(one_shard_stages)).has_handoff(0));
}

TEST(graph_gives_the_bytes_per_token_of_an_allreduce)
{
	GroupConfig group_config = make_config(layout, { 2, 0 });
	group_config.model.stages[0].allreduces[1] = AllreduceBytes{ 4, 8 };
	group_config.model.stages[0].handoff = AllreduceBytes{ 0, 16 };
	const Graph graph(layout, group_config);
	CHECK(graph.partial_sum_bytes_per_token(0, 0) == AllreduceBytes{});
	CHECK(graph.partial_sum_bytes_per_token(0, 1) == (AllreduceBytes{ 4, 8 }));
	CHECK(graph.partial_sum_bytes_per_token(0, handoff_allreduce) == (AllreduceBytes{ 0, 16 }));
	CHECK(graph.partial_sum_bytes_per_token(0, 2) == AllreduceBytes{} &&
		graph.partial_sum_bytes_per_token(1, 0) == AllreduceBytes{});
	CHECK(graph.partial_sum_bytes_per_token(1, head_allreduce) == AllreduceBytes{});
}

TEST(graph_says_what_a_step_takes_and_gives)
{
	// stage 0 has two all-reduces, stage 1 has one
	const Graph graph(three_stages, make_config(three_stages, { 2, 1, 0 }));
	const RequestSteps steps(20, 8, 4);  // 3 prompt steps, 6 steps in all; tokens from step 2 on
	CHECK(steps.prompt_step_count() == 3 && steps.step_count() == 6 && !steps.yields_token(1) &&
		steps.yields_token(2));
	// stage 0, a prompt step: no input, because the request has the prompt; its own two all-reduces; its output and
	// its partial sum of the handoff; no table rows, because the node stores the tables
	const StepInputsOutputs first = graph.step_inputs_outputs(r1, steps, 1, 1, {}, 1);
	CHECK(!first.input && !first.table_rows && first.allreduces.size() == 2);
	CHECK(first.allreduces[0].partial_sum_stage == 0 && first.allreduces[0].sum == sum_name(r1, 0, 0, 1));
	CHECK(first.allreduces[0].partial_sums == partial_sums_of_stage(0, 0, 1));
	CHECK(first.allreduces[1].number == 1);
	CHECK(first.outputs ==
		(std::vector<ValueName>{ stage_output_name(r1, 0, 1), partial_sum_name(r1, 1, handoff_allreduce, 1) }));
	// node 21 stores stage 1's shards, not stage 0's tables: it takes the rows from another node
	CHECK(graph.step_inputs_outputs(r1, steps, 1, 21, {}, 1).table_rows == table_rows_name(r1, 0, 1));
	// a step after the prompt takes the token of the step before
	CHECK(graph.step_inputs_outputs(r1, steps, 1, 1, {}, 3).input == token_name(r1, 2));
	// stage 1 takes stage 0's output, and waits first at the handoff, whose partial sums are stage 0's
	const StepInputsOutputs middle = graph.step_inputs_outputs(r1, steps, 4, 4, {}, 1);
	CHECK(middle.input == stage_output_name(r1, 0, 1) && middle.allreduces.size() == 2);
	CHECK(middle.allreduces[0].partial_sum_stage == 0 && middle.allreduces[0].number == handoff_allreduce);
	CHECK(middle.allreduces[0].sum == sum_name(r1, 0, handoff_allreduce, 1));
	CHECK(middle.allreduces[0].partial_sums[2] == partial_sum_name(r1, 2, handoff_allreduce, 1));
	CHECK(middle.allreduces[1].partial_sum_stage == 1);
	// the last stage has no handoff of its own, and gives nothing at a prompt step that yields no token
	const StepInputsOutputs without_token = graph.step_inputs_outputs(r1, steps, 7, 7, {}, 1);
	CHECK(without_token.allreduces.size() == 1 && without_token.outputs.empty());
	// at a step that yields a token it waits last at the head's all-reduce, gives the token, and shard 7 gathers
	// the partial sums of stage 1's shards
	const StepInputsOutputs last = graph.step_inputs_outputs(r1, steps, 7, 7, {}, 2);
	CHECK(last.allreduces.size() == 2);
	const Allreduce &head = last.allreduces[1];
	CHECK(head.number == head_allreduce && head.partial_sum_stage == 2 && head.partial_sums.size() == 3);
	CHECK(head.gathered_partial_sums == partial_sums_of_stage(3, head_allreduce, 2));
	CHECK(last.outputs == (std::vector<ValueName>{ stage_output_name(r1, 2, 2), token_name(r1, 2) }));
	// one shard per stage: no handoff, but still the head's all-reduce, for which the last stage gathers the other
	// stages' partial sums
	const StepInputsOutputs alone =
		Graph(one_shard_stages, make_config(one_shard_stages)).step_inputs_outputs(r1, steps, 1, 1, {}, 2);
	CHECK(alone.allreduces.size() == 1 && alone.allreduces[0].number == head_allreduce);
	CHECK(alone.allreduces[0].gathered_partial_sums ==
		(std::vector<ValueName>{ partial_sum_name(r1, 0, head_allreduce, 2) }));
}

TEST(graph_producers_agree_with_what_steps_give)
{
	const Graph graph(three_stages, make_config(three_stages, { 2, 1, 0 }));
	const RequestSteps steps(20, 8, 4);
	for (int32_t shard = 0; shard < three_stages.S; shard++)
		for (int32_t step = 0; step < steps.step_count(); step++) {
			const int32_t stage = three_stages.stage(shard);
			const int rank = three_stages.rank(shard);
			const StepInputsOutputs inputs_outputs =
				graph.step_inputs_outputs(r1, steps, shard, shard, {}, step);
			for (const ValueName &given : inputs_outputs.outputs) {
				const ProducerLocation producer = graph.producer_location(given);
				CHECK(graph.is_produced_on(producer, shard) &&
					(given.kind == ValueKind::partial_sum) == (producer.shard == shard));
			}
			for (const Allreduce &allreduce : inputs_outputs.allreduces) {
				CHECK(graph.is_produced_on(graph.producer_location(allreduce.sum), shard));
				CHECK(graph.partial_sum_stage(stage, allreduce.number) == allreduce.partial_sum_stage);
				CHECK(graph.sum_stage(allreduce.partial_sum_stage, allreduce.number) == stage);
				CHECK(graph.is_produced_on(
					graph.producer_location(slice_name(allreduce.sum, rank)), shard));
				CHECK(!graph.is_produced_on(
					graph.producer_location(slice_name(allreduce.sum, (rank + 1) % 3)), shard));
				for (const ValueName &partial_sum : allreduce.partial_sums) {
					const ProducerLocation producer = graph.producer_location(partial_sum);
					CHECK(producer.shard == partial_sum.shard() &&
						producer.stage == allreduce.partial_sum_stage);
					CHECK(graph.is_produced_on(producer, partial_sum.shard()));
				}
			}
			// the input is produced by another stage: the one before, or for stage 0 the last
			if (inputs_outputs.input) {
				const ProducerLocation producer = graph.producer_location(*inputs_outputs.input);
				CHECK(producer.stage == (stage > 0 ? stage - 1 : 2) &&
					!graph.is_produced_on(producer, shard));
			}
		}
	CHECK(graph.producer_location(request_name(r1)).stage == no_stage &&
		graph.producer_location(table_rows_name(r1, 0, 1)).stage == no_stage);
}

// One all-reduce of a step may be sliced and another whole, by the bytes of the step's tokens.
TEST(graph_slices_an_allreduce_where_the_rule_says)
{
	GroupConfig group_config = make_config(three_stages, { 2, 1, 0 });
	// large enough to end sooner in slices
	group_config.model.stages[0].allreduces[0] = AllreduceBytes{ 4, 4 << 20 };
	group_config.model.stages[0].allreduces[1] = AllreduceBytes{ 4, 4 };
	group_config.model.stages[1].allreduces[0] = AllreduceBytes{ 0, 4 << 20 };
	const RequestSteps steps(20, 8, 4);
	struct Counted {
		int sliced = 0, whole = 0;
	};
	const auto count = [&](const GroupConfig &counted_config, bool as_the_rule) {
		const Graph graph(three_stages, counted_config);
		Counted counted;
		for (int32_t shard = 0; shard < three_stages.S; shard++)
			for (int32_t step = 0; step < steps.step_count(); step++)
				for (const Allreduce &allreduce :
					graph.step_inputs_outputs(r1, steps, shard, shard, {}, step).allreduces) {
					const AllreduceBytes per_token = graph.partial_sum_bytes_per_token(
						allreduce.partial_sum_stage, allreduce.number);
					const size_t tokens = static_cast<size_t>(steps.token_count(step));
					const size_t own = per_token.own * tokens;
					const bool rule = graph.should_slice(group_config.link, allreduce.number,
						own + per_token.added * tokens, own);
					CHECK(!allreduce.is_sliced || allreduce.number != head_allreduce);
					CHECK(!as_the_rule || allreduce.is_sliced == rule);
					counted.sliced += allreduce.is_sliced;
					counted.whole += !allreduce.is_sliced && allreduce.number != head_allreduce;
				}
		return counted;
	};
	const Counted with_slices = count(group_config, true);
	CHECK(with_slices.sliced > 0 && with_slices.whole > 0);
	group_config.allreduce_slices = false;
	CHECK(count(group_config, false).sliced == 0);
}

TEST(graph_says_what_is_produced_together)
{
	const Graph graph(three_stages, make_config(three_stages));
	const ValueName partial_sum = partial_sum_name(r1, 0, 1, 3);
	CHECK(graph.are_produced_at_same_point(partial_sum, partial_sum_name(r1, 2, 1, 3)));
	CHECK(graph.are_produced_at_same_point(slice_name(partial_sum, 1), partial_sum_name(r1, 2, 1, 3)));
	CHECK(!graph.are_produced_at_same_point(partial_sum, partial_sum_name(r1, 2, 0, 3)));  // of another all-reduce
	CHECK(!graph.are_produced_at_same_point(partial_sum, partial_sum_name(r1, 2, 1, 4)));  // of another step
	CHECK(!graph.are_produced_at_same_point(partial_sum, partial_sum_name(r1, 3, 1, 3)));  // of another stage
	CHECK(!graph.are_produced_at_same_point(partial_sum, partial_sum_name(r2, 2, 1, 3)));  // of another request
	CHECK(graph.are_produced_at_same_point(
		stage_output_name(r1, 0, 3), partial_sum_name(r1, 1, handoff_allreduce, 3)));
	CHECK(!graph.are_produced_at_same_point(
		stage_output_name(r1, 1, 3), partial_sum_name(r1, 1, handoff_allreduce, 3)));
	CHECK(!graph.are_produced_at_same_point(
		stage_output_name(r1, 2, 3), stage_output_name(r1, 2, 3)));  // no handoff
	const ValueName sum = sum_name(r1, 0, 1, 3);
	CHECK(graph.are_produced_at_same_point(slice_name(sum, 0), slice_name(sum, 2)));
	CHECK(!graph.are_produced_at_same_point(sum, slice_name(sum, 2)));
	CHECK(!graph.are_produced_at_same_point(slice_name(sum, 0), slice_name(partial_sum, 2)));
	CHECK(!graph.are_produced_at_same_point(token_name(r1, 3), token_name(r1, 3)));
	// one shard per stage: no handoff, so a stage output is produced with nothing else
	CHECK(!Graph(one_shard_stages, make_config(one_shard_stages))
			.are_produced_at_same_point(stage_output_name(r1, 0, 3), stage_output_name(r1, 0, 3)));
}

// Table rows are not produced by any node: the storage reads them.
TEST(graph_says_what_is_produced_on_demand)
{
	const Graph graph(three_stages, make_config(three_stages));
	CHECK(graph.is_on_demand(partial_sum_name(r1, 3, head_allreduce, 2)));
	CHECK(!graph.is_on_demand(table_rows_name(r1, 0, 1)));
	CHECK(!graph.is_on_demand(partial_sum_name(r1, 7, head_allreduce, 2)));  // the last stage's
	CHECK(!graph.is_on_demand(partial_sum_name(r1, 3, 0, 2)));
	CHECK(!graph.is_on_demand(stage_output_name(r1, 0, 2)));
	CHECK(!graph.is_on_demand(weights_name(1, 0)));
}

TEST(graph_orders_what_a_node_produces)
{
	const Graph graph(three_stages, make_config(three_stages));
	const auto in_order = [&](const std::vector<ValueName> &names) {
		for (size_t i = 0; i < names.size(); i++)
			for (size_t j = 0; j < names.size(); j++)
				if (graph.is_produced_before(names[i], names[j]) != (i < j))
					return false;
		return true;
	};
	// shard 4 of stage 1: step 3, then step 4
	CHECK(in_order({
		slice_name(sum_name(r1, 0, handoff_allreduce, 3), 1),
		slice_name(partial_sum_name(r1, 4, 0, 3), 0),
		slice_name(sum_name(r1, 1, 0, 3), 1),
		partial_sum_name(r1, 4, 1, 3),
		sum_name(r1, 1, 1, 3),
		stage_output_name(r1, 1, 3),
		slice_name(sum_name(r1, 0, handoff_allreduce, 4), 1),
		stage_output_name(r1, 1, 4),
	}));
	// the last stage, whose output is the head's input
	CHECK(in_order({
		sum_name(r1, 2, 1, 3),
		stage_output_name(r1, 2, 3),
		partial_sum_name(r1, 7, head_allreduce, 3),
		sum_name(r1, 2, head_allreduce, 3),
		token_name(r1, 3),
		stage_output_name(r1, 2, 4),
	}));
	const auto neither_before = [&](const ValueName &a, const ValueName &b) {
		return !graph.is_produced_before(a, b) && !graph.is_produced_before(b, a);
	};
	// produced together
	CHECK(neither_before(stage_output_name(r1, 1, 3), partial_sum_name(r1, 4, handoff_allreduce, 3)));
	CHECK(neither_before(partial_sum_name(r1, 3, 0, 3), partial_sum_name(r1, 4, 0, 3)));
	// on demand: at no point of a step
	CHECK(neither_before(partial_sum_name(r1, 3, head_allreduce, 3), stage_output_name(r1, 1, 4)));
	CHECK(neither_before(stage_output_name(r1, 1, 2), partial_sum_name(r1, 3, head_allreduce, 3)));
	CHECK(neither_before(table_rows_name(r1, 0, 3), stage_output_name(r1, 0, 4)));
	CHECK(neither_before(weights_name(1, 0), weights_name(1, 1)));
	// two stages, two requests
	CHECK(neither_before(stage_output_name(r1, 0, 3), stage_output_name(r1, 1, 4)));
	CHECK(neither_before(stage_output_name(r1, 1, 3), stage_output_name(r2, 1, 4)));
}

TEST(graph_says_what_a_node_will_produce_soon)
{
	const Graph graph(layout, make_config(layout));
	const Records near = records_on(0, 4), far = records_on(0, 1);
	const auto will_produce = [&](const Records &records, const ValueName &name) {
		return graph.will_produce(0, records.node_record, records.lane_record, name);
	};
	const auto will_produce_soon = [&](const Records &records, const ValueName &name) {
		return graph.will_produce_soon(0, records.node_record, records.lane_record, name);
	};
	CHECK(will_produce(near, stage_output_name(r1, 0, 6)) && will_produce_soon(near, stage_output_name(r1, 0, 6)));
	CHECK(will_produce(near, stage_output_name(r1, 0, 7)) && !will_produce_soon(near, stage_output_name(r1, 0, 7)));
	CHECK(will_produce(far, stage_output_name(r1, 0, 6)) && !will_produce_soon(far, stage_output_name(r1, 0, 6)));
	CHECK(will_produce_soon(far, stage_output_name(r1, 0, 3)) &&
		!will_produce_soon(far, stage_output_name(r1, 1, 3)));
	// on demand: the head's partial sum before the last stage, whatever step the node continues from
	CHECK(will_produce_soon(far, partial_sum_name(r1, 0, head_allreduce, 9)));
}

// It holds nothing of the step it computes or of the steps in its KV cache.
TEST(graph_a_node_without_a_log_holds_no_step_values)
{
	const Graph graph(layout, make_config(layout));
	const auto holds = [&](const Records &records, const ValueName &name) {
		return graph.holds(0, records.node_record, records.lane_record, name);
	};
	const Records computing = records_on(1, 4, 5);  // shard 1, at step 5
	CHECK(!holds(computing, partial_sum_name(r1, 1, 3, 5)));
	CHECK(!holds(computing, sum_name(r1, 0, 2, 5)));
	CHECK(!holds(computing, stage_output_name(r1, 0, 5)));
	CHECK(!holds(computing, stage_output_name(r1, 0, 4)));
	CHECK(!holds(computing, sum_name(r1, 0, 9, 4)));
	CHECK(!holds(computing, partial_sum_name(r1, 1, handoff_allreduce, 4)));
	// the tokens it has
	Records with_tokens = records_on(2, 4);
	with_tokens.lane_record.first_missing_token_step = 2;
	CHECK(holds(with_tokens, token_name(r1, 1)));
	CHECK(!holds(with_tokens, token_name(r1, 2)) && !holds(with_tokens, token_name(r1, 4)));
	// the weights in its storage
	const Records stores = records_on(0, 4);
	CHECK(holds(stores, weights_name(0, 7)) && !holds(stores, weights_name(1, 7)));
	// a node on no shard holds no step values
	const Records nowhere = records_on(no_shard, no_step);
	CHECK(!holds(nowhere, stage_output_name(r1, 1, 4)) && !holds(nowhere, partial_sum_name(r1, 3, 0, 5)));
}

TEST(graph_says_what_a_node_will_produce)
{
	const Graph graph(layout, make_config(layout));
	const auto will_produce = [&](int32_t node, const Records &records, const ValueName &name) {
		return graph.will_produce(node, records.node_record, records.lane_record, name);
	};
	const Records first = records_on(1, 4), last = records_on(3, 4);
	CHECK(will_produce(1, first, partial_sum_name(r1, 1, 3, 5)));
	CHECK(!will_produce(1, first, partial_sum_name(r1, 1, 3, 4)) &&
		!will_produce(1, first, partial_sum_name(r1, 0, 3, 5)));
	CHECK(will_produce(1, first, sum_name(r1, 0, 3, 5)));
	CHECK(will_produce(1, first, slice_name(sum_name(r1, 0, 3, 5), 1)));
	CHECK(!will_produce(1, first, slice_name(sum_name(r1, 0, 3, 5), 0)));
	CHECK(!will_produce(1, first, sum_name(r1, 0, handoff_allreduce, 5)));
	CHECK(will_produce(2, records_on(2, 4), sum_name(r1, 0, handoff_allreduce, 5)));
	CHECK(will_produce(1, first, stage_output_name(r1, 0, 5)) &&
		!will_produce(1, first, stage_output_name(r1, 1, 5)));
	CHECK(!will_produce(1, first, token_name(r1, 5)) && will_produce(3, last, token_name(r1, 5)));

	// a node can compute once its weights are loaded, however far behind it is
	const Records behind = records_on(1, 1);
	Records unloaded = first;
	unloaded.node_record.is_loaded = false;
	CHECK(graph.can_compute(first.node_record) && graph.can_compute(behind.node_record));
	CHECK(!graph.can_compute(unloaded.node_record) &&
		!graph.can_compute(records_on(no_shard, no_step).node_record));
	CHECK(will_produce(1, behind, partial_sum_name(r1, 1, 3, 5)) &&
		will_produce(1, behind, stage_output_name(r1, 0, 5)));
	CHECK(!will_produce(1, behind, stage_output_name(r1, 0, 1)));
	// a node that cannot compute produces nothing, even for steps after its KV cache
	CHECK(!will_produce(1, unloaded, partial_sum_name(r1, 1, 3, 5)));

	// a node without a KV cache continues from the empty one
	const Records none_yet = records_on(1, no_step);
	CHECK(last_computed_step(first.lane_record) == 4 &&
		last_computed_step(none_yet.lane_record) == before_first_step);
	CHECK(will_produce(1, none_yet, partial_sum_name(r1, 1, 3, 0)) &&
		will_produce(1, none_yet, partial_sum_name(r1, 1, 3, 5)));

	// the head's partial sum before the last stage needs no KV cache, whatever step the node continues from
	CHECK(will_produce(1, first, partial_sum_name(r1, 1, head_allreduce, 2)) &&
		will_produce(1, behind, partial_sum_name(r1, 1, head_allreduce, 2)));
	CHECK(!will_produce(1, unloaded, partial_sum_name(r1, 1, head_allreduce, 2)));
	// the last stage's belongs to a step
	CHECK(!will_produce(3, last, partial_sum_name(r1, 3, head_allreduce, 2)) &&
		will_produce(3, last, partial_sum_name(r1, 3, head_allreduce, 5)));
}

// Each storage is assigned its node's home shard: node 5 shard 1, node 6 shard 2, node 0 shard 0 and with it stage 0's
// tables.
TEST(graph_a_node_holds_what_its_storage_has)
{
	const Graph graph(layout, make_config(layout));
	const auto will_produce = [&](int32_t node, const Records &records, const ValueName &name) {
		return graph.will_produce(node, records.node_record, records.lane_record, name);
	};
	const auto stores = [&](int32_t node, const Records &records, const ValueName &name) {
		return graph.holds(node, records.node_record, records.lane_record, name) &&
			!will_produce(node, records, name);
	};
	const Records as_layout = records_on(2, 4);
	CHECK(stores(5, as_layout, weights_name(1, 0)) && !stores(5, as_layout, weights_name(2, 0)));
	CHECK(stores(6, as_layout, weights_name(2, 0)) && !stores(6, records_on(1, 4), weights_name(3, 0)));

	Records moved = records_on(2, 4);
	moved.node_record.storage_diff = layout.make_storage_diff(5, { 1, 2 }, layout.assigned_tables(5));
	CHECK(moved.node_record.storage_diff.has_extra(2) && !moved.node_record.storage_diff.has_extra(1));
	CHECK(moved.node_record.storage_diff.missing_weights == 0);
	CHECK(stores(5, moved, weights_name(1, 0)) && stores(5, moved, weights_name(2, 0)));

	Records emptied = records_on(2, 4);
	emptied.node_record.storage_diff = layout.make_storage_diff(6, {}, {});
	CHECK(emptied.node_record.storage_diff.missing_weights == 1 &&
		!emptied.node_record.storage_diff.missing_tables);
	CHECK(!stores(6, emptied, weights_name(2, 0)) && !will_produce(6, emptied, weights_name(2, 0)));

	// what each storage holds, by its report
	for (int32_t shard = 0; shard < layout.S; shard++) {
		CHECK(layout.stores_weights(5, moved.node_record.storage_diff, shard) == (shard == 1 || shard == 2));
		CHECK(!layout.stores_weights(6, emptied.node_record.storage_diff, shard));
		CHECK(layout.stores_weights(6, {}, shard) == (shard == 2));
	}

	Records no_tables = records_on(1, 4);
	no_tables.node_record.storage_diff = layout.make_storage_diff(0, { 0 }, {});
	CHECK(no_tables.node_record.storage_diff.missing_tables &&
		no_tables.node_record.storage_diff.missing_weights == 0);
	// Table rows are read from the tables by the tokens of the steps before: a node that has them all holds the
	// rows, one that lacks a token will.
	Records with_tables = records_on(1, 4);
	with_tables.lane_record.has_request = no_tables.lane_record.has_request = true;
	with_tables.lane_record.first_missing_token_step = no_tables.lane_record.first_missing_token_step = 5;
	const ValueName rows = table_rows_name(r1, 0, 5), next_rows = table_rows_name(r1, 0, 6);
	CHECK(stores(0, with_tables, rows) && stores(0, with_tables, table_rows_name(r1, 0, 0)));
	CHECK(!stores(0, with_tables, next_rows) && will_produce(0, with_tables, next_rows) &&
		graph.will_produce_soon(0, with_tables.node_record, with_tables.lane_record, next_rows));
	for (const ValueName &name : { rows, next_rows })
		CHECK(!stores(2, with_tables, name) && !will_produce(2, with_tables, name) &&
			!stores(0, no_tables, name) && !will_produce(0, no_tables, name));
	CHECK(!stores(0, with_tables, table_rows_name(r1, 1, 5)) &&
		!will_produce(0, with_tables, table_rows_name(r1, 1, 5)));
	with_tables.lane_record.has_request = false;  // the prompt's tokens are in the request
	CHECK(!stores(0, with_tables, rows) && will_produce(0, with_tables, rows));
	CHECK(graph.needs_remote_rows(2, {}, 0) && !graph.needs_remote_rows(0, {}, 0) &&
		!graph.needs_remote_rows(2, {}, 1));
	CHECK(graph.needs_remote_rows(0, no_tables.node_record.storage_diff, 0));
}

// A node on shard 1 with its KV cache at step 5.
TEST(graph_keeps_values_of_the_next_steps_in_memory)
{
	const Graph graph(layout, make_config(layout));
	std::set<ValueName> held_values;
	const auto stays = [&](const ValueName &name, int32_t kv_cache_step = 5) {
		return graph.belongs_in_memory(
			name, 1, kv_cache_step, [&](const ValueName &held) { return held_values.count(held) > 0; });
	};
	// the values of the next two steps stay; those of finished steps and of later steps do not
	for (int32_t step = 3; step < 10; step++)
		for (const ValueName &name :
			{ stage_output_name(r1, 0, step), table_rows_name(r1, 0, step), sum_name(r1, 0, 3, step),
				partial_sum_name(r1, 0, 3, step), partial_sum_name(r1, 1, handoff_allreduce, step) })
			CHECK(stays(name) == (step == 6 || step == 7), name.str());
	// with the empty KV cache: steps 0 and 1; without a KV cache: no step
	CHECK(stays(stage_output_name(r1, 0, 0), before_first_step) &&
		stays(stage_output_name(r1, 0, 1), before_first_step));
	CHECK(!stays(stage_output_name(r1, 0, 2), before_first_step));
	CHECK(!stays(stage_output_name(r1, 0, 0), no_step) && !stays(stage_output_name(r1, 0, 1), no_step));
	// a sum's slices and other shards' partial sums stay until the sum is held; its own partial sum stays until the
	// step is done
	const ValueName sum = sum_name(r1, 0, 3, 6);
	const ValueName own_partial_sum = partial_sum_name(r1, 1, 3, 6),
			other_partial_sum = partial_sum_name(r1, 0, 3, 6);
	CHECK(stays(slice_name(sum, 1)) && stays(other_partial_sum) && stays(own_partial_sum));
	held_values = { sum };
	CHECK(stays(sum) && stays(own_partial_sum));
	CHECK(!stays(slice_name(sum, 1)) && !stays(other_partial_sum));
	CHECK(stays(partial_sum_name(r1, 0, 3, 7)));  // the sum of this step is not held
	CHECK(!stays(own_partial_sum, 6));
	// its own partial sum of the handoff stays even when the handoff's sum is held, because the next stage produces
	// that sum; another shard's belongs to no step of this shard
	held_values.insert(sum_name(r1, 0, handoff_allreduce, 6));
	CHECK(stays(partial_sum_name(r1, 1, handoff_allreduce, 6)) &&
		!stays(partial_sum_name(r1, 0, handoff_allreduce, 6)));
	// the request and its tokens always stay
	CHECK(stays(token_name(r1, 1)) && stays(request_name(r1)));
}

// Four stages of one shard each, and a node on shard 2.
TEST(graph_step_values_are_of_the_nodes_own_stage)
{
	const Layout four = make_block_layout(4, 1, 9, 1);
	const Graph graph(four, make_config(four));
	const auto stays = [&](const ValueName &name) {
		return graph.belongs_in_memory(name, 2, 5, [](const ValueName &) { return false; });
	};
	CHECK(stays(stage_output_name(r1, 1, 6)) && stays(stage_output_name(r1, 2, 6)));
	CHECK(!stays(stage_output_name(r1, 0, 6)) && !stays(stage_output_name(r1, 3, 6)));
	CHECK(stays(sum_name(r1, 2, 0, 6)) && !stays(sum_name(r1, 0, 0, 6)));
	CHECK(!stays(table_rows_name(r1, 0, 6)) && !stays(partial_sum_name(r1, 0, 0, 6)));
	CHECK(graph.is_step_value(stage_output_name(r1, 3, 4), 3) &&
		!graph.is_step_value(stage_output_name(r1, 3, 4), 2));
	CHECK(!graph.is_step_value(stage_output_name(r1, 3, 4), no_shard));
}

// The node has no KV cache: its log alone says what it holds.
TEST(graph_a_node_holds_what_its_log_has)
{
	const Graph graph(layout, make_config(layout, { 1, 1 }));
	Records records = records_on(1, no_step);
	records.lane_record.log_progress = LogProgress{ .shared_through = 3, .partial_sums_through = 3 };
	const auto holds = [&](const ValueName &name) {
		return graph.holds(0, records.node_record, records.lane_record, name);
	};
	const ValueName stage_output = stage_output_name(r1, 0, 3);
	const ValueName sum = sum_name(r1, 0, 0, 3);
	const ValueName partial_sum = partial_sum_name(r1, 1, handoff_allreduce, 3);
	CHECK(holds(stage_output) && holds(sum) && holds(partial_sum) && holds(stage_output_name(r1, 0, 0)));
	CHECK(holds(slice_name(sum, 0)) && holds(slice_name(sum, 1)));
	CHECK(holds(slice_name(partial_sum, 0)) && holds(slice_name(partial_sum, 1)));
	// a later step
	CHECK(!holds(stage_output_name(r1, 0, 4)));
	CHECK(!holds(slice_name(sum_name(r1, 0, 0, 4), 0)));
	CHECK(!holds(slice_name(partial_sum_name(r1, 1, handoff_allreduce, 4), 1)));
	// another shard's partial sum of the handoff; its own of another all-reduce; table rows
	CHECK(!holds(partial_sum_name(r1, 0, handoff_allreduce, 3)) &&
		!holds(slice_name(partial_sum_name(r1, 0, handoff_allreduce, 3), 0)));
	CHECK(!holds(partial_sum_name(r1, 1, 0, 3)) && !holds(slice_name(partial_sum_name(r1, 1, 0, 3), 0)));
	CHECK(!holds(table_rows_name(r1, 0, 3)));

	records.lane_record.log_progress = LogProgress{ .shared_through = 3, .partial_sums_through = 1 };
	CHECK(holds(stage_output) && holds(slice_name(sum, 1)));
	CHECK(!holds(partial_sum) && !holds(slice_name(partial_sum, 1)));
	CHECK(holds(partial_sum_name(r1, 1, handoff_allreduce, 1)) &&
		!holds(partial_sum_name(r1, 1, handoff_allreduce, 2)));
}

// Of a partial sum, only the slice of its shard's rank begins with the own bytes.
TEST(graph_cuts_a_slice_from_the_whole)
{
	GroupConfig group_config = make_config(three_stages, { 1, 0, 0 });
	group_config.model.stages[0].allreduces[0] = AllreduceBytes{ 2, 8 };  // per token: 2 own bytes, 8 added
	const Graph graph(three_stages, group_config);
	using Bytes = std::vector<char>;
	const auto letters = [](size_t n) {
		Bytes b(n);
		for (size_t i = 0; i < n; i++)
			b[i] = static_cast<char>('a' + i);
		return b;
	};
	// a sum of two tokens: the own bytes of three shards, then the added bytes
	const Bytes sum = letters(2 * (3 * 2 + 8));
	const ValueName sum_of_two = sum_name(r1, 0, 0, 4);
	std::vector<Bytes> slices;
	for (int rank = 0; rank < 3; rank++) {
		const std::optional<Bytes> slice = graph.cut_slice(slice_name(sum_of_two, rank), sum);
		CHECK(slice.has_value());
		slices.push_back(*slice);
	}
	CHECK(join_slices({ &slices[0], &slices[1], &slices[2] }, 4) == sum);
	// the partial sum of shard 1 (rank 1) for two tokens: 4 own bytes, then 16 added bytes in slices of 4, 4 and 8
	const Bytes partial_sum = letters(2 * (2 + 8));
	const ValueName partial_sum_of_two = partial_sum_name(r1, 1, 0, 4);
	Bytes own_first(partial_sum.begin(), partial_sum.begin() + 4);
	own_first.insert(own_first.end(), partial_sum.begin() + 8, partial_sum.begin() + 12);
	CHECK(graph.cut_slice(slice_name(partial_sum_of_two, 0), partial_sum) ==
		Bytes(partial_sum.begin() + 4, partial_sum.begin() + 8));
	CHECK(graph.cut_slice(slice_name(partial_sum_of_two, 1), partial_sum) == own_first);
	CHECK(graph.cut_slice(slice_name(partial_sum_of_two, 2), partial_sum) ==
		Bytes(partial_sum.begin() + 12, partial_sum.end()));

	CHECK(!graph.cut_slice(partial_sum_of_two, partial_sum) && !graph.cut_slice(sum_of_two, sum));
	CHECK(!graph.cut_slice(slice_name(partial_sum_of_two, 0), letters(7)));
	CHECK(!graph.cut_slice(slice_name(stage_output_name(r1, 0, 4), 0), partial_sum));
}

TEST(graph_accepts_only_names_of_the_layout)
{
	// 2 x 2 shards, nine nodes; six all-reduces per step, 41 ranges per shard
	const Graph graph(layout, make_config(layout, { 6, 6 }, 41));
	const std::vector<ValueName> valid_names{
		request_name(r1),
		token_name(r1, 0),
		stage_output_name(r1, 1, 7),
		partial_sum_name(r1, 3, head_allreduce, 0),
		partial_sum_name(r1, 0, handoff_allreduce, 2),
		slice_name(partial_sum_name(r1, 2, 5, 9), 0),
		sum_name(r1, 1, 5, 9),
		slice_name(sum_name(r1, 0, 5, 9), 1),
		weights_name(3, 40),
		table_rows_name(r1, 0, 0),
		tables_name(0, 40),
	};
	for (const ValueName &name : valid_names)
		CHECK(graph.is_valid_name(name), name.str());

	ValueName weights_of_a_request = weights_name(1, 0);
	weights_of_a_request.request = r1;
	ValueName token_of_an_allreduce = token_name(r1, 0);
	token_of_an_allreduce.allreduce_number = 2;
	const std::vector<ValueName> invalid_names{
		// a negative step or range
		token_name(r1, -1),
		stage_output_name(r1, 0, -7),
		table_rows_name(r1, 0, -7),
		weights_name(0, -1),
		tables_name(0, -1),
		// a stage or shard that does not exist
		stage_output_name(r1, 2, 0),
		sum_name(r1, 2, 0, 0),
		table_rows_name(r1, 2, 0),
		partial_sum_name(r1, 4, 0, 0),
		partial_sum_name(r1, -1, 0, 0),
		weights_name(4, 0),
		// a slice past the last rank, a slice below -1, a slice of a value that has none
		slice_name(sum_name(r1, 0, 5, 9), 2),
		slice_name(partial_sum_name(r1, 0, 5, 9), -2),
		slice_name(stage_output_name(r1, 0, 0), 0),
		// a seventh all-reduce; the handoff of the last stage; the head's sum at a stage before the last
		sum_name(r1, 0, 6, 0),
		partial_sum_name(r1, 1, 6, 0),
		sum_name(r1, 1, handoff_allreduce, 0),
		partial_sum_name(r1, 2, handoff_allreduce, 0),
		sum_name(r1, 0, head_allreduce, 0),
		// a 42nd range; the tables of a stage that reads none
		weights_name(3, 41),
		tables_name(0, 41),
		tables_name(1, 0),
		// a field that its kind does not use
		weights_of_a_request,
		token_of_an_allreduce,
	};
	for (const ValueName &name : invalid_names)
		CHECK(!graph.is_valid_name(name), name.str());
}

// Checked on three stages of two shards, for every name of a step and for stored ones.
TEST(graph_says_where_a_value_is)
{
	const Layout layout = make_block_layout(3, 2, 12, 1);
	const Graph graph(layout, make_config(layout, { 2, 1, 1 }));
	std::vector<ValueName> all{ request_name(r1), token_name(r1, 4), weights_name(3, 0), tables_name(0, 0) };
	for (int32_t stage = 0; stage < layout.G; stage++) {
		all.push_back(stage_output_name(r1, stage, 4));
		all.push_back(table_rows_name(r1, stage, 4));
		for (uint8_t allreduce :
			{ static_cast<uint8_t>(0), static_cast<uint8_t>(1), handoff_allreduce, head_allreduce })
			for (int slice : { -1, 0, 1 }) {
				all.push_back(slice_name(sum_name(r1, stage, allreduce, 4), slice));
				for (int32_t shard : graph.stage_shards(stage))
					all.push_back(slice_name(partial_sum_name(r1, shard, allreduce, 4), slice));
			}
	}
	for (const ValueName &name : all) {
		const bool is_stage_output = name.kind == ValueKind::stage_output;
		const bool is_sum = name.kind == ValueKind::sum;
		const bool is_partial_sum = name.kind == ValueKind::partial_sum;
		const bool is_steps = is_stage_output || is_sum || is_partial_sum || name.kind == ValueKind::table_rows;
		CHECK(is_request_or_token(name) + is_range(name) + is_steps == 1);
		CHECK(is_request_or_token(name) == (name.kind == ValueKind::request || name.kind == ValueKind::token));
		CHECK(can_be_sliced(name) == ((is_sum || is_partial_sum) && name.slice == -1));
		CHECK(graph.is_head_input(name) == (name == stage_output_name(r1, 2, 4)));
		const std::optional<Graph::SharedLogStages> stages_that_log = graph.shared_log_stages(name);
		CHECK(stages_that_log.has_value() == (is_stage_output || is_sum));
		if (is_stage_output)
			CHECK(stages_that_log->producer_stage == name.stage() &&
				stages_that_log->consumer_stage == (name.stage() < 2 ? name.stage() + 1 : no_stage));
		// the next stage sums the handoff
		if (is_sum)
			CHECK(stages_that_log->producer_stage ==
					name.stage() + (name.allreduce_number == handoff_allreduce) &&
				stages_that_log->consumer_stage == no_stage);
		// a node whose log is complete through the step holds the value if its stage logs it alike, and only
		// then
		if (stages_that_log && graph.is_valid_name(name))
			for (int32_t shard = 0; shard < layout.S; shard++) {
				Records records = records_on(shard, 4);
				records.lane_record.log_progress =
					LogProgress{ .shared_through = 4, .partial_sums_through = before_first_step };
				const bool logs_it = layout.stage(shard) == stages_that_log->producer_stage ||
					layout.stage(shard) == stages_that_log->consumer_stage;
				CHECK(graph.holds(shard, records.node_record, records.lane_record, name) == logs_it);
			}
		for (int32_t stage = 0; stage < layout.G; stage++)
			CHECK(Graph::is_shared_input(name, stage) ==
				(is_sum || name == stage_output_name(r1, stage - 1, 4)));
	}
}

// A node of the last stage drops the head's partial sums of the other shards once it holds the head's sum, those of
// earlier stages too. Two stages of two shards, and a node on shard 2.
TEST(graph_head_partial_sums_stay_until_the_heads_sum_is_held)
{
	const Graph graph(layout, make_config(layout));
	std::set<ValueName> held_values;
	const auto stays = [&](const ValueName &name) {
		return graph.belongs_in_memory(
			name, 2, 5, [&](const ValueName &held) { return held_values.count(held) > 0; });
	};
	const ValueName of_earlier_stage = partial_sum_name(r1, 0, head_allreduce, 6),
			of_own_stage = partial_sum_name(r1, 3, head_allreduce, 6),
			own = partial_sum_name(r1, 2, head_allreduce, 6);
	CHECK(stays(of_earlier_stage) && stays(of_own_stage) && stays(own));
	held_values = { sum_name(r1, graph.last_stage(), head_allreduce, 6) };
	CHECK(!stays(of_earlier_stage) && !stays(of_own_stage) && stays(own));
}

TEST(graph_names_a_snapshot_of_each_step_that_one_is_taken_after)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	GroupConfig with_snapshots = make_config(layout);
	with_snapshots.snapshot_every = 2;  // one after every second step, of two ranges
	for (ModelShape::StageShape &stage_shape : with_snapshots.model.stages)
		stage_shape.snapshot_bytes = with_snapshots.range_bytes + 1;
	const Graph graph(layout, with_snapshots);
	const RequestId request{ 9, 1 };
	CHECK(graph.is_valid_name(snapshot_name(request, 3, 1, 0)) &&
		graph.is_valid_name(snapshot_name(request, 3, 5, 1)));
	CHECK(!graph.is_valid_name(snapshot_name(request, 3, 2, 0)), "no snapshot is taken after step 2");
	CHECK(!graph.is_valid_name(snapshot_name(request, 4, 1, 0)), "the layout has four shards");
	CHECK(!graph.is_valid_name(snapshot_name(request, 3, 1, 2)), "a snapshot has two ranges");
	CHECK(!graph.is_valid_name(snapshot_name(RequestId{}, 3, 1, 0)), "a snapshot is of a request");
	const Graph without(layout, make_config(layout));
	CHECK(!without.is_valid_name(snapshot_name(request, 3, 1, 0)), "no snapshots are taken");
	CHECK_EQ(snapshot_name(request, 3, 5, 1).str(), "K(3,5,1)");
	CHECK(stored_object_name(snapshot_name(request, 3, 5, 1)) == snapshot_name(request, 3, 5, 0) &&
		range_name(snapshot_name(request, 3, 5, 0), 1) == snapshot_name(request, 3, 5, 1));
	CHECK(stored_object_name(weights_name(3, 5)) == weights_name(3, 0) &&
		range_name(tables_name(1, 0), 5) == tables_name(1, 5));
	// the nodes that store the shard, with those on it, may hold it; one on the shard holds it by its record once
	// its KV cache is at the step
	CHECK(graph.candidates(snapshot_name(request, 3, 1, 0)) ==
		Candidates{ .nodes = CandidatesStoringWeights{ 3 } });
	NodeRecord on_shard, on_another;
	on_shard.shard = 3;
	on_another.shard = 2;
	CHECK(graph.holds(3, on_shard, LaneRecord{ .kv_cache_step = 1 }, snapshot_name(request, 3, 1, 0)));
	CHECK(!graph.holds(3, on_shard, LaneRecord{ .kv_cache_step = 0 }, snapshot_name(request, 3, 1, 0)));
	CHECK(!graph.holds(3, on_another, LaneRecord{ .kv_cache_step = 1 }, snapshot_name(request, 3, 1, 0)));
	// a name says a range in one byte: a group whose snapshot would have more ranges is refused
	with_snapshots.model.stages[0].snapshot_bytes =
		static_cast<uint64_t>(max_snapshot_ranges) * with_snapshots.range_bytes;
	const Graph largest(layout, with_snapshots);
	with_snapshots.model.stages[0].snapshot_position_bytes = 1;
	CHECK_THROWS(Graph(layout, with_snapshots), std::invalid_argument);
}

TEST(graph_refuses_more_all_reduces_in_a_stage_than_a_name_numbers)
{
	const Layout layout = make_block_layout(1, 2, 2, 1);
	GroupConfig group_config;
	group_config.model.stages.resize(1);
	group_config.model.stages[0].allreduces.resize(handoff_allreduce);
	const Graph most(layout, group_config);
	group_config.model.stages[0].allreduces.resize(handoff_allreduce + 1);
	CHECK_THROWS(Graph(layout, group_config), std::invalid_argument);
}
