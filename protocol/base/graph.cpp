#include "protocol/base/graph.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "protocol/base/allreduce_load.h"
#include "protocol/base/reduce.h"

namespace protocol {

// ---- what a stage's log records

bool is_logged(const Layout &layout, int32_t shard, const ValueName &name)
{
	const int32_t stage = layout.stage(shard);
	switch (name.kind) {
	case ValueKind::stage_output:
		return name.stage() == stage || name.stage() == stage - 1;
	case ValueKind::table_rows:
		return name.stage() == stage;
	case ValueKind::sum:
		return !name.is_slice() &&
			name.stage() == (name.allreduce_number == handoff_allreduce ? stage - 1 : stage);
	case ValueKind::partial_sum:
		return !name.is_slice() && name.allreduce_number == handoff_allreduce && name.shard() == shard;
	case ValueKind::request:
	case ValueKind::token:
	case ValueKind::weights:
	case ValueKind::tables:
	case ValueKind::snapshot:
		break;
	}
	return false;
}

std::vector<ValueName> logged_values(const Layout &layout, int32_t shard, const StepInputsOutputs &inputs_outputs)
{
	std::vector<ValueName> names;
	if (inputs_outputs.input)
		names.push_back(*inputs_outputs.input);
	if (inputs_outputs.table_rows)
		names.push_back(*inputs_outputs.table_rows);
	for (const Allreduce &allreduce : inputs_outputs.allreduces)
		names.push_back(allreduce.sum);
	names.insert(names.end(), inputs_outputs.outputs.begin(), inputs_outputs.outputs.end());
	std::erase_if(names, [&](const ValueName &name) { return !is_logged(layout, shard, name); });
	return names;
}

Graph::Graph(const Layout &layout, const GroupConfig &group_config)
	: layout_(layout),
	  config_(group_config)
{
	const int stages = group_config.model.stages.size();
	if (stages != layout_.G)
		throw std::invalid_argument(
			std::format("the model's shape is of {} stages, the layout has {}", stages, layout_.G));
	// The numbers from handoff_allreduce on are the handoff's and the head's.
	for (const ModelShape::StageShape &stage_shape : config_.model.stages)
		if (stage_shape.allreduces.size() > handoff_allreduce)
			throw std::invalid_argument(std::format("a stage of {} all-reduces: {} at most",
				stage_shape.allreduces.size(), int{ handoff_allreduce }));
	if (config_.snapshot_every == 0)
		return;
	for (const ModelShape::StageShape &stage_shape : config_.model.stages) {
		const int32_t ranges = config_.count_ranges(stage_shape.snapshot_bytes_at(config_.n_ctx));
		if (ranges > max_snapshot_ranges)
			throw std::invalid_argument(std::format("a snapshot of {} ranges of {} bytes: {} at most",
				ranges, config_.range_bytes, max_snapshot_ranges));
	}
}

// ---- a stage, and what a storage holds of it

std::vector<int32_t> Graph::stage_shards(int32_t stage) const
{
	std::vector<int32_t> shards;
	for (int rank = 0; rank < layout_.P; rank++)
		shards.push_back(layout_.shard(stage, rank));
	return shards;
}

uint64_t Graph::stored_object_bytes(const ValueName &name) const
{
	if (name.kind == ValueKind::weights)
		return stage_shape(layout_.stage(name.shard())).weights_bytes;
	return stage_shape(name.stage()).tables_bytes;
}

// ---- a stage's all-reduces

AllreduceBytes Graph::partial_sum_bytes_per_token(int32_t stage, uint8_t allreduce) const
{
	if (allreduce == handoff_allreduce)
		return stage_shape(stage).handoff;
	const IndexedVector<AllreduceBytes> &numbered = stage_shape(stage).allreduces;
	return allreduce < numbered.size() ? numbered[allreduce] : AllreduceBytes{};
}

bool Graph::should_slice(const Link &link, uint8_t allreduce, size_t whole, size_t own) const
{
	return allreduce != head_allreduce &&
		is_slicing_sooner(link.up_mbit, link.one_way_delay_ms(), layout_.P, whole, own,
			allreduce == handoff_allreduce ? SummedBy::next_stage : SummedBy::own_stage);
}

// ---- a step: what it takes and what it gives

StepInputsOutputs Graph::step_inputs_outputs(const RequestId &request, const RequestSteps &steps, int32_t shard,
	int32_t node, const StorageDiff &storage_diff, int32_t step) const
{
	const int32_t stage = layout_.stage(shard);
	const bool is_last_stage = stage == last_stage();
	const bool yields_token = steps.yields_token(step);
	StepInputsOutputs inputs_outputs;
	if (stage > 0)
		inputs_outputs.input = stage_output_name(request, stage - 1, step);
	else if (step >= steps.prompt_step_count())
		inputs_outputs.input = token_name(request, step - 1);
	if (needs_remote_rows(node, storage_diff, stage))
		inputs_outputs.table_rows = table_rows_name(request, stage, step);

	if (stage > 0 && has_handoff(stage - 1))
		inputs_outputs.allreduces.push_back(make_allreduce(request, steps, stage - 1, handoff_allreduce, step));
	for (int number = 0; number < stage_shape(stage).allreduces.size(); number++)
		inputs_outputs.allreduces.push_back(
			make_allreduce(request, steps, stage, common::narrow<uint8_t>(number), step));
	if (is_last_stage && yields_token && layout_.S > 1) {
		Allreduce head = make_allreduce(request, steps, stage, head_allreduce, step);
		for (int32_t gathered_shard : layout_.shards_gathered_by(shard))
			head.gathered_partial_sums.push_back(
				partial_sum_name(request, gathered_shard, head_allreduce, step));
		inputs_outputs.allreduces.push_back(std::move(head));
	}

	// The last stage's output is the head's input: only a step that yields a token needs it.
	if (!is_last_stage || yields_token)
		inputs_outputs.outputs.push_back(stage_output_name(request, stage, step));
	if (has_handoff(stage))
		inputs_outputs.outputs.push_back(partial_sum_name(request, shard, handoff_allreduce, step));
	if (is_last_stage && yields_token)
		inputs_outputs.outputs.push_back(token_name(request, step));
	return inputs_outputs;
}

Allreduce Graph::make_allreduce(
	const RequestId &request, const RequestSteps &steps, int32_t stage, uint8_t allreduce, int32_t step) const
{
	std::vector<ValueName> partial_sums;
	for (int32_t shard : stage_shards(stage))
		partial_sums.push_back(partial_sum_name(request, shard, allreduce, step));
	const AllreduceBytes per_token = partial_sum_bytes_per_token(stage, allreduce);
	const size_t tokens = step < steps.step_count() ? static_cast<size_t>(steps.token_count(step)) : 0;
	const size_t whole = (per_token.own + per_token.added) * tokens;
	return Allreduce{
		.partial_sum_stage = stage,
		.number = allreduce,
		.sum = sum_name(request, stage, allreduce, step),
		.partial_sums = std::move(partial_sums),
		.gathered_partial_sums = {},
		.is_sliced = config_.allreduce_slices &&
			should_slice(config_.link, allreduce, whole, per_token.own * tokens),
	};
}

bool Graph::is_step_value(const ValueName &name, int32_t shard) const
{
	if (!layout_.is_shard(shard))
		return false;
	const int32_t stage = layout_.stage(shard);
	switch (name.kind) {
	case ValueKind::stage_output:
		return name.stage() == stage || name.stage() == stage - 1;
	case ValueKind::table_rows:
		return name.stage() == stage;
	case ValueKind::sum:
		return sum_stage(name.stage(), name.allreduce_number) == stage;
	case ValueKind::partial_sum: {
		// The last stage's steps take the head's partial sums of every shard.
		if (name.allreduce_number == head_allreduce)
			return stage == last_stage();
		const int32_t producing_stage = layout_.is_shard(name.shard()) ? layout_.stage(name.shard()) : no_stage;
		if (name.allreduce_number == handoff_allreduce)
			return producing_stage == stage - 1 || name.shard() == shard;
		return producing_stage == stage;
	}
	case ValueKind::request:
	case ValueKind::token:
	case ValueKind::weights:
	case ValueKind::tables:
	case ValueKind::snapshot:
		break;
	}
	return false;
}

// ---- who produces a value, and when

ProducerLocation Graph::producer_location(const ValueName &name) const
{
	switch (name.kind) {
	case ValueKind::token:
		return { .stage = last_stage() };
	case ValueKind::stage_output:
		return { .stage = name.stage() };
	case ValueKind::partial_sum:
		return { .stage = layout_.stage(name.shard()), .shard = name.shard() };
	case ValueKind::sum:
		return { .stage = sum_stage(name.stage(), name.allreduce_number),
			.rank = name.is_slice() ? name.slice : any_rank };
	case ValueKind::request:
	case ValueKind::weights:
	case ValueKind::table_rows:
	case ValueKind::tables:
	case ValueKind::snapshot:
		break;
	}
	return {};
}

bool Graph::is_produced_on(const ProducerLocation &producer, int32_t shard) const
{
	if (!layout_.is_shard(shard) || layout_.stage(shard) != producer.stage)
		return false;
	const bool is_its_shard = producer.shard == no_shard || producer.shard == shard;
	const bool is_its_rank = producer.rank == any_rank || producer.rank == layout_.rank(shard);
	return is_its_shard && is_its_rank;
}

int32_t Graph::producer_shard_for(const ValueName &name, int32_t shard) const
{
	const ProducerLocation producer = producer_location(name);
	const bool is_whole_sum = name.kind == ValueKind::sum && !name.is_slice();
	if (producer.stage == no_stage || is_whole_sum)
		return no_shard;
	if (producer.shard != no_shard)
		return producer.shard;
	const int rank = producer.rank != any_rank ? producer.rank : layout_.rank(shard);
	return layout_.shard(producer.stage, rank);
}

static bool is_head_partial_sum(const ValueName &name)
{
	return name.kind == ValueKind::partial_sum && name.allreduce_number == head_allreduce;
}

bool Graph::is_on_demand(const ValueName &name) const
{
	return is_head_partial_sum(name) && layout_.stage(name.shard()) != last_stage();
}

bool Graph::are_produced_at_same_point(const ValueName &first, const ValueName &second) const
{
	if (first.request != second.request || first.step != second.step)
		return false;
	if (first.kind == ValueKind::sum || second.kind == ValueKind::sum) {
		const bool are_slices = first.kind == second.kind && first.is_slice() && second.is_slice();
		return are_slices && first.stage() == second.stage() &&
			first.allreduce_number == second.allreduce_number;
	}
	// The head's partial sums of all stages are produced from one input, the last stage's output.
	if (is_head_partial_sum(first) && is_head_partial_sum(second))
		return true;
	const std::optional<AllreduceId> made_with = find_allreduce_at_same_point(first);
	return made_with && made_with == find_allreduce_at_same_point(second);
}

std::optional<Graph::AllreduceId> Graph::find_allreduce_at_same_point(const ValueName &name) const
{
	if (name.kind == ValueKind::partial_sum)
		return AllreduceId{ .partial_sum_stage = layout_.stage(name.shard()), .number = name.allreduce_number };
	if (name.kind == ValueKind::stage_output && has_handoff(name.stage()))
		return AllreduceId{ .partial_sum_stage = name.stage(), .number = handoff_allreduce };
	return std::nullopt;
}

bool Graph::is_produced_before(const ValueName &earlier, const ValueName &later) const
{
	const std::optional<int> earlier_position = find_position_in_step(earlier);
	const std::optional<int> later_position = find_position_in_step(later);
	if (!earlier_position || !later_position)
		return false;
	const bool are_of_one_stage = producer_location(earlier).stage == producer_location(later).stage;
	if (earlier.request != later.request || !are_of_one_stage)
		return false;
	return earlier.step < later.step || (earlier.step == later.step && *earlier_position < *later_position);
}

std::optional<int> Graph::find_position_in_step(const ValueName &name) const
{
	// Each numbered all-reduce has two points: its partial sum, then its sum. A name can number 256 of them.
	const int handoff_sum = 0;
	const int numbered_partial_sum = 1 + 2 * static_cast<int>(name.allreduce_number);
	const int output = 1 + 2 * 256;
	const int head_partial_sum = output + 1;
	const int head_sum = output + 2;
	const int token = output + 3;
	if (is_on_demand(name))
		return std::nullopt;
	switch (name.kind) {
	case ValueKind::sum:
		if (name.allreduce_number == handoff_allreduce)
			return handoff_sum;
		return name.allreduce_number == head_allreduce ? head_sum : numbered_partial_sum + 1;
	case ValueKind::partial_sum:
		if (name.allreduce_number == handoff_allreduce)
			return output;
		return name.allreduce_number == head_allreduce ? head_partial_sum : numbered_partial_sum;
	case ValueKind::stage_output:
		return output;
	case ValueKind::token:
		return token;
	case ValueKind::request:
	case ValueKind::weights:
	case ValueKind::table_rows:
	case ValueKind::tables:
	case ValueKind::snapshot:
		break;
	}
	return std::nullopt;
}

// ---- who may hold a value, by the layout

Candidates Graph::candidates(const ValueName &name) const
{
	using OnShards = CandidatesOnShards;
	const int32_t requester = name.request.requester;
	switch (name.kind) {
	case ValueKind::request:
		return { .nodes = OnShards{ .producers = { .shards = { 0, layout_.S } } }, .requester = requester };
	case ValueKind::token:
		return { .nodes = OnShards{ .producers = { layout_.shards_of_stage(last_stage()), true },
				 .consumers = { .shards = layout_.shards_of_stage(0) } },
			.requester = requester };
	case ValueKind::stage_output: {
		if (!layout_.is_stage(name.stage()))
			return {};
		const int32_t next_stage = name.stage() + 1;
		const ShardSpan consumers = next_stage < layout_.G ? layout_.shards_of_stage(next_stage) : ShardSpan{};
		return { .nodes = OnShards{ .producers = { layout_.shards_of_stage(name.stage()), true },
				 .consumers = { .shards = consumers } } };
	}
	case ValueKind::partial_sum:
	case ValueKind::sum: {
		// Every node of the stage can provide a slice of a sum: it cuts the slice from the sum.
		const ProducerLocation producer = producer_location(name);
		return producer.shard != no_shard ? shard_candidates({ producer.shard, producer.shard + 1 })
						  : stage_log_candidates(producer.stage);
	}
	case ValueKind::weights:
	case ValueKind::snapshot:
		return snapshot_candidates(name.shard());
	case ValueKind::table_rows:
	case ValueKind::tables:
		if (layout_.is_stage(name.stage()))
			return { .nodes = CandidatesStoringTables{ name.stage() } };
		break;
	}
	return {};
}

Candidates Graph::shard_candidates(ShardSpan shards) const
{
	if (!layout_.is_shard(shards.first))
		return {};
	return { .nodes = CandidatesOnShards{ .producers = { shards, true } } };
}

std::optional<Graph::SharedLogStages> Graph::shared_log_stages(const ValueName &name) const
{
	if (name.kind == ValueKind::sum)
		return SharedLogStages{ .producer_stage = sum_stage(name.stage(), name.allreduce_number) };
	if (name.kind != ValueKind::stage_output)
		return std::nullopt;
	const int32_t next_stage = name.stage() + 1;
	return SharedLogStages{ .producer_stage = name.stage(),
		.consumer_stage = next_stage < layout_.G ? next_stage : no_stage };
}

std::vector<ValueName> Graph::shared_log_values(const StepInputsOutputs &inputs_outputs, int32_t stage)
{
	std::vector<ValueName> names;
	if (inputs_outputs.input && is_shared_input(*inputs_outputs.input, stage))
		names.push_back(*inputs_outputs.input);
	for (const Allreduce &allreduce : inputs_outputs.allreduces)
		if (is_shared_input(allreduce.sum, stage))
			names.push_back(allreduce.sum);
	for (const ValueName &output : inputs_outputs.outputs)
		if (output.kind == ValueKind::stage_output)
			names.push_back(output);
	return names;
}

// ---- what a node holds and will produce, by its record

bool Graph::holds(
	int32_t node, const NodeRecord &node_record, const LaneRecord &lane_record, const ValueName &name) const
{
	const int32_t logged_through = name.kind == ValueKind::partial_sum
		? lane_record.log_progress.partial_sums_through
		: lane_record.log_progress.shared_through;
	const bool is_on_a_stage = log_stage(node_record) != no_stage;
	const bool may_be_logged = is_on_a_stage && name.kind != ValueKind::table_rows && name.step <= logged_through;
	if (may_be_logged && is_logged(layout_, node_record.shard, whole_name(name)))
		return true;
	switch (name.kind) {
	case ValueKind::request:
		return lane_record.has_request;
	case ValueKind::token:
		return name.step < lane_record.first_missing_token_step;
	case ValueKind::weights:
		return layout_.stores_weights(node, node_record.storage_diff, name.shard());
	case ValueKind::tables:
		return layout_.holds_tables(node, node_record.storage_diff, name.stage());
	// The rows are read by the tokens of the steps before; those of a prompt step are in the request.
	case ValueKind::table_rows:
		return layout_.holds_tables(node, node_record.storage_diff, name.stage()) && lane_record.has_request &&
			name.step <= lane_record.first_missing_token_step;
	case ValueKind::snapshot:
		return node_record.shard == name.shard() && lane_record.kv_cache_step != no_step &&
			lane_record.kv_cache_step >= name.step;
	// The log alone has these, and it was checked above.
	case ValueKind::stage_output:
	case ValueKind::partial_sum:
	case ValueKind::sum:
		return false;
	}
	return false;
}

bool Graph::will_produce(
	int32_t node, const NodeRecord &node_record, const LaneRecord &lane_record, const ValueName &name) const
{
	if (name.kind == ValueKind::table_rows)
		return layout_.holds_tables(node, node_record.storage_diff, name.stage()) &&
			!holds(node, node_record, lane_record, name);
	// It takes no KV cache, so how far the node is in the request does not matter.
	if (is_on_demand(name))
		return node_record.shard == name.shard() && node_record.is_loaded;
	return can_compute(node_record) && is_produced_on(producer_location(name), node_record.shard) &&
		name.step > last_computed_step(lane_record);
}

bool Graph::will_produce_soon(
	int32_t node, const NodeRecord &node_record, const LaneRecord &lane_record, const ValueName &name) const
{
	if (!will_produce(node, node_record, lane_record, name))
		return false;
	return is_on_demand(name) || name.kind == ValueKind::table_rows ||
		name.step <= last_computed_step(lane_record) + fetch_ahead_steps;
}

// ---- a value's name, and its slices

bool Graph::is_valid_name(const ValueName &name) const
{
	// (of whichever kind the name is: each case below takes the one that its kind has)
	const bool has_stage = layout_.is_stage(name.stage_or_shard);
	const bool has_shard = layout_.is_shard(name.stage_or_shard);
	const bool has_step = name.step >= 0;
	const bool has_slice = name.slice == no_slice || (name.is_slice() && name.slice < layout_.P);
	const bool is_plain = name.slice == no_slice && name.allreduce_number == 0;
	switch (name.kind) {
	case ValueKind::request:
		return is_plain && name.stage_or_shard == 0 && name.step == 0;
	case ValueKind::token:
		return is_plain && name.stage_or_shard == 0 && has_step;
	case ValueKind::stage_output:
	case ValueKind::table_rows:
		return is_plain && has_stage && has_step;
	case ValueKind::partial_sum:
		return has_shard && has_slice && has_step && has_allreduce(name, layout_.stage(name.shard()));
	case ValueKind::sum:
		return has_stage && has_slice && has_step && has_allreduce(name, name.stage());
	case ValueKind::weights:
		return is_plain && has_shard && !name.request && has_step && name.range() < range_count(name);
	case ValueKind::tables:
		return is_plain && has_stage && layout_.reads_tables(name.stage()) && !name.request && has_step &&
			name.range() < range_count(name);
	case ValueKind::snapshot:
		return name.slice == no_slice && has_shard && name.request && config_.is_snapshot_step(name.step) &&
			name.range() < config_.count_ranges(snapshot_bytes(name.shard(), config_.n_ctx));
	}
	return false;
}

bool Graph::has_allreduce(const ValueName &name, int32_t stage) const
{
	if (name.allreduce_number == handoff_allreduce)
		return has_handoff(stage);
	// The last stage produces the head's sum. The nodes of every shard produce its partial sums.
	if (name.allreduce_number == head_allreduce)
		return layout_.S > 1 && (name.kind == ValueKind::partial_sum || stage == last_stage());
	return name.allreduce_number < stage_shape(stage).allreduces.size();
}

std::optional<std::vector<char>> Graph::cut_slice(const ValueName &name, const std::vector<char> &whole) const
{
	const bool is_partial_sum = name.kind == ValueKind::partial_sum;
	if (!name.is_slice() || !(is_partial_sum || name.kind == ValueKind::sum))
		return std::nullopt;
	const int32_t stage = is_partial_sum ? layout_.stage(name.shard()) : name.stage();
	const AllreduceBytes per_token = partial_sum_bytes_per_token(stage, name.allreduce_number);
	// First the bytes that are not summed (a partial sum: its own; a sum: every shard's own), then the summed ones.
	const size_t shards_own = is_partial_sum ? 1 : static_cast<size_t>(layout_.P);
	const size_t token_bytes = shards_own * per_token.own + per_token.added;
	const bool is_whole_tokens = token_bytes ? whole.size() % token_bytes == 0 : whole.empty();
	if (!is_whole_tokens)
		return std::nullopt;
	const size_t tokens = token_bytes ? whole.size() / token_bytes : 0;
	const size_t own = per_token.own * tokens;
	const ByteRange added = slice_range(per_token.added * tokens, name.slice, layout_.P);

	const auto own_begin = whole.begin() +
		(is_partial_sum ? 0 : static_cast<std::ptrdiff_t>(static_cast<size_t>(name.slice) * own));
	const auto added_begin = whole.begin() + static_cast<std::ptrdiff_t>(shards_own * own + added.offset);
	const bool has_own = !is_partial_sum || layout_.rank(name.shard()) == name.slice;
	std::vector<char> slice;
	if (has_own)
		slice.assign(own_begin, own_begin + static_cast<std::ptrdiff_t>(own));
	slice.insert(slice.end(), added_begin, added_begin + static_cast<std::ptrdiff_t>(added.size));
	return slice;
}

}  // namespace protocol
