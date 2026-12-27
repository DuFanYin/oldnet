#include "protocol/exchange/missing_values.h"

#include <algorithm>
#include <numeric>
#include <set>
#include <utility>

namespace protocol {

// ---- the weights and the tables

WeightsToFetch find_weights_to_fetch(const HostedShard &hosted_shard, const FetchTable &fetch_table, int provider_count,
	bool should_pull_first_copy, bool has_more_urgent_fetch)
{
	WeightsToFetch out;
	if (!hosted_shard.pull_progress())
		return out;
	const bool is_extra = is_pulling_extra_copy(hosted_shard, should_pull_first_copy);
	// A range that is already being fetched goes on.
	const bool may_start_range = !(is_extra && has_more_urgent_fetch);
	for (const ValueName &range : hosted_shard.ranges_to_fetch(provider_count * HostedShard::ranges_per_provider))
		if (may_start_range || fetch_table.find(range))
			out.missing_values.push_back(MissingValue{
				.name = range, .priority = is_extra ? Priority::extra_copy : Priority::background });
	out.slot_count = is_extra ? 0 : std::min(provider_count, hosted_shard.pull_progress()->remaining_count());
	return out;
}

// ---- the headers

std::vector<MissingValue> find_header_values_to_fetch(const PeerRecords &peer_records, const RequestHeaders &headers,
	const std::map<int32_t, HeaderSource> &sources, const FetchTable *run_table, uint64_t now)
{
	std::vector<MissingValue> out;
	const auto add = [&](const ValueName &name, int32_t endpoint) {
		const bool is_fetched_by_run = run_table && run_table->find(name);
		if (!headers.is_in_storage(name) && !is_fetched_by_run)
			out.push_back(MissingValue{ .name = name,
				.likely_holder = endpoint,
				.blocked_since = BlockedSince::not_blocking,
				.priority = Priority::background,
				.only_from_likely_holder = true });
	};
	for (const auto &[requester, source] : sources) {
		if (!peer_records.can_be_asked(source.endpoint, now))
			continue;
		const RequestId &request = source.report.request;
		add(request_name(request), source.endpoint);
		// Its tokens cannot be stored before the request itself.
		if (!headers.is_in_storage(request_name(request)))
			continue;
		const int32_t first_missing = headers.first_missing_token_step(request);
		const int32_t missing_tokens =
			source.report.held_token_count - headers.consecutive_token_count(request);
		for (int32_t step = 0; step < missing_tokens && (int)out.size() < max_header_names; step++)
			add(token_name(request, first_missing + step), source.endpoint);
	}
	return out;
}

// ---- the lane's run

uint64_t max_run_names(const Layout &layout, const GroupConfig &group_config, int tokens)
{
	const uint64_t P = (uint64_t)layout.P;
	const uint64_t steps_ahead = fetch_ahead_steps;
	const uint64_t chunk_tokens = (uint64_t)std::max(tokens, 1);
	const uint64_t max_tokens = (uint64_t)group_config.n_ctx;  // the most tokens a request has
	uint64_t max_own_allreduces = 0;                           // the most all-reduces in a step of one stage
	uint64_t max_gathered = 0;
	for (const ModelShape::StageShape &stage_shape : group_config.model.stages)
		max_own_allreduces = std::max<uint64_t>(max_own_allreduces, stage_shape.allreduces.size());
	for (int shard = (layout.G - 1) * layout.P; layout.S > 1 && shard < layout.S; shard++)
		max_gathered = std::max<uint64_t>(max_gathered, layout.shards_gathered_by(shard).size());
	const uint64_t names_per_allreduce = 2 * P;
	const uint64_t handoff_names = names_per_allreduce;
	const uint64_t own_allreduce_names = max_own_allreduces * names_per_allreduce;
	const uint64_t head_names = names_per_allreduce + max_gathered;
	const uint64_t step_names = handoff_names + own_allreduce_names + head_names;
	constexpr uint64_t input_and_table_rows = 2;
	const uint64_t ahead_names = steps_ahead * (handoff_names + input_and_table_rows);
	const uint64_t askers = P * steps_ahead;
	const uint64_t on_demand_names = std::min(max_tokens, askers) +
		std::min(max_tokens, (uint64_t)layout.table_stages.size() * askers * chunk_tokens);
	constexpr uint64_t input = 1, handoff_sum = 1, head_sum = 1;
	const uint64_t logged_per_step = input + handoff_sum + max_own_allreduces + head_sum;
	constexpr uint64_t request_itself = 1;
	return step_names + ahead_names + on_demand_names + request_itself +
		(uint64_t)group_config.link.max_providers() * logged_per_step;
}

std::vector<RunInput> list_inputs_with_backfill(
	const Lane &lane, const HostedShard &hosted_shard, const std::vector<ValueName> &log_backfill)
{
	std::vector<RunInput> out = list_run_inputs(lane, hosted_shard);
	for (const ValueName &name : log_backfill)
		out.push_back(RunInput{
			.kind = RunInput::Kind::log, .name = name, .blocked_since = BlockedSince::not_blocking });
	return out;
}

MissingValuesKey make_missing_values_key(
	const RunContext &run_context, const Placement &placement, const std::vector<ValueName> &log_backfill)
{
	const RunInputsKey inputs_key = make_run_inputs_key(run_context.lane, run_context.hosted_shard);
	return MissingValuesKey{ .inputs_key = inputs_key,
		.request_holder = inputs_key.has_request ? no_node : run_context.request_holder,
		.on_demand_version = run_context.on_demand_values.version(),
		.placement_version = placement.version(),
		.storage_version = run_context.hosted_shard.storage_version(),
		.log_backfill = log_backfill };
}

namespace {

// Adds a value that a step waits for, unless the lane has it, or it is table rows and the node's own storage has the
// tables.
void add_missing(const RunContext &run_context, std::vector<MissingValue> &out, const ValueName &name,
	BlockedSince blocked_since, int32_t likely_holder = no_node)
{
	const bool is_in_own_tables = name.kind == ValueKind::table_rows &&
		run_context.hosted_shard.stored_tables().contains(name.stage_or_shard);
	if (!run_context.lane.has_locally(name) && !is_in_own_tables)
		out.push_back(MissingValue{ .name = name,
			.likely_holder = likely_holder,
			.blocked_since = blocked_since,
			.priority = Priority::step });
}

// Adds the inputs of what other nodes asked this run for: of the head's partial sum the stage output, of table rows the
// tokens. The node that asked for the head's partial sum has its input or will have it shortly, whatever its record
// says. A node that asked for table rows is not taken to have their tokens: if it computes that step, its record says
// that it has them; if it asks ahead, it lacks them too.
void add_on_demand_inputs(const RunContext &run_context, std::vector<MissingValue> &out, BlockedSince blocked_since)
{
	for (const auto &[output, job] : run_context.on_demand_values.all()) {
		const int32_t likely_holder = output.kind == ValueKind::partial_sum ? job.last_asker : no_node;
		for (const ValueName &name : run_context.on_demand_values.inputs_of(output))
			add_missing(run_context, out, name, blocked_since, likely_holder);
	}
}

std::vector<MissingValue> values_for_allreduce(const RunContext &run_context, const RunInput &run_input)
{
	std::vector<MissingValue> out;
	const AllreduceState state =
		make_allreduce_state(run_context.lane, run_context.hosted_shard.current_shard(), run_input.allreduce);
	for (size_t position = 0; position < state.size(); position++)
		if (std::optional<MissingValue> missing_value =
				find_missing_at(state, position, run_input.blocked_since))
			out.push_back(std::move(*missing_value));
	return out;
}

}  // namespace

std::vector<MissingValue> find_missing_values(const RunContext &run_context, const std::vector<RunInput> &inputs)
{
	std::vector<MissingValue> out;
	std::set<ValueName> seen;
	for (const RunInput &run_input : inputs) {
		const std::vector<MissingValue> missing_values = run_input.kind == RunInput::Kind::allreduce
			? values_for_allreduce(run_context, run_input)
			: values_for_input(run_context, run_input);
		for (const MissingValue &missing_value : missing_values) {
			const auto [name, is_first] = seen.insert(missing_value.name);
			if (is_first)
				out.push_back(missing_value);
		}
	}
	return out;
}

// What this reads must be covered by depends_on_value.
std::vector<MissingValue> values_for_input(const RunContext &run_context, const RunInput &run_input)
{
	using Kind = RunInput::Kind;
	std::vector<MissingValue> out;
	switch (run_input.kind) {
	case Kind::request:
		add_missing(run_context, out, request_name(run_context.lane.request()), run_input.blocked_since,
			run_context.request_holder);
		break;
	case Kind::on_demand_inputs:
		add_on_demand_inputs(run_context, out, run_input.blocked_since);
		break;
	case Kind::allreduce:
		break;  // see find_missing_at
	case Kind::value:
		add_missing(run_context, out, run_input.name, run_input.blocked_since);
		break;
	case Kind::log:
		// No check against the logs: Lane::log_values_to_fetch returns no value that a log has or is writing.
		out.push_back(MissingValue{ .name = run_input.name,
			.blocked_since = run_input.blocked_since,
			.is_for_log = true,
			.priority = Priority::background });
		break;
	}
	return out;
}

static bool allreduce_depends_on(const Env &env, const RunInput &run_input, const ValueName &name)
{
	const Allreduce &allreduce = run_input.allreduce;
	if (name.step != run_input.step || name.allreduce_number != allreduce.number)
		return false;
	if (name.kind == ValueKind::sum)
		return name.stage_or_shard == allreduce.partial_sum_stage;
	if (name.kind != ValueKind::partial_sum)
		return false;
	// The head also gathers partial sums from shards of other stages.
	const bool is_gathered = std::any_of(allreduce.gathered_partial_sums.begin(),
		allreduce.gathered_partial_sums.end(),
		[&](const ValueName &partial_sum) { return partial_sum.stage_or_shard == name.stage_or_shard; });
	return is_gathered || env.layout.stage(name.stage_or_shard) == allreduce.partial_sum_stage;
}

// Must cover every value whose presence or arrival decides what values_for_input and find_missing_at return.
bool depends_on_value(const Env &env, const RunInput &run_input, const ValueName &name)
{
	using Kind = RunInput::Kind;
	switch (run_input.kind) {
	case Kind::request:
		return name.kind == ValueKind::request;
	case Kind::on_demand_inputs:
		return name.kind == ValueKind::token || env.graph.is_head_input(name);
	case Kind::allreduce:
		return allreduce_depends_on(env, run_input, name);
	case Kind::value:
	case Kind::log:
		return name == run_input.name;
	}
	return true;
}

// A missing sum can come from a node that holds it, or be added up here from its partial sums. Both ways stay open
// while it is missing: each missing partial sum is asked for, and so is the sum, but only from a holder while the
// partial sums are on their way (MissingValue::can_be_summed_here, Fetcher::ask_value).
std::optional<MissingValue> find_missing_at(const AllreduceState &state, size_t position, BlockedSince blocked_since)
{
	if (state.is_done)
		return std::nullopt;
	if (position < state.sum_position()) {
		if (!state.is_partial_sum_missing(position))
			return std::nullopt;
		return MissingValue{ .name = state.partial_sums[position].name, .blocked_since = blocked_since };
	}
	if (position == state.sum_position()) {
		if (state.sum.is_held)
			return std::nullopt;
		return MissingValue{
			.name = state.sum.name, .can_be_summed_here = true, .blocked_since = blocked_since
		};
	}
	const AllreduceState::AllreduceValue &slice = state.slices[position - state.slice_position(0)];
	if (slice.is_held)
		return std::nullopt;
	return MissingValue{ .name = slice.name, .blocked_since = blocked_since };
}

// ---- kept from one reconcile to the next

void RunInputTable::rebuild(const RunContext &run_context, std::vector<RunInput> &new_inputs)
{
	std::vector<InputEntry> old_entries = std::exchange(inputs_, {});
	// The inputs keep their order, so each search starts after the last match.
	auto search_start = old_entries.begin();
	for (RunInput &run_input : new_inputs) {
		InputEntry &entry = inputs_.emplace_back();
		entry.input = std::move(run_input);
		if (entry.input.kind != RunInput::Kind::allreduce)
			continue;
		const ValueName &sum = entry.input.allreduce.sum;
		const auto match = std::find_if(search_start, old_entries.end(), [&](const InputEntry &old_entry) {
			return old_entry.allreduce && old_entry.input.allreduce.sum == sum;
		});
		if (match == old_entries.end()) {
			entry.allreduce = make_allreduce_state(
				run_context.lane, run_context.hosted_shard.current_shard(), entry.input.allreduce);
			entry.is_new = true;
		} else {
			entry.allreduce = std::move(match->allreduce);
			search_start = match + 1;
		}
	}
}

void RunInputTable::update(const RunContext &run_context, std::vector<RunInput> *new_inputs, const ChangeList &changes,
	FetchTable &fetch_table)
{
	if (new_inputs)
		rebuild(run_context, *new_inputs);
	fetch_table.resize_groups(inputs_.size());
	for (size_t group = 0; group < inputs_.size(); group++) {
		const InputEntry &entry = inputs_[group];
		if (entry.allreduce) {
			update_allreduce(run_context, group, new_inputs != nullptr, changes, fetch_table);
			continue;
		}
		const auto affects_input = [&](const ValueName &name) {
			return depends_on_value(run_context.lane.env(), entry.input, name);
		};
		const bool may_differ = new_inputs ||
			std::any_of(changes.held_changed.begin(), changes.held_changed.end(), affects_input) ||
			std::any_of(changes.arriving_changed.begin(), changes.arriving_changed.end(), affects_input);
		if (may_differ)
			fetch_table.set_missing(group, values_for_input(run_context, entry.input));
	}
	fetch_table.commit();
}

void RunInputTable::update_allreduce(
	const RunContext &run_context, size_t group, bool is_all, const ChangeList &changes, FetchTable &fetch_table)
{
	InputEntry &entry = inputs_[group];
	AllreduceState &state = *entry.allreduce;
	std::vector<size_t> positions;
	if (!std::exchange(entry.is_new, false))
		for (const ValueName &name : changes.held_changed)
			if (depends_on_value(run_context.lane.env(), entry.input, name)) {
				const AllreduceChange change = update_allreduce_state(run_context.lane,
					run_context.hosted_shard.current_shard(), entry.input.allreduce, state, name);
				is_all |= change.is_all;
				positions.insert(positions.end(), change.positions.begin(), change.positions.end());
			}
	if (is_all) {
		fetch_table.resize_group(group, state.size());
		positions.resize(state.size());
		std::iota(positions.begin(), positions.end(), (size_t)0);
	}
	for (size_t position : positions)
		fetch_table.set_missing(group, position, find_missing_at(state, position, entry.input.blocked_since));
}

}  // namespace protocol
