#include "protocol/exchange/missing_values.h"

#include <algorithm>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace protocol {

// ---- the weights and the tables

WeightsToFetch find_weights_to_fetch(const HostedShard &hosted_shard, const FetchTable &fetch_table, int provider_count,
	Priority priority, bool lacks_more_urgent)
{
	WeightsToFetch out;
	const StoredObjects::PullProgress *pull = hosted_shard.pull_progress();
	if (!pull)
		return out;
	const bool is_extra = priority == Priority::extra_copy;
	const bool may_start_range = !(is_extra && lacks_more_urgent);
	for (const ValueName &range : hosted_shard.ranges_to_fetch(provider_count * StoredObjects::ranges_per_provider))
		if (may_start_range || fetch_table.find(range))
			out.missing_values.push_back(MissingValue{ .name = range, .priority = priority });
	out.slot_count = is_extra ? 0 : std::min(provider_count, pull->remaining_count());
	return out;
}

// ---- the headers

std::vector<MissingValue> find_header_values_to_fetch(const PeerRecords &peer_records, const RequestHeaders &headers,
	const std::map<int32_t, HeaderSource> &sources, const FetchTable *run_table, Time now)
{
	std::vector<MissingValue> out;
	const auto add = [&](const ValueName &name, int32_t endpoint) {
		const bool is_fetched_by_run = run_table && run_table->find(name);
		if (!headers.is_in_storage(name) && !is_fetched_by_run)
			out.push_back(MissingValue{ .name = name,
				.likely_holder = endpoint,
				.blocked_since = BlockedSince::not_blocking,
				.priority = Priority::step,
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
		const int32_t first_missing = *headers.first_missing_token_step(request);
		const int32_t missing_tokens =
			source.report.held_token_count - headers.consecutive_token_count(request);
		for (int32_t step = 0; step < missing_tokens && static_cast<int>(out.size()) < max_header_names; step++)
			add(token_name(request, first_missing + step), source.endpoint);
	}
	return out;
}

// ---- the lane's run

uint64_t max_run_names(const Layout &layout, const GroupConfig &group_config, int tokens)
{
	const uint64_t P = static_cast<uint64_t>(layout.P);
	const uint64_t steps_ahead = fetch_ahead_steps;
	const uint64_t chunk_tokens = static_cast<uint64_t>(std::max(tokens, 1));
	const uint64_t max_tokens = static_cast<uint64_t>(group_config.n_ctx);  // the most tokens a request has
	uint64_t max_own_allreduces = 0;  // the most all-reduces in a step of one stage
	uint64_t max_gathered = 0;
	for (const ModelShape::StageShape &stage_shape : group_config.model.stages)
		max_own_allreduces = std::max(max_own_allreduces, static_cast<uint64_t>(stage_shape.allreduces.size()));
	const ShardSpan last_stage = layout.shards_of_stage(layout.G - 1);
	for (int32_t shard = last_stage.first; layout.S > 1 && shard < last_stage.end; shard++)
		max_gathered = std::max<uint64_t>(max_gathered, layout.shards_gathered_by(shard).size());
	const uint64_t names_per_allreduce = 2 * P;  // the partial sums, the sum and its other slices
	const uint64_t handoff_names = names_per_allreduce;
	// Of one step: those of the next are fetched only once these have their sums (has_all_stage_sums).
	const uint64_t own_allreduce_names = max_own_allreduces * names_per_allreduce;
	const uint64_t head_names = names_per_allreduce + max_gathered;
	const uint64_t step_names = handoff_names + own_allreduce_names + head_names;
	constexpr uint64_t input_and_table_rows = 2;
	const uint64_t ahead_names = steps_ahead * (handoff_names + input_and_table_rows);
	// One node of each shard asks for the head's partial sum or for table rows, for each step ahead.
	const uint64_t askers = P * steps_ahead;
	const uint64_t on_demand_names =
		std::min(max_tokens, askers) + std::min(max_tokens, layout.table_stages.size() * askers * chunk_tokens);
	constexpr uint64_t input = 1, handoff_sum = 1, head_sum = 1;
	// With snapshots, a step's output is backfilled too (RequestRun::log_values_to_fetch).
	const uint64_t output = group_config.snapshot_every > 0 ? 1 : 0;
	const uint64_t logged_per_step = input + handoff_sum + max_own_allreduces + head_sum + output;
	constexpr uint64_t request_itself = 1;
	return step_names + ahead_names + on_demand_names + request_itself +
		static_cast<uint64_t>(group_config.link.max_providers()) * logged_per_step;
}

std::vector<RunInput> list_inputs_with_backfill(const RequestRun &run, const HostedShard &hosted_shard,
	const std::vector<ValueName> &log_backfill, Priority backfill_priority)
{
	std::vector<RunInput> out;
	if (backfill_priority != Priority::step)
		out = list_run_inputs(run, hosted_shard);
	for (const ValueName &name : log_backfill)
		out.push_back(RunInput{ .kind = RunInput::Kind::log,
			.name = name,
			.blocked_since = BlockedSince::not_blocking,
			.priority = backfill_priority });
	if (backfill_priority == Priority::step)
		out.append_range(list_run_inputs(run, hosted_shard));
	return out;
}

MissingValuesKey make_missing_values_key(
	const RunContext &run_context, const std::vector<ValueName> &log_backfill, Priority backfill_priority)
{
	const RunInputsKey inputs_key = make_run_inputs_key(run_context.run, run_context.hosted_shard);
	return MissingValuesKey{ .inputs_key = inputs_key,
		.request_holder = inputs_key.has_request ? no_node : run_context.request_holder,
		.on_demand_version = run_context.on_demand_values.version(),
		.storage_version = run_context.hosted_shard.storage_version(),
		.load_epoch = run_context.hosted_shard.load_epoch(),
		.log_backfill = log_backfill,
		.backfill_priority = backfill_priority };
}

namespace {

// Adds a value that a step waits for, unless the lane has it or, for table rows, the node's own storage has the tables.
void add_missing(const RunContext &run_context, std::vector<MissingValue> &out, const ValueName &name,
	BlockedSince blocked_since, int32_t likely_holder = no_node)
{
	const bool is_in_own_tables =
		name.kind == ValueKind::table_rows && run_context.hosted_shard.stores_tables(name.stage());
	if (!run_context.run.has_locally(name) && !is_in_own_tables)
		out.push_back(MissingValue{ .name = name,
			.likely_holder = likely_holder,
			.blocked_since = blocked_since,
			.priority = Priority::step });
}

// Adds the inputs of what other nodes asked this run for (OnDemandValues::inputs_of). The node that asked for the
// head's partial sum has its input or will have it shortly, whatever its record says. A node that asked for table rows
// may lack their tokens too, so it does not count as a likely holder.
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
		make_allreduce_state(run_context.run, run_context.hosted_shard.current_shard(), run_input.allreduce);
	for (size_t position = 0; position < state.size(); position++)
		if (std::optional<MissingValue> missing_value =
				find_missing_at(state, position, run_input.blocked_since))
			out.push_back(*missing_value);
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

std::vector<MissingValue> values_for_input(const RunContext &run_context, const RunInput &run_input)
{
	using Kind = RunInput::Kind;
	std::vector<MissingValue> out;
	switch (run_input.kind) {
	case Kind::request:
		add_missing(run_context, out, request_name(run_context.run.request()), run_input.blocked_since,
			run_context.request_holder);
		break;
	case Kind::on_demand_inputs:
		add_on_demand_inputs(run_context, out, run_input.blocked_since);
		break;
	// find_missing_at has its values.
	case Kind::allreduce:
		break;
	case Kind::value:
		add_missing(run_context, out, run_input.name, run_input.blocked_since);
		break;
	case Kind::log:
		// No check against the logs: RequestRun::log_values_to_fetch returns no value that a log has or is
		// writing.
		out.push_back(MissingValue{ .name = run_input.name,
			.blocked_since = run_input.blocked_since,
			.log_stage = run_context.run.stage(),
			.priority = run_input.priority });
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
		return name.stage() == allreduce.partial_sum_stage;
	if (name.kind != ValueKind::partial_sum)
		return false;
	// The head also gathers partial sums from shards of other stages.
	const bool is_gathered =
		std::any_of(allreduce.gathered_partial_sums.begin(), allreduce.gathered_partial_sums.end(),
			[&](const ValueName &partial_sum) { return partial_sum.shard() == name.shard(); });
	return is_gathered || env.layout.stage(name.shard()) == allreduce.partial_sum_stage;
}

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

// A missing sum can come from a node that holds it, or be added up here. So it is listed besides its missing partial
// sums (MissingValue::can_be_summed_here).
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
				run_context.run, run_context.hosted_shard.current_shard(), entry.input.allreduce);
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
			return depends_on_value(run_context.run.env(), entry.input, name);
		};
		const bool may_differ = new_inputs ||
			std::any_of(changes.held_changed.begin(), changes.held_changed.end(), affects_input);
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
			if (depends_on_value(run_context.run.env(), entry.input, name)) {
				const AllreduceChange change = update_allreduce_state(run_context.run,
					run_context.hosted_shard.current_shard(), entry.input.allreduce, state, name);
				is_all |= change.is_all;
				positions.insert(positions.end(), change.positions.begin(), change.positions.end());
			}
	if (is_all) {
		fetch_table.resize_group(group, state.size());
		positions.resize(state.size());
		std::iota(positions.begin(), positions.end(), static_cast<size_t>(0));
	}
	for (size_t position : positions)
		fetch_table.set_missing(group, position, find_missing_at(state, position, entry.input.blocked_since));
}

}  // namespace protocol
