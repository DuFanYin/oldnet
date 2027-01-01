#include "protocol/optimize/snapshots.h"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <ranges>
#include <set>
#include <utility>

#include "protocol/serving/run_values.h"

namespace protocol {

// ---- taking one

void Snapshots::take_after(const RequestRun &run, int32_t step, ComputeSide &compute) const
{
	if (!is_taken_after(step, request_headers_.last_token_step(run.request())))
		return;
	const ValueName snapshot = snapshot_name(run.request(), hosted_shard_.current_shard(), step, 0);
	if (stored_objects_.holds(snapshot))
		return;
	compute.save_kv_cache(
		run.id().number, snapshot, env_.graph.snapshot_bytes(snapshot, run.loaded_request()->steps));
}

// ---- which stay

std::vector<ValueName> Snapshots::find_unneeded() const
{
	std::vector<ValueName> unneeded;
	for (const auto &[request_and_shard, snapshots] : stored_objects_.held_snapshots()) {
		const size_t stay_count = request_headers_.is_unfinished(request_and_shard.first) ? kept_count : 0;
		const size_t unneeded_count = snapshots.size() - std::min(snapshots.size(), stay_count);
		for (const auto &held : snapshots | std::views::take(unneeded_count) | std::views::reverse)
			unneeded.push_back(held.object);
	}
	return unneeded;
}

void Snapshots::drop_unneeded(StoredObjects &stored_objects)
{
	const DropKey key{ stored_objects.version(), request_headers_.unfinished_version(), pulled_snapshot_ };
	if (settled_drop_key_.matches(key)) {
		verify_.check([&] { return !is_pull_of_ended_request() && find_unneeded().empty(); },
			"a snapshot is to be dropped though nothing that it follows from has changed");
		return;
	}
	const bool gives_up_pull = is_pull_of_ended_request();
	if (gives_up_pull)
		set_pull(stored_objects, std::nullopt, 0);
	const std::vector<ValueName> unneeded = find_unneeded();
	for (const ValueName &snapshot : unneeded)
		stored_objects.drop_snapshot(snapshot);
	if (!gives_up_pull && unneeded.empty())
		settled_drop_key_.set(key);
}

// ---- pulling one into the storage

std::optional<ValueName> Snapshots::choose_pull() const
{
	const RequestHeaders::LoadedRequest *request = lane_.loaded_request();
	if (!request || hosted_shard_.is_pulling_own_shard())
		return std::nullopt;
	const int32_t last_token_step = request_headers_.last_token_step(request->id);
	const int32_t latest = latest_kept_step(last_token_step);
	const int32_t earlier = earlier_kept_step(last_token_step);
	if (latest == no_step)
		return std::nullopt;
	// the latest step that the storage holds a snapshot of
	const auto held_step = [&](int32_t shard) {
		const std::span<const StoredObjects::HeldSnapshot> held =
			stored_objects_.held_snapshots_of(request->id, shard);
		return held.empty() ? no_step : held.back().object.step;
	};
	const int32_t current = hosted_shard_.current_shard();
	if (current != no_shard && hosted_shard_.stores_weights(current)) {
		const int32_t reached = std::max(held_step(current), lane_.run()->kv_cache().last_step + 1);
		for (int32_t step : { earlier, latest })
			if (step > reached)
				return snapshot_name(request->id, current, step, 0);
	}
	const auto is_kept_in_store = [&](int32_t shard) {
		return shard != current && hosted_shard_.stores_weights(shard);
	};
	if (const StoredObjects::PullProgress *pull = pull_progress())
		if (const ValueName &pulled = pull->object; pulled.request == request->id &&
			(pulled.step == earlier || pulled.step == latest) && is_kept_in_store(pulled.shard()))
			return pulled;
	// From the shard as many places after its own as a stage has shards, and round.
	const std::set<int32_t> &assigned = env_.layout.assigned_shards_by_node[env_.id];
	std::vector<int32_t> shards(assigned.begin(), assigned.end());
	const auto own_place = std::ranges::lower_bound(shards, current) - shards.begin();
	std::ranges::rotate(shards, shards.begin() + (own_place + env_.layout.P) % std::ssize(shards));
	for (int32_t shard : shards)
		if (is_kept_in_store(shard) && held_step(shard) < latest)
			return snapshot_name(request->id, shard, latest, 0);
	return std::nullopt;
}

void Snapshots::set_pull(StoredObjects &stored_objects, const std::optional<ValueName> &snapshot, uint64_t bytes)
{
	if (is_pulled(snapshot))
		return;
	if (pulled_snapshot_)
		stored_objects.give_up_pull(*pulled_snapshot_);
	pulled_snapshot_ = snapshot;
	if (snapshot)
		stored_objects.start_pull(*snapshot, bytes);
}

Snapshots::PullKey Snapshots::make_pull_key() const
{
	const RequestHeaders::LoadedRequest *request = lane_.loaded_request();
	return { .request = request ? request->id : RequestId{},
		.latest_kept_step = request ? latest_kept_step(request_headers_.last_token_step(request->id)) : no_step,
		.current_shard = hosted_shard_.current_shard(),
		.kv_cache_step = lane_.run() ? lane_.run()->kv_cache().last_step : no_step,
		.stored_version = stored_objects_.version(),
		.is_pulling_own_shard = hosted_shard_.is_pulling_own_shard(),
		.is_pull_in_progress = pull_progress() != nullptr,
		.pulled_snapshot = pulled_snapshot_ };
}

void Snapshots::update_pull(StoredObjects &stored_objects)
{
	const PullKey key = make_pull_key();
	if (settled_pull_key_.matches(key)) {
		verify_.check([&] { return is_pulled(choose_pull()); },
			"another snapshot is to be pulled though nothing that it follows from has changed");
		return;
	}
	const std::optional<ValueName> snapshot = choose_pull();
	if (is_pulled(snapshot)) {
		settled_pull_key_.set(key);
		return;
	}
	set_pull(stored_objects, snapshot,
		snapshot ? env_.graph.snapshot_bytes(*snapshot, lane_.loaded_request()->steps) : 0);
}

const std::vector<ValueName> &Snapshots::lacking_log_values(Logs &logs, const ValueName &snapshot, int max_names)
{
	const RequestHeaders::LoadedRequest *request = lane_.loaded_request();
	const LogValuesKey key{ .snapshot = snapshot,
		.request = request ? request->id : RequestId{},
		.current_shard = hosted_shard_.current_shard(),
		.held_version = logs.held_version() };
	if (log_values_key_.update(key))
		lacking_log_values_ = log_values_to_fetch(logs, snapshot, max_names);
	else
		verify_.check([&] {
			return lacking_log_values_ == log_values_to_fetch(logs, snapshot, max_names);
		}, "what the logs lack for the snapshot being pulled has changed though nothing that it follows from has");
	return lacking_log_values_;
}

MoreForStorage Snapshots::values_to_fetch(Logs &logs, const ShardPeers &shard_peers, const CatchUp &catch_up)
{
	MoreForStorage out;
	const StoredObjects::PullProgress *pull = pull_progress();
	if (!pull)
		return out;
	const ValueName &snapshot = pull->object;
	const int32_t stage = env_.layout.stage(snapshot.shard());
	out.priority = pull_priority(snapshot, shard_peers, catch_up);
	const int max_names = common::narrow<int>(max_fetched_names(env_.config));
	const std::vector<ValueName> &lacking = lacking_log_values(logs, snapshot, max_names);
	// However slow the storage is, no more than max_names are in memory.
	const int room = std::max(max_names - logs.count_unwritten_pulled_values(), 0);
	for (const ValueName &name : lacking | std::views::take(room))
		out.missing_values.push_back(
			MissingValue{ .name = name, .log_stage = stage, .priority = out.priority });
	if (lacking.empty())
		for (const ValueName &range : stored_objects_.ranges_to_fetch(*pull, max_names))
			out.missing_values.push_back(MissingValue{ .name = range, .priority = out.priority });
	return out;
}

std::vector<ValueName> Snapshots::log_values_to_fetch(Logs &logs, const ValueName &snapshot, int max_names) const
{
	const RequestId &request = snapshot.request;
	const int32_t shard = snapshot.shard(), stage = env_.layout.stage(shard);
	const int32_t current_shard = hosted_shard_.current_shard();
	const LogId log_id{ request, stage };
	const RequestSteps &steps = lane_.loaded_request()->steps;
	std::vector<ValueName> lacking;
	const auto add_lacking = [&](int32_t logged_through, const auto &names_of) {
		int looked_at = 0;
		for (int32_t step = logged_through + 1; step <= snapshot.step; step++)
			for (const ValueName &name : names_of(step)) {
				if (std::cmp_equal(lacking.size(), max_names) ||
					looked_at++ == max_rounds_ahead * max_names)
					return;
				if (!logs.find_log_with(name))
					lacking.push_back(name);
			}
	};
	if (current_shard == no_shard || env_.layout.stage(current_shard) != stage) {
		const LoggedNamesByStep names = lane_.run()->shared_log_names(stage);
		add_lacking(lane_.run()->other_stage_logged_through(stage),
			[&](int32_t step) { return *names.names(step); });
	}
	if (env_.graph.has_handoff(stage)) {
		Log *log = logs.find(log_id);
		add_lacking(log ? log->partial_sums_through(shard, steps.step_count(), verify_) : before_first_step,
			[&](int32_t step) {
			return std::array{ partial_sum_name(request, shard, handoff_allreduce, step) };
		});
	}
	return lacking;
}

Priority Snapshots::pull_priority(
	const ValueName &snapshot, const ShardPeers &shard_peers, const CatchUp &catch_up) const
{
	const bool is_first_on_shard = shard_peers.lowest_alive_below_self == no_node;
	if (snapshot.shard() != hosted_shard_.current_shard() || !is_first_on_shard)
		return Priority::extra_copy;
	return catch_up.is_none_past(snapshot.step - 1) ? Priority::step : Priority::extra_copy;
}

// ---- memory budget

uint64_t Snapshots::max_to_storage_bytes(const GroupConfig &group_config, int tokens)
{
	if (group_config.snapshot_every == 0)
		return 0;
	uint64_t largest_snapshot = 0;
	for (const ModelShape::StageShape &stage_shape : group_config.model.stages)
		largest_snapshot = std::max(largest_snapshot, stage_shape.snapshot_bytes_at(group_config.n_ctx));
	const int32_t ranges_in_memory = std::min(
		group_config.count_ranges(largest_snapshot), StoredObjects::max_ranges_in_memory(group_config));
	return largest_snapshot +
		static_cast<uint64_t>(ranges_in_memory) * (group_config.range_bytes + value_overhead_bytes) +
		max_fetched_names(group_config) *
		(max_step_value_bytes(group_config.model, tokens) + value_overhead_bytes);
}

}  // namespace protocol
