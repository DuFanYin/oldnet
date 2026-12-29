#include "protocol/optimize/snapshots.h"

#include <algorithm>
#include <functional>
#include <map>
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

void Snapshots::drop_unneeded(StoredObjects &stored_objects)
{
	if (pulled_snapshot_ && !request_headers_.is_unfinished(pulled_snapshot_->request))
		set_pull(stored_objects, std::nullopt, 0);
	std::map<std::pair<RequestId, int32_t>, std::vector<ValueName>> held;  // by request and shard
	for (const auto &[object, bytes] : stored_objects.held())
		if (is_snapshot(object))
			held[{ object.request, object.shard() }].push_back(object);
	for (auto &[request_and_shard, snapshots] : held) {
		const size_t stay_count = request_headers_.is_unfinished(request_and_shard.first) ? kept_count : 0;
		std::ranges::sort(snapshots, std::greater{}, &ValueName::step);
		for (size_t i = stay_count; i < snapshots.size(); i++)
			stored_objects.drop(snapshots[i]);
	}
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
	std::map<int32_t, int32_t> held_steps;  // by shard, the latest step that the storage holds a snapshot of
	for (const auto &[object, bytes] : stored_objects_.held())
		if (is_snapshot(object) && object.request == request->id) {
			int32_t &held = held_steps.try_emplace(object.shard(), object.step).first->second;
			held = std::max(held, object.step);
		}
	const auto held_step = [&](int32_t shard) {
		const auto held = held_steps.find(shard);
		return held != held_steps.end() ? held->second : no_step;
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
	// From the shard after its own on, and round.
	const std::set<int32_t> &assigned = env_.layout.assigned_shards_by_node[env_.id];
	std::vector<int32_t> shards(assigned.begin(), assigned.end());
	std::ranges::rotate(shards, std::ranges::upper_bound(shards, current));
	for (int32_t shard : shards)
		if (is_kept_in_store(shard) && held_step(shard) < latest)
			return snapshot_name(request->id, shard, latest, 0);
	return std::nullopt;
}

void Snapshots::set_pull(StoredObjects &stored_objects, const std::optional<ValueName> &snapshot, uint64_t bytes)
{
	if (snapshot == pulled_snapshot_ && (!snapshot || pull_progress()))
		return;
	if (pulled_snapshot_)
		stored_objects.give_up_pull(*pulled_snapshot_);
	pulled_snapshot_ = snapshot;
	if (snapshot)
		stored_objects.start_pull(*snapshot, bytes);
}

void Snapshots::update_pull(StoredObjects &stored_objects)
{
	const std::optional<ValueName> snapshot = choose_pull();
	set_pull(stored_objects, snapshot,
		snapshot ? env_.graph.snapshot_bytes(*snapshot, lane_.loaded_request()->steps) : 0);
}

std::vector<MissingValue> Snapshots::values_to_fetch(
	Logs &logs, const ShardPeers &shard_peers, const Holders &holders, Time now) const
{
	std::vector<MissingValue> out;
	const StoredObjects::PullProgress *pull = pull_progress();
	if (!pull)
		return out;
	const ValueName &snapshot = pull->object;
	const int32_t stage = env_.layout.stage(snapshot.shard());
	const Priority priority = pull_priority(snapshot, shard_peers, holders, now);
	// How far the log of the snapshot's stage has the shard's partial sums of the handoff without a gap.
	Log *log = logs.find(LogId{ snapshot.request, stage });
	const int32_t step_count = lane_.loaded_request()->steps.step_count();
	const int32_t partial_sums_through =
		log ? log->partial_sums_through(snapshot.shard(), step_count, verify_) : before_first_step;
	const int max_names = common::narrow<int>(max_fetched_names(env_.config));
	if (env_.graph.has_handoff(stage) && partial_sums_through < snapshot.step) {
		// Those pulled that wait to be written count, of whichever pull: however slow the storage is, no more
		// than max_names are in memory.
		int room = max_names - logs.count_unwritten_pulled_values();
		for (int32_t step = partial_sums_through + 1; step <= snapshot.step && room > 0; step++) {
			const ValueName name =
				partial_sum_name(snapshot.request, snapshot.shard(), handoff_allreduce, step);
			if (log && log->contains(name))
				continue;
			out.push_back(MissingValue{ .name = name, .is_for_log = true, .priority = priority });
			room--;
		}
		return out;
	}
	for (const ValueName &range : stored_objects_.ranges_to_fetch(*pull, max_names))
		out.push_back(MissingValue{ .name = range, .priority = priority });
	return out;
}

Priority Snapshots::pull_priority(
	const ValueName &snapshot, const ShardPeers &shard_peers, const Holders &holders, Time now) const
{
	const bool is_first_on_shard = shard_peers.lowest_alive_below_self == no_node;
	if (snapshot.shard() != hosted_shard_.current_shard() || !is_first_on_shard)
		return Priority::extra_copy;
	const std::vector<int32_t> nodes = holders.candidates_from_own_offset(MissingValue{ snapshot });
	const bool is_another_past_it = std::any_of(
		nodes.begin(), nodes.end(), [&](int32_t node) { return holders.holds(node, snapshot, now); });
	return is_another_past_it ? Priority::extra_copy : Priority::background;
}

// ---- memory budget

uint64_t Snapshots::max_to_storage_bytes(const GroupConfig &group_config, uint64_t partial_sum_bytes)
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
		max_fetched_names(group_config) * (partial_sum_bytes + value_overhead_bytes);
}

}  // namespace protocol
