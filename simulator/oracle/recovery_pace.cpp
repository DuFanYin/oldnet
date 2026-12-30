#include "simulator/oracle/recovery_pace.h"

#include <algorithm>
#include <format>

#include "common/numbers.h"
#include "common/time.h"

using namespace protocol;

namespace simulator {

std::vector<std::string> RecoveryPace::find_parts_over_bound() const
{
	std::vector<std::string> over;
	for (const MeasuredPart &part : measured_.all())
		if (part.is_over_bound())
			over.push_back(describe(part));
	over.append_range(find_late_replacements());
	return over;
}

std::vector<MeasuredPart> RecoveryPace::parts_under_way() const
{
	std::vector<MeasuredPart> parts = copies_.parts_under_way();
	parts.append_range(steps_.parts_under_way());
	return parts;
}

// ---- the inputs, the seconds, the end

void RecoveryPace::on_input_handled(int node, bool has_kv_cache_step_changed)
{
	const WatchedNode before = watched_nodes_[node];
	update_node(node);
	const WatchedNode &state = watched_nodes_[node];
	if (!facts_.is_measuring())
		return;
	const bool has_loaded = before.activity == NodeActivity::loading && state.activity == NodeActivity::none;
	if (before.power_epoch != state.power_epoch || before.shard != state.shard || has_loaded)
		steps_.update_loaded_shards(nodes_changed_at());
	if (has_kv_cache_step_changed) {
		cores_.on_kv_cache_step_changed(node);
		steps_.on_kv_cache_step_changed(node);
	}
}

void RecoveryPace::on_second(
	const std::vector<int> &connected_nodes, bool feasible, const std::set<uint32_t> &requests_to_progress)
{
	copies_.advance();
	const bool is_waiting = !vacant_shards_.empty() || steps_.is_recovering();
	cores_.count_second(is_waiting || copies_.is_pulling(), is_waiting);
	const std::set<int> running = running_nodes();
	if (!feasible || connected_nodes.size() != running.size()) {
		stop_measuring(running);
		return;
	}
	const bool was_measuring = facts_.is_measuring();
	facts_.connected_nodes = connected_nodes;
	facts_.requests_to_progress = requests_to_progress;
	steps_.drop_other_requests(looked_at_);

	const std::map<int, Time> shards_of_failed = record_failures(running);
	if (was_measuring)
		for (const auto &[shard, since] : shards_of_failed)
			record_vacant_shard(shard, since);
	// A node that was stopped and runs again fills its shard itself.
	for (int node : running)
		if (vacant_shards_.erase(facts_.truth.current_shard(node)) > 0)
			measured_.leave_unjudged(RecoveryPart::replaced, "a node that had left the shard runs again");
	if (!shards_of_failed.empty() || !was_measuring || !steps_.is_every_shard_loaded())
		steps_.update_loaded_shards(nodes_changed_at());
	steps_.start_catching_up_if_behind();
	steps_.start_new_requests();
	for (int node : running)
		copies_.update_refill(node);
}

std::set<int> RecoveryPace::running_nodes() const
{
	std::set<int> running;
	for (const SimulatedNode &simulated_node : cluster_.nodes)
		if (cluster_.is_running(simulated_node.device.id))
			running.insert(simulated_node.device.id);
	return running;
}

Time RecoveryPace::nodes_changed_at() const
{
	Time last_failed;  // no_time: none did
	for (int node = 0; node < cluster_.env.layout.N; node++)
		last_failed = std::max({ last_failed, cluster_.died_at[node], cluster_.stopped_at[node] });
	return last_failed > looked_at_ ? last_failed : cluster_.env.queue.now;
}

void RecoveryPace::stop_measuring(const std::set<int> &running)
{
	const Time now = cluster_.env.queue.now;
	for (const auto &[shard, vacant_shard] : vacant_shards_)
		measured_.cut_short(measured_until(now, shard, vacant_shard),
			"the nodes no longer all reach each other, or cannot compute a request");
	facts_.connected_nodes.clear();
	vacant_shards_.clear();
	copies_.stop_measuring();
	steps_.stop_measuring();
	for (auto &[node, state] : watched_nodes_)
		if (state.activity == NodeActivity::loading)
			state.activity = NodeActivity::none;
	running_ = running;
	looked_at_ = now;
}

// Of the nodes that failed or were stopped since the last second, whether they run again or not. Returns the shards
// they were on, each with the time the last of them left it.
std::map<int, Time> RecoveryPace::record_failures(const std::set<int> &running)
{
	Time last_failed;  // no_time: none did
	std::map<int, Time> shards_of_failed;
	for (int node : running_) {
		if (running.contains(node) && !(cluster_.stopped_at[node] > looked_at_))
			continue;
		const Time failed = std::max(cluster_.died_at[node], cluster_.stopped_at[node]);
		last_failed = std::max(last_failed, failed);
		WatchedNode &state = watched_nodes_[node];
		if (state.shard != no_shard)
			shards_of_failed[state.shard] = std::max(shards_of_failed[state.shard], failed);
		copies_.on_node_failed(node);
		state = { .power_epoch = state.power_epoch, .is_down = true };
	}
	running_ = running;
	looked_at_ = cluster_.env.queue.now;
	if (last_failed.is_set()) {
		postpone_replacements(last_failed);
		steps_.on_nodes_failed(last_failed);
	}
	return shards_of_failed;
}

void RecoveryPace::on_run_end()
{
	steps_.on_run_end();
	cores_.on_run_end();
}

// ---- a node

void RecoveryPace::update_node(int node)
{
	const SimulatedNode &simulated_node = cluster_.nodes[node];
	WatchedNode &state = watched_nodes_[node];
	if (state.power_epoch != simulated_node.device.power_epoch || state.shard != facts_.truth.current_shard(node))
		record_arrival(node, state);
	if (state.activity == NodeActivity::pulling && simulated_node.storage.shards.contains(state.shard))
		record_pulled(node, state);
	if (state.activity == NodeActivity::loading && facts_.truth.loaded_shard(node) == state.shard)
		record_loaded(node, state);
	copies_.update_refill(node);
}

// The node is on another shard than before, its process started, or it runs again after a stop. Only a node that moved
// counts as coming to a vacant shard.
void RecoveryPace::record_arrival(int node, WatchedNode &state)
{
	const SimulatedNode &simulated_node = cluster_.nodes[node];
	const Time now = cluster_.env.queue.now;
	const WatchedNode before = state;
	const bool is_same_power_epoch = before.power_epoch == simulated_node.device.power_epoch;
	const bool has_moved = is_same_power_epoch && !before.is_down;
	const bool has_started_again = !is_same_power_epoch && simulated_node.device.power_epoch > 1;
	state = { .power_epoch = simulated_node.device.power_epoch, .shard = facts_.truth.current_shard(node) };
	if (state.shard != no_shard)
		facts_.last_shards[node] = state.shard;
	running_.insert(node);
	if (!has_moved)
		postpone_replacements(now);
	copies_.on_node_arrived(node);
	if (const auto it = vacant_shards_.find(state.shard); it != vacant_shards_.end()) {
		const VacantShard &vacant_shard = it->second;
		if (has_moved) {
			MeasuredPart replaced = measured_until(now, state.shard, vacant_shard);
			replaced.node = node;
			measured_.add(replaced);
		} else
			measured_.leave_unjudged(RecoveryPart::replaced, "a node that had left the shard runs again");
		vacant_shards_.erase(it);
	}
	if (has_moved && before.shard != no_shard && facts_.is_measuring())
		record_vacant_shard(before.shard, now);

	// The first loads of a run are not timed. Nor is a return to a shard that is still loaded.
	const bool is_first_load = !has_moved && !has_started_again;
	if (state.shard == no_shard || is_first_load || facts_.truth.loaded_shard(node) == state.shard)
		return;
	if (!simulated_node.storage.shards.contains(state.shard)) {
		state.activity = NodeActivity::pulling;
		copies_.start_pull(node, state.shard);
	} else if (facts_.is_measuring()) {
		state.activity = NodeActivity::loading;
		copies_.start_load(node, state.shard, has_started_again);
	}
}

void RecoveryPace::record_pulled(int node, WatchedNode &state)
{
	copies_.on_weights_stored(node);
	copies_.start_load(node, state.shard, false);
	state.activity = NodeActivity::loading;
}

void RecoveryPace::record_loaded(int node, WatchedNode &state)
{
	copies_.on_loaded(node);
	state.activity = NodeActivity::none;
}

// ---- a shard with no node

void RecoveryPace::record_vacant_shard(int shard, Time since)
{
	const bool has_node = std::ranges::any_of(cluster_.nodes, [&](const SimulatedNode &simulated_node) {
		return cluster_.is_running(simulated_node.device.id) &&
			facts_.truth.current_shard(simulated_node.device.id) == shard;
	});
	if (!has_node)
		vacant_shards_.try_emplace(shard, VacantShard{ .since = since, .due_at = replacement_due_at(since) });
}

Time RecoveryPace::replacement_due_at(Time failed) const
{
	constexpr int spreads_to_replace = 2;
	const RecoveryRates &rates = facts_.rates;
	const double due_s = rates.timeout_s + spreads_to_replace * rates.spread_s + rates.first_answer_s;
	return failed + Duration::from_s(due_s);
}

// The timeout counts from this failure, or start of a node, too. One that is late already stays late.
void RecoveryPace::postpone_replacements(Time failed)
{
	std::erase_if(vacant_shards_, [&](const auto &entry) {
		const MeasuredPart so_far = measured_until(failed, entry.first, entry.second);
		if (so_far.is_over_bound())
			measured_.add(so_far);
		return so_far.is_over_bound();
	});
	for (auto &[shard, vacant_shard] : vacant_shards_)
		vacant_shard.due_at = std::max(vacant_shard.due_at, replacement_due_at(failed));
}

MeasuredPart RecoveryPace::measured_until(Time until, int shard, const VacantShard &vacant_shard) const
{
	return { .part = RecoveryPart::replaced,
		.shard = shard,
		.ended_at_s = facts_.now_s(),
		.took_s = common::ns_to_s((std::max(until, vacant_shard.since) - vacant_shard.since).ns()),
		.expected_s = common::ns_to_s((vacant_shard.due_at - vacant_shard.since).ns()) };
}

std::vector<std::string> RecoveryPace::find_late_replacements() const
{
	std::vector<std::string> late;
	for (const auto &[shard, vacant_shard] : vacant_shards_) {
		const MeasuredPart so_far = measured_until(cluster_.env.queue.now, shard, vacant_shard);
		if (so_far.is_over_bound())
			late.push_back(std::format(
				"at {:.3f} shard {} has had no node for {:.1f} s, one was to come in "
				"{:.1f} s: {:.2f} times its bound (replaced)",
				facts_.now_s(), shard, so_far.took_s, so_far.expected_s, so_far.ratio_to_expected()));
	}
	return late;
}

}  // namespace simulator
