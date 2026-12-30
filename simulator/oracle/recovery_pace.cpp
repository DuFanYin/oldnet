#include "simulator/oracle/recovery_pace.h"

#include <algorithm>
#include <format>

#include "common/numbers.h"
#include "common/time.h"
#include "protocol/exchange/reads_for_peers.h"

using namespace protocol;

namespace simulator {

std::vector<std::string> RecoveryPace::find_slow_parts() const
{
	std::vector<std::string> slow;
	for (const MeasuredPart &part : measured_.all())
		if (part.is_slow())
			slow.push_back(describe(part));
	slow.append_range(find_late_replacements());
	slow.append_range(copies_.find_slow_parts());
	slow.append_range(steps_.find_slow_parts());
	return slow;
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
		steps_.update_loaded_shards();
	if (has_kv_cache_step_changed) {
		cores_.on_kv_cache_step_changed(node);
		steps_.on_kv_cache_step_changed(node);
	}
}

void RecoveryPace::on_second(
	const std::vector<int> &connected_nodes, bool feasible, const std::set<uint32_t> &requests_to_progress)
{
	copies_.advance();
	cores_.count_second(!vacant_shards_.empty() || copies_.is_pulling() || steps_.is_recovering());
	const std::set<int> running = running_nodes();
	if (!feasible || connected_nodes.size() != running.size()) {
		stop_measuring(running);
		return;
	}
	const bool was_measuring = facts_.is_measuring();
	facts_.connected_nodes = connected_nodes;
	facts_.requests_to_progress = requests_to_progress;
	steps_.drop_other_requests();

	const std::map<int, Time> shards_of_failed = record_failures(running);
	if (was_measuring)
		for (const auto &[shard, since] : shards_of_failed)
			record_vacant_shard(shard, since);
	// A node that was stopped and runs again fills its shard itself.
	for (int node : running)
		vacant_shards_.erase(facts_.truth.current_shard(node));
	if (!shards_of_failed.empty() || !was_measuring || !steps_.is_every_shard_loaded())
		steps_.update_loaded_shards();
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

void RecoveryPace::stop_measuring(const std::set<int> &running)
{
	facts_.connected_nodes.clear();
	vacant_shards_.clear();
	copies_.stop_measuring();
	steps_.stop_measuring();
	for (auto &[node, state] : watched_nodes_)
		if (state.activity == NodeActivity::loading)
			state.activity = NodeActivity::none;
	running_ = running;
}

// Of the nodes that failed or were stopped since the last second. Returns the shards they were on, each with the time
// the last of them left it.
std::map<int, Time> RecoveryPace::record_failures(const std::set<int> &running)
{
	Time last_failed;  // no_time: none did
	std::map<int, Time> shards_of_failed;
	for (int node : running_) {
		if (running.contains(node))
			continue;
		const Time failed = std::max(cluster_.died_at[node], cluster_.stopped_at[node]);
		last_failed = std::max(last_failed, failed);
		WatchedNode &state = watched_nodes_[node];
		if (state.shard != no_shard)
			shards_of_failed[state.shard] = std::max(shards_of_failed[state.shard], failed);
		copies_.on_node_failed(node);
		state = { .power_epoch = state.power_epoch, .since = cluster_.env.queue.now, .is_down = true };
	}
	running_ = running;
	if (last_failed.is_set()) {
		postpone_replacements(last_failed);
		steps_.on_nodes_failed();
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
	state = { .power_epoch = simulated_node.device.power_epoch,
		.since = now,
		.range_read_ns = simulated_node.storage.counts.range_read_ns,
		.shard = facts_.truth.current_shard(node) };
	running_.insert(node);
	if (!has_moved)
		postpone_replacements(now);
	copies_.on_node_arrived(node);
	if (const auto it = vacant_shards_.find(state.shard); it != vacant_shards_.end()) {
		const VacantShard &vacant_shard = it->second;
		if (has_moved)
			measured_.add({ .part = RecoveryPart::replaced,
				.node = node,
				.shard = state.shard,
				.ended_at_s = facts_.now_s(),
				.took_s = common::ns_to_s((now - vacant_shard.since).ns()),
				.expected_s = common::ns_to_s((vacant_shard.due_at - vacant_shard.since).ns()) });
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
	} else if (facts_.is_measuring())
		state.activity = NodeActivity::loading;
}

void RecoveryPace::record_pulled(int node, WatchedNode &state)
{
	copies_.on_weights_stored(node);
	state.activity = NodeActivity::loading;
	state.since = cluster_.env.queue.now;
	state.range_read_ns = cluster_.nodes[node].storage.counts.range_read_ns;
}

// The storage takes turns between the load and the few ranges that it reads for others at a time.
void RecoveryPace::record_loaded(int node, WatchedNode &state)
{
	const double load_s = facts_.storage_rates_of(node).load_s;
	const double read_for_others_s =
		common::ns_to_s(cluster_.nodes[node].storage.counts.range_read_ns - state.range_read_ns);
	const double lent_s = std::min(read_for_others_s, ReadsForPeers::values_per_priority * load_s);
	measured_.add({ .part = RecoveryPart::loaded,
		.node = node,
		.shard = state.shard,
		.ended_at_s = facts_.now_s(),
		.took_s = common::ns_to_s((cluster_.env.queue.now - state.since).ns()),
		.expected_s = load_s > 0 ? load_s + lent_s : 0 });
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

// The timeout counts from this failure, or start of a node, too.
void RecoveryPace::postpone_replacements(Time failed)
{
	for (auto &[shard, vacant_shard] : vacant_shards_)
		vacant_shard.due_at = std::max(vacant_shard.due_at, replacement_due_at(failed));
}

std::vector<std::string> RecoveryPace::find_late_replacements() const
{
	std::vector<std::string> late;
	const double max_ratio = max_ratio_of(RecoveryPart::replaced);
	for (const auto &[shard, vacant_shard] : vacant_shards_) {
		const double vacant_s = common::ns_to_s((cluster_.env.queue.now - vacant_shard.since).ns());
		const double expected_s = common::ns_to_s((vacant_shard.due_at - vacant_shard.since).ns());
		if (vacant_s > max_ratio * expected_s)
			late.push_back(
				std::format("at {:.3f} shard {} has had no node for {:.1f} s, one was to come in "
					    "{:.1f} s: {:.2f} times, {:.2f} at the most (replaced)",
					facts_.now_s(), shard, vacant_s, expected_s, vacant_s / expected_s, max_ratio));
	}
	return late;
}

}  // namespace simulator
