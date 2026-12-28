#include "simulator/oracle/recovery_pace.h"

#include <algorithm>
#include <format>

#include "protocol/exchange/reads_for_peers.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/log.h"

using namespace protocol;

namespace simulator {

// ---- describing a part

namespace {

struct PartInfo {
	const char *name;         // in the output
	const char *description;  // what its node or request did; for a core: during what
	double max_ratio;         // how many times its due time it may take
};

// By RecoveryPart. The comment before each entry gives the largest ratio in the small runs with nothing wrong
// (tests/sim_small.sh). The limit is set above it.
constexpr PartInfo part_infos[] = {
	// 0.8, with one node on each shard
	{ .name = "replaced", .description = "was sent there", .max_ratio = 1.25 },
	// 1.7
	{ .name = "pulled", .description = "pulled its weights", .max_ratio = 3.5 },
	// 1.9: a node that moves while it loads its shard. Its new load waits until that read is over.
	{ .name = "loaded", .description = "loaded them", .max_ratio = 2.1 },
	// 1.1
	{ .name = "caught-up", .description = "caught up last", .max_ratio = 2.5 },
	// 1.6
	{ .name = "resumed", .description = "went a step on", .max_ratio = 2 },
	// 1.3
	{ .name = "steady", .description = "went on", .max_ratio = 2 },
	// 1.7, with a twentieth of the datagrams lost. No formula gives this limit. It was set when the largest
	// ratio seen in the small runs was 2.4, with some room above that.
	{ .name = "refilled", .description = "took its storage's shards in again", .max_ratio = 2.75 },
	// 0.11: sending weights at the full uplink rate takes this much of the compute node's core
	{ .name = "core-steady", .description = "in which a request went on", .max_ratio = 0.15 },
	// 0.47: receiving weights at the full downlink rate takes 0.38. A node that computes meanwhile needs its core
	// for that too, no more than when nothing is lost.
	{ .name = "core-recovery", .description = "in which one recovered", .max_ratio = 0.53 },
};

const PartInfo &info_of(RecoveryPart part) { return part_infos[(size_t)part]; }

std::string describe(const RecoveryPace::MeasuredPart &measured)
{
	const PartInfo &info = info_of(measured.part);
	std::string who;
	if (measured.node != no_node)
		who = measured.shard == no_shard ? std::format("node {}, on no shard, ", measured.node)
						 : std::format("node {}, on shard {}, ", measured.node, measured.shard);
	if (measured.part == RecoveryPart::core_steady || measured.part == RecoveryPart::core_recovery)
		return std::format("{}had its core at the protocol's and its kernel's work {:.1f}% of {:.0f} s {}, "
				   "{:.0f}% at the most ({})",
			who, 100 * measured.ratio_to_expected(), measured.expected_s, info.description,
			100 * info.max_ratio, info.name);
	const std::string request = measured.request ? std::format("request {}: ", measured.request) : "";
	return std::format("at {:.3f} {}{}{} in {:.1f} s, to take {:.1f} s: {:.2f} times, {:.2f} at the most ({})",
		measured.ended_at_s, request, who, info.description, measured.took_s, measured.expected_s,
		measured.ratio_to_expected(), info.max_ratio, info.name);
}

}  // namespace

const char *name_of(RecoveryPart part) { return info_of(part).name; }

double max_ratio_of(RecoveryPart part) { return info_of(part).max_ratio; }

void RecoveryPace::add_measured_part(MeasuredPart part)
{
	if (part.expected_s <= 0)
		return;
	part.ended_at_s = now_s();
	measured_parts.push_back(part);
}

std::vector<std::string> RecoveryPace::find_slow_parts() const
{
	std::vector<std::string> out;
	const auto judge = [&](const MeasuredPart &measured, const char *still) {
		if (measured.expected_s > 0 && measured.ratio_to_expected() > max_ratio_of(measured.part))
			out.push_back(describe(measured) + still);
	};
	for (const MeasuredPart &part : measured_parts)
		judge(part, "");
	const uint64_t now = cluster_.env.queue.now;
	for (const auto &[shard, vacant_shard] : vacant_shards_) {
		const double vacant_s = (now - vacant_shard.since) / 1e9;
		const double expected_s = (vacant_shard.due_at - vacant_shard.since) / 1e9;
		const double max_ratio = max_ratio_of(RecoveryPart::replaced);
		if (vacant_s > max_ratio * expected_s)
			out.push_back(std::format("at {:.3f} shard {} has had no node for {:.1f} s, one was to come in "
						  "{:.1f} s: {:.2f} times, {:.2f} at the most (replaced)",
				now_s(), shard, vacant_s, expected_s, vacant_s / expected_s, max_ratio));
	}
	for (const auto &[node, refill] : refills_)
		if (refill.copies.bytes_not_expected <= 0)
			judge({ .part = RecoveryPart::refilled,
				      .node = node,
				      .shard = truth_.current_shard(node),
				      .ended_at_s = now_s(),
				      .took_s = refill.took_s,
				      .expected_s = refill.copies.total_expected_s(rates_.first_answer_s) },
				", and lacks some still");
	for (const Pull &pull : pulls_)
		if (pull.is_timed && pull.weights.bytes_not_expected <= 0)
			judge({ .part = RecoveryPart::pulled,
				      .node = pull.node,
				      .shard = pull.shard,
				      .ended_at_s = now_s(),
				      .took_s = pull.took_s,
				      .expected_s = pull.weights.total_expected_s(rates_.first_answer_s) },
				", and has not all");
	for (const auto &[request, recovering] : recovering_) {
		const bool has_step_to_make =
			recovering.last_step_at_start + 1 < cluster_.env.references.at(request).steps.step_count();
		if (recovering.phase != RecoveryPhase::waiting && has_step_to_make)
			judge({ .part = recovering.phase == RecoveryPhase::stepping ? RecoveryPart::resumed
										    : RecoveryPart::caught_up,
				      .request = request,
				      .ended_at_s = now_s(),
				      .took_s = (now - recovering.since) / 1e9,
				      .expected_s = recovering.expected_s },
				", and has not yet");
	}
	return out;
}

// ---- the inputs, the seconds, the end

void RecoveryPace::on_input_handled(int node, bool has_kv_cache_step_changed)
{
	const WatchedNode before = watched_nodes_[node];
	update_node(node);
	const WatchedNode &state = watched_nodes_[node];
	if (!is_measuring())
		return;
	const bool has_loaded = before.activity == NodeActivity::loading && state.activity == NodeActivity::none;
	if (before.power_epoch != state.power_epoch || before.shard != state.shard || has_loaded)
		update_loaded_shards();
	if (!has_kv_cache_step_changed)
		return;
	const int shard = truth_.loaded_shard(node);
	for (uint32_t request : requests_to_progress_) {
		start_catching_up_if_behind(request);
		if (const auto it = recovering_.find(request); it != recovering_.end())
			record_recovery_step(node, request, it->second);
		else if (shard != no_shard && cluster_.env.layout.is_last_stage(shard))
			record_steady_step(request, truth_.last_produced_step(request, connected_nodes_));
	}
}

void RecoveryPace::on_second(
	const std::vector<int> &connected_nodes, bool feasible, const std::set<uint32_t> &requests_to_progress)
{
	std::set<int> running;
	for (const SimulatedNode &simulated_node : cluster_.nodes)
		if (cluster_.is_running(simulated_node.device.id))
			running.insert(simulated_node.device.id);
	advance_transfers();
	count_cores(running);
	if (!feasible || connected_nodes.size() != running.size()) {
		stop_measuring(running);
		return;
	}
	const bool was_measuring = is_measuring();
	connected_nodes_ = connected_nodes;
	for (uint32_t request : requests_to_progress_)
		if (!requests_to_progress.count(request))
			end_steady_steps(request);
	requests_to_progress_ = requests_to_progress;
	std::erase_if(recovering_, [&](const auto &entry) { return !requests_to_progress_.count(entry.first); });

	const std::map<int, uint64_t> shards_of_failed = record_failures(running);
	if (was_measuring)
		for (const auto &[shard, since] : shards_of_failed)
			record_vacant_shard(shard, since);
	// A node that was stopped and runs again fills its shard itself.
	for (int node : running)
		vacant_shards_.erase(truth_.current_shard(node));
	if (!shards_of_failed.empty() || !was_measuring || !is_every_shard_loaded_)
		update_loaded_shards();
	for (uint32_t request : requests_to_progress_)
		start_catching_up_if_behind(request);
	for (int node : running)
		update_refill(node);
}

// The nodes can no longer be expected to do anything, so what is under way is not timed any more.
void RecoveryPace::stop_measuring(const std::set<int> &running)
{
	connected_nodes_.clear();
	vacant_shards_.clear();
	std::erase_if(pulls_, [&](const Pull &pull) { return !running.count(pull.node); });
	for (Pull &pull : pulls_)
		pull.is_timed = false;
	refills_.clear();
	recovering_.clear();
	steady_steps_.clear();
	for (auto &[node, state] : watched_nodes_)
		if (state.activity == NodeActivity::loading)
			state.activity = NodeActivity::none;
	running_ = running;
}

// Takes note of the nodes that failed or were stopped since the last second. Returns the shards they were on, each with
// the time the last of them left it.
std::map<int, uint64_t> RecoveryPace::record_failures(const std::set<int> &running)
{
	uint64_t last_failed = 0;  // (0: none)
	std::map<int, uint64_t> shards_of_failed;
	for (int node : running_) {
		if (running.count(node))
			continue;
		const uint64_t failed = std::max(cluster_.died_at[(size_t)node], cluster_.stopped_at[(size_t)node]);
		last_failed = std::max(last_failed, failed);
		WatchedNode &state = watched_nodes_[node];
		if (state.shard != no_shard)
			shards_of_failed[state.shard] = std::max(shards_of_failed[state.shard], failed);
		drop_pulls_of(node);
		refills_.erase(node);
		state = { .power_epoch = state.power_epoch, .since = cluster_.env.queue.now, .is_down = true };
	}
	running_ = running;
	if (last_failed) {
		for (auto &[shard, vacant_shard] : vacant_shards_)
			vacant_shard.due_at = std::max(vacant_shard.due_at, replacement_due_at(last_failed));
		// The steady steps begin again at the next step made: until then the steps wait for the nodes to notice
		// the loss.
		for (uint32_t request : requests_to_progress_)
			end_steady_steps(request);
	}
	return shards_of_failed;
}

void RecoveryPace::on_run_end()
{
	for (const auto &[request, reference] : cluster_.env.references)
		end_steady_steps(request);
	add_busiest_core(RecoveryPart::core_steady, &CoreUse::steady);
	add_busiest_core(RecoveryPart::core_recovery, &CoreUse::recovering);
}

// ---- a node

const RecoveryRates::Storage &RecoveryPace::storage_rates_of(int node) const
{
	return rates_.storage_by_device_kind.at((size_t)cluster_.env.devices.kind_or_nominal(node));
}

void RecoveryPace::update_node(int node)
{
	const SimulatedNode &simulated_node = cluster_.nodes[(size_t)node];
	WatchedNode &state = watched_nodes_[node];
	if (state.power_epoch != simulated_node.device.power_epoch || state.shard != truth_.current_shard(node))
		record_arrival(node, state);
	if (state.activity == NodeActivity::pulling && simulated_node.storage.shards.count(state.shard))
		record_pulled(node, state);
	if (state.activity == NodeActivity::loading && truth_.loaded_shard(node) == state.shard)
		record_loaded(node, state);
	update_refill(node);
}

// The node is on another shard than before, its process started, or it runs again after a stop. Only a node that moved
// counts as coming to a vacant shard. One that starts or runs again is back on its own.
void RecoveryPace::record_arrival(int node, WatchedNode &state)
{
	const SimulatedNode &simulated_node = cluster_.nodes[(size_t)node];
	const uint64_t now = cluster_.env.queue.now;
	const WatchedNode before = state;
	const bool is_same_power_epoch = before.power_epoch == simulated_node.device.power_epoch;
	const bool has_moved = is_same_power_epoch && !before.is_down;
	const bool has_started_again = !is_same_power_epoch && simulated_node.device.power_epoch > 1;
	state = { .power_epoch = simulated_node.device.power_epoch, .since = now, .shard = truth_.current_shard(node) };
	// A node that runs again may be the one to move, and it takes no node as failed before it has listened for a
	// timeout.
	if (!has_moved)
		for (auto &[shard, vacant_shard] : vacant_shards_)
			vacant_shard.due_at = std::max(vacant_shard.due_at, replacement_due_at(now));
	advance_transfers();
	drop_pulls_of(node);
	if (const auto it = vacant_shards_.find(state.shard); it != vacant_shards_.end()) {
		const VacantShard &vacant_shard = it->second;
		if (has_moved)
			add_measured_part({ .part = RecoveryPart::replaced,
				.node = node,
				.shard = state.shard,
				.took_s = (now - vacant_shard.since) / 1e9,
				.expected_s = (vacant_shard.due_at - vacant_shard.since) / 1e9 });
		vacant_shards_.erase(it);
	}
	if (has_moved && before.shard != no_shard && is_measuring())
		record_vacant_shard(before.shard, now);

	// The first loads of a run are not timed. Nor is a return to a shard that is still loaded.
	const bool is_first_load = !has_moved && !has_started_again;
	if (state.shard == no_shard || is_first_load || truth_.loaded_shard(node) == state.shard)
		return;
	if (!simulated_node.storage.shards.count(state.shard)) {
		state.activity = NodeActivity::pulling;
		pulls_.push_back({ .node = node,
			.shard = state.shard,
			.weights = { .total_bytes = rates_.shard_bytes, .bytes_not_expected = rates_.shard_bytes },
			.is_timed = is_measuring() });
	} else if (is_measuring())
		state.activity = NodeActivity::loading;
}

void RecoveryPace::record_pulled(int node, WatchedNode &state)
{
	advance_transfers();
	for (const Pull &pull : pulls_)
		if (pull.node == node && pull.is_timed && (pull.is_first_copy || pull.weights.bytes_not_expected <= 0))
			add_measured_part({ .part = RecoveryPart::pulled,
				.node = node,
				.shard = state.shard,
				.took_s = pull.took_s,
				.expected_s = pull.weights.total_expected_s(rates_.first_answer_s) });
	drop_pulls_of(node);
	state.activity = NodeActivity::loading;
	state.since = cluster_.env.queue.now;
	state.storage_lent_s = 0;
}

void RecoveryPace::record_loaded(int node, WatchedNode &state)
{
	advance_transfers();
	const double load_s = storage_rates_of(node).load_s;
	add_measured_part({ .part = RecoveryPart::loaded,
		.node = node,
		.shard = state.shard,
		.took_s = (cluster_.env.queue.now - state.since) / 1e9,
		.expected_s = load_s > 0 ? load_s + state.storage_lent_s : 0 });
	state.activity = NodeActivity::none;
}

// ---- a shard with no node

void RecoveryPace::record_vacant_shard(int shard, uint64_t since)
{
	const bool has_node =
		std::any_of(cluster_.nodes.begin(), cluster_.nodes.end(), [&](const SimulatedNode &simulated_node) {
		return cluster_.is_running(simulated_node.device.id) &&
			truth_.current_shard(simulated_node.device.id) == shard;
	});
	if (!has_node)
		vacant_shards_.try_emplace(shard, VacantShard{ .since = since, .due_at = replacement_due_at(since) });
}

uint64_t RecoveryPace::replacement_due_at(uint64_t failed) const
{
	// The second is for two nodes that moved to the same shard.
	constexpr int spreads_to_replace = 2;
	return failed + s_to_ns(rates_.timeout_s + spreads_to_replace * rates_.spread_s + rates_.first_answer_s);
}

// ---- the weights

void RecoveryPace::ExpectedTransfer::advance(double arrived_bytes, double seconds)
{
	expected_s += arrived_bytes >= bytes_not_expected ? seconds * bytes_not_expected / arrived_bytes : seconds;
	bytes_not_expected = std::max(0.0, bytes_not_expected - arrived_bytes);
}

// How long all the bytes were due to take, with the answer before the first of them (0: none could come). If they were
// there sooner than they could come, the storage held some before, and the rate until then counts for all of them.
double RecoveryPace::ExpectedTransfer::total_expected_s(double answer_s) const
{
	const double arrived_bytes = total_bytes - bytes_not_expected;
	return arrived_bytes > 0 ? expected_s * total_bytes / arrived_bytes + answer_s : 0;
}

void RecoveryPace::on_sent_ahead_of_weights(int from, size_t bytes) { queued_uplink_bytes_[from] += (double)bytes; }

// Works out what the links and storages could carry since the last call. A provider divides what it can send among the
// nodes that pull a first copy from it. Only if there are none, it provides to the nodes that refill from it.
void RecoveryPace::advance_transfers()
{
	const uint64_t now = cluster_.env.queue.now;
	const double seconds = (now - advanced_until_) / 1e9;
	advanced_until_ = now;
	if (seconds <= 0)
		return;
	for (Pull &pull : pulls_)
		pull.is_first_copy = is_first_copy(pull);
	BytesByProvider bytes_for_pulls;
	BytesByProvider bytes_for_refills;
	for (const SimulatedNode &simulated_node : cluster_.nodes) {
		const int provider = simulated_node.device.id;
		const double uplink_left = take_unused_uplink_bytes(provider, seconds);
		if (const long pulling = count_pulls_from(provider))
			bytes_for_pulls[provider] = bytes_for_each_taker(provider, pulling, uplink_left, seconds);
		else if (const long refilling = count_refills_from(provider))
			bytes_for_refills[provider] = bytes_for_each_taker(provider, refilling, uplink_left, seconds);
	}
	for (auto &[node, refill] : refills_)
		advance_refill(node, refill, bytes_for_refills, seconds);
	for (Pull &pull : pulls_)
		advance_pull(pull, bytes_for_pulls, seconds);
}

double RecoveryPace::take_unused_uplink_bytes(int node, double seconds)
{
	double &queued_bytes = queued_uplink_bytes_[node];
	const double unused_bytes = std::max(0.0, rates_.uplink_bytes_per_s * seconds - queued_bytes);
	queued_bytes = std::max(0.0, queued_bytes - rates_.uplink_bytes_per_s * seconds);
	return unused_bytes;
}

// Its storage reads the weights of its own shard, for its compute side.
bool RecoveryPace::is_loading(int node) const
{
	const SimulatedNode &simulated_node = cluster_.nodes[(size_t)node];
	return simulated_node.compute.is_loading && simulated_node.storage.shards.count(simulated_node.compute.shard);
}

// What each of these takers can get from a node with this much uplink left. The storage has to read it. While it loads
// its own node's shard, it takes turns between that load and the ranges it reads for others, a few at a time
// (ReadsForPeers). A taker asks for two ranges at once: while the last pieces of one are asked for again, the other is
// sent.
double RecoveryPace::bytes_for_each_taker(int provider, long takers, double uplink_left, double seconds) const
{
	constexpr double ranges_a_turn = ReadsForPeers::values_per_priority;
	const double share_for_others = is_loading(provider) ? ranges_a_turn / (ranges_a_turn + 1) : 1;
	const double rate = storage_rates_of(provider).bytes_per_s;
	const double readable = rate * seconds * share_for_others;
	const double each = (rate > 0 ? std::min(uplink_left, readable) : uplink_left) / (double)takers;
	if (each <= 0)
		return 0;
	const double range_s = seconds * rates_.range_bytes / each;
	const double retried_range_s = (range_s + rates_.range_retry_s) / HostedShard::ranges_per_provider;
	return seconds * rates_.range_bytes / std::max(range_s, retried_range_s);
}

// The bytes that arrive at a node to which these are offered. At most this many nodes provide to it at once, and those
// that offer most are counted. No more arrives than its downlink carries and its storage writes. If it lacks fewer
// bytes, it takes only those. Which of the nodes it asks is not known here, so each is taken to give a share of what it
// takes, in proportion to its offer. The storage of each has read that share, and a load there takes that much longer.
double RecoveryPace::take_in(
	int node, std::vector<Offer> offers, size_t max_providers, double missing_bytes, double seconds)
{
	std::ranges::stable_sort(offers, std::ranges::greater{}, &Offer::bytes);
	double offered_bytes = 0;
	double arrived_bytes = 0;
	for (size_t i = 0; i < offers.size(); i++) {
		offered_bytes += offers[i].bytes;
		if (i < max_providers)
			arrived_bytes = offered_bytes;
	}
	arrived_bytes = std::min(arrived_bytes, rates_.downlink_bytes_per_s * seconds);
	if (const double rate = storage_rates_of(node).bytes_per_s; rate > 0)
		arrived_bytes = std::min(arrived_bytes, rate * seconds);
	const double taken_bytes = std::min(arrived_bytes, missing_bytes);
	for (const auto &[provider, bytes] : offers)
		if (const double rate = storage_rates_of(provider).bytes_per_s;
			rate > 0 && bytes > 0 && is_loading(provider))
			watched_nodes_[provider].storage_lent_s += taken_bytes * bytes / offered_bytes / rate;
	return arrived_bytes;
}

// The time does not count while no node can provide the weights.
void RecoveryPace::advance_pull(Pull &pull, const BytesByProvider &bytes_by_provider, double seconds)
{
	if (!pull.is_first_copy)
		return;
	bool has_provider = false;
	std::vector<Offer> offers;
	for (const SimulatedNode &simulated_node : cluster_.nodes) {
		const int provider = simulated_node.device.id;
		if (!can_provide(provider, pull))
			continue;
		has_provider = true;
		if (const auto it = bytes_by_provider.find(provider); it != bytes_by_provider.end())
			offers.push_back({ .provider = provider, .bytes = it->second });
	}
	if (!has_provider)
		return;
	pull.took_s += seconds;
	if (const double missing_bytes = pull.weights.bytes_not_expected; missing_bytes > 0)
		pull.weights.advance(take_in(pull.node, offers, offers.size(), missing_bytes, seconds), seconds);
}

// The providers that provide most count, as many as its downlink takes at once (Link::max_providers). The time in which
// they are busy with first copies belongs to the refill. The time in which nobody has what its node is pulling does
// not. While its node catches up on a request, less may come in, so that time says nothing of what is due.
void RecoveryPace::advance_refill(int node, Refill &refill, const BytesByProvider &bytes_by_provider, double seconds)
{
	const bool has_provider =
		std::any_of(cluster_.nodes.begin(), cluster_.nodes.end(), [&](const SimulatedNode &simulated_node) {
		return can_provide(simulated_node.device.id, node, refill.missing.front());
	});
	if (!has_provider)
		return;
	refill.took_s += seconds;
	if (refill.copies.bytes_not_expected <= 0)
		return;
	std::vector<Offer> offers;
	for (const auto &[provider, bytes] : bytes_by_provider)
		if (can_refill(provider, node))
			offers.push_back({ .provider = provider, .bytes = bytes });
	const double arrived_bytes =
		take_in(node, offers, (size_t)rates_.max_providers, refill.copies.bytes_not_expected, seconds);
	if (!is_catching_up(node))
		refill.copies.advance(arrived_bytes, seconds);
}

// ---- the weights: a pull

bool RecoveryPace::can_provide(int node, const Pull &pull) const
{
	return node != pull.node && cluster_.is_running(node) &&
		cluster_.nodes[(size_t)node].storage.shards.count(pull.shard);
}

// Whether the shard waits for this pull: no other running node on the shard has the weights in its storage, and none
// has a lower id, which would make it the one to pull first.
bool RecoveryPace::is_first_copy(const Pull &pull) const
{
	return std::none_of(cluster_.nodes.begin(), cluster_.nodes.end(), [&](const SimulatedNode &simulated_node) {
		const int other = simulated_node.device.id;
		return other != pull.node && cluster_.is_running(other) && truth_.current_shard(other) == pull.shard &&
			(other < pull.node || simulated_node.storage.shards.count(pull.shard));
	});
}

long RecoveryPace::count_pulls_from(int provider) const
{
	return std::count_if(pulls_.begin(), pulls_.end(), [&](const Pull &pull) {
		return pull.is_first_copy && pull.weights.bytes_not_expected > 0 && can_provide(provider, pull);
	});
}

const RecoveryPace::Pull *RecoveryPace::pull_of(int node) const
{
	const auto it = std::ranges::find(pulls_, node, &Pull::node);
	return it != pulls_.end() ? &*it : nullptr;
}

void RecoveryPace::drop_pulls_of(int node)
{
	std::erase_if(pulls_, [&](const Pull &pull) { return pull.node == node; });
}

// ---- the weights: a storage being refilled

void RecoveryPace::update_refill(int node)
{
	const Pull *pull = pull_of(node);
	const bool has_first_copy_to_pull = pull && is_first_copy(*pull);
	const std::vector<ValueName> missing = objects_to_pull(node);
	if (refills_.contains(node))
		end_refill_if_over(node, missing, has_first_copy_to_pull);
	if (!refills_.contains(node) && !has_first_copy_to_pull)
		start_refill(node, missing);
}

// It is over once nothing is missing. Before that it ends if its node fails or is stopped, gets a first copy to pull,
// or has something to pull that it did not have before.
void RecoveryPace::end_refill_if_over(int node, const std::vector<ValueName> &missing, bool has_first_copy_to_pull)
{
	Refill &refill = refills_.at(node);
	if (refill.power_epoch != cluster_.nodes[(size_t)node].device.power_epoch || !cluster_.is_running(node)) {
		refills_.erase(node);
		return;
	}
	if (missing == refill.missing && !has_first_copy_to_pull)
		return;
	advance_transfers();
	const bool has_more_to_pull = std::ranges::any_of(
		missing, [&](const ValueName &object) { return !std::ranges::contains(refill.objects, object); });
	if (!missing.empty() && !has_first_copy_to_pull && !has_more_to_pull) {
		refill.missing = missing;
		return;
	}
	if (missing.empty() || refill.copies.bytes_not_expected <= 0)
		add_measured_part({ .part = RecoveryPart::refilled,
			.node = node,
			.shard = truth_.current_shard(node),
			.took_s = refill.took_s,
			.expected_s = refill.copies.total_expected_s(rates_.first_answer_s) });
	refills_.erase(node);
}

void RecoveryPace::start_refill(int node, const std::vector<ValueName> &objects)
{
	if (objects.empty() || !cluster_.is_running(node) || !is_measuring())
		return;
	advance_transfers();
	double bytes = 0;
	for (const ValueName &object : objects)
		bytes += bytes_of(object);
	refills_[node] = { .power_epoch = cluster_.nodes[(size_t)node].device.power_epoch,
		.objects = objects,
		.missing = objects,
		.copies = { .total_bytes = bytes, .bytes_not_expected = bytes } };
}

RecoveryPace::MissingData RecoveryPace::missing_on(int node) const
{
	const Layout &layout = cluster_.env.layout;
	const FakeStorage &storage = cluster_.nodes[(size_t)node].storage;
	MissingData missing;
	for (int shard : layout.assigned_shards_by_node[(size_t)node])
		if (!storage.shards.count(shard))
			missing.shards.insert(shard);
	for (int stage : layout.assigned_tables(node))
		if (!storage.tables.count(stage))
			missing.tables.insert(stage);
	return missing;
}

bool RecoveryPace::holds_any(int node, const MissingData &missing) const
{
	const FakeStorage &storage = cluster_.nodes[(size_t)node].storage;
	const auto has_shard = [&](int shard) { return storage.shards.count(shard) > 0; };
	const auto has_tables = [&](int stage) { return storage.tables.count(stage) > 0; };
	return std::ranges::any_of(missing.shards, has_shard) || std::ranges::any_of(missing.tables, has_tables);
}

// What a node still has to pull, in the order of HostedShard::start_pull.
std::vector<ValueName> RecoveryPace::objects_to_pull(int node) const
{
	const Pull *pull = pull_of(node);
	const MissingData missing = missing_on(node);
	std::vector<ValueName> objects;
	if (pull)
		objects.push_back(weights_name(pull->shard, 0));
	for (int shard : missing.shards)
		if (!pull || shard != pull->shard)
			objects.push_back(weights_name(shard, 0));
	const int shard = truth_.current_shard(node);
	const int own_stage = shard == no_shard ? no_stage : cluster_.env.layout.stage(shard);
	if (missing.tables.contains(own_stage))
		objects.push_back(tables_name(own_stage, 0));
	for (int stage : missing.tables)
		if (stage != own_stage)
			objects.push_back(tables_name(stage, 0));
	return objects;
}

double RecoveryPace::bytes_of(const ValueName &object) const
{
	return object.kind == ValueKind::weights ? rates_.shard_bytes : rates_.table_bytes;
}

// The object that its node would be pulling now if all had come as fast as it could. If the node is ahead of that, it
// is the one the node is pulling.
const ValueName &RecoveryPace::object_expected_now(const Refill &refill) const
{
	double arrived_bytes = refill.copies.total_bytes - refill.copies.bytes_not_expected;
	for (const ValueName &object : refill.objects) {
		arrived_bytes -= bytes_of(object);
		if (arrived_bytes < 0 && std::ranges::contains(refill.missing, object))
			return object;
	}
	return refill.missing.back();
}

bool RecoveryPace::can_provide(int provider, int taker, const ValueName &object) const
{
	return provider != taker && cluster_.is_running(provider) &&
		cluster_.nodes[(size_t)provider].storage.holds(object);
}

bool RecoveryPace::can_refill(int provider, int taker) const
{
	return can_provide(provider, taker, object_expected_now(refills_.at(taker)));
}

long RecoveryPace::count_refills_from(int provider) const
{
	return std::count_if(refills_.begin(), refills_.end(), [&](const auto &entry) {
		const auto &[node, refill] = entry;
		return refill.copies.bytes_not_expected > 0 && can_refill(provider, node);
	});
}

// Its KV cache is more than one step behind a request that should make progress.
bool RecoveryPace::is_catching_up(int node) const
{
	if (truth_.loaded_shard(node) == no_shard)
		return false;
	return std::any_of(requests_to_progress_.begin(), requests_to_progress_.end(), [&](uint32_t request) {
		return truth_.kv_cache_step(node, request) + 1 < truth_.last_produced_step(request, connected_nodes_);
	});
}

// ---- a request that some shard is behind

// Looks whether every shard has a node that computes. If not, every request waits for that. Once it is so, each waiting
// request begins to catch up.
void RecoveryPace::update_loaded_shards()
{
	std::set<int> shards;
	for (const auto &[node, shard] : nodes_with_loaded_shard())
		shards.insert(shard);
	is_every_shard_loaded_ = (int)shards.size() == cluster_.env.layout.S;
	if (!is_every_shard_loaded_) {
		for (uint32_t request : requests_to_progress_) {
			recovering_[request] = {};
			end_steady_steps(request);
		}
		return;
	}
	for (auto &[request, recovering] : recovering_)
		if (recovering.phase == RecoveryPhase::waiting)
			start_catching_up(request, recovering);
}

void RecoveryPace::start_catching_up_if_behind(uint32_t request)
{
	if (!is_every_shard_loaded_ || recovering_.count(request) || !is_behind(request))
		return;
	end_steady_steps(request);
	start_catching_up(request, recovering_[request]);
}

// Whether the most advanced node of some shard is behind the request by more than the current step, and the request has
// a step left. One step behind is normal, as the shards of a stage do not end a step at the same time. The last step
// made is taken from the KV caches and the tokens, not from the logs: a log may hold a value before its step ends.
bool RecoveryPace::is_behind(uint32_t request) const
{
	const int32_t last_step = truth_.last_produced_step(request, connected_nodes_);
	if (last_step + 1 >= cluster_.env.references.at(request).steps.step_count())
		return false;
	return std::max(std::ranges::min(farthest_step_by_shard(request)), before_first_step) + 1 < last_step;
}

// Due: each step from where the shard furthest behind is to the last one made, and one more for each stage after the
// first.
void RecoveryPace::start_catching_up(uint32_t request, RecoveringRequest &recovering)
{
	recovering = { .phase = RecoveryPhase::catching_up,
		.since = cluster_.env.queue.now,
		.last_step_at_start = truth_.last_step_replayable(request, connected_nodes_) };
	const int32_t from = std::max(std::ranges::min(farthest_step_by_shard(request)), before_first_step);
	for (int32_t step = from + 1; step <= recovering.last_step_at_start; step++)
		recovering.expected_s += catch_up_step_s(request, step);
	if (recovering.expected_s > 0)
		recovering.expected_s +=
			(rates_.stage_count - 1) * catch_up_step_s(request, recovering.last_step_at_start);
	else
		start_step(request, recovering, false);
}

// One more step. After a catch-up it also waits for logs to be written.
void RecoveryPace::start_step(uint32_t request, RecoveringRequest &recovering, bool has_caught_up)
{
	const int32_t last_step = std::max(truth_.last_produced_step(request, connected_nodes_), before_first_step);
	double logs_s = 0;
	if (has_caught_up) {
		const RecoveryRates::Step &rates = step_rates(request, last_step);
		logs_s = max_unwritten_steps * rates.stages[rates.slowest_stage(pacing_device_kinds())].log_s;
	}
	recovering = { .phase = RecoveryPhase::stepping,
		.since = cluster_.env.queue.now,
		.last_step_at_start = last_step,
		.expected_s = all_stages_step_s(request, last_step + 1) +
			rates_.stage_count * rates_.lone_value_delay_s + logs_s };
}

// A KV cache of the node is at another step. That may end the catch-up, or be the one more step.
void RecoveryPace::record_recovery_step(int node, uint32_t request, RecoveringRequest &recovering)
{
	const auto add_part = [&](RecoveryPart part) {
		add_measured_part({ .part = part,
			.node = node,
			.shard = truth_.current_shard(node),
			.request = request,
			.took_s = (cluster_.env.queue.now - recovering.since) / 1e9,
			.expected_s = recovering.expected_s });
	};
	if (recovering.phase == RecoveryPhase::catching_up) {
		if (std::ranges::min(farthest_step_by_shard(request)) < recovering.last_step_at_start)
			return;
		add_part(RecoveryPart::caught_up);
		start_step(request, recovering, true);
	} else if (recovering.phase == RecoveryPhase::stepping &&
		truth_.last_produced_step(request, connected_nodes_) > recovering.last_step_at_start) {
		add_part(RecoveryPart::resumed);
		recovering_.erase(request);
	}
}

// ---- a request that goes on with nothing lost

void RecoveryPace::record_steady_step(uint32_t request, int32_t last_step)
{
	SteadySteps &steady = steady_steps_[request];
	if (last_step <= before_first_step || last_step <= steady.last_step)
		return;
	const uint64_t now = cluster_.env.queue.now;
	if (steady.first_step != no_step) {
		steady.expected_s += (last_step - steady.last_step) * all_stages_step_s(request, last_step);
		steady.last_step = last_step;
		steady.last_at = now;
	} else if (cluster_.env.references.at(request).steps.token_count(last_step) == 1)
		steady = { .since = now, .first_step = last_step, .last_step = last_step };
}

void RecoveryPace::end_steady_steps(uint32_t request)
{
	const auto it = steady_steps_.find(request);
	if (it == steady_steps_.end())
		return;
	const SteadySteps &steady = it->second;
	// Fewer steps say too little about the pace.
	constexpr int min_steady_steps = 5;
	if (steady.last_step >= steady.first_step + min_steady_steps)
		add_measured_part({ .part = RecoveryPart::steady,
			.request = request,
			.took_s = (steady.last_at - steady.since) / 1e9,
			.expected_s = steady.expected_s });
	steady_steps_.erase(it);
}

// ---- how long a step is to take

std::vector<RecoveryPace::LoadedNode> RecoveryPace::nodes_with_loaded_shard() const
{
	std::vector<LoadedNode> computing;
	for (const SimulatedNode &simulated_node : cluster_.nodes)
		if (const int shard = truth_.loaded_shard(simulated_node.device.id); shard != no_shard)
			computing.push_back({ .node = simulated_node.device.id, .shard = shard });
	return computing;
}

// By shard: the last step in the KV cache of its most advanced node (no_step: no node on it computes).
std::vector<int32_t> RecoveryPace::farthest_step_by_shard(uint32_t request) const
{
	std::vector<int32_t> farthest((size_t)cluster_.env.layout.S, no_step);
	for (const auto &[node, shard] : nodes_with_loaded_shard())
		farthest[(size_t)shard] = std::max(farthest[(size_t)shard], truth_.kv_cache_step(node, request));
	return farthest;
}

const RecoveryRates::Step &RecoveryPace::step_rates(uint32_t request, int32_t step) const
{
	const RequestSteps &steps = cluster_.env.references.at(request).steps;
	return steps.token_count(std::clamp(step, 0, steps.step_count() - 1)) > 1 ? rates_.chunk_step
										  : rates_.token_step;
}

// A step through every stage and the head. On each stage it also waits until the nodes have sent their values.
double RecoveryPace::all_stages_step_s(uint32_t request, int32_t step) const
{
	const RecoveryRates::Step &rates = step_rates(request, step);
	const std::vector<double> send_counts = send_count_by_stage();
	double resend_s = 0;
	for (size_t stage = 0; stage < send_counts.size(); stage++)
		resend_s += (send_counts[stage] - 1) * rates.stages[stage].uplink_s;
	const double step_s = rates.all_stages_s(pacing_device_kinds()) + resend_s;
	const double log_s = rates.max_log_s();
	const bool may_be_delayed = rates_.max_storage_turn_s + log_s > step_s;  // by the copies that storages take in
	double delayed_step_s = 0;
	if (may_be_delayed) {
		// The step also reads the table rows of the token before it. If every storage with a stage's tables is
		// busy with copies, that read waits for a piece too, and only one step goes by for each piece.
		const Copies copies = copies_under_way();
		const int steps_per_turn = do_table_rows_wait_for(copies) ? 1 : max_unwritten_steps;
		delayed_step_s = min_step_beside_copies_s(copies, log_s, steps_per_turn);
	}
	return with_requests_taking_turns_s(std::max(step_s, delayed_step_s));
}

// A step on the slowest stage, and the sending on the stage that sends most.
double RecoveryPace::catch_up_step_s(uint32_t request, int32_t step) const
{
	const RecoveryRates::Step &rates = step_rates(request, step);
	const std::vector<int> device_kind_by_stage = pacing_device_kinds();
	const size_t slowest = rates.slowest_stage(device_kind_by_stage);
	const double resend_s = (std::ranges::max(send_count_by_stage()) - 1) * rates.max_uplink_s();
	const double step_s = rates.catch_up_s(slowest, device_kind_by_stage) + resend_s;
	const double log_s = rates.stages[slowest].log_s;
	const bool may_be_delayed = rates_.max_storage_turn_s + log_s > step_s;
	const double delayed_step_s =
		may_be_delayed ? min_step_beside_copies_s(copies_under_way(), log_s, max_unwritten_steps) : 0;
	return with_requests_taking_turns_s(std::max(step_s, delayed_step_s));
}

// The requests that should make progress take turns on the nodes.
double RecoveryPace::with_requests_taking_turns_s(double step_s) const
{
	return step_s * (double)std::max<size_t>(1, requests_to_progress_.size());
}

// By stage: the kind of device whose pace it has now (RecoveryRates::Step::pacing_device_kinds).
std::vector<int> RecoveryPace::pacing_device_kinds() const
{
	std::vector<std::set<int>> kinds((size_t)cluster_.env.layout.S);
	for (const auto &[node, shard] : nodes_with_loaded_shard())
		kinds[(size_t)shard].insert(cluster_.env.devices.kind_or_nominal(node));
	return rates_.token_step.pacing_device_kinds(kinds);
}

// By stage: how many times a node sends each of its values in a step, for the shard whose nodes send most. The nodes of
// a shard share the sending to every node on the other shards of their stage and on the next stage. With equally many
// nodes on every shard this is 1, and it is never less.
std::vector<double> RecoveryPace::send_count_by_stage() const
{
	const Layout &layout = cluster_.env.layout;
	std::vector<int> nodes_on((size_t)layout.S);  // by shard
	for (const auto &[node, shard] : nodes_with_loaded_shard())
		nodes_on[(size_t)shard]++;
	std::vector<double> send_counts((size_t)layout.G, 1.0);
	for (int shard = 0; shard < layout.S; shard++) {
		if (!nodes_on[(size_t)shard])
			continue;
		const int stage = layout.stage(shard);
		const int end = std::min((stage + 2) * layout.P, layout.S);
		int shards = 0;  // those it sends to, and the nodes on them
		int nodes = 0;
		for (int to = stage * layout.P; to < end; to++) {
			if (to == shard)
				continue;
			shards++;
			nodes += nodes_on[(size_t)to];
		}
		if (!shards)
			continue;
		double &send_count = send_counts[(size_t)stage];
		send_count = std::max(send_count, (double)nodes / nodes_on[(size_t)shard] / shards);
	}
	return send_counts;
}

// The least a step takes while storages take in copies (0: none do). A storage reads or writes one piece at a time, and
// what a step waits for goes before the next piece. So the write of a log waits for one piece, and this many steps go
// by for each piece.
double RecoveryPace::min_step_beside_copies_s(const Copies &copies, double log_s, int steps_per_turn) const
{
	return copies.takers.empty() ? 0 : rates_.max_storage_turn_s / steps_per_turn + log_s;
}

// What the storages of running nodes lack of the layout's: written there, and read from the storages that have it.
RecoveryPace::Copies RecoveryPace::copies_under_way() const
{
	Copies copies;
	for (const SimulatedNode &simulated_node : cluster_.nodes) {
		const int node = simulated_node.device.id;
		if (!cluster_.is_running(node))
			continue;
		MissingData missing = missing_on(node);
		if (missing.empty())
			continue;
		copies.takers.insert(node);
		copies.missing.shards.merge(missing.shards);
		copies.missing.tables.merge(missing.tables);
	}
	return copies;
}

// Whether, for some stage, every storage with its tables takes in or provides a copy.
bool RecoveryPace::do_table_rows_wait_for(const Copies &copies) const
{
	const auto can_read_at_once = [&](const SimulatedNode &simulated_node, int stage) {
		const int node = simulated_node.device.id;
		return cluster_.is_running(node) && simulated_node.storage.tables.count(stage) &&
			!copies.takers.count(node) && !holds_any(node, copies.missing);
	};
	const std::vector<int> &stages = cluster_.env.layout.table_stages;
	return std::any_of(stages.begin(), stages.end(), [&](int stage) {
		return std::none_of(cluster_.nodes.begin(), cluster_.nodes.end(),
			[&](const SimulatedNode &simulated_node) { return can_read_at_once(simulated_node, stage); });
	});
}

// ---- the cores

// Adds the last second to each node that ran all through it, if a request should make progress. It counts as recovering
// if something is lost, or if the node's own storage lacks something.
void RecoveryPace::count_cores(const std::set<int> &running)
{
	const bool is_recovering =
		!vacant_shards_.empty() || !pulls_.empty() || !recovering_.empty() || !is_every_shard_loaded_;
	for (const SimulatedNode &simulated_node : cluster_.nodes) {
		const int node = simulated_node.device.id;
		CoreUse &core = core_uses_[node];
		const bool ran_all_along = core.power_epoch == simulated_node.device.power_epoch && running.count(node);
		if (ran_all_along && !requests_to_progress_.empty() && is_measuring()) {
			CoreShare &share = is_recovering || !missing_on(node).empty() ? core.recovering : core.steady;
			share.seconds++;
			share.busy_s += (simulated_node.device.core_charged_ns - core.last_charged_ns) / 1e9;
		}
		core.power_epoch = simulated_node.device.power_epoch;
		core.last_charged_ns = simulated_node.device.core_charged_ns;
	}
}

void RecoveryPace::add_busiest_core(RecoveryPart part, CoreShare CoreUse::*share)
{
	constexpr double min_core_seconds = 5;  // less says too little about the share
	int busiest = no_node;
	double max_share = 0;
	for (const auto &[node, core] : core_uses_) {
		const CoreShare &of_node = core.*share;
		if (of_node.seconds >= min_core_seconds && of_node.busy_s / of_node.seconds > max_share) {
			max_share = of_node.busy_s / of_node.seconds;
			busiest = node;
		}
	}
	if (busiest == no_node)
		return;
	const CoreShare &of_busiest = core_uses_[busiest].*share;
	add_measured_part({ .part = part,
		.node = busiest,
		.shard = truth_.current_shard(busiest),
		.took_s = of_busiest.busy_s,
		.expected_s = of_busiest.seconds });
}

}  // namespace simulator
