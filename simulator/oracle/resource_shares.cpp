#include "simulator/oracle/resource_shares.h"

#include <algorithm>
#include <functional>
#include <ranges>
#include <utility>

#include "common/numbers.h"
#include "protocol/exchange/reads_for_peers.h"
#include "protocol/serving/log.h"
#include "protocol/serving/stored_objects.h"

using common::IndexedVector;
using namespace protocol;

namespace simulator {

double share_left(std::span<const ResourceUse> uses, Work work, Priority priority, int askers)
{
	double left = 1;
	std::vector<double> beside;  // of the same priority
	for (const ResourceUse &use : uses)
		if (use.priority < priority)
			left -= use.share;
		else if (use.priority == priority && use.work != work)
			beside.push_back(use.share);
	left = std::max(left, 0.0);
	std::ranges::sort(beside);
	auto sharing = static_cast<double>(beside.size()) + askers;
	for (const double share : beside) {
		if (share >= left / sharing)
			break;
		left -= share;
		sharing--;
	}
	return left / sharing;
}

// ---- copies

CopiesUnderWay::CopiesUnderWay(const GroundTruth &truth)
	: cluster_(truth.cluster)
{
	for (const SimulatedNode &simulated_node : cluster_.nodes) {
		const int node = simulated_node.device.id;
		if (!cluster_.is_running(node))
			continue;
		if (simulated_node.device.has_storage_job(protocol::Priority::background) ||
			simulated_node.device.has_storage_job(protocol::Priority::extra_copy))
			copying_.insert(node);
		if (StorageContents missing = truth.missing_objects(node); !missing.empty())
			missing_by_taker_[node] = std::move(missing);
	}
	add_snapshots(truth);
}

// Its requester has made a later request.
static bool knows_end_of(const FakeStorage &storage, const RequestId &request)
{
	return std::ranges::any_of(storage.marks.latest_marks(), [&](const RequestMark &mark) {
		return mark.request.requester == request.requester && mark.request.number > request.number;
	});
}

// Of the shard that a node computes on it takes each itself, unless it is behind that step.
void CopiesUnderWay::add_snapshots(const GroundTruth &truth)
{
	using Holders = std::map<int32_t, std::set<int>>;       // by step
	std::map<std::pair<RequestId, int32_t>, Holders> held;  // by request and shard
	for (const SimulatedNode &simulated_node : cluster_.nodes)
		if (cluster_.is_running(simulated_node.device.id))
			for (const auto &[object, snapshot] : simulated_node.storage.snapshots)
				held[{ object.request, object.shard() }][object.step].insert(simulated_node.device.id);
	for (const auto &[request_and_shard, holders] : held) {
		const auto &[id, shard] = request_and_shard;
		const uint32_t request = cluster_.env.number_in_run(id);
		const auto &[last_step, having_last] = *holders.rbegin();
		for (const SimulatedNode &simulated_node : cluster_.nodes) {
			const int node = simulated_node.device.id;
			const bool is_to_store = cluster_.env.layout.assigned_shards_by_node[node].contains(shard) &&
				simulated_node.storage.shards.contains(shard);
			if (!cluster_.is_running(node) || !is_to_store || having_last.contains(node) ||
				knows_end_of(simulated_node.storage, id) ||
				(truth.loaded_shard(node) == shard &&
					truth.kv_cache_step(node, request) + 1 >= last_step))
				continue;
			snapshot_takers_.insert(node);
			snapshot_givers_.insert(having_last.begin(), having_last.end());
		}
	}
}

int CopiesUnderWay::takers_from(int node) const
{
	const FakeStorage &storage = cluster_.nodes[node].storage;
	return common::narrow<int>(std::ranges::count_if(missing_by_taker_, [&](const auto &taker) {
		const StorageContents &missing = taker.second;
		return std::ranges::any_of(missing.shards, [&](int shard) { return storage.shards.contains(shard); }) ||
			std::ranges::any_of(missing.tables, [&](int stage) { return storage.tables.contains(stage); });
	}));
}

double CopiesUnderWay::bytes_to_take(int node, const RecoveryRates &rates) const
{
	const auto it = missing_by_taker_.find(node);
	if (it == missing_by_taker_.end())
		return 0;
	const StorageContents &missing = it->second;
	return static_cast<double>(missing.shards.size()) * rates.shard_bytes +
		static_cast<double>(missing.tables.size()) * rates.table_bytes;
}

double CopiesUnderWay::bytes_to_give(int node, const RecoveryRates &rates) const
{
	const FakeStorage &storage = cluster_.nodes[node].storage;
	const auto part_of = [&](std::set<int> FakeStorage::*kind, int object) {
		if (!(storage.*kind).contains(object))
			return 0.0;
		const auto holders = std::ranges::count_if(cluster_.nodes, [&](const SimulatedNode &simulated_node) {
			return cluster_.is_running(simulated_node.device.id) &&
				(simulated_node.storage.*kind).contains(object);
		});
		return 1 / static_cast<double>(std::max<std::ptrdiff_t>(holders, 1));
	};
	double bytes = 0;
	for (const auto &[taker, missing] : missing_by_taker_) {
		for (int shard : missing.shards)
			bytes += part_of(&FakeStorage::shards, shard) * rates.shard_bytes;
		for (int stage : missing.tables)
			bytes += part_of(&FakeStorage::tables, stage) * rates.table_bytes;
	}
	return bytes;
}

bool CopiesUnderWay::delay_table_rows() const
{
	const auto can_read_at_once = [&](const SimulatedNode &simulated_node, int stage) {
		const int node = simulated_node.device.id;
		return cluster_.is_running(node) && simulated_node.storage.tables.contains(stage) &&
			!use_storage_of(node);
	};
	return std::ranges::any_of(cluster_.env.layout.table_stages, [&](int stage) {
		return std::ranges::none_of(cluster_.nodes,
			[&](const SimulatedNode &simulated_node) { return can_read_at_once(simulated_node, stage); });
	});
}

double CopiesUnderWay::min_step_s(const RecoveryRates &rates, double log_s, int steps_per_turn) const
{
	const bool is_any_copying = !copying_.empty() || !missing_by_taker_.empty() || !snapshot_takers_.empty();
	return is_any_copying ? rates.max_storage_turn_s / steps_per_turn + log_s : 0;
}

bool waits_for_copy_of(const GroundTruth &truth, int node)
{
	const SimulatedCluster &cluster = truth.cluster;
	const int shard = truth.current_shard(node);
	return shard != no_shard && std::ranges::none_of(cluster.nodes, [&](const SimulatedNode &simulated_node) {
		const int other = simulated_node.device.id;
		return other != node && cluster.is_running(other) && truth.current_shard(other) == shard &&
			(other < node || simulated_node.storage.shards.contains(shard));
	});
}

Time misses_others_on_shard_at(const RecoveryFacts &facts, int node)
{
	const SimulatedCluster &cluster = facts.truth.cluster;
	const int shard = facts.truth.current_shard(node);
	Time last_gone;  // no_time: none is
	for (int other = 0; other < cluster.env.layout.N; other++)
		if (other != node && !cluster.is_running(other) && facts.last_shard_of(other) == shard)
			last_gone = std::max({ last_gone, cluster.died_at[other], cluster.stopped_at[other] });
	if (!last_gone.is_set())
		return last_gone;
	return std::max(last_gone, cluster.nodes[node].device.booted_at) + Duration::from_s(facts.rates.timeout_s);
}

// ---- who uses what now

ResourceShares::ResourceShares(const RecoveryFacts &facts)
	: facts_(facts),
	  copies_(facts.truth),
	  lacked_logs_(find_lacked_logs(facts))
{
	add_logs();
	add_first_copies();
	add_loads();
	add_steps();
}

// The nodes that have what one lacks give it alike.
void ResourceShares::add_logs()
{
	const RecoveryRates &rates = facts_.rates;
	for (const auto &[taker, lacked] : lacked_logs_) {
		if (lacked.holders.empty())
			continue;
		const auto holders = static_cast<double>(lacked.holders.size());
		const Priority priority = lacked.is_holding_up ? Priority::step : Priority::background;
		// In the next second it takes no more than it lacks.
		const double taken_per_s = std::min({ rates.downlink_bytes_per_s, holders * rates.uplink_bytes_per_s,
			lacked.bytes_per_s, lacked.bytes });
		for (int holder : lacked.holders)
			on_uplink_[holder].push_back(
				{ Work::log, priority, taken_per_s / holders / rates.uplink_bytes_per_s });
		on_storage_[taker].push_back(
			{ Work::log, Priority::background, storage_share_for(taker, taken_per_s) });
	}
}

void ResourceShares::add_first_copies()
{
	const RecoveryRates &rates = facts_.rates;
	const SimulatedCluster &cluster = facts_.truth.cluster;
	for (int taker : facts_.connected_nodes) {
		const int shard = facts_.truth.current_shard(taker);
		if (!cluster.is_running(taker) || !waits_for_copy_of(facts_.truth, taker) ||
			cluster.nodes[taker].storage.shards.contains(shard) ||
			misses_others_on_shard_at(facts_, taker) >= cluster.env.queue.now)
			continue;
		std::vector<int> holders;
		for (int node : facts_.connected_nodes)
			if (node != taker && cluster.is_running(node) &&
				cluster.nodes[node].storage.shards.contains(shard))
				holders.push_back(node);
		if (holders.empty())
			continue;
		const auto holder_count = static_cast<double>(holders.size());
		double taken_per_s = std::min(rates.downlink_bytes_per_s, holder_count * rates.uplink_bytes_per_s);
		if (const double rate = facts_.storage_rates_of(taker).bytes_per_s; rate > 0)
			taken_per_s = std::min(taken_per_s, rate);
		for (int holder : holders)
			on_uplink_[holder].push_back(
				{ Work::copy, Priority::step, taken_per_s / holder_count / rates.uplink_bytes_per_s });
		on_storage_[taker].push_back(
			{ Work::copy, Priority::background, storage_share_for(taker, taken_per_s) });
	}
}

void ResourceShares::add_loads()
{
	for (int node : facts_.connected_nodes)
		if (facts_.truth.cluster.nodes[node].compute.weights == FakeCompute::Weights::loading)
			on_storage_[node].push_back({ Work::load, Priority::background, 1 });
}

// Of the first request: the others take turns with it.
void ResourceShares::add_steps()
{
	if (facts_.requests_to_progress.empty())
		return;
	const uint32_t request = *facts_.requests_to_progress.begin();
	const int32_t last_step = facts_.truth.last_produced_step(request, facts_.connected_nodes);
	const RecoveryRates::Step &step = step_rates(facts_, request, last_step + 1);
	// So is a shard with no node.
	const bool is_any_behind = std::ranges::min(facts_.truth.farthest_step_by_shard(request)) + 1 < last_step ||
		std::ranges::any_of(nodes_in_pairing_order(facts_), &IndexedVector<int>::empty);
	if (is_any_behind)
		add_replays(request, last_step, step);
	else
		add_steps_being_made(step);
}

// The request waits for the nodes that are behind, and those read what they replay.
void ResourceShares::add_replays(uint32_t request, int32_t last_step, const RecoveryRates::Step &step)
{
	const SimulationEnvironment &env = facts_.truth.cluster.env;
	for (const auto &[node, shard] : facts_.truth.nodes_with_loaded_shard()) {
		const RecoveryRates::Step::Stage &on_stage = step.stages[env.layout.stage(shard)];
		if (facts_.truth.kv_cache_step(node, request) >= last_step || on_stage.read_s <= 0)
			continue;
		const double replay_s = std::max(on_stage.replay_s[env.devices.kind_or_nominal(node)], on_stage.read_s);
		on_storage_[node].push_back({ Work::step, Priority::step, on_stage.read_s / replay_s });
	}
}

// To how many nodes of each other shard that takes its values a node gives them, as nodes are paired
// (RecoveryRates::Step::pacing_device_kinds). place: the node's on its shard.
static double takers_on_each_shard(const Layout &layout, const NodesByShard<int> &nodes, int shard, int place)
{
	const int stage = layout.stage(shard);
	int shards = 0, takers = 0;
	for (int other = 0; other < layout.S; other++) {
		const int of_stage = layout.stage(other);
		if (other == shard || (of_stage != stage && of_stage != stage + 1))
			continue;
		shards++;
		for (int taker = place; taker < nodes[other].size(); taker += nodes[shard].size())
			takers++;
	}
	return shards > 0 ? common::ratio(takers, shards) : 0;
}

// Each node gives a step's values to the nodes paired with it, reads the table rows and writes its log.
void ResourceShares::add_steps_being_made(const RecoveryRates::Step &step)
{
	const Layout &layout = facts_.truth.cluster.env.layout;
	const IndexedVector<int> device_kinds = pacing_device_kinds(facts_);
	const bool is_chunk = &step == &facts_.rates.chunk_step;
	const double step_s = is_chunk ? step.made_again_s(step.slowest_stage(device_kinds), device_kinds)
				       : step.all_stages_s(device_kinds);
	const NodesByShard<int> nodes = nodes_in_pairing_order(facts_);
	for (int shard = 0; shard < layout.S; shard++) {
		const RecoveryRates::Step::Stage &on_stage = step.stages[layout.stage(shard)];
		for (int place = 0; place < nodes[shard].size(); place++) {
			const int node = nodes[shard][place];
			const double given_bytes =
				takers_on_each_shard(layout, nodes, shard, place) * on_stage.uplink_bytes;
			on_uplink_[node].push_back(
				{ Work::step, Priority::step, given_bytes / step_s / facts_.rates.uplink_bytes_per_s });
			on_storage_[node].push_back({ Work::step, Priority::step, on_stage.rows_s / step_s });
			on_storage_[node].push_back({ Work::log, log_write_priority, on_stage.log_s / step_s });
		}
	}
	// A node that has not loaded its shard yet takes each step into its log as it is made.
	for (int node : facts_.connected_nodes) {
		const int shard = facts_.truth.current_shard(node);
		if (shard != no_shard && facts_.truth.loaded_shard(node) != shard)
			on_storage_[node].push_back(
				{ Work::log, Priority::background, step.stages[layout.stage(shard)].log_s / step_s });
	}
}

std::vector<ResourceUse> ResourceShares::uplink_uses(int node) const
{
	const auto it = on_uplink_.find(node);
	return it != on_uplink_.end() ? it->second : std::vector<ResourceUse>{};
}

// Of a storage's time, for as many bytes a second.
double ResourceShares::storage_share_for(int node, double bytes_per_s) const
{
	const double rate = facts_.storage_rates_of(node).bytes_per_s;
	return rate > 0 ? bytes_per_s / rate : 0;
}

// What it gives is read at the priority of who asks.
std::vector<ResourceUse> ResourceShares::storage_uses(int node) const
{
	const auto it = on_storage_.find(node);
	std::vector<ResourceUse> uses = it != on_storage_.end() ? it->second : std::vector<ResourceUse>{};
	for (const ResourceUse &given : uplink_uses(node))
		if (given.work != Work::step)
			uses.push_back({ given.work, given.priority,
				storage_share_for(node, given.share * facts_.rates.uplink_bytes_per_s) });
	return uses;
}

const LackedLog *ResourceShares::lacked_log_of(int node) const
{
	const auto it = lacked_logs_.find(node);
	return it != lacked_logs_.end() ? &it->second : nullptr;
}

// ---- a node that gives

double ResourceShares::given_bytes_per_s(int node, Work work, Priority priority, int takers) const
{
	const double sent = facts_.rates.uplink_bytes_per_s * share_left(uplink_uses(node), work, priority, takers);
	const double rate = facts_.storage_rates_of(node).bytes_per_s;
	return rate > 0 ? std::min(sent, rate * share_left(storage_uses(node), work, priority, takers)) : sent;
}

// Of a taker it is asked for a few ranges at a time (StoredObjects::ranges_per_provider), and for the next when one is
// whole. Each goes its way alone: the ask is answered, the range is read, then sent, and then its lost pieces are asked
// for again.
//
// It holds only a few ranges that it read for others at a time (ReadsForPeers::values_per_priority): each for as long
// as ReadsForPeers::range_held_s says, and longer while its lost pieces are asked for again. So no more than those few
// leave it in the time one is held, however many nodes take them. An answer comes a retry interval after its ask, so
// first_answer_s is that interval.
double ResourceShares::range_bytes_per_s(int node, Priority priority, int takers) const
{
	const RecoveryRates &rates = facts_.rates;
	const double each = given_bytes_per_s(node, Work::copy, priority, takers);
	if (each <= 0)
		return 0;
	const double sent_per_s =
		rates.uplink_bytes_per_s * takers * share_left(uplink_uses(node), Work::copy, priority, takers);
	const double read_per_s = facts_.storage_rates_of(node).bytes_per_s * takers *
		share_left(storage_uses(node), Work::copy, priority, takers);
	const double send_s = rates.range_bytes / sent_per_s;
	const double read_s = read_per_s > 0 ? rates.range_bytes / read_per_s : 0;
	const double beside_sending_s = rates.first_answer_s + takers * read_s + rates.range_retry_s;
	// One after the other they keep the uplink busy, if there are enough of them. While one is not being sent, the
	// other is by itself.
	const double range_s = std::max(rates.range_bytes / each + rates.window_stall_share * beside_sending_s,
		(beside_sending_s + takers * send_s) / StoredObjects::ranges_per_provider);
	const double for_a_taker = rates.range_bytes / range_s;

	const double held_s =
		ReadsForPeers::range_held_s(read_s, send_s, rates.first_answer_s, rates.tick_s) + rates.range_retry_s;
	constexpr double ranges_held = ReadsForPeers::values_per_priority;
	return std::min(for_a_taker, ranges_held * rates.range_bytes / held_s / takers);
}

// ---- a node that takes

ResourceShares::TakenRanges ResourceShares::taken_ranges(
	int node, Priority priority, std::vector<double> offers, size_t max_providers) const
{
	std::ranges::sort(offers, std::ranges::greater{});
	while (!offers.empty() && (offers.size() > max_providers || offers.back() <= 0))
		offers.pop_back();
	if (offers.empty())
		return {};
	double offered = 0;
	for (const double bytes_per_s : offers)
		offered += bytes_per_s;
	double most = facts_.rates.downlink_bytes_per_s;
	if (const double rate = facts_.storage_rates_of(node).bytes_per_s; rate > 0)
		most = std::min(most, rate * storage_share(node, Work::copy, priority));
	if (offered > most)
		return { .bytes_per_s = most };
	// When there is none left to ask for, each provider has its last ranges to send, for between one and two times
	// as long as it takes over one: one and a half times on average. Of n alike, the last is done n / (n + 1) of
	// the way.
	const auto count = static_cast<double>(offers.size());
	const double slowest_s = facts_.rates.range_bytes / offers.back();
	const double average_s = count * facts_.rates.range_bytes / offered;
	return { .bytes_per_s = offered,
		.last_ones_s = 1.5 * (slowest_s - average_s) + average_s * (count / (count + 1) - 0.5) };
}

// The nodes that lack a step share what the others send. A node takes from so many at once.
double ResourceShares::log_bytes_taken_per_s(double offered_per_s, int takers) const
{
	const RecoveryRates &rates = facts_.rates;
	return std::min(
		{ offered_per_s / takers, rates.downlink_bytes_per_s, rates.max_providers * rates.uplink_bytes_per_s });
}

// ---- a node by itself

double ResourceShares::storage_share(int node, Work work, Priority priority) const
{
	return share_left(storage_uses(node), work, priority);
}

// Each as fast as its links and storage carry them, until there are no more.
double ResourceShares::core_share_for_compute(int node, double after_s) const
{
	const RecoveryRates &rates = facts_.rates;
	const double storage_per_s = facts_.storage_rates_of(node).bytes_per_s;
	const auto share_of = [&](double bytes, double link_per_s, double piece_s) {
		const double per_s = storage_per_s > 0 ? std::min(link_per_s, storage_per_s) : link_per_s;
		return after_s * per_s < bytes ? per_s / rates.sent_per_byte / piece_bytes * piece_s : 0;
	};
	const double taken_per_s = std::min(rates.downlink_bytes_per_s, rates.max_providers * rates.uplink_bytes_per_s);
	const double taking =
		share_of(copies_.bytes_to_take(node, rates), taken_per_s, rates.core_work.weights_piece_taken_s);
	const double giving =
		share_of(copies_.bytes_to_give(node, rates), rates.uplink_bytes_per_s, rates.core_work.piece_given_s);
	constexpr double min_share_left = 0.1;  // chosen by hand: a core that these fill computes nothing
	return std::max(1 - facts_.core_slowdown_of(node) * (taking + giving), min_share_left);
}

}  // namespace simulator
