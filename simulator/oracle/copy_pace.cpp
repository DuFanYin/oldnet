#include "simulator/oracle/copy_pace.h"

#include <algorithm>
#include <functional>

#include "common/numbers.h"
#include "common/time.h"
#include "protocol/exchange/reads_for_peers.h"
#include "protocol/serving/hosted_shard.h"

using namespace protocol;

namespace simulator {

// ---- what was measured

MeasuredPart CopyPace::measured_so_far(const Pull &pull) const
{
	return { .part = RecoveryPart::pulled,
		.node = pull.node,
		.shard = pull.shard,
		.ended_at_s = facts_.now_s(),
		.took_s = pull.took_s,
		.expected_s = pull.weights.total_expected_s(rates_.first_answer_s) };
}

MeasuredPart CopyPace::measured_so_far(int node, const Refill &refill) const
{
	return { .part = RecoveryPart::refilled,
		.node = node,
		.shard = truth_.current_shard(node),
		.ended_at_s = facts_.now_s(),
		.took_s = refill.took_s,
		.expected_s = refill.copies.total_expected_s(rates_.first_answer_s) };
}

std::vector<std::string> CopyPace::find_slow_parts() const
{
	std::vector<std::string> slow;
	for (const auto &[node, refill] : refills_) {
		const MeasuredPart part = measured_so_far(node, refill);
		if (refill.copies.is_due() && part.is_slow())
			slow.push_back(describe(part) + ", and lacks some still");
	}
	for (const Pull &pull : pulls_) {
		const MeasuredPart part = measured_so_far(pull);
		if (pull.is_timed && pull.weights.is_due() && part.is_slow())
			slow.push_back(describe(part) + ", and has not all");
	}
	return slow;
}

// ---- what the links and storages carry

void CopyPace::ExpectedTransfer::advance(double arrived_bytes, double seconds)
{
	expected_s += arrived_bytes >= bytes_not_expected ? seconds * bytes_not_expected / arrived_bytes : seconds;
	bytes_not_expected = std::max(0.0, bytes_not_expected - arrived_bytes);
}

// 0: none could come. If the bytes were there sooner than they could come, the storage held some before, and the rate
// until then counts for all of them.
double CopyPace::ExpectedTransfer::total_expected_s(double answer_s) const
{
	const double arrived_bytes = total_bytes - bytes_not_expected;
	return arrived_bytes > 0 ? expected_s * total_bytes / arrived_bytes + answer_s : 0;
}

void CopyPace::on_sent_ahead_of_weights(int from, size_t bytes)
{
	queued_uplink_bytes_[from] += static_cast<double>(bytes);
}

void CopyPace::on_value_sent_to(int to, size_t bytes) { queued_value_bytes_[to] += static_cast<double>(bytes); }

// A provider divides what it can send among the nodes that pull a first copy from it, and if there are none, among
// those that refill from it.
void CopyPace::advance()
{
	const Time now = cluster_.env.queue.now;
	double seconds = common::ns_to_s((now - advanced_until_).ns());
	advanced_until_ = now;
	// Part by part: each up to the moment at which the next node has heard who is on its shard.
	while (seconds > 0) {
		double part = seconds;
		for (const Pull &pull : pulls_)
			if (pull.unheard_s > 0)
				part = std::min(part, pull.unheard_s);
		advance_by(part);
		for (Pull &pull : pulls_)
			pull.unheard_s = std::max(pull.unheard_s - part, 0.0);
		seconds -= part;
	}
}

void CopyPace::advance_by(double seconds)
{
	for (Pull &pull : pulls_)
		pull.is_first_copy = is_first_copy(pull);
	BytesByProvider bytes_for_pulls;
	BytesByProvider bytes_for_refills;
	values_under_way_s_.assign(cluster_.nodes.size(), 0);
	for (const SimulatedNode &simulated_node : cluster_.nodes) {
		const int provider = simulated_node.device.id;
		values_under_way_s_[provider] = take_value_seconds(provider, seconds);
		const double uplink_left = take_unused_uplink_bytes(provider, seconds);
		if (const int pulling = count_pulls_from(provider))
			bytes_for_pulls[provider] = bytes_for_each_taker(provider, pulling, uplink_left, seconds);
		else if (const int refilling = count_refills_from(provider))
			bytes_for_refills[provider] = bytes_for_each_taker(provider, refilling, uplink_left, seconds);
	}
	for (auto &[node, refill] : refills_)
		advance_refill(node, refill, bytes_for_refills, seconds);
	for (Pull &pull : pulls_)
		advance_pull(pull, bytes_for_pulls, seconds);
}

double CopyPace::take_unused_uplink_bytes(int node, double seconds)
{
	double &queued_bytes = queued_uplink_bytes_[node];
	const double unused_bytes = std::max(0.0, rates_.uplink_bytes_per_s * seconds - queued_bytes);
	queued_bytes = std::max(0.0, queued_bytes - rates_.uplink_bytes_per_s * seconds);
	return unused_bytes;
}

double CopyPace::take_value_seconds(int node, double seconds)
{
	const auto queued = queued_value_bytes_.find(node);
	if (queued == queued_value_bytes_.end())
		return 0;
	const double under_way_s = std::min(seconds, queued->second / rates_.uplink_bytes_per_s);
	queued->second -= under_way_s * rates_.uplink_bytes_per_s;
	if (queued->second <= 0)
		queued_value_bytes_.erase(queued);
	return under_way_s;
}

// Its storage reads the weights of its own shard.
bool CopyPace::is_loading(int node) const
{
	const SimulatedNode &simulated_node = cluster_.nodes[node];
	return simulated_node.compute.is_loading &&
		simulated_node.storage.shards.contains(simulated_node.compute.shard);
}

// The provider's storage has to read the bytes. While it loads its own node's shard, it takes turns between that load
// and the ranges it reads for others, a few at a time (ReadsForPeers). At the end of each range lost pieces are asked
// for again, and meanwhile the taker's other range is sent (StoredObjects::ranges_per_provider).
//
// The provider holds only a few ranges that it read for others at a time (ReadsForPeers::values_per_priority): each
// for as long as ReadsForPeers::range_held_s says, and longer while its lost pieces are asked for again. So no more
// than those few leave it in the time one is held, however many nodes take them. An answer comes a retry interval after
// its ask, so first_answer_s is that interval.
double CopyPace::bytes_for_each_taker(int provider, int takers, double uplink_left, double seconds) const
{
	constexpr double ranges_held = ReadsForPeers::values_per_priority;
	const double share_for_others = is_loading(provider) ? ranges_held / (ranges_held + 1) : 1;
	const double rate = facts_.storage_rates_of(provider).bytes_per_s;
	const double readable = rate * seconds * share_for_others;
	const double each = (rate > 0 ? std::min(uplink_left, readable) : uplink_left) / takers;
	if (each <= 0)
		return 0;
	const double range_s = seconds * rates_.range_bytes / each;
	const double retried_range_s = (range_s + rates_.range_retry_s) / protocol::StoredObjects::ranges_per_provider;
	const double for_a_taker = seconds * rates_.range_bytes / std::max(range_s, retried_range_s);
	const double read_s = rate > 0 ? seconds * rates_.range_bytes / readable : 0;
	const double sent_s = seconds * rates_.range_bytes / uplink_left;
	const double held_s = ReadsForPeers::range_held_s(read_s, sent_s, rates_.first_answer_s, rates_.tick_s) +
		rates_.range_retry_s;
	return std::min(for_a_taker, seconds * ranges_held * rates_.range_bytes / held_s / takers);
}

// The bytes that arrive at a node to which these are offered. The max_providers largest offers count, up to what its
// downlink carries and its storage writes. Which of the nodes it asks is not known here, so each is taken to give a
// share of what it takes, in proportion to its offer, and a load on that node's storage takes that much longer.
double CopyPace::take_in(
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
	if (const double rate = facts_.storage_rates_of(node).bytes_per_s; rate > 0)
		arrived_bytes = std::min(arrived_bytes, rate * seconds);
	const double taken_bytes = std::min(arrived_bytes, missing_bytes);
	for (const auto &[provider, bytes] : offers) {
		const double rate = facts_.storage_rates_of(provider).bytes_per_s;
		const bool delays_its_load = bytes > 0 && rate > 0 && is_loading(provider);
		if (delays_its_load)
			storage_lent_s_[provider] += taken_bytes * bytes / offered_bytes / rate;
	}
	return arrived_bytes;
}

void CopyPace::advance_pull(Pull &pull, const BytesByProvider &bytes_by_provider, double seconds)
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

// While its node catches up on a request, less may come in, so that time says nothing of what is due. While values of
// a request are under way to a node with no weights loaded, it starts no range: that time is not the copy's at all.
void CopyPace::advance_refill(int node, Refill &refill, const BytesByProvider &bytes_by_provider, double seconds)
{
	const bool has_provider = std::ranges::any_of(cluster_.nodes, [&](const SimulatedNode &simulated_node) {
		return can_provide(simulated_node.device.id, node, refill.missing.front());
	});
	if (!has_provider)
		return;
	const bool is_loaded = truth_.loaded_shard(node) != no_shard;
	const double free_s = is_loaded ? seconds : seconds - values_under_way_s_[node];
	refill.took_s += free_s;
	if (refill.copies.is_due())
		return;
	std::vector<Offer> offers;
	for (const auto &[provider, bytes] : bytes_by_provider)
		if (can_refill(provider, node))
			offers.push_back({ .provider = provider, .bytes = bytes });
	const double arrived_bytes = take_in(
		node, offers, common::narrow<size_t>(rates_.max_providers), refill.copies.bytes_not_expected, seconds);
	if (!is_catching_up(node) && free_s > 0)
		refill.copies.advance(arrived_bytes * free_s / seconds, free_s);
}

double CopyPace::storage_lent_s(int node) const
{
	const auto it = storage_lent_s_.find(node);
	return it != storage_lent_s_.end() ? it->second : 0;
}

// ---- what happens to a node

void CopyPace::on_node_arrived(int node)
{
	storage_lent_s_[node] = 0;
	advance();
	drop_pulls_of(node);
}

void CopyPace::on_node_failed(int node)
{
	storage_lent_s_[node] = 0;
	drop_pulls_of(node);
	refills_.erase(node);
}

void CopyPace::start_pull(int node, int shard)
{
	pulls_.push_back({ .node = node,
		.shard = shard,
		.weights = { .total_bytes = rates_.shard_bytes, .bytes_not_expected = rates_.shard_bytes },
		.unheard_s = rates_.spread_s,
		.is_timed = facts_.is_measuring() });
}

void CopyPace::on_weights_stored(int node)
{
	advance();
	for (const Pull &pull : pulls_) {
		if (pull.node != node || !pull.is_timed)
			continue;
		const bool is_comparable = pull.is_first_copy || pull.weights.is_due();
		if (is_comparable)
			measured_.add(measured_so_far(pull));
	}
	drop_pulls_of(node);
	storage_lent_s_[node] = 0;
}

void CopyPace::stop_measuring()
{
	std::erase_if(pulls_, [&](const Pull &pull) { return !cluster_.is_running(pull.node); });
	for (Pull &pull : pulls_)
		pull.is_timed = false;
	refills_.clear();
}

// ---- a pull

bool CopyPace::can_provide(int node, const Pull &pull) const
{
	return node != pull.node && cluster_.is_running(node) &&
		cluster_.nodes[node].storage.shards.contains(pull.shard);
}

// No other running node on the shard has the weights in its storage, and none has a lower id, which would make it the
// one to pull first.
bool CopyPace::is_first_copy(const Pull &pull) const
{
	return std::ranges::none_of(cluster_.nodes, [&](const SimulatedNode &simulated_node) {
		const int other = simulated_node.device.id;
		return other != pull.node && cluster_.is_running(other) && truth_.current_shard(other) == pull.shard &&
			(other < pull.node || simulated_node.storage.shards.contains(pull.shard));
	});
}

int CopyPace::count_pulls_from(int provider) const
{
	return common::narrow<int>(std::ranges::count_if(pulls_, [&](const Pull &pull) {
		return asks_as_first_copy(pull) && !pull.weights.is_due() && can_provide(provider, pull);
	}));
}

// The node whose copy its shard waits for does. So does another that pulls the weights of a shard on which no running
// node has them in its storage, for as long as it may not have heard of that node (ShardPeers::should_pull_first_copy
// goes by what a node has heard): the two share what a provider holds and sends for a first copy.
bool CopyPace::asks_as_first_copy(const Pull &pull) const
{
	if (pull.is_first_copy || pull.unheard_s <= 0)
		return pull.is_first_copy;
	return std::ranges::none_of(cluster_.nodes, [&](const SimulatedNode &simulated_node) {
		const int other = simulated_node.device.id;
		return other != pull.node && cluster_.is_running(other) && truth_.current_shard(other) == pull.shard &&
			simulated_node.storage.shards.contains(pull.shard);
	});
}

const CopyPace::Pull *CopyPace::pull_of(int node) const
{
	const auto it = std::ranges::find(pulls_, node, &Pull::node);
	return it != pulls_.end() ? &*it : nullptr;
}

void CopyPace::drop_pulls_of(int node)
{
	std::erase_if(pulls_, [&](const Pull &pull) { return pull.node == node; });
}

// ---- a storage being refilled

void CopyPace::update_refill(int node)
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
// or lacks something that it did not lack before.
void CopyPace::end_refill_if_over(int node, const std::vector<ValueName> &missing, bool has_first_copy_to_pull)
{
	Refill &refill = refills_.at(node);
	if (refill.power_epoch != cluster_.nodes[node].device.power_epoch || !cluster_.is_running(node)) {
		refills_.erase(node);
		return;
	}
	if (missing == refill.missing && !has_first_copy_to_pull)
		return;
	advance();
	const bool has_more_to_pull = std::ranges::any_of(
		missing, [&](const ValueName &object) { return !std::ranges::contains(refill.objects, object); });
	if (!missing.empty() && !has_first_copy_to_pull && !has_more_to_pull) {
		refill.missing = missing;
		return;
	}
	if (missing.empty() || refill.copies.is_due())
		measured_.add(measured_so_far(node, refill));
	refills_.erase(node);
}

void CopyPace::start_refill(int node, const std::vector<ValueName> &objects)
{
	if (objects.empty() || !cluster_.is_running(node) || !facts_.is_measuring())
		return;
	advance();
	double bytes = 0;
	for (const ValueName &object : objects)
		bytes += bytes_of(object);
	refills_[node] = { .power_epoch = cluster_.nodes[node].device.power_epoch,
		.objects = objects,
		.missing = objects,
		.copies = { .total_bytes = bytes, .bytes_not_expected = bytes } };
}

// What a node still has to pull, in the order of HostedShard::start_pull.
std::vector<ValueName> CopyPace::objects_to_pull(int node) const
{
	const Pull *pull = pull_of(node);
	const StorageContents missing = truth_.missing_objects(node);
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

double CopyPace::bytes_of(const ValueName &object) const
{
	return object.kind == ValueKind::weights ? rates_.shard_bytes : rates_.table_bytes;
}

// If all had come as fast as it could. If the node has that one already, the next that it lacks.
const ValueName &CopyPace::object_expected_now(const Refill &refill) const
{
	double arrived_bytes = refill.copies.total_bytes - refill.copies.bytes_not_expected;
	for (const ValueName &object : refill.objects) {
		arrived_bytes -= bytes_of(object);
		if (arrived_bytes < 0 && std::ranges::contains(refill.missing, object))
			return object;
	}
	return refill.missing.front();
}

bool CopyPace::can_provide(int provider, int taker, const ValueName &object) const
{
	return provider != taker && cluster_.is_running(provider) && cluster_.nodes[provider].storage.holds(object);
}

bool CopyPace::can_refill(int provider, int taker) const
{
	return can_provide(provider, taker, object_expected_now(refills_.at(taker)));
}

int CopyPace::count_refills_from(int provider) const
{
	return common::narrow<int>(std::ranges::count_if(refills_, [&](const auto &entry) {
		const auto &[node, refill] = entry;
		return !refill.copies.is_due() && can_refill(provider, node);
	}));
}

// Its KV cache is more than one step behind a request that should make progress.
bool CopyPace::is_catching_up(int node) const
{
	if (truth_.loaded_shard(node) == no_shard)
		return false;
	return std::ranges::any_of(facts_.requests_to_progress, [&](uint32_t request) {
		return truth_.kv_cache_step(node, request) + 1 <
			truth_.last_produced_step(request, facts_.connected_nodes);
	});
}

}  // namespace simulator
