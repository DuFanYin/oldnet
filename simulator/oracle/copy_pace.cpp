#include "simulator/oracle/copy_pace.h"

#include <algorithm>
#include <ranges>
#include <utility>

#include "common/numbers.h"
#include "common/time.h"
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
		.expected_s = pull.weights.total_expected_s(rates_.first_answer_s),
		.besides_s = rates_.longest_outage_s };
}

MeasuredPart CopyPace::measured_so_far(int node, const Load &load) const
{
	return { .part = RecoveryPart::loaded,
		.node = node,
		.shard = load.shard,
		.ended_at_s = facts_.now_s(),
		.took_s = load.took_s,
		.expected_s = load.read.total_expected_s(0) };
}

MeasuredPart CopyPace::measured_so_far(int node, const Refill &refill) const
{
	return { .part = RecoveryPart::refilled,
		.node = node,
		.shard = truth_.current_shard(node),
		.ended_at_s = facts_.now_s(),
		.took_s = refill.took_s,
		.expected_s = refill.copies.total_expected_s(rates_.first_answer_s),
		.besides_s = rates_.longest_outage_s };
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
	for (const auto &[node, load] : loads_) {
		const MeasuredPart part = measured_so_far(node, load);
		if (load.read.is_due() && part.is_slow())
			slow.push_back(describe(part) + ", and has not all");
	}
	return slow;
}

// ---- what the links and storages carry

void CopyPace::ExpectedTransfer::advance(double arrived, double seconds, double last_ones_s)
{
	expected_s += arrived >= not_expected ? seconds * not_expected / arrived : seconds;
	const double expected_now = std::min(arrived, not_expected);
	last_ones_sum += last_ones_s * expected_now;
	not_expected -= expected_now;
}

// 0: none could come. If it was there sooner than it could come, the storage held some before, and the rate until then
// counts for all of it.
double CopyPace::ExpectedTransfer::total_expected_s(double answer_s) const
{
	const double arrived = total - not_expected;
	if (arrived <= 0)
		return 0;
	return expected_s * total / arrived + objects * (answer_s + last_ones_sum / arrived);
}

void CopyPace::advance()
{
	const Time now = cluster_.env.queue.now;
	at_ = std::exchange(advanced_until_, now);
	double seconds = common::ns_to_s((now - at_).ns());
	if (seconds <= 0 || (pulls_.empty() && loads_.empty() && refills_.empty()))
		return;
	const ResourceShares shares(facts_);
	for (Pull &pull : pulls_)
		pull.misses_others_at = misses_others_on_shard_at(facts_, pull.node);
	// Part by part: each up to the moment at which the next node has heard, or missed, who is on its shard.
	while (seconds > 0) {
		double part = seconds;
		for (const Pull &pull : pulls_) {
			if (pull.unheard_s > 0)
				part = std::min(part, pull.unheard_s);
			if (is_taken_for_further(pull))
				part = std::min(part, common::ns_to_s((pull.misses_others_at - at_).ns()));
		}
		advance_by(shares, part);
		for (Pull &pull : pulls_)
			pull.unheard_s = std::max(pull.unheard_s - part, 0.0);
		seconds -= part;
		at_ += Duration::from_s(part);
	}
}

void CopyPace::advance_by(const ResourceShares &shares, double seconds)
{
	for (Pull &pull : pulls_)
		pull.is_first_copy = is_first_copy(pull);
	for (auto &[node, refill] : refills_)
		advance_refill(shares, node, refill, seconds);
	std::vector<std::vector<double>> offers;  // to each pull
	for (const Pull &pull : pulls_)
		offers.push_back(offers_to(shares, pull));
	for (auto &&[pull, offered] : std::views::zip(pulls_, offers)) {
		if (!pull.is_first_copy || offered.empty() || !cluster_.is_running(pull.node))
			continue;
		pull.took_s += seconds;
		if (pull.weights.is_due())
			continue;
		// What a node writes of a further copy, it writes behind all else, and it starts no range of one while
		// its log lacks something.
		const bool is_further = is_taken_for_further(pull);
		const ResourceShares::TakenRanges taken = is_further && shares.lacked_log_of(pull.node)
			? ResourceShares::TakenRanges{}
			: shares.taken_ranges(pull.node, is_further ? Priority::extra_copy : Priority::background,
				  offered, offered.size());
		pull.weights.advance(seconds * taken.bytes_per_s, seconds, taken.last_ones_s);
	}
	for (auto &[node, load] : loads_)
		if (cluster_.is_running(node))
			advance_load(shares, node, load, seconds);
}

// Bytes a second, of each node that can provide it.
std::vector<double> CopyPace::offers_to(const ResourceShares &shares, const Pull &pull) const
{
	std::vector<double> offers;
	for (const SimulatedNode &simulated_node : cluster_.nodes)
		if (const int provider = simulated_node.device.id; can_provide(provider, pull))
			offers.push_back(is_taken_for_further(pull)
					? shares.range_bytes_per_s(provider, Priority::extra_copy,
						  count_refills_from(provider, pull.node) + 1)
					: shares.range_bytes_per_s(
						  provider, Priority::step, std::max(count_pulls_from(provider), 1)));
	return offers;
}

void CopyPace::advance_load(const ResourceShares &shares, int node, Load &load, double seconds)
{
	load.took_s += seconds;
	if (!load.read.is_due())
		load.read.advance(seconds * shares.storage_share(node, Work::load, Priority::background), seconds);
}

void CopyPace::advance_refill(const ResourceShares &shares, int node, Refill &refill, double seconds)
{
	const bool has_provider = std::ranges::any_of(cluster_.nodes, [&](const SimulatedNode &simulated_node) {
		return can_provide(simulated_node.device.id, node, refill.missing.front());
	});
	if (!has_provider)
		return;
	const bool lacks_log = shares.lacked_log_of(node) != nullptr;
	const bool lacked_log = std::exchange(refill.lacked_log, lacks_log);
	const double free_s = seconds * (2 - lacked_log - lacks_log) / 2;
	refill.took_s += free_s;
	if (refill.copies.is_due() || free_s <= 0)
		return;
	std::vector<double> offers;
	for (const SimulatedNode &simulated_node : cluster_.nodes)
		if (const int provider = simulated_node.device.id; can_refill(provider, node))
			offers.push_back(shares.range_bytes_per_s(
				provider, Priority::extra_copy, std::max(count_refills_from(provider), 1)));
	const ResourceShares::TakenRanges taken = shares.taken_ranges(
		node, Priority::extra_copy, std::move(offers), common::narrow<size_t>(rates_.max_providers));
	refill.copies.advance(free_s * taken.bytes_per_s, free_s, taken.last_ones_s);
}

// ---- what happens to a node

void CopyPace::on_node_arrived(int node)
{
	advance();
	cut_short(node, "its node came to another shard, or started again");
}

void CopyPace::on_node_failed(int node)
{
	advance();
	cut_short(node, "its node was lost");
	if (const auto it = refills_.find(node); it != refills_.end()) {
		measured_.leave_unjudged(RecoveryPart::refilled, "its node was lost");
		refills_.erase(it);
	}
}

void CopyPace::start_pull(int node, int shard)
{
	pulls_.push_back({ .node = node,
		.shard = shard,
		.weights = { .total = rates_.shard_bytes },
		.unheard_s = rates_.spread_s,
		.misses_others_at = misses_others_on_shard_at(facts_, node),
		.is_timed = facts_.is_measuring() });
}

void CopyPace::on_weights_stored(int node)
{
	advance();
	if (const Pull *pull = pull_of(node); pull && pull->is_timed) {
		if (pull->is_first_copy || pull->weights.is_due())
			measured_.add(measured_so_far(*pull));
		else
			measured_.leave_unjudged(RecoveryPart::pulled, "another node on the shard had them first");
	}
	std::erase_if(pulls_, [&](const Pull &pull) { return pull.node == node; });
}

void CopyPace::start_load(int node, int shard, bool has_just_started)
{
	advance();
	const double read_first_s = has_just_started ? requests_read_s(node) : 0;
	loads_[node] = { .shard = shard, .read = { .total = facts_.storage_rates_of(node).load_s + read_first_s } };
}

double CopyPace::requests_read_s(int node) const
{
	uint64_t values = 0, bytes = 0;
	for (const auto &[log, by_name] : cluster_.nodes[node].storage.logs) {
		if (!is_header_log(log) || !truth_.is_open_on(node, cluster_.env.number_in_run(log.request)))
			continue;
		values += by_name.size();
		for (const auto &[name, value] : by_name)
			bytes += value->size();
	}
	return values > 0 ? common::ns_to_s(cluster_.env.devices.at(node).storage.duration_ns(values, bytes)) : 0;
}

void CopyPace::on_loaded(int node)
{
	advance();
	if (const auto it = loads_.find(node); it != loads_.end()) {
		measured_.add(measured_so_far(node, it->second));
		loads_.erase(it);
	}
}

void CopyPace::stop_measuring()
{
	const std::string reason = "the nodes no longer all reach each other, or cannot compute a request";
	std::erase_if(pulls_, [&](const Pull &pull) { return !cluster_.is_running(pull.node); });
	for (Pull &pull : pulls_)
		if (std::exchange(pull.is_timed, false))
			measured_.leave_unjudged(RecoveryPart::pulled, reason);
	for ([[maybe_unused]] const auto &load : loads_)
		measured_.leave_unjudged(RecoveryPart::loaded, reason);
	loads_.clear();
	for ([[maybe_unused]] const auto &refill : refills_)
		measured_.leave_unjudged(RecoveryPart::refilled, reason);
	refills_.clear();
}

// ---- a pull

bool CopyPace::can_provide(int node, const Pull &pull) const
{
	return node != pull.node && cluster_.is_running(node) &&
		cluster_.nodes[node].storage.shards.contains(pull.shard);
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
	if (is_taken_for_further(pull))
		return false;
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

void CopyPace::cut_short(int node, const std::string &reason)
{
	if (const Pull *pull = pull_of(node); pull && pull->is_timed)
		measured_.cut_short(measured_so_far(*pull), reason);
	std::erase_if(pulls_, [&](const Pull &pull) { return pull.node == node; });
	if (const auto it = loads_.find(node); it != loads_.end()) {
		measured_.cut_short(measured_so_far(node, it->second), reason);
		loads_.erase(it);
	}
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
		measured_.leave_unjudged(RecoveryPart::refilled, "its node was lost");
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
	else
		measured_.leave_unjudged(RecoveryPart::refilled, "it got more to pull, before it could have had all");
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
		.copies = { .total = bytes, .objects = common::narrow<int>(objects.size()) },
		.lacked_log = ResourceShares(facts_).lacked_log_of(node) != nullptr };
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
	double arrived_bytes = refill.copies.total - refill.copies.not_expected;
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

int CopyPace::count_refills_from(int provider, int besides) const
{
	return common::narrow<int>(std::ranges::count_if(refills_, [&](const auto &entry) {
		const auto &[node, refill] = entry;
		return node != besides && !refill.copies.is_due() && can_refill(provider, node);
	}));
}

}  // namespace simulator
