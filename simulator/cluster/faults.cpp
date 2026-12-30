#include <algorithm>
#include <cmath>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "common/parse_number.h"
#include "common/time.h"
#include "simulator/cluster/faults.h"

using namespace protocol;

namespace simulator {

namespace {

using LossKind = SimulatedCluster::LossKind;

// ---- a parsed fault

struct FaultTargets {
	std::set<int> named;
	std::set<int> shards;         // sQ: the nodes then on these shards
	int drawn = 0;                // ~K: how many nodes are drawn
	std::set<std::string> aimed;  // self, mate, mates, holder, holders
	bool is_all_named() const { return shards.empty() && drawn == 0 && aimed.empty(); }
	bool is_empty() const { return named.empty() && is_all_named(); }
};

struct FaultSides {
	FaultTargets first = {};   // NODES, or the first SET of a cut
	FaultTargets second = {};  // of a cut (none: everything else)
};

struct FaultMoment {
	DecisionPoint point;
	int nth = 1;  // which occurrence, from 1
};

// Times in seconds, from the start of the run or from the moment.
struct FaultInterval {
	std::optional<FaultMoment> moment = {};
	double begins_s = 0;
	std::optional<double> ends_s = {};
};

struct Fault {
	std::string spec;
	enum Kind { killrand, kill, restart, wipe, stop, freeze, corrupt, hang, forget, unread, cut, oneway };
	Kind kind = kill;
	FaultSides sides = {};
	FaultInterval when = {};
	bool is_feasible_only = false;  // NODES/feasible

	bool is_cut() const { return kind == cut || kind == oneway; }
	// The node is off or stopped until the fault ends.
	bool is_absence() const { return kind == restart || kind == wipe || kind == stop || kind == freeze; }
	// An absence must have an end, a cut may have one, no other fault has one.
	bool has_a_valid_end() const { return is_cut() || when.ends_s.has_value() == is_absence(); }
	LossKind loss() const
	{
		switch (kind) {
		case wipe:
		case unread:
			return LossKind::storage;
		case restart:
			return LossKind::memory;
		case killrand:
		case kill:
		case stop:
		case freeze:
		case corrupt:
		case hang:
		case forget:
		case cut:
		case oneway:
			break;
		}
		return LossKind::node;
	}
};

// ---- parsing (nullopt, an error: not a valid fault)

template <class Number> struct NumberPair {
	Number first{};
	Number last{};
};
template <class Number> std::optional<NumberPair<Number>> number_pair(const std::string &text)
{
	// A dash may be part of a number (1e-3), so each dash is tried.
	for (size_t dash = text.find('-'); dash != std::string::npos; dash = text.find('-', dash + 1)) {
		const std::optional<Number> first = common::parse_number<Number>(text.substr(0, dash));
		const std::optional<Number> last = common::parse_number<Number>(text.substr(dash + 1));
		if (first && last)
			return NumberPair<Number>{ .first = *first, .last = *last };
	}
	return std::nullopt;
}

// Whether nodes can be named so by this moment (faults.h).
bool is_name_at(const FaultMoment &moment, std::string_view name)
{
	if (name == "self")
		return moment.point.is_of_a_node();
	return name == "mate" || name == "mates" || name == "holder" || name == "holders";
}

// Adds one item of a SET to the targets. False: the item is not valid.
bool add_item(const SimulatedCluster &cluster, const std::string &item, const std::optional<FaultMoment> &moment,
	FaultTargets &targets)
{
	const int first_requester = cluster.env.layout.N;
	if (moment && is_name_at(*moment, item)) {
		targets.aimed.insert(item);
		return true;
	}
	if (item == "r") {
		for (int i = 0; i < cluster.requesters.size(); i++)
			targets.named.insert(first_requester + i);
		return true;
	}
	if (const std::optional<NumberPair<int>> range = number_pair<int>(item)) {
		for (int node = range->first; node <= range->last; node++)
			targets.named.insert(node);
		return range->first <= range->last;
	}
	if (const std::optional<int> node = common::parse_number<int>(item)) {
		targets.named.insert(*node);
		return true;
	}

	const std::optional<int> number = item.empty() ? std::nullopt : common::parse_number<int>(item.substr(1));
	if (!number)
		return false;
	const bool are_some_drawn = targets.drawn > 0;
	switch (item[0]) {
	case 's':
		targets.shards.insert(*number);
		return *number >= 0 && *number < cluster.env.layout.S;
	case '~':
		targets.drawn = *number;
		// A set has at most one ~K.
		return *number > 0 && !are_some_drawn;
	case 'r':
		targets.named.insert(first_requester + *number);
		return *number >= 0;
	default:
		return false;
	}
}

std::optional<FaultTargets> parse_set(
	const SimulatedCluster &cluster, const std::string &text, const std::optional<FaultMoment> &moment)
{
	FaultTargets targets;
	for (size_t begin = 0; begin <= text.size();) {
		const size_t end = std::min(text.find(',', begin), text.size());
		if (!add_item(cluster, text.substr(begin, end - begin), moment, targets))
			return std::nullopt;
		begin = end + 1;
	}
	const auto is_endpoint = [&](int endpoint) { return cluster.network.is_endpoint(endpoint); };
	const bool are_all_there = std::all_of(targets.named.begin(), targets.named.end(), is_endpoint);
	return are_all_there && !targets.is_empty() ? std::optional(targets) : std::nullopt;
}

// "after-leave" or "after-leave#2".
std::optional<FaultMoment> parse_moment(const std::string &text)
{
	const size_t separator = text.find('#');
	const std::optional<DecisionPoint> point = Moment::parse_moment_name(text.substr(0, separator));
	const std::optional<int> nth =
		separator == std::string::npos ? 1 : common::parse_number<int>(text.substr(separator + 1));
	if (!point || !nth || *nth < 1)
		return std::nullopt;
	return FaultMoment{ .point = *point, .nth = *nth };
}

// T or T1-T2.
std::optional<FaultInterval> parse_times(const std::string &text)
{
	FaultInterval interval;
	if (const std::optional<double> begins_s = common::parse_number<double>(text)) {
		interval.begins_s = *begins_s;
	} else if (const std::optional<NumberPair<double>> times = number_pair<double>(text)) {
		interval.begins_s = times->first;
		interval.ends_s = times->last;
	} else {
		return std::nullopt;
	}
	const bool is_in_order = !interval.ends_s || *interval.ends_s > interval.begins_s;
	return interval.begins_s >= 0 && is_in_order ? std::optional(interval) : std::nullopt;
}

std::optional<FaultInterval> parse_when(const std::string &text)
{
	const bool is_aimed = text.starts_with("before-") || text.starts_with("after-");
	if (!is_aimed)
		return parse_times(text);
	const size_t separator = text.find('+');
	const std::optional<FaultMoment> moment = parse_moment(text.substr(0, separator));
	std::optional<FaultInterval> interval =
		separator == std::string::npos ? FaultInterval{} : parse_times(text.substr(separator + 1));
	if (!moment || !interval)
		return std::nullopt;
	interval->moment = moment;
	return interval;
}

// SET or SET|SET.
std::optional<FaultSides> parse_cut_sides(const SimulatedCluster &cluster, const std::string &text,
	const std::optional<FaultMoment> &moment, bool needs_second)
{
	const size_t separator = text.find('|');
	const bool has_second = separator != std::string::npos;
	if (needs_second && !has_second)
		return std::nullopt;
	const std::optional<FaultTargets> first = parse_set(cluster, text.substr(0, separator), moment);
	const std::optional<FaultTargets> second =
		has_second ? parse_set(cluster, text.substr(separator + 1), moment) : FaultTargets{};
	if (!first || !second)
		return std::nullopt;
	return FaultSides{ .first = *first, .second = *second };
}

std::optional<FaultSides> parse_nodes(const SimulatedCluster &cluster, const std::string &text,
	const std::optional<FaultMoment> &moment, bool may_be_requesters)
{
	const std::optional<FaultTargets> nodes = parse_set(cluster, text, moment);
	if (!nodes)
		return std::nullopt;
	const bool names_per_requester = !nodes->named.empty() && *nodes->named.rbegin() >= cluster.env.layout.N;
	if (names_per_requester && !may_be_requesters)
		return std::nullopt;
	return FaultSides{ .first = *nodes };
}

// Of killrand.
std::optional<FaultSides> parse_share(const SimulatedCluster &cluster, const std::string &text)
{
	const std::optional<double> share = common::parse_number<double>(text);
	if (!share || *share < 0 || *share > 1)
		return std::nullopt;
	FaultSides sides;
	sides.first.drawn = static_cast<int>(std::lround(*share * cluster.env.layout.N));
	return sides;
}

std::optional<FaultSides> parse_whom(const SimulatedCluster &cluster, Fault::Kind kind, const std::string &text,
	const std::optional<FaultMoment> &moment)
{
	switch (kind) {
	case Fault::killrand:
		return parse_share(cluster, text);
	case Fault::cut:
	case Fault::oneway:
		return parse_cut_sides(cluster, text, moment, kind == Fault::oneway);
	case Fault::kill:
	case Fault::restart:
	case Fault::wipe:
	case Fault::stop:
	case Fault::freeze:
	case Fault::corrupt:
	case Fault::hang:
	case Fault::forget:
	case Fault::unread:
		break;
	}
	return parse_nodes(cluster, text, moment, kind == Fault::kill || kind == Fault::stop);
}

const char *describe_whom(Fault::Kind kind)
{
	switch (kind) {
	case Fault::killrand:
		return "a share of the nodes, 0 to 1";
	case Fault::cut:
		return "SET or SET|SET of this run's nodes and requesters";
	case Fault::oneway:
		return "SET|SET of this run's nodes and requesters";
	case Fault::kill:
	case Fault::stop:
		return "a SET of this run's nodes and requesters";
	case Fault::restart:
	case Fault::wipe:
	case Fault::freeze:
	case Fault::corrupt:
	case Fault::hang:
	case Fault::forget:
	case Fault::unread:
		break;
	}
	return "a SET of this run's nodes";
}

std::optional<Fault::Kind> find_kind(std::string_view name)
{
	static constexpr std::pair<std::string_view, Fault::Kind> kinds[] = {
		{ "killrand", Fault::killrand },
		{ "kill", Fault::kill },
		{ "restart", Fault::restart },
		{ "wipe", Fault::wipe },
		{ "stop", Fault::stop },
		{ "freeze", Fault::freeze },
		{ "corrupt", Fault::corrupt },
		{ "hang", Fault::hang },
		{ "forget", Fault::forget },
		{ "unread", Fault::unread },
		{ "cut", Fault::cut },
		{ "oneway", Fault::oneway },
	};
	for (const auto &[kind_name, kind] : kinds)
		if (kind_name == name)
			return kind;
	return std::nullopt;
}

[[nodiscard]] std::expected<Fault, std::string> parse_fault(const SimulatedCluster &cluster, const std::string &spec)
{
	const size_t at = spec.rfind('@');
	if (at == std::string::npos)
		return std::unexpected("no @WHEN");
	const std::optional<FaultInterval> when = parse_when(spec.substr(at + 1));
	const std::string what = spec.substr(0, at);
	const size_t colon = what.find(':');
	const std::string kind_name = what.substr(0, colon);
	const std::optional<Fault::Kind> kind = find_kind(kind_name);
	if (!kind)
		return std::unexpected(std::format("\"{}\" is not a kind of fault", kind_name));
	if (!when)
		return std::unexpected(
			std::format("\"{}\" is not T, T1-T2 with T2 later, or a moment", spec.substr(at + 1)));

	std::string whom = colon != std::string::npos ? what.substr(colon + 1) : "";
	const bool is_feasible_only = whom.ends_with("/feasible");
	if (is_feasible_only)
		whom.erase(whom.rfind('/'));
	const std::optional<FaultSides> sides = parse_whom(cluster, *kind, whom, when->moment);
	if (!sides)
		return std::unexpected(std::format("\"{}\" is not {}", whom, describe_whom(*kind)));

	Fault fault{
		.spec = spec, .kind = *kind, .sides = *sides, .when = *when, .is_feasible_only = is_feasible_only
	};
	if (!fault.has_a_valid_end())
		return std::unexpected(
			std::format("{} {}", kind_name, fault.is_absence() ? "needs an end (T1-T2)" : "has no end"));
	return fault;
}

// ---- resolving the targets when a fault falls

// Only nodes that are not off.
template <class Matches> std::vector<int> nodes_that(const SimulatedCluster &cluster, Matches &&matches)
{
	std::vector<int> nodes;
	for (const SimulatedNode &node : cluster.nodes)
		if (node.device.power != Power::off && matches(node))
			nodes.push_back(node.device.id);
	return nodes;
}

bool is_on_shard(const SimulatedNode &node, int shard)
{
	return node.device.node && node.device.node->current_shard() == shard;
}

// name: self, mate, mates, holder or holders.
std::vector<int> resolve_aimed(SimulatedCluster &cluster, const std::string &name, const Moment &moment)
{
	if (name == "self")
		return { moment.node };
	const bool are_shard_peers = name.starts_with("mate");
	std::vector<int> nodes = nodes_that(cluster, [&](const SimulatedNode &node) {
		if (node.device.id == moment.node)
			return false;
		return are_shard_peers ? is_on_shard(node, moment.shard)
				       : node.storage.shards.contains(moment.shard_to_read);
	});
	const bool is_one_of_them = name == "mate" || name == "holder";
	if (is_one_of_them && !nodes.empty())
		return { nodes[cluster.rng_fault.next() % nodes.size()] };
	return nodes;
}

struct ResolvedTargets {
	std::set<int> named;   // for ~K, those drawn
	std::set<int> struck;  // of these, all but those spared
};

// With spared_loss, an endpoint is struck only if the cluster can lose it along with those struck before it.
ResolvedTargets resolve_targets(SimulatedCluster &cluster, const FaultTargets &targets, const Moment &moment,
	std::optional<LossKind> spared_loss)
{
	ResolvedTargets resolved;
	std::set<int> &struck = resolved.struck;
	const auto add = [&](int endpoint) {
		resolved.named.insert(endpoint);
		const bool is_new = struck.insert(endpoint).second;
		if (is_new && spared_loss && !cluster.can_lose(struck, *spared_loss))
			struck.erase(endpoint);
	};
	for (int endpoint : targets.named)
		add(endpoint);
	for (int shard : targets.shards)
		for (int node :
			nodes_that(cluster, [&](const SimulatedNode &node) { return is_on_shard(node, shard); }))
			add(node);

	if (!targets.aimed.empty()) {
		Moment aimed_from = moment;
		if (moment.shard == no_shard) {
			const int drawn = below(cluster.rng_fault.next(), cluster.env.layout.S);
			aimed_from.shard = drawn;
			if (moment.shard_to_read == no_shard)
				aimed_from.shard_to_read = drawn;
		}
		for (const std::string &name : targets.aimed)
			for (int node : resolve_aimed(cluster, name, aimed_from))
				add(node);
	}

	std::vector<int> others =
		nodes_that(cluster, [&](const SimulatedNode &node) { return !struck.contains(node.device.id); });
	const size_t target_count = struck.size() + common::narrow<size_t>(targets.drawn);
	while (struck.size() < target_count && !others.empty()) {
		const size_t drawn = cluster.rng_fault.next() % others.size();
		add(others[drawn]);
		others.erase(others.begin() + common::narrow<std::ptrdiff_t>(drawn));
	}
	return resolved;
}

// ---- applying a fault

// Kept from the beginning of a fault to its end.
struct StruckEndpoints {
	std::set<int> first_side;
	std::set<int> second_side;
	std::optional<int> cut;  // its id
};

void begin_cut(SimulatedCluster &cluster, const Fault &fault, StruckEndpoints &struck)
{
	const std::set<int> &first_side = struck.first_side;
	const std::set<int> &second_side = struck.second_side;
	std::set<int> on_the_second_alone;
	std::set_difference(second_side.begin(), second_side.end(), first_side.begin(), first_side.end(),
		std::inserter(on_the_second_alone, on_the_second_alone.end()));
	const bool is_from_the_rest = fault.sides.second.is_empty();
	const bool strikes_nobody = first_side.empty() || (!is_from_the_rest && on_the_second_alone.empty());
	if (strikes_nobody)
		return;
	// If all endpoints were named, one named on both sides stays on both. If some were resolved only now, one on
	// both sides counts on the first side alone.
	const bool are_all_named = fault.sides.first.is_all_named() && fault.sides.second.is_all_named();
	const CutOptions options{ .is_oneway = fault.kind == Fault::oneway, .is_permanent = !fault.when.ends_s };
	struck.cut = cluster.add_cut(first_side, are_all_named ? second_side : on_the_second_alone, options);
}

void begin_fault(SimulatedCluster &cluster, const Fault &fault, StruckEndpoints &struck)
{
	if (fault.is_cut()) {
		begin_cut(cluster, fault, struck);
		return;
	}
	for (int endpoint : struck.first_side) {
		switch (fault.kind) {
		case Fault::killrand:
		case Fault::kill:
			cluster.power_off(endpoint);
			break;
		case Fault::restart:
			cluster.power_off_to_restart(endpoint);
			break;
		case Fault::wipe:
			cluster.power_off_to_restart(endpoint);
			cluster.wipe_storage(endpoint);
			break;
		case Fault::stop:
			cluster.stop(endpoint);
			break;
		case Fault::freeze:
			cluster.freeze(endpoint);
			break;
		case Fault::corrupt:
			cluster.corrupt_node(endpoint);
			break;
		case Fault::hang:
			cluster.hang_node(endpoint);
			break;
		case Fault::forget:
			cluster.lose_logs(endpoint);
			break;
		case Fault::unread:
			cluster.nodes[endpoint].storage.fail_next_log_read();
			break;
		case Fault::cut:
		case Fault::oneway:
			break;
		}
	}
}

void end_fault(SimulatedCluster &cluster, const Fault &fault, const StruckEndpoints &struck)
{
	if (struck.cut)
		cluster.remove_cut(*struck.cut);
	if (!fault.is_absence())
		return;
	for (int endpoint : struck.first_side) {
		if (fault.kind == Fault::restart)
			cluster.restart(endpoint);
		else if (fault.kind == Fault::wipe)
			cluster.restart_wiped(endpoint);
		else
			cluster.resume(endpoint);
	}
}

// The times of the fault count from `from`.
void put_on_queue(SimulatedCluster *cluster, const Fault &fault, Time from, const Moment &moment)
{
	const auto struck = std::make_shared<StruckEndpoints>();
	const auto at = [&](double seconds, std::function<void()> then) {
		const Time due = from + Duration::from_s(seconds);
		cluster->last_fault_at = std::max(cluster->last_fault_at, due);
		cluster->env.queue.call_at(due, std::move(then));
	};
	at(fault.when.begins_s, [=] {
		// Both sides may draw at random. The first side must draw first, or the same seed gives another run.
		const std::optional<LossKind> spared_loss =
			fault.is_feasible_only ? std::optional(fault.loss()) : std::nullopt;
		const ResolvedTargets first_side = resolve_targets(*cluster, fault.sides.first, moment, spared_loss);
		struck->first_side = first_side.struck;
		struck->second_side = resolve_targets(*cluster, fault.sides.second, moment, std::nullopt).struck;
		if (cluster->on_fault)
			cluster->on_fault(
				{ .spec = fault.spec, .named = first_side.named, .struck = first_side.struck });
		begin_fault(*cluster, fault, *struck);
	});
	if (fault.when.ends_s)
		at(*fault.when.ends_s, [=] { end_fault(*cluster, fault, *struck); });
}

}  // namespace

std::expected<void, std::string> schedule_fault(SimulatedCluster *cluster, const std::string &spec)
{
	const std::expected<Fault, std::string> fault = parse_fault(*cluster, spec);
	if (!fault)
		return std::unexpected(fault.error());
	const std::optional<FaultMoment> &aimed_at = fault->when.moment;
	if (!aimed_at) {
		put_on_queue(cluster, *fault, Time{}, Moment{});
		return {};
	}
	const auto falls = [cluster, fault = *fault](const Moment &moment) {
		put_on_queue(cluster, fault, cluster->env.queue.now, moment);
	};
	cluster->moments.call_at_moment(aimed_at->point, aimed_at->nth, falls);
	return {};
}

}  // namespace simulator
