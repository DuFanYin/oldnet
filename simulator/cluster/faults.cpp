// The faults of a run (faults.h has their syntax): a spec is parsed, its targets are chosen when it falls, and it is
// applied.
#include <algorithm>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/number.h"
#include "simulator/cluster/faults.h"

using namespace protocol;

namespace simulator {

namespace {

using LossKind = SimulatedCluster::LossKind;

// ---- a parsed fault

// The endpoints a fault strikes: those it names, and those that are chosen when it falls.
struct FaultTargets {
	std::set<int> named;
	std::set<int> shards;         // sQ: the nodes then on these shards
	int drawn = 0;                // ~K: how many nodes are drawn
	std::set<std::string> aimed;  // self, mate, mates, holder, holders
	// Nothing is chosen when it falls.
	bool is_all_named() const { return shards.empty() && drawn == 0 && aimed.empty(); }
	bool is_empty() const { return named.empty() && is_all_named(); }
};

// Times in seconds, from the start of the run or from a moment.
struct FaultInterval {
	std::optional<DecisionPoint> moment;
	int nth = 1;  // which occurrence of the moment, from 1
	double begins_s = 0;
	double ends_s = -1;
	bool has_end = false;  // an end was given
};

struct Fault {
	std::string spec;
	enum Kind { killrand, kill, restart, wipe, stop, freeze, corrupt, hang, forget, unread, cut, oneway };
	Kind kind = kill;
	FaultTargets first_side = {};   // the targets
	FaultTargets second_side = {};  // a cut: the other side (none: everything else)
	FaultInterval when = {};
	bool is_feasible_only = false;  // NODES/feasible

	bool is_cut() const { return kind == cut || kind == oneway; }
	// A node's fault that lasts: the node is off or stopped until its end.
	bool is_absence() const { return kind == restart || kind == wipe || kind == stop || kind == freeze; }
	// An absence must have an end. A cut may have one (none: the cut is permanent). No other fault has one.
	bool has_a_valid_end() const { return is_cut() || when.has_end == is_absence(); }
	// What a struck node loses, as can_lose() asks: itself, or, if it comes back, its storage or what it had not
	// written yet.
	LossKind loss() const
	{
		switch (kind) {
		case wipe:
		case unread:
			return LossKind::storage;
		case restart:
			return LossKind::memory;
		default:
			return LossKind::node;
		}
	}
};

// ---- parsing (nullopt, false, an error: not a valid fault)

template <class Number> struct NumberPair {
	Number first{};
	Number last{};
};
// Two numbers with a dash between them, and nothing else.
template <class Number> std::optional<NumberPair<Number>> number_pair(const std::string &text)
{
	// A dash may be part of a number (1e-3), so each dash is tried.
	for (size_t dash = text.find('-'); dash != std::string::npos; dash = text.find('-', dash + 1)) {
		const std::optional<Number> first = protocol::parse_number<Number>(text.substr(0, dash));
		const std::optional<Number> last = protocol::parse_number<Number>(text.substr(dash + 1));
		if (first && last)
			return NumberPair<Number>{ .first = *first, .last = *last };
	}
	return std::nullopt;
}

// Parses one item of a set into `targets`. moment: what the fault is aimed at, for the names that need a moment.
bool parse_item(const SimulatedCluster &cluster, const std::string &item, const std::optional<DecisionPoint> &moment,
	FaultTargets &targets)
{
	static const std::set<std::string> aimed_names{ "mate", "mates", "holder", "holders" };
	const int first_requester = cluster.env.layout.N;
	if (moment && (aimed_names.contains(item) || (item == "self" && moment->is_of_a_node()))) {
		targets.aimed.insert(item);
		return true;
	}
	if (item == "r") {
		for (size_t i = 0; i < cluster.requesters.size(); i++)
			targets.named.insert(first_requester + (int)i);
		return true;
	}
	if (const std::optional<NumberPair<int>> range = number_pair<int>(item)) {
		for (int node = range->first; node <= range->last; node++)
			targets.named.insert(node);
		return range->first <= range->last;
	}
	if (const std::optional<int> node = protocol::parse_number<int>(item)) {
		targets.named.insert(*node);
		return true;
	}

	const std::optional<int> number = item.empty() ? std::nullopt : protocol::parse_number<int>(item.substr(1));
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

std::optional<FaultTargets> parse_whom(
	const SimulatedCluster &cluster, const std::string &text, const std::optional<DecisionPoint> &moment)
{
	FaultTargets targets;
	for (size_t begin = 0; begin <= text.size();) {
		const size_t end = std::min(text.find(',', begin), text.size());
		if (!parse_item(cluster, text.substr(begin, end - begin), moment, targets))
			return std::nullopt;
		begin = end + 1;
	}
	const auto is_endpoint = [&](int endpoint) { return cluster.network.is_endpoint(endpoint); };
	const bool are_all_there = std::all_of(targets.named.begin(), targets.named.end(), is_endpoint);
	return are_all_there && !targets.is_empty() ? std::optional(targets) : std::nullopt;
}

// Parses "after-leave" or "after-leave#2".
bool parse_moment(const std::string &text, FaultInterval &interval)
{
	const size_t count = text.find('#');
	interval.moment = Moment::parse_moment_name(text.substr(0, count));
	if (!interval.moment)
		return false;
	if (count == std::string::npos)
		return true;
	const std::optional<int> nth = protocol::parse_number<int>(text.substr(count + 1));
	interval.nth = nth.value_or(0);
	return interval.nth >= 1;
}

// Parses SECONDS or SECONDS-SECONDS. Neither may be negative, and the second must be the later one.
bool parse_times(const std::string &text, FaultInterval &interval)
{
	if (const std::optional<double> begins_s = protocol::parse_number<double>(text)) {
		interval.begins_s = *begins_s;
		return interval.begins_s >= 0;
	}
	const std::optional<NumberPair<double>> times = number_pair<double>(text);
	if (!times)
		return false;
	interval.begins_s = times->first;
	interval.ends_s = times->last;
	interval.has_end = true;
	return interval.begins_s >= 0 && interval.ends_s > interval.begins_s;
}

std::optional<FaultInterval> parse_when(const std::string &text)
{
	FaultInterval interval;
	std::string times = text;
	const bool is_aimed = text.starts_with("before-") || text.starts_with("after-");
	if (is_aimed) {
		const size_t separator = text.find('+');
		if (!parse_moment(text.substr(0, separator), interval))
			return std::nullopt;
		if (separator == std::string::npos)
			return interval;
		times = text.substr(separator + 1);
	}
	return parse_times(times, interval) ? std::optional(interval) : std::nullopt;
}

// Parses the two sides of a cut: SET or SET|SET.
bool parse_sides(const SimulatedCluster &cluster, const std::string &text, Fault &fault)
{
	const std::optional<DecisionPoint> &moment = fault.when.moment;
	const size_t separator = text.find('|');
	const std::optional<FaultTargets> first_side = parse_whom(cluster, text.substr(0, separator), moment);
	if (!first_side)
		return false;
	fault.first_side = *first_side;
	if (separator == std::string::npos)
		return fault.kind != Fault::oneway;
	const std::optional<FaultTargets> second_side = parse_whom(cluster, text.substr(separator + 1), moment);
	if (!second_side)
		return false;
	fault.second_side = *second_side;
	return true;
}

// Parses the targets of a fault of nodes. Only kill and stop may name requesters.
bool parse_nodes(const SimulatedCluster &cluster, const std::string &text, Fault &fault)
{
	const std::optional<FaultTargets> nodes = parse_whom(cluster, text, fault.when.moment);
	if (!nodes)
		return false;
	fault.first_side = *nodes;
	const bool names_a_requester = !nodes->named.empty() && *nodes->named.rbegin() >= cluster.env.layout.N;
	const bool may_be_a_requesters = fault.kind == Fault::kill || fault.kind == Fault::stop;
	return !names_a_requester || may_be_a_requesters;
}

// Parses the share of the nodes that killrand draws, 0 to 1.
bool parse_share(const SimulatedCluster &cluster, const std::string &text, Fault &fault)
{
	const std::optional<double> share = protocol::parse_number<double>(text);
	if (!share || *share < 0 || *share > 1)
		return false;
	fault.first_side.drawn = (int)(*share * cluster.env.layout.N + 0.5);
	return true;
}

// What WHOM is for a fault of this kind.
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
	default:
		return "a SET of this run's nodes";
	}
}

// Parses KIND:WHOM@WHEN. The error says which part is wrong.
std::expected<Fault, std::string> parse_fault(const SimulatedCluster &cluster, const std::string &spec)
{
	static const std::map<std::string, Fault::Kind> kinds = {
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
	const size_t at = spec.rfind('@');
	if (at == std::string::npos)
		return std::unexpected("no @WHEN");
	const std::optional<FaultInterval> when = parse_when(spec.substr(at + 1));
	const std::string what = spec.substr(0, at);
	const size_t colon = what.find(':');
	const auto kind = kinds.find(what.substr(0, colon));
	if (kind == kinds.end())
		return std::unexpected(std::format("\"{}\" is not a kind of fault", what.substr(0, colon)));
	if (!when)
		return std::unexpected(
			std::format("\"{}\" is not T, T1-T2 with T2 later, or a moment", spec.substr(at + 1)));

	Fault fault{ .spec = spec, .kind = kind->second, .when = *when };
	std::string whom = colon != std::string::npos ? what.substr(colon + 1) : "";
	fault.is_feasible_only = whom.ends_with("/feasible");
	if (fault.is_feasible_only)
		whom.erase(whom.rfind('/'));

	bool is_read = false;
	if (fault.kind == Fault::killrand)
		is_read = parse_share(cluster, whom, fault);
	else if (fault.is_cut())
		is_read = parse_sides(cluster, whom, fault);
	else
		is_read = parse_nodes(cluster, whom, fault);
	if (!is_read)
		return std::unexpected(std::format("\"{}\" is not {}", whom, describe_whom(fault.kind)));
	if (!fault.has_a_valid_end())
		return std::unexpected(
			std::format("{} {}", kind->first, fault.is_absence() ? "needs an end (T1-T2)" : "has no end"));
	return fault;
}

// ---- choosing the targets when a fault falls

// The nodes that are not off and satisfy `is`.
template <class Matches> std::vector<int> nodes_that(const SimulatedCluster &cluster, Matches &&matches)
{
	std::vector<int> nodes;
	for (const SimulatedNode &node : cluster.nodes)
		if (node.device.power != Power::off && matches(node))
			nodes.push_back(node.device.id);
	return nodes;
}

// A node that has not started yet is on no shard.
bool is_on_shard(const SimulatedNode &node, int shard)
{
	return node.device.node && node.device.node->current_shard() == shard;
}

// The nodes that self, mate, mates, holder or holders (faults.h) name at this moment.
std::vector<int> aimed_at(SimulatedCluster &cluster, const std::string &name, const Moment &moment)
{
	if (name == "self")
		return { moment.node };
	const bool are_shard_peers = name.starts_with("mate");
	const std::vector<int> nodes = nodes_that(cluster, [&](const SimulatedNode &node) {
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

// What a side of a fault comes to when the fault falls.
struct Chosen {
	std::set<int> named;   // the endpoints it names then, and for ~K those drawn
	std::set<int> struck;  // of these, all but those spared
};

// The endpoints a fault strikes. With `spared_loss`, an endpoint is struck only if the cluster can lose it along with
// those struck before it.
Chosen choose(SimulatedCluster &cluster, const FaultTargets &targets, const Moment &moment,
	std::optional<LossKind> spared_loss)
{
	Chosen chosen;
	std::set<int> &struck = chosen.struck;
	const auto add = [&](int endpoint) {
		chosen.named.insert(endpoint);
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
		// A moment that belongs to no shard is given a random one.
		if (moment.shard == no_shard) {
			const int drawn = (int)(cluster.rng_fault.next() % (uint64_t)cluster.env.layout.S);
			aimed_from.shard = drawn;
			if (moment.shard_to_read == no_shard)
				aimed_from.shard_to_read = drawn;
		}
		for (const std::string &name : targets.aimed)
			for (int node : aimed_at(cluster, name, aimed_from))
				add(node);
	}

	std::vector<int> others =
		nodes_that(cluster, [&](const SimulatedNode &node) { return !struck.contains(node.device.id); });
	const size_t target_count = struck.size() + (size_t)targets.drawn;
	while (struck.size() < target_count && !others.empty()) {
		const size_t drawn = cluster.rng_fault.next() % others.size();
		add(others[drawn]);
		others.erase(others.begin() + (std::ptrdiff_t)drawn);
	}
	return chosen;
}

// ---- applying a fault

// The endpoints a fault struck, kept from its beginning to its end.
struct StruckEndpoints {
	std::set<int> first_side;
	std::set<int> second_side;
	std::optional<int> cut;  // the id of the cut it made
};

void begin_cut(SimulatedCluster &cluster, const Fault &fault, StruckEndpoints &struck)
{
	const std::set<int> &first_side = struck.first_side, &second_side = struck.second_side;
	std::set<int> on_the_second_alone;
	std::set_difference(second_side.begin(), second_side.end(), first_side.begin(), first_side.end(),
		std::inserter(on_the_second_alone, on_the_second_alone.end()));
	const bool is_from_the_rest = fault.second_side.is_empty();
	const bool strikes_nobody = first_side.empty() || (!is_from_the_rest && on_the_second_alone.empty());
	// No endpoint matched: there is nothing to cut.
	if (strikes_nobody)
		return;
	// If all endpoints were named, one named on both sides stays on both. If some were chosen only now, one on both
	// sides counts on the first side alone.
	const bool are_all_named = fault.first_side.is_all_named() && fault.second_side.is_all_named();
	const CutOptions options{ .is_oneway = fault.kind == Fault::oneway, .is_permanent = !fault.when.has_end };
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
		// These three break a node without telling it. The run's checks must report them.
		case Fault::corrupt:
			cluster.corrupt_node(endpoint);
			break;
		case Fault::hang:
			cluster.hang_node(endpoint);
			break;
		case Fault::forget:
			cluster.forget_logs(endpoint);
			break;
		// The next read of a logged value fails (FakeStorage::fail_next_log_read).
		case Fault::unread:
			cluster.nodes[(size_t)endpoint].storage.fail_next_log_read();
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

// Queues the beginning and the end of a fault, counted from `from`. The targets are chosen when it begins.
void put_on_queue(SimulatedCluster *cluster, const Fault &fault, uint64_t from, const Moment &moment)
{
	const auto struck = std::make_shared<StruckEndpoints>();
	const auto at = [&](double seconds, std::function<void()> then) {
		const uint64_t due = from + s_to_ns(seconds);
		cluster->last_fault_at = std::max(cluster->last_fault_at, due);
		cluster->env.queue.call_at(due, std::move(then));
	};
	at(fault.when.begins_s, [=] {
		// Both sides may draw at random. The first side must draw first, or the same seed gives another run.
		const std::optional<LossKind> spared_loss =
			fault.is_feasible_only ? std::optional(fault.loss()) : std::nullopt;
		const Chosen first_side = choose(*cluster, fault.first_side, moment, spared_loss);
		struck->first_side = first_side.struck;
		struck->second_side = choose(*cluster, fault.second_side, moment, std::nullopt).struck;
		if (cluster->on_fault)
			cluster->on_fault(
				{ .spec = fault.spec, .named = first_side.named, .struck = first_side.struck });
		begin_fault(*cluster, fault, *struck);
	});
	if (fault.when.has_end)
		at(fault.when.ends_s, [=] { end_fault(*cluster, fault, *struck); });
}

}  // namespace

std::expected<void, std::string> schedule_fault(SimulatedCluster *cluster, const std::string &spec)
{
	const std::expected<Fault, std::string> fault = parse_fault(*cluster, spec);
	if (!fault)
		return std::unexpected(fault.error());
	const FaultInterval &interval = fault->when;
	if (!interval.moment) {
		put_on_queue(cluster, *fault, 0, Moment{});
		return {};
	}
	const auto falls = [cluster, fault = *fault](const Moment &moment) {
		put_on_queue(cluster, fault, cluster->env.queue.now, moment);
	};
	cluster->moments.call_at_moment(*interval.moment, interval.nth, falls);
	return {};
}

}  // namespace simulator
