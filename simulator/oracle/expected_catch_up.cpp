#include "simulator/oracle/expected_catch_up.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "protocol/base/graph.h"
#include "protocol/serving/log.h"
#include "protocol/serving/stored_objects.h"
#include "simulator/oracle/copies_under_way.h"
#include "simulator/oracle/expected_step_time.h"

using common::IndexedVector;
using namespace protocol;

namespace simulator {

namespace {

// Of a stage, the steps of a request from the first that a node lacks to the last: whose logs, written or being
// written, have what each takes.
class StageLogs {
public:
	StageLogs(
		const RecoveryFacts &facts, const RequestId &request, int stage, int32_t first_step, int32_t last_step);

	struct Held {               // of one step
		bool input = true;  // the output of the stage before
		bool sums = true;
		bool all() const { return input && sums; }
	};
	Held held_by(int node, int32_t step) const
	{
		const auto it = held_by_node_.find(node);
		return it != held_by_node_.end() ? it->second[step - first_step_] : Held{ false, false };
	}
	// What the other nodes that have a step's values send of them a second, all together.
	struct Offered {
		double input_bytes_per_s = 0;  // by the nodes with the input or the sums
		double sum_bytes_per_s = 0;
	};
	std::optional<Offered> offered_to(int node, int32_t step) const;  // nullopt: they lack some of it

private:
	const RecoveryFacts &facts_;
	int32_t first_step_;
	std::map<int, IndexedVector<Held>> held_by_node_;  // by step after first_step_
};

class StageCatchUp {
public:
	StageCatchUp(const RecoveryFacts &facts, uint32_t request, const RequestId &id, int stage, int32_t last_step);

	struct Due {
		double seconds = 0;
		bool makes_steps_again = false;
	};
	Due last_shard() const;

private:
	struct NodeBehind {
		int node, shard;
		int32_t next_step;
	};
	static std::vector<NodeBehind> find_nodes_behind(
		const RecoveryFacts &facts, uint32_t request, int stage, int32_t last_step);
	static int32_t first_step_of(const std::vector<NodeBehind> &behind, int32_t last_step);
	Due due_of(const NodeBehind &behind) const;
	Due steps_from(const NodeBehind &behind, int32_t first_step) const;
	struct PulledSnapshots {  // that the node's storage has not
		int count = 0;
		double bytes = 0;
	};
	double snapshot_s(const NodeBehind &behind, const ValueName &snapshot, const PulledSnapshots &pulled) const;
	double install_s(int node, uint64_t bytes) const;
	std::map<ValueName, uint64_t> find_snapshots(const NodeBehind &behind) const;
	double taken_from_logs_s(int node, int32_t step) const;
	double bytes_taken_per_s(double offered_per_s, int takers) const;

	const RecoveryFacts &facts_;
	const uint32_t request_;
	const RequestId id_;
	const int stage_;
	const int32_t last_step_;
	const std::vector<NodeBehind> behind_;
	const StageLogs logs_;
	const CopiesUnderWay copies_;
};

}  // namespace

// What a node sends of its log: no more than its uplink carries and its storage reads.
static double sent_bytes_per_s(const RecoveryFacts &facts, int node)
{
	const double read_per_s = facts.storage_rates_of(node).bytes_per_s;
	const double uplink_per_s = facts.rates.uplink_bytes_per_s;
	return read_per_s > 0 ? std::min(uplink_per_s, read_per_s) : uplink_per_s;
}

// ---- the logs

// Without the table rows: a backfilled log has none, and the node asks for them steps ahead.
static std::vector<ValueName> values_taken(
	const SimulationEnvironment &env, uint32_t request, const RequestId &id, int stage, int32_t step)
{
	const int shard = env.layout.shard(stage, 0);  // a stage's shards take the same
	StepInputsOutputs inputs = env.graph.step_inputs_outputs(
		id, env.references.at(request).steps, shard, env.layout.home_node(shard, 0), {}, step);
	inputs.table_rows.reset();
	inputs.outputs.clear();
	return logged_values(env.layout, shard, inputs);
}

StageLogs::StageLogs(
	const RecoveryFacts &facts, const RequestId &request, int stage, int32_t first_step, int32_t last_step)
	: facts_(facts),
	  first_step_(first_step)
{
	const SimulatedCluster &cluster = facts.truth.cluster;
	std::vector<std::vector<ValueName>> taken_by_step;
	for (int32_t step = first_step; step <= last_step; step++)
		taken_by_step.push_back(
			values_taken(cluster.env, cluster.env.number_in_run(request), request, stage, step));
	for (int node : facts.connected_nodes) {
		const FakeStorage &storage = cluster.nodes[node].storage;
		// A node logs a value with the stage it was on then: the one before, which gave its output, or the one
		// after, which took it, too.
		const auto is_near = [&](const LogId &log) {
			return log.request == request && std::abs(log.stage - stage) <= 1;
		};
		const auto has = [&](const auto &logs, const ValueName &name) {
			return std::ranges::any_of(
				logs, [&](const auto &log) { return is_near(log.first) && log.second.contains(name); });
		};
		const auto has_log = [&](const auto &logs) {
			return std::ranges::any_of(logs, [&](const auto &log) { return is_near(log.first); });
		};
		if (!has_log(storage.logs) && !has_log(storage.unwritten_logs))
			continue;
		IndexedVector<Held> &held_by_step = held_by_node_[node];
		for (const std::vector<ValueName> &names : taken_by_step) {
			Held held;
			for (const ValueName &name : names) {
				bool &is_held = name.kind == ValueKind::stage_output ? held.input : held.sums;
				is_held = is_held && (has(storage.logs, name) || has(storage.unwritten_logs, name));
			}
			held_by_step.push_back(held);
		}
	}
}

std::optional<StageLogs::Offered> StageLogs::offered_to(int node, int32_t step) const
{
	Offered offered;
	bool has_input = false;
	for (const auto &[holder, held_by_step] : held_by_node_) {
		const Held &held = held_by_step[step - first_step_];
		if (holder == node)
			continue;
		has_input = has_input || held.input;
		if (held.input || held.sums)
			offered.input_bytes_per_s += sent_bytes_per_s(facts_, holder);
		if (held.sums)
			offered.sum_bytes_per_s += sent_bytes_per_s(facts_, holder);
	}
	const Held own = held_by(node, step);
	if ((!own.input && !has_input) || (!own.sums && offered.sum_bytes_per_s <= 0))
		return std::nullopt;
	return offered;
}

// ---- a stage

StageCatchUp::StageCatchUp(
	const RecoveryFacts &facts, uint32_t request, const RequestId &id, int stage, int32_t last_step)
	: facts_(facts),
	  request_(request),
	  id_(id),
	  stage_(stage),
	  last_step_(last_step),
	  behind_(find_nodes_behind(facts, request, stage, last_step)),
	  logs_(facts, id, stage, first_step_of(behind_, last_step), last_step),
	  copies_(facts.truth)
{
}

// The nodes on the stage's shards of which none has made the last step.
std::vector<StageCatchUp::NodeBehind> StageCatchUp::find_nodes_behind(
	const RecoveryFacts &facts, uint32_t request, int stage, int32_t last_step)
{
	const IndexedVector<int32_t> farthest = facts.truth.farthest_step_by_shard(request);
	std::vector<NodeBehind> behind;
	for (const auto &[node, shard] : facts.truth.nodes_with_loaded_shard()) {
		const int32_t made = std::max(facts.truth.kv_cache_step(node, request), before_first_step);
		if (facts.truth.cluster.env.layout.stage(shard) == stage && farthest[shard] < last_step)
			behind.push_back({ .node = node, .shard = shard, .next_step = made + 1 });
	}
	return behind;
}

int32_t StageCatchUp::first_step_of(const std::vector<NodeBehind> &behind, int32_t last_step)
{
	int32_t first_step = last_step + 1;
	for (const NodeBehind &node : behind)
		first_step = std::min(first_step, node.next_step);
	return first_step;
}

StageCatchUp::Due StageCatchUp::last_shard() const
{
	std::map<int, Due> first_by_shard;
	for (const NodeBehind &behind : behind_) {
		const Due due = due_of(behind);
		const auto [it, is_only] = first_by_shard.try_emplace(behind.shard, due);
		if (!is_only && due.seconds < it->second.seconds)
			it->second = due;
	}
	Due last;
	for (const auto &[shard, due] : first_by_shard)
		if (due.seconds > last.seconds)
			last = due;
	return last;
}

// ---- a node

StageCatchUp::Due StageCatchUp::due_of(const NodeBehind &behind) const
{
	Due soonest = steps_from(behind, behind.next_step);
	const FakeStorage &storage = facts_.truth.cluster.nodes[behind.node].storage;
	PulledSnapshots pulled;
	for (const auto &[snapshot, bytes] : find_snapshots(behind)) {
		if (!storage.snapshots.contains(snapshot)) {
			pulled.count++;
			pulled.bytes += static_cast<double>(bytes) * facts_.rates.sent_per_byte;
		}
		Due due = steps_from(behind, snapshot.step + 1);
		due.seconds += snapshot_s(behind, snapshot, pulled) + install_s(behind.node, bytes);
		if (due.seconds < soonest.seconds)
			soonest = due;
	}
	return soonest;
}

StageCatchUp::Due StageCatchUp::steps_from(const NodeBehind &behind, int32_t first_step) const
{
	const RecoveryRates &rates = facts_.rates;
	const int device_kind = facts_.truth.cluster.env.devices.kind_or_nominal(behind.node);
	Due due;
	for (int32_t step = first_step; step <= last_step_; step++) {
		const RecoveryRates::Step &step_time = step_rates(facts_, request_, step);
		const RecoveryRates::Step::Stage &on_stage = step_time.stages[stage_];
		const bool is_own = logs_.held_by(behind.node, step).all();
		if (!is_own && !logs_.offered_to(behind.node, step)) {
			due.seconds += step_made_again_s(facts_, step_time);
			due.makes_steps_again = true;
			continue;
		}
		const bool waits_for_others = !is_own && step < first_step + fetch_ahead_steps;
		double step_s = waits_for_others ? on_stage.compute_s[device_kind] + on_stage.wait_for_others_s
						 : std::max(on_stage.replay_s[device_kind], on_stage.read_s);
		step_s = on_stage.rows_s + std::max(step_s, on_stage.log_s);
		if (!is_own)
			step_s = std::max(step_s, taken_from_logs_s(behind.node, step));
		if (copies_.use_storage_of(behind.node))
			step_s = std::max(step_s, copies_.min_step_s(rates, on_stage.log_s, max_unwritten_steps));
		due.seconds += with_requests_taking_turns_s(facts_, step_s);
	}
	return due;
}

// The nodes that lack the step share what the others send. A node takes no more than its downlink carries, and from so
// many at once.
double StageCatchUp::bytes_taken_per_s(double offered_per_s, int takers) const
{
	const RecoveryRates &rates = facts_.rates;
	return std::min(
		{ offered_per_s / takers, rates.downlink_bytes_per_s, rates.max_providers * rates.uplink_bytes_per_s });
}

// The stage's nodes have the sums; those of the stage before have the input too. The node asks for as many steps at
// once as it takes from nodes, and for the next one when one has come. Its storage writes them all, a turn of a copy
// between two times as many.
double StageCatchUp::taken_from_logs_s(int node, int32_t step) const
{
	const std::optional<StageLogs::Offered> offered = logs_.offered_to(node, step);
	const StageLogs::Held own = logs_.held_by(node, step);
	if (own.all() || !offered)
		return 0;
	const RecoveryRates &rates = facts_.rates;
	const RecoveryRates::Step::Stage &on_stage = step_rates(facts_, request_, step).stages[stage_];
	const double sum_bytes = own.sums ? 0 : on_stage.sum_bytes;
	const double input_bytes = own.input ? 0 : on_stage.input_bytes;
	const auto takers = common::narrow<int>(std::ranges::count_if(behind_, [&](const NodeBehind &behind) {
		return behind.next_step <= step && !logs_.held_by(behind.node, step).all();
	}));
	const auto taken_s = [&](double bytes, double offered_per_s) {
		return bytes > 0 ? bytes / bytes_taken_per_s(offered_per_s, takers) : 0;
	};
	const double turn_s = copies_.use_storage_of(node) ? rates.max_storage_turn_s : 0;
	return std::max({ taken_s(sum_bytes, offered->sum_bytes_per_s),
		taken_s(sum_bytes + input_bytes, offered->input_bytes_per_s),
		on_stage.fill_round_s / rates.max_providers, on_stage.log_s + turn_s / rates.max_providers });
}

// ---- a snapshot

// That a connected node has and that spare this one steps, with their bytes.
std::map<ValueName, uint64_t> StageCatchUp::find_snapshots(const NodeBehind &behind) const
{
	std::map<ValueName, uint64_t> found;
	for (int node : facts_.connected_nodes)
		for (const auto &[object, snapshot] : facts_.truth.cluster.nodes[node].storage.snapshots)
			if (object.request == id_ && object.shard() == behind.shard &&
				object.step >= behind.next_step && object.step <= last_step_)
				found[object] = snapshot.bytes;
	return found;
}

// Until the node can install it: its log is whole through that step, and its storage has it. pulled: this one and those
// before it, which come first, each behind the shard's partial sums up to it.
double StageCatchUp::snapshot_s(
	const NodeBehind &behind, const ValueName &snapshot, const PulledSnapshots &pulled) const
{
	double logs_s = 0;
	double partial_sum_bytes = 0;
	for (int32_t step = behind.next_step; step <= snapshot.step; step++) {
		if (!logs_.held_by(behind.node, step).all() && !logs_.offered_to(behind.node, step))
			return std::numeric_limits<double>::infinity();
		logs_s += taken_from_logs_s(behind.node, step);
		partial_sum_bytes += step_rates(facts_, request_, step).stages[stage_].partial_sum_bytes;
	}
	if (pulled.count == 0)
		return logs_s;

	const RecoveryRates &rates = facts_.rates;
	double offered_per_s = 0;
	for (int node : facts_.connected_nodes)
		if (facts_.truth.cluster.nodes[node].storage.snapshots.contains(snapshot))
			offered_per_s += sent_bytes_per_s(facts_, node);
	const double taken_bytes = pulled.bytes + partial_sum_bytes;
	const double written_per_s = facts_.storage_rates_of(behind.node).bytes_per_s;
	// So many partial sums are asked for at once.
	const int asked_at_once = rates.max_providers * StoredObjects::ranges_per_provider;
	const int asked = partial_sum_bytes > 0 ? snapshot.step + 1 - behind.next_step : 0;
	const int parts = pulled.count * (partial_sum_bytes > 0 ? 2 : 1);  // one after another
	return logs_s + parts * (rates.first_answer_s + rates.range_retry_s) +
		std::max({ taken_bytes / bytes_taken_per_s(offered_per_s, 1),
			asked * rates.first_answer_s / asked_at_once,
			written_per_s > 0 ? taken_bytes / written_per_s : 0 });
}

// Read of the storage, and copied: read and written.
double StageCatchUp::install_s(int node, uint64_t bytes) const
{
	const SimulationEnvironment &env = facts_.truth.cluster.env;
	const uint64_t read_ns = env.devices.at(node).storage.duration_ns(1, bytes);
	return common::ns_to_s(read_ns) + 2 * static_cast<double>(bytes) / (env.config.model.snapshot_copy_gb_s * 1e9);
}

// ---- the request

static RequestId id_of(const SimulationEnvironment &env, uint32_t request)
{
	RequestId latest;
	for (const auto &[id, number] : env.numbers_in_run)
		if (number == request)
			latest = id;
	return latest;
}

double catch_up_s(const RecoveryFacts &facts, uint32_t request, int32_t last_step)
{
	const SimulationEnvironment &env = facts.truth.cluster.env;
	double longest_s = 0;
	int stages_made_again = 0;
	for (int stage = 0; stage < env.layout.G; stage++) {
		const StageCatchUp::Due due =
			StageCatchUp(facts, request, id_of(env, request), stage, last_step).last_shard();
		longest_s = std::max(longest_s, due.seconds);
		stages_made_again += due.makes_steps_again;
	}
	if (stages_made_again > 1)
		longest_s += (stages_made_again - 1) * step_made_again_s(facts, step_rates(facts, request, last_step));
	return longest_s;
}

}  // namespace simulator
