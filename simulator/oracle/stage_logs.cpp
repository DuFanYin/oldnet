#include "simulator/oracle/stage_logs.h"

#include <algorithm>
#include <cstdlib>
#include <set>

#include "protocol/base/graph.h"
#include "protocol/optimize/snapshots.h"
#include "protocol/serving/log.h"

using common::IndexedVector;
using namespace protocol;

namespace simulator {

RequestId latest_id_of(const SimulationEnvironment &env, uint32_t request)
{
	RequestId latest;
	for (const auto &[id, number] : env.numbers_in_run)
		if (number == request)
			latest = id;
	return latest;
}

// Without the table rows: a backfilled log has none, and the node asks for them steps ahead. Of what the step gives,
// the stage's output.
static std::vector<ValueName> values_in_backfilled_log(
	const SimulationEnvironment &env, uint32_t request, const RequestId &id, int stage, int32_t step)
{
	const int shard = env.layout.shard(stage, 0);  // a stage's shards take the same
	StepInputsOutputs inputs = env.graph.step_inputs_outputs(
		id, env.references.at(request).steps, shard, env.layout.home_node(shard, 0), {}, step);
	inputs.table_rows.reset();
	std::erase_if(inputs.outputs, [](const ValueName &name) { return name.kind != ValueKind::stage_output; });
	return logged_values(env.layout, shard, inputs);
}

static bool is_output_of(const ValueName &name, int stage)
{
	return name.kind == ValueKind::stage_output && name.stage() == stage;
}

// A node logs a value with the stage it was on then: the one before, which gave its output, or the one after, which
// took it, too.
static bool is_near(const LogId &log, const RequestId &request, int stage)
{
	return log.request == request && std::abs(log.stage - stage) <= 1;
}

// Written, or being written.
static bool has_logged(const FakeStorage &storage, const RequestId &request, int stage, const ValueName &name)
{
	const auto has = [&](const auto &logs) {
		return std::ranges::any_of(logs, [&](const auto &log) {
			return is_near(log.first, request, stage) && log.second.contains(name);
		});
	};
	return has(storage.logs) || has(storage.unwritten_logs);
}

StageLogs::StageLogs(
	const RecoveryFacts &facts, const RequestId &request, int stage, int32_t first_step, int32_t last_step)
	: first_step_(first_step)
{
	const SimulatedCluster &cluster = facts.truth.cluster;
	std::vector<std::vector<ValueName>> names_by_step;
	for (int32_t step = first_step; step <= last_step; step++)
		names_by_step.push_back(values_in_backfilled_log(
			cluster.env, cluster.env.number_in_run(request), request, stage, step));
	for (int node : facts.connected_nodes) {
		const FakeStorage &storage = cluster.nodes[node].storage;
		const auto has_log = [&](const auto &logs) {
			return std::ranges::any_of(
				logs, [&](const auto &log) { return is_near(log.first, request, stage); });
		};
		if (!has_log(storage.logs) && !has_log(storage.unwritten_logs))
			continue;
		IndexedVector<Held> &held_by_step = held_by_node_[node];
		for (const std::vector<ValueName> &names : names_by_step) {
			Held held;
			for (const ValueName &name : names) {
				bool &is_held = is_output_of(name, stage)      ? held.output
					: name.kind == ValueKind::stage_output ? held.input
									       : held.sums;
				is_held = is_held && has_logged(storage, request, stage, name);
			}
			held_by_step.push_back(held);
		}
	}
}

std::vector<int> StageLogs::holders() const
{
	std::vector<int> nodes;
	for (const auto &[node, held_by_step] : held_by_node_)
		nodes.push_back(node);
	return nodes;
}

// ---- what nodes lack

namespace {

// A request whose steps up to last_step are made, as all nodes that lack some of them are looked at.
struct MadeSteps {
	uint32_t request = 0;
	RequestId id;
	int32_t last_step = no_step;
	IndexedVector<int32_t> farthest_by_shard;
};

}  // namespace

enum class LoggedValues : uint8_t { taken, given };  // by a step: its input and its sums, or the stage's output

static bool lacks_values(
	const RecoveryFacts &facts, const MadeSteps &made, int node, int stage, int32_t step, LoggedValues logged)
{
	const SimulatedCluster &cluster = facts.truth.cluster;
	return std::ranges::any_of(
		values_in_backfilled_log(cluster.env, made.request, made.id, stage, step), [&](const ValueName &name) {
		return is_output_of(name, stage) == (logged == LoggedValues::given) &&
			!has_logged(cluster.nodes[node].storage, made.id, stage, name);
	});
}

static std::set<int32_t> steps_of_snapshots(const FakeStorage &storage, const RequestId &request, int shard)
{
	std::set<int32_t> steps;
	for (const auto &[object, snapshot] : storage.snapshots)
		if (object.request == request && object.shard() == shard)
			steps.insert(object.step);
	return steps;
}

// The step of the snapshot that the node on this shard is to install next, past the last step it made (no_step: none).
// Once its storage has the shard's weights, it pulls one past those it has: of the two that nodes keep of a shard, the
// earlier first (protocol::Snapshots).
static int32_t next_snapshot_step(
	const RecoveryFacts &facts, const RequestId &request, int node, int shard, int32_t last_made)
{
	const SimulatedCluster &cluster = facts.truth.cluster;
	const FakeStorage &storage = cluster.nodes[node].storage;
	const std::set<int32_t> own = steps_of_snapshots(storage, request, shard);
	const int32_t last_held = own.empty() ? no_step : *own.rbegin();
	std::set<int32_t> pullable;
	if (storage.shards.contains(shard))
		for (int other : facts.connected_nodes)
			pullable.merge(steps_of_snapshots(cluster.nodes[other].storage, request, shard));
	while (pullable.size() > Snapshots::kept_count)
		pullable.erase(pullable.begin());
	const auto next = pullable.upper_bound(std::max(last_held, last_made + 1));
	const int32_t step = next != pullable.end() ? *next : last_held;
	return step > last_made ? step : no_step;
}

// Adds those of the steps from first_step to last_step that the node lacks. The earliest come first, so what it lacks
// is the last.
static void add_lacked(LackedLog &lacked, const RecoveryFacts &facts, const MadeSteps &made, int node, int stage,
	int32_t first_step, int32_t last_step, LoggedValues logged)
{
	int32_t step = last_step;
	for (; step >= first_step && lacks_values(facts, made, node, stage, step, logged); step--) {
		const IndexedVector<RecoveryRates::Step::Stage> &stages = step_rates(facts, made.request, step).stages;
		const RecoveryRates::Step::Stage &on_stage = stages[stage];
		const double output_bytes = stages.has(stage + 1) ? stages[stage + 1].input_bytes : 0;
		const double step_bytes =
			logged == LoggedValues::given ? output_bytes : on_stage.input_bytes + on_stage.sum_bytes;
		lacked.steps++;
		lacked.bytes += step_bytes;
		if (on_stage.fill_round_s > 0)
			lacked.bytes_per_s = facts.rates.max_providers * step_bytes / on_stage.fill_round_s;
	}
	if (step == last_step)
		return;
	lacked.holders.clear();
	for (int other : facts.connected_nodes)
		if (other != node && facts.truth.cluster.is_running(other) &&
			!lacks_values(facts, made, other, stage, last_step, logged))
			lacked.holders.push_back(other);
}

static LackedLog lacked_log_of(const RecoveryFacts &facts, const MadeSteps &made, int node, int shard)
{
	const int stage = facts.truth.cluster.env.layout.stage(shard);
	const bool has_kv_cache = facts.truth.loaded_shard(node) != no_shard;
	const int32_t node_made = has_kv_cache
		? std::max(facts.truth.kv_cache_step(node, made.request), before_first_step)
		: before_first_step;
	const int32_t snapshot_step = next_snapshot_step(facts, made.id, node, shard, node_made);
	const int32_t first_step = node_made == before_first_step ? 0 : node_made + fetch_ahead_steps + 1;
	LackedLog lacked{ .is_holding_up = made.farthest_by_shard[shard] < made.last_step };
	add_lacked(lacked, facts, made, node, stage, 0, std::min(snapshot_step, made.last_step), LoggedValues::given);
	add_lacked(lacked, facts, made, node, stage, first_step, made.last_step, LoggedValues::taken);
	return lacked;
}

std::map<int, LackedLog> find_lacked_logs(const RecoveryFacts &facts)
{
	std::map<int, LackedLog> lacked_by_node;
	for (uint32_t request : facts.requests_to_progress) {
		const MadeSteps made{ .request = request,
			.id = latest_id_of(facts.truth.cluster.env, request),
			.last_step = facts.truth.last_produced_step(request, facts.connected_nodes),
			.farthest_by_shard = facts.truth.farthest_step_by_shard(request) };
		for (int node : facts.connected_nodes) {
			const int shard = facts.truth.current_shard(node);
			if (shard == no_shard || !facts.truth.cluster.is_running(node) || lacked_by_node.contains(node))
				continue;
			if (LackedLog lacked = lacked_log_of(facts, made, node, shard); lacked.steps > 0)
				lacked_by_node[node] = std::move(lacked);
		}
	}
	return lacked_by_node;
}

}  // namespace simulator
