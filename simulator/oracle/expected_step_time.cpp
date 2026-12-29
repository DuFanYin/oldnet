#include "simulator/oracle/expected_step_time.h"

#include <algorithm>
#include <set>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "protocol/serving/log.h"

using namespace protocol;

namespace simulator {

static const RecoveryRates::Step &step_rates(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RequestSteps &steps = facts.truth.cluster.env.references.at(request).steps;
	const bool is_chunk = steps.token_count(std::clamp(step, 0, steps.step_count() - 1)) > 1;
	return is_chunk ? facts.rates.chunk_step : facts.rates.token_step;
}

static double with_requests_taking_turns_s(const RecoveryFacts &facts, double step_s)
{
	return step_s * static_cast<double>(std::max<size_t>(1, facts.requests_to_progress.size()));
}

static IndexedVector<int> pacing_device_kinds(const RecoveryFacts &facts)
{
	const SimulationEnvironment &env = facts.truth.cluster.env;
	IndexedVector<std::set<int>> kinds(env.layout.S);
	for (const auto &[node, shard] : facts.truth.nodes_with_loaded_shard())
		kinds[shard].insert(env.devices.kind_or_nominal(node));
	return facts.rates.token_step.pacing_device_kinds(kinds);
}

// How many times a node sends each of its values in a step, for the shard of the stage whose nodes send most: at least
// 1, which it is with equally many nodes on every shard. The nodes of a shard share the sending to every node on the
// other shards of their stage and on the next stage.
static IndexedVector<double> send_count_by_stage(const GroundTruth &truth)
{
	const Layout &layout = truth.cluster.env.layout;
	IndexedVector<int> nodes_on(layout.S);  // by shard
	for (const auto &[node, shard] : truth.nodes_with_loaded_shard())
		nodes_on[shard]++;
	IndexedVector<double> send_counts(layout.G, 1.0);
	for (int shard = 0; shard < layout.S; shard++) {
		if (!nodes_on[shard])
			continue;
		const int stage = layout.stage(shard);
		const int end = std::min(layout.shards_of_stage(stage + 1).end, layout.S);
		int shards = 0;  // that it sends to, and the nodes on them
		int nodes = 0;
		for (int to = layout.shards_of_stage(stage).first; to < end; to++) {
			if (to == shard)
				continue;
			shards++;
			nodes += nodes_on[to];
		}
		if (!shards)
			continue;
		double &send_count = send_counts[stage];
		send_count = std::max(send_count, common::ratio(nodes, nodes_on[shard]) / shards);
	}
	return send_counts;
}

// ---- beside the copies that storages take in

namespace {

struct Copies {  // under way
	StorageContents missing;
	std::set<int> takers;
};

}  // namespace

static Copies copies_under_way(const GroundTruth &truth)
{
	Copies copies;
	for (const SimulatedNode &simulated_node : truth.cluster.nodes) {
		const int node = simulated_node.device.id;
		if (!truth.cluster.is_running(node))
			continue;
		StorageContents missing = truth.missing_objects(node);
		if (missing.empty())
			continue;
		copies.takers.insert(node);
		copies.missing.shards.merge(missing.shards);
		copies.missing.tables.merge(missing.tables);
	}
	return copies;
}

static bool holds_any(const FakeStorage &storage, const StorageContents &objects)
{
	return std::ranges::any_of(objects.shards, [&](int shard) { return storage.shards.contains(shard); }) ||
		std::ranges::any_of(objects.tables, [&](int stage) { return storage.tables.contains(stage); });
}

// For some stage, every storage with its tables takes in or provides a copy.
static bool do_table_rows_wait_for(const SimulatedCluster &cluster, const Copies &copies)
{
	const auto can_read_at_once = [&](const SimulatedNode &simulated_node, int stage) {
		const int node = simulated_node.device.id;
		const FakeStorage &storage = simulated_node.storage;
		return cluster.is_running(node) && storage.tables.contains(stage) && !copies.takers.contains(node) &&
			!holds_any(storage, copies.missing);
	};
	return std::ranges::any_of(cluster.env.layout.table_stages, [&](int stage) {
		return std::ranges::none_of(cluster.nodes,
			[&](const SimulatedNode &simulated_node) { return can_read_at_once(simulated_node, stage); });
	});
}

// 0: no storage takes in a copy. A storage takes one turn after another, and what a step waits for goes before the next
// turn of a copy. So the write of a log waits for one turn, and steps_per_turn steps go by for each.
static double min_step_beside_copies_s(
	const RecoveryRates &rates, const Copies &copies, double log_s, int steps_per_turn)
{
	return copies.takers.empty() ? 0 : rates.max_storage_turn_s / steps_per_turn + log_s;
}

// ---- a step

// On each stage it also waits until the nodes have sent their values.
double all_stages_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RecoveryRates::Step &rates = step_rates(facts, request, step);
	const IndexedVector<double> send_counts = send_count_by_stage(facts.truth);
	double resend_s = 0;
	for (int stage = 0; stage < send_counts.size(); stage++)
		resend_s += (send_counts[stage] - 1) * rates.stages[stage].uplink_s;
	const double step_s = rates.all_stages_s(pacing_device_kinds(facts)) + resend_s;
	const double log_s = rates.max_log_s();
	const bool may_be_delayed = facts.rates.max_storage_turn_s + log_s > step_s;  // by copies
	double delayed_step_s = 0;
	if (may_be_delayed) {
		// The step also reads the table rows of the token before it. If every storage with a stage's tables is
		// busy with copies, that read waits for a turn too, and only one step goes by for each turn.
		const Copies copies = copies_under_way(facts.truth);
		const int steps_per_turn =
			do_table_rows_wait_for(facts.truth.cluster, copies) ? 1 : max_unwritten_steps;
		delayed_step_s = min_step_beside_copies_s(facts.rates, copies, log_s, steps_per_turn);
	}
	return with_requests_taking_turns_s(facts, std::max(step_s, delayed_step_s));
}

// A step on the slowest stage, and the sending on the stage that sends most.
double catch_up_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RecoveryRates::Step &rates = step_rates(facts, request, step);
	const IndexedVector<int> device_kind_by_stage = pacing_device_kinds(facts);
	const int slowest = rates.slowest_stage(device_kind_by_stage);
	const double resend_s = (std::ranges::max(send_count_by_stage(facts.truth)) - 1) * rates.max_uplink_s();
	const double step_s = rates.catch_up_s(slowest, device_kind_by_stage) + resend_s;
	const double log_s = rates.stages[slowest].log_s;
	const bool may_be_delayed = facts.rates.max_storage_turn_s + log_s > step_s;  // by copies
	const double delayed_step_s = may_be_delayed
		? min_step_beside_copies_s(facts.rates, copies_under_way(facts.truth), log_s, max_unwritten_steps)
		: 0;
	return with_requests_taking_turns_s(facts, std::max(step_s, delayed_step_s));
}

double unwritten_logs_s(const RecoveryFacts &facts, uint32_t request, int32_t last_step)
{
	const RecoveryRates::Step &rates = step_rates(facts, request, last_step);
	return max_unwritten_steps * rates.stages[rates.slowest_stage(pacing_device_kinds(facts))].log_s;
}

}  // namespace simulator
