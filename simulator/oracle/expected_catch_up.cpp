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
#include "simulator/oracle/expected_step_time.h"
#include "simulator/oracle/resource_shares.h"
#include "simulator/oracle/stage_logs.h"

using common::IndexedVector;
using namespace protocol;

namespace simulator {

namespace {

class StageCatchUp {
public:
	StageCatchUp(const RecoveryFacts &facts, const ResourceShares &shares, uint32_t request, const RequestId &id,
		int stage, int32_t last_step);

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
	double first_read_waits_s(int node, int32_t step, double turns) const;
	double step_under_way_s(const NodeBehind &behind) const;
	struct PulledSnapshots {  // that the node's storage has not
		int count = 0;
		double bytes = 0;
	};
	double snapshot_s(const NodeBehind &behind, const ValueName &snapshot, const PulledSnapshots &pulled) const;
	int takers_of_snapshots_from(int holder) const;
	double install_s(int node, uint64_t bytes) const;
	std::map<ValueName, uint64_t> find_snapshots(const NodeBehind &behind) const;
	// What the other nodes that have a step's values send of them a second, all together.
	struct Offered {
		double input_bytes_per_s = 0;  // by the nodes with the input or the sums
		double sum_bytes_per_s = 0;
		double output_bytes_per_s = 0;
	};
	std::optional<Offered> offered_to(int node, int32_t step) const;  // nullopt: they lack some input
	enum class Taken : uint8_t { inputs, inputs_and_output };
	double taken_from_logs_s(int node, int32_t step, Taken taken) const;

	const RecoveryFacts &facts_;
	const uint32_t request_;
	const RequestId id_;
	const int stage_;
	const int32_t last_step_;
	const std::vector<NodeBehind> behind_;
	const StageLogs logs_;
	const ResourceShares &shares_;
	const CopiesUnderWay &copies_;
};

}  // namespace

// ---- a stage

StageCatchUp::StageCatchUp(const RecoveryFacts &facts, const ResourceShares &shares, uint32_t request,
	const RequestId &id, int stage, int32_t last_step)
	: facts_(facts),
	  request_(request),
	  id_(id),
	  stage_(stage),
	  last_step_(last_step),
	  behind_(find_nodes_behind(facts, request, stage, last_step)),
	  logs_(facts, id, stage, first_step_of(behind_, last_step), last_step),
	  shares_(shares),
	  copies_(shares.copies())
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
	soonest.seconds += first_read_waits_s(behind.node, behind.next_step, 0.5);
	const FakeStorage &storage = facts_.truth.cluster.nodes[behind.node].storage;
	PulledSnapshots pulled;
	for (const auto &[snapshot, bytes] : find_snapshots(behind)) {
		if (!storage.snapshots.contains(snapshot)) {
			pulled.count++;
			pulled.bytes += static_cast<double>(bytes) * facts_.rates.sent_per_byte;
		}
		Due due = steps_from(behind, snapshot.step + 1);
		const double lacking_s = snapshot_s(behind, snapshot, pulled);
		due.seconds += lacking_s + (lacking_s > 0 ? step_under_way_s(behind) : 0) +
			install_s(behind.node, bytes) + first_read_waits_s(behind.node, snapshot.step + 1, 1);
		if (due.seconds < soonest.seconds)
			soonest = due;
	}
	return soonest;
}

// While it lacks something of a snapshot, the node makes its steps as any other, and it installs one between two steps
// (RequestRun::install_snapshot). Half of a step is left on average.
double StageCatchUp::step_under_way_s(const NodeBehind &behind) const
{
	const int device_kind = facts_.truth.cluster.env.devices.kind_or_nominal(behind.node);
	return step_rates(facts_, request_, behind.next_step).stages[stage_].step_s(device_kind) / 2;
}

// To replay from this step on, the node reads its log, behind the turn of a copy that is under way: half of one is left
// on average. Behind an install it is a whole one, which began as the install ended.
double StageCatchUp::first_read_waits_s(int node, int32_t step, double turns) const
{
	const bool reads_log = step <= last_step_ && logs_.held_by(node, step).all();
	return reads_log && copies_.use_storage_of(node) ? turns * facts_.rates.max_storage_turn_s : 0;
}

StageCatchUp::Due StageCatchUp::steps_from(const NodeBehind &behind, int32_t first_step) const
{
	const RecoveryRates &rates = facts_.rates;
	const SimulatedCluster &cluster = facts_.truth.cluster;
	const int device_kind = cluster.env.devices.kind_or_nominal(behind.node);
	Due due;
	if (cluster.env.layout.reads_tables(stage_) && !cluster.nodes[behind.node].storage.tables.contains(stage_) &&
		first_step <= last_step_)
		due.seconds += rates.first_answer_s;
	for (int32_t step = first_step; step <= last_step_; step++) {
		const RecoveryRates::Step &step_time = step_rates(facts_, request_, step);
		const RecoveryRates::Step::Stage &on_stage = step_time.stages[stage_];
		const StageLogs::Held own = logs_.held_by(behind.node, step);
		const bool is_own = own.all();
		if (!is_own && !offered_to(behind.node, step)) {
			// The next ones' input is asked for steps ahead.
			if (!due.makes_steps_again && !own.input)
				due.seconds += on_stage.fill_round_s;
			due.seconds += step_made_again_s(facts_, step_time);
			due.makes_steps_again = true;
			continue;
		}
		const double replay_s =
			on_stage.replay_s[device_kind] / shares_.core_share_for_compute(behind.node, due.seconds);
		const bool waits_for_others = !is_own && step < first_step + fetch_ahead_steps;
		double step_s = waits_for_others ? on_stage.compute_s[device_kind] + on_stage.wait_for_others_s
						 : std::max(replay_s, on_stage.read_s);
		step_s = on_stage.rows_s + std::max(step_s, on_stage.log_s);
		if (!is_own)
			step_s = std::max(step_s, taken_from_logs_s(behind.node, step, Taken::inputs));
		if (copies_.use_storage_of(behind.node))
			step_s = std::max(step_s, copies_.min_step_s(rates, on_stage.log_s, max_unwritten_steps));
		due.seconds += step_s;
	}
	return due;
}

std::optional<StageCatchUp::Offered> StageCatchUp::offered_to(int node, int32_t step) const
{
	Offered offered;
	bool has_input = false;
	for (int holder : logs_.holders()) {
		const StageLogs::Held held = logs_.held_by(holder, step);
		if (holder == node || (!held.input && !held.sums && !held.output))
			continue;
		has_input = has_input || held.input;
		// The request waits for the nodes that lack it.
		const double given_per_s = shares_.given_bytes_per_s(holder, Work::log, Priority::step, 1);
		if (held.input || held.sums)
			offered.input_bytes_per_s += given_per_s;
		if (held.sums)
			offered.sum_bytes_per_s += given_per_s;
		if (held.output)
			offered.output_bytes_per_s += given_per_s;
	}
	const StageLogs::Held own = logs_.held_by(node, step);
	if ((!own.input && !has_input) || (!own.sums && offered.sum_bytes_per_s <= 0))
		return std::nullopt;
	return offered;
}

// The stage's nodes have the sums; those of the stage before have the input too. The node asks for as many steps at
// once as it takes from nodes, and for the next one when one has come. Its storage writes them all, a turn of a copy
// between two times as many.
double StageCatchUp::taken_from_logs_s(int node, int32_t step, Taken taken) const
{
	const std::optional<Offered> offered = offered_to(node, step);
	const StageLogs::Held own = logs_.held_by(node, step);
	const RecoveryRates &rates = facts_.rates;
	const RecoveryRates::Step &step_time = step_rates(facts_, request_, step);
	const RecoveryRates::Step::Stage &on_stage = step_time.stages[stage_];
	const bool takes_output = taken == Taken::inputs_and_output && !own.output && step_time.stages.has(stage_ + 1);
	if ((own.all() && !takes_output) || !offered)
		return 0;
	const double sum_bytes = own.sums ? 0 : on_stage.sum_bytes;
	const double input_bytes = own.input ? 0 : on_stage.input_bytes;
	const double output_bytes = takes_output ? step_time.stages[stage_ + 1].input_bytes : 0;
	const auto lacking = common::narrow<int>(std::ranges::count_if(behind_, [&](const NodeBehind &behind) {
		return behind.next_step <= step && !logs_.held_by(behind.node, step).all();
	}));
	const int takers = std::max(lacking, 1);
	const auto taken_s = [&](double bytes, double offered_per_s) {
		return bytes > 0 ? bytes / shares_.log_bytes_taken_per_s(offered_per_s, takers) : 0;
	};
	const double turn_s = copies_.use_storage_of(node) ? rates.max_storage_turn_s : 0;
	return std::max({ taken_s(sum_bytes, offered->sum_bytes_per_s),
		taken_s(sum_bytes + input_bytes, offered->input_bytes_per_s),
		taken_s(output_bytes, offered->output_bytes_per_s), on_stage.fill_round_s / rates.max_providers,
		on_stage.log_s + turn_s / rates.max_providers });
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

// The nodes behind that lack a snapshot of their shard that this one has.
int StageCatchUp::takers_of_snapshots_from(int holder) const
{
	const auto &held = facts_.truth.cluster.nodes[holder].storage.snapshots;
	return common::narrow<int>(std::ranges::count_if(behind_, [&](const NodeBehind &behind) {
		const auto &own = facts_.truth.cluster.nodes[behind.node].storage.snapshots;
		return std::ranges::any_of(find_snapshots(behind),
			[&](const auto &found) { return held.contains(found.first) && !own.contains(found.first); });
	}));
}

// Until the node can install it: its log is whole through that step, with the stage's output, and its storage has it.
// pulled: this one and those before it, which come first, each behind the shard's partial sums up to it.
double StageCatchUp::snapshot_s(
	const NodeBehind &behind, const ValueName &snapshot, const PulledSnapshots &pulled) const
{
	double logs_s = 0;
	double partial_sum_bytes = 0;
	for (int32_t step = behind.next_step; step <= snapshot.step; step++) {
		if (!logs_.held_by(behind.node, step).all() && !offered_to(behind.node, step))
			return std::numeric_limits<double>::infinity();
		logs_s += taken_from_logs_s(behind.node, step, Taken::inputs_and_output);
		partial_sum_bytes += step_rates(facts_, request_, step).stages[stage_].partial_sum_bytes;
	}
	if (pulled.count == 0)
		return logs_s;

	const RecoveryRates &rates = facts_.rates;
	double offered_per_s = 0;
	for (int node : facts_.connected_nodes)
		if (facts_.truth.cluster.nodes[node].storage.snapshots.contains(snapshot))
			offered_per_s += shares_.given_bytes_per_s(
				node, Work::copy, Priority::step, takers_of_snapshots_from(node));
	const double taken_bytes = pulled.bytes + partial_sum_bytes;
	const double written_per_s = facts_.storage_rates_of(behind.node).bytes_per_s;
	// So many partial sums are asked for at once.
	const int asked_at_once = rates.max_providers * StoredObjects::ranges_per_provider;
	const int asked = partial_sum_bytes > 0 ? snapshot.step + 1 - behind.next_step : 0;
	const int parts = pulled.count * (partial_sum_bytes > 0 ? 2 : 1);  // one after another
	return logs_s + parts * (rates.first_answer_s + rates.range_retry_s) +
		std::max({ taken_bytes / shares_.log_bytes_taken_per_s(offered_per_s, 1),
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

double catch_up_s(const RecoveryFacts &facts, uint32_t request, int32_t last_step)
{
	const SimulationEnvironment &env = facts.truth.cluster.env;
	const ResourceShares shares(facts);
	const double step_s = step_made_again_s(facts, step_rates(facts, request, last_step));
	double longest_s = 0;
	double stage_before_s = 0;
	for (int stage = 0; stage < env.layout.G; stage++) {
		const StageCatchUp::Due due =
			StageCatchUp(facts, shares, request, latest_id_of(env, request), stage, last_step).last_shard();
		const bool waits_for_input = due.makes_steps_again && stage_before_s > 0;
		stage_before_s = waits_for_input ? std::max(due.seconds, stage_before_s + step_s) : due.seconds;
		longest_s = std::max(longest_s, stage_before_s);
	}
	return longest_s;
}

}  // namespace simulator
