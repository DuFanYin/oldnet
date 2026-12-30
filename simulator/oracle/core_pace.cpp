#include "simulator/oracle/core_pace.h"

#include <algorithm>
#include <vector>

#include "common/numbers.h"
#include "simulator/oracle/expected_step_time.h"

using namespace protocol;

namespace simulator {

void CorePace::on_kv_cache_step_changed(int node)
{
	const int shard = facts_.truth.loaded_shard(node);
	if (shard == no_shard)
		return;
	forget_steps_if_wiped(node);
	const int stage = facts_.truth.cluster.env.layout.stage(shard);
	for (uint32_t request : facts_.requests_to_progress) {
		const int32_t step = facts_.truth.kv_cache_step(node, request);
		int32_t &last_taken = core_uses_[node]
					      .last_steps_taken.try_emplace({ request, stage }, before_first_step)
					      .first->second;
		if (step == last_taken + 1)
			add_further_pieces(node, shard, request, step);
		last_taken = std::max(last_taken, step);
	}
}

// A wiped storage counts its incarnations from the start again.
void CorePace::forget_steps_if_wiped(int node)
{
	const SimulatedDevice &device = facts_.truth.cluster.nodes[node].device;
	CoreUse &core = core_uses_[node];
	if (device.power_epoch != core.power_epoch_of_steps && device.incarnation <= core.incarnation)
		core.last_steps_taken.clear();
	core.power_epoch_of_steps = device.power_epoch;
	core.incarnation = device.incarnation;
}

void CorePace::add_further_pieces(int node, int shard, uint32_t request, int32_t step)
{
	using PiecesCore = RecoveryRates::Step::Stage::PiecesCore;
	const RecoveryRates::Step &rates = step_rates(facts_, request, step);
	const RecoveryRates::Step &token_step = facts_.rates.token_step;
	if (&rates == &token_step)
		return;
	const auto further_s = [&](int stage, double PiecesCore::*part) {
		return rates.stages[stage].pieces_core.*part - token_step.stages[stage].pieces_core.*part;
	};
	const Layout &layout = facts_.truth.cluster.env.layout;
	const int stage = layout.stage(shard);
	core_uses_[node].further_pieces_s += further_s(stage, &PiecesCore::taken_s);

	std::map<int, std::vector<int>> givers;  // by shard: the nodes that make the step or have made it
	for (const auto &[other, of_shard] : facts_.truth.nodes_with_loaded_shard()) {
		const int of_stage = layout.stage(of_shard);
		const bool can_give = of_shard != shard && (of_stage == stage || of_stage == stage - 1);
		if (can_give && facts_.truth.kv_cache_step(other, request) >= step - 1)
			givers[of_shard].push_back(other);
	}
	for (const auto &[of_shard, nodes] : givers) {
		const bool is_own_stage = layout.stage(of_shard) == stage;
		const double given_s = is_own_stage ? further_s(stage, &PiecesCore::given_in_stage_s) / (layout.P - 1)
						    : further_s(stage - 1, &PiecesCore::given_on_s) / layout.P;
		for (int giver : nodes)
			core_uses_[giver].further_pieces_s += given_s / static_cast<double>(nodes.size());
	}
}

void CorePace::count_second(bool is_recovering)
{
	const SimulatedCluster &cluster = facts_.truth.cluster;
	const bool is_counted = !facts_.requests_to_progress.empty() && facts_.is_measuring();
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const SimulatedDevice &device = simulated_node.device;
		CoreUse &core = core_uses_[device.id];
		const bool ran_all_along = core.power_epoch == device.power_epoch && cluster.is_running(device.id);
		if (is_counted && ran_all_along) {
			const bool lacks_something = !facts_.truth.missing_objects(device.id).empty();
			const bool is_steady = !is_recovering && !lacks_something;
			CoreShare &share = is_steady ? core.steady : core.recovering;
			share.seconds++;
			share.busy_s += common::ns_to_s(device.core_charged_ns - core.last_charged_ns) /
				core_slowdown(device.id);
			if (is_steady)
				share.busy_s -= core.further_pieces_s;
		}
		core.further_pieces_s = 0;
		core.power_epoch = device.power_epoch;
		core.last_charged_ns = device.core_charged_ns;
	}
}

double CorePace::core_slowdown(int node) const
{
	const device::Devices &devices = facts_.truth.cluster.env.devices;
	const uint64_t nominal_ps = devices.nominal().core.instruction_ps;
	return nominal_ps ? common::ratio(devices.at(node).core.instruction_ps, nominal_ps) : 1;
}

void CorePace::on_run_end()
{
	add_busiest_core(RecoveryPart::core_steady, &CoreUse::steady);
	add_busiest_core(RecoveryPart::core_recovery, &CoreUse::recovering);
}

void CorePace::add_busiest_core(RecoveryPart part, CoreShare CoreUse::*share)
{
	// Work counts when it is charged, not when it is done, so a short look can be off by what waits. Chosen by
	// hand.
	constexpr double min_core_seconds = 5;
	int busiest = no_node;
	double max_share = 0;
	for (const auto &[node, core] : core_uses_) {
		const CoreShare &of_node = core.*share;
		if (of_node.seconds >= min_core_seconds && of_node.busy_share() > max_share) {
			max_share = of_node.busy_share();
			busiest = node;
		}
	}
	if (busiest == no_node)
		return;
	const CoreShare &of_busiest = core_uses_[busiest].*share;
	measured_.add({ .part = part,
		.node = busiest,
		.shard = facts_.truth.current_shard(busiest),
		.ended_at_s = facts_.now_s(),
		.took_s = of_busiest.busy_s,
		.expected_s = of_busiest.seconds });
}

}  // namespace simulator
