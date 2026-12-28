#include "simulator/oracle/core_pace.h"

using namespace protocol;

namespace simulator {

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
			CoreShare &share = is_recovering || lacks_something ? core.recovering : core.steady;
			share.seconds++;
			share.busy_s += (device.core_charged_ns - core.last_charged_ns) / 1e9;
		}
		core.power_epoch = device.power_epoch;
		core.last_charged_ns = device.core_charged_ns;
	}
}

void CorePace::on_run_end()
{
	add_busiest_core(RecoveryPart::core_steady, &CoreUse::steady);
	add_busiest_core(RecoveryPart::core_recovery, &CoreUse::recovering);
}

void CorePace::add_busiest_core(RecoveryPart part, CoreShare CoreUse::*share)
{
	constexpr double min_core_seconds = 5;  // less says too little; no formula gives the number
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
