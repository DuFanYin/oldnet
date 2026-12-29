#include "simulator/oracle/core_pace.h"

#include "common/numbers.h"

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
			share.busy_s += common::ns_to_s(device.core_charged_ns - core.last_charged_ns) /
				core_slowdown(device.id);
		}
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
