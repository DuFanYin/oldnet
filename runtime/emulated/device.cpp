#include "runtime/emulated/device.h"

#include <format>
#include <stdexcept>

#include "common/line.h"
#include "runtime/emulated/compute_device.h"
#include "runtime/log.h"

namespace runtime {

std::unique_ptr<EmulatedDevice> EmulatedDevice::for_node(
	const RunPlan &plan, int id, Loop &loop, StorageThread &storage_thread)
{
	const device::DeviceSpec &spec = plan.devices.at(id);
	if (!spec.is_cpu_emulated() && !spec.core.is_charged() && !spec.storage.has_duration())
		return nullptr;
	return std::unique_ptr<EmulatedDevice>(new EmulatedDevice(plan, id, loop, storage_thread));
}

EmulatedDevice::EmulatedDevice(const RunPlan &plan, int id, Loop &loop, StorageThread &storage_thread)
	: spec_(plan.devices.at(id)),
	  chunk_len_(plan.settings.chunk_len),
	  loop_(loop),
	  storage_thread_(storage_thread),
	  at_once_(loop)
{
	if (spec_.core.is_charged())
		core_ = std::make_unique<EmulatedCore>(loop, spec_.core);
	if (!spec_.is_cpu_emulated())
		return;
	if (plan.cost_lines.empty())
		throw std::runtime_error(std::format(
			"node {}: the plan has no costs of the host's, by which its CPU is emulated (experiments.run: calibrate)",
			id));
	costs_ = HostCosts::parse(plan.cost_lines);
	log_own(std::format("the host's costs: the plan's, {}",
		plan.calibrated.empty() ? "not said where made" : "calibrated " + plan.calibrated));
}

protocol::NodeNetwork &EmulatedDevice::network(protocol::NodeNetwork &real)
{
	if (!core_)
		return real;
	network_ = std::make_unique<EmulatedNetwork>(real, *core_, loop_);
	return *network_;
}

std::unique_ptr<model::ComputeDevice> EmulatedDevice::make_compute_device(const model::Model &model)
{
	auto device = std::make_unique<EmulatedComputeDevice>(
		model.w, spec_, costs_, core_ ? core_->shared : uncharged_core_, storage_thread_);
	if (spec_.is_cpu_emulated())
		device->check_costs(chunk_len_, model.hp.n_used);
	return device;
}

void EmulatedDevice::log_counts() const
{
	// core_charged_ns: all that the core was busy with, as a simulated device's core says it.
	if (core_)
		log_own(common::Line("counts core")
				.add(core_->counts)
				.put("core_charged_ns",
					core_->counts.core_in_ns + core_->counts.core_out_ns +
						core_->counts.core_work_ns)
				.str());
}

}  // namespace runtime
