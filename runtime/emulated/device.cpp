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
	if (!spec.padded() && !spec.core.on() && !spec.storage.on())
		return nullptr;
	return std::unique_ptr<EmulatedDevice>(new EmulatedDevice(plan, id, loop, storage_thread));
}

EmulatedDevice::EmulatedDevice(const RunPlan &plan, int id, Loop &loop, StorageThread &storage_thread)
	: spec_(plan.devices.at(id)),
	  chunk_len_(plan.set.chunk_len),
	  loop_(loop),
	  storage_thread_(storage_thread),
	  at_once_(loop)
{
	if (spec_.core.on())
		core_ = std::make_unique<EmulatedCore>(loop, spec_.core);
	if (!spec_.padded())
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

std::unique_ptr<model::ComputeDevice> EmulatedDevice::compute_device(const model::Model &model)
{
	auto device = std::make_unique<EmulatedComputeDevice>(
		model.w, spec_, costs_, core_ ? core_->shared : uncharged_core_, storage_thread_);
	if (spec_.padded())
		device->check_costs(chunk_len_, model.hp.n_used);
	return device;
}

void EmulatedDevice::log_counts() const
{
	if (core_)
		log_own(device::Line("counts core").add(core_->counts).str());
}

}  // namespace runtime
