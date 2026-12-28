#include "simulator/node/environment.h"

using namespace protocol;

namespace simulator {

SimulationEnvironment::SimulationEnvironment(const Layout &run_layout, const Settings &settings,
	const device::Devices &run_devices, const SimulationConfig &run_config, uint64_t run_seed)
	: layout(run_layout),
	  settings(settings),
	  devices(run_devices),
	  config(run_config),
	  seed(run_seed),
	  // (the member: the model keeps a reference to its settings, and the argument may be a temporary)
	  model(layout, this->settings, config.model),
	  graph(layout, make_group_config(this->settings, model.shape))
{
}

}  // namespace simulator
