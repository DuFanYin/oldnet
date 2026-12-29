#include "simulator/node/environment.h"

using namespace protocol;

namespace simulator {

SimulationEnvironment::SimulationEnvironment(const Layout &run_layout, const Settings &run_settings,
	const device::Devices &run_devices, const SimulationConfig &run_config, uint64_t run_seed)
	: layout(run_layout),
	  settings(run_settings),
	  devices(run_devices),
	  config(run_config),
	  seed(run_seed),
	  model(layout, settings, config.model),
	  graph(layout, make_group_config(settings, model.shape))
{
}

}  // namespace simulator
