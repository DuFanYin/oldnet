#include "simulator/node/environment.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <print>
#include <stdexcept>

using namespace protocol;

namespace simulator {

SimulationEnvironment::SimulationEnvironment(const Layout &l, const Settings &s, const device::Devices &d, const SimulationConfig &c, uint64_t seed_)
	: layout(l), set(s), devices(d), config(c), seed(seed_), model(layout, set, config.model), graph(layout, terms_of(set, model.shape))
{
}

}	// namespace simulator
