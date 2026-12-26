// Tests of a run built (simulator/run/build.h): its settings the options', and with a model's data the planning's budget of the
// run's layout, which refuses it as a real node's plan does.
#include <memory>
#include <stdexcept>

#include "planning/budget.h"
#include "simulator/run/build.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace protocol;
using namespace simulator;

TEST(run_planned)
{
	SimulateOptions o;	// two stages of two shards, a node a shard and one more
	o.G = 2;
	o.P = 2;
	o.replication = 1;
	o.spares = 1;
	o.store = 1;
	// no data: built, whatever the device's memory
	o.config.device.memory = 1000;
	CHECK(build(o, 1)->env.set.checkpoint_every == o.set.checkpoint_every);
	o.config.device.memory = 0;
	// a made-up model's data of that layout, which fits the compute node's own memory: the settings are the options'
	planning::ModelData m = made_up(4, 7);
	m.S = 4;
	m.n_ctx = o.set.n_ctx;
	m.tokens = o.set.chunk_len;
	o.data = std::make_shared<const planning::ModelData>(m);
	const Settings all = build(o, 1)->env.set;
	CHECK(all.checkpoint_every == o.set.checkpoint_every && all.chunk_len == o.set.chunk_len);
	// the same budget as the planning's own, of the run's layout, network and device: built with a memory all of it
	// takes, refused with a byte less
	const Layout layout = block_layout(2, 2, 5, 1);
	device::DeviceSpec dev = o.config.device;
	dev.sock = device::compute_node.sock;
	device::NetworkSpec net = o.net;
	net.core = dev.core;
	const uint64_t cap = (uint64_t)(device::compute_node.graph_cap_mib * 1048576);
	uint64_t peak = planning::layout_budget(m, layout, net, all, cap, dev).heaviest().peak();
	for (int k = 0; k < 8; k++) {	// (the layers divided for a memory of just that)
		dev.memory = peak;
		peak = planning::layout_budget(m, layout, net, all, cap, dev).heaviest().peak();
	}
	o.config.device.memory = peak;
	CHECK(build(o, 1)->env.set.checkpoint_every == all.checkpoint_every);
	o.config.device.memory = peak - 1;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
	// a plan that does not fit is refused, and so is a data of another layout: nothing is built
	o.config.device.memory = 1000;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
	o.config.device.memory = 0;
	o.P = 1;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}
