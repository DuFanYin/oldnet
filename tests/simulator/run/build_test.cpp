// Tests of a run built (simulator/run/build.h): its settings the options', and with a model's data the steps in flight and
// kept that the planning decides for the run's layout, as a real node's plan has them.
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
	// no data: the settings', whatever the device's memory
	o.config.device.memory = 1000;
	CHECK(build(o, 1)->env.set.retention_steps == chosen::retention_steps && build(o, 1)->env.set.steps_in_flight == chosen::steps_in_flight);
	o.config.device.memory = 0;
	// a made-up model's data of that layout: all of it fits the compute node's own memory, so the settings' still
	planning::ModelData m = made_up(4, 7);
	m.S = 4;
	m.n_ctx = o.set.n_ctx;
	m.tokens = o.set.chunk_len;
	o.data = std::make_shared<const planning::ModelData>(m);
	const Settings all = build(o, 1)->env.set;
	CHECK(all.retention_steps == chosen::retention_steps && all.steps_in_flight == chosen::steps_in_flight &&
	      all.checkpoint_every == o.set.checkpoint_every);
	// the same budget as the planning's own, of the run's layout, network and device: a byte less than all of it takes
	// keeps fewer steps
	const Layout layout = block_layout(2, 2, 5, 1);
	device::DeviceSpec dev = o.config.device;
	dev.sock = device::compute_node.sock;
	device::NetworkSpec net = o.net;
	net.core = dev.core;
	const uint64_t cap = (uint64_t)(device::compute_node.graph_cap_mib * 1048576);
	const uint64_t peak = planning::layout_budget(m, layout, net, all, cap, dev).heaviest().peak();
	o.config.device.memory = peak - 1;
	dev.memory = peak - 1;
	const planning::Budget less = planning::layout_budget(m, layout, net, all, cap, dev);
	const Settings fit = build(o, 1)->env.set;
	CHECK(less.fits() && less.retention_steps < 16);
	CHECK(fit.retention_steps == less.retention_steps && fit.steps_in_flight == less.steps_in_flight && fit.checkpoint_every == all.checkpoint_every);
	CHECK(fit.ask_again_ms == all.ask_again_ms && fit.up_mbit == all.up_mbit);
	// what the options set is what is wanted: fewer steps kept than fit stay as set
	o.set.retention_steps = 2;
	o.set.checkpoint_every = 1;
	CHECK(build(o, 1)->env.set.retention_steps == 2 && build(o, 1)->env.set.checkpoint_every == 1);
	o.set = Settings{};
	// a plan that does not fit is refused, and so is a data of another layout: nothing is built
	o.config.device.memory = 1000;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
	o.config.device.memory = 0;
	o.P = 1;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}
