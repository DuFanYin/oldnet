// Tests of a run's settings (simulator/run.h, build): the options', and with a model's data the steps in flight and kept
// that the planning decides for the run's layout, as a real node's plan has them.
#include <memory>
#include <stdexcept>

#include "planning/budget.h"
#include "simulator/run.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace protocol;
using namespace simulator;

// a KV cache's bytes by its shard's stage, as the profile gives them (here three stages' of the target layout, whose files
// of 128 positions are of these sizes); a profile of other stages than the layout's is refused
TEST(checkpoint_bytes_by_stage)
{
	SimulateOptions o;
	o.G = 3;
	o.P = 2;
	o.host.model.checkpoint_bytes = { 569376, 137248, 274464 };
	o.host.model.checkpoint_position_bytes = { 4, 1348, 4 };
	const auto sim = build(o, 1);
	const World &w = sim->world;
	CHECK(w.kv_cache_bytes(0, 128) == 569888 && w.kv_cache_bytes(1, 128) == 309792 && w.kv_cache_bytes(2, 128) == 274976);
	CHECK(w.kv_cache_most(128) == 569888 && w.kv_cache_most(2048) == 137248 + 1348 * 2048);
	o.G = 2;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}

// a step's time on a stage: its weights read, its ops beyond that and each token more, as the profile gives them; and the
// last stage's rows of the head computed beside the other shards', not before them: with rows of 200 ms a token takes 200 ms
// more than with none, not 400
TEST(step_time_by_tokens)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 2;
	FakeModel &m = o.host.model;
	CHECK(m.ms_of(0) == 260 && m.ms_of(1, 8) == 260 + 7 * 13);
	m.stage_ms = { 100, 80 };
	m.stage_ops_ms = { 10, 5 };
	m.stage_token_ms = { 8, 7 };
	CHECK(m.ms_of(0) == 110 && m.ms_of(0, 8) == 166 && m.ms_of(1, 2) == 92);
	auto total = [&](double head_ms) {
		SimulateOptions x = o;
		x.host.model.head_ms = head_ms;
		x.n_gen = 9;
		const auto sim = build(x, 1);
		sim->run_until(s_ns(60), [&] { return sim->requester_of(1) && sim->requester_of(1)->done(); });
		return (double)sim->world.queue.now / 1e6;
	};
	const double more = (total(200) - total(0)) / 9;
	CHECK(more > 190 && more < 230);
}

TEST(run_planned)
{
	SimulateOptions o;	// two stages of two shards, a node a shard and one more
	o.G = 2;
	o.P = 2;
	o.replication = 1;
	o.spares = 1;
	o.store = 1;
	// no data: the settings', whatever the device's memory
	o.host.device.memory = 1000;
	CHECK(build(o, 1)->world.set.retention_steps == chosen::retention_steps && build(o, 1)->world.set.steps_in_flight == chosen::steps_in_flight);
	o.host.device.memory = 0;
	// a made-up model's data of that layout: all of it fits the compute node's own memory, so the settings' still
	planning::ModelData m = made_up(4, 7);
	m.S = 4;
	m.n_ctx = o.set.n_ctx;
	m.tokens = o.set.chunk_len;
	o.data = std::make_shared<const planning::ModelData>(m);
	const Settings all = build(o, 1)->world.set;
	CHECK(all.retention_steps == chosen::retention_steps && all.steps_in_flight == chosen::steps_in_flight &&
	      all.checkpoint_every == o.set.checkpoint_every);
	// the same budget as the planning's own, of the run's layout, network and device: a byte less than all of it takes
	// keeps fewer steps
	const Layout layout = block_layout(2, 2, 5, 1);
	device::DeviceSpec dev = o.host.device;
	dev.sock = device::compute_node.sock;
	device::NetworkSpec net = o.net;
	net.core = dev.core;
	const uint64_t cap = (uint64_t)(device::compute_node.graph_cap_mib * 1048576);
	const uint64_t peak = planning::layout_budget(m, layout, net, all, cap, dev).heaviest().peak();
	o.host.device.memory = peak - 1;
	dev.memory = peak - 1;
	const planning::Budget less = planning::layout_budget(m, layout, net, all, cap, dev);
	const Settings fit = build(o, 1)->world.set;
	CHECK(less.fits() && less.retention_steps < 16);
	CHECK(fit.retention_steps == less.retention_steps && fit.steps_in_flight == less.steps_in_flight && fit.checkpoint_every == all.checkpoint_every);
	CHECK(fit.ask_again_ms == all.ask_again_ms && fit.up_mbit == all.up_mbit);
	// what the options set is what is wanted: fewer steps kept than fit stay as set
	o.set.retention_steps = 2;
	o.set.checkpoint_every = 1;
	CHECK(build(o, 1)->world.set.retention_steps == 2 && build(o, 1)->world.set.checkpoint_every == 1);
	o.set = Settings{};
	// a plan that does not fit is refused, and so is a data of another layout: nothing is built
	o.host.device.memory = 1000;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
	o.host.device.memory = 0;
	o.P = 1;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}
