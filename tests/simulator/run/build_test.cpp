// Tests of a run built (simulator/run/build.h): its settings the options', and with a model's data the planning's budget of the
// run's layout, which refuses it as a real node's plan does; and by when a request is to be made.
#include <cmath>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>

#include "planning/budget.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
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
	o.device.memory = 1000;
	CHECK(build(o, 1)->env.set.chunk_len == o.set.chunk_len);
	o.device.memory = 0;
	// a made-up model's data of that layout, which fits the compute node's own memory: the settings are the options'
	planning::ModelData m = made_up(4, 7);
	m.S = 4;
	m.n_ctx = o.set.n_ctx;
	m.tokens = o.set.chunk_len;
	o.data = std::make_shared<const planning::ModelData>(m);
	const Settings all = build(o, 1)->env.set;
	CHECK(all.n_ctx == o.set.n_ctx && all.chunk_len == o.set.chunk_len);
	// the same budget as the planning's own, of the run's layout, network and device: built with a memory all of it
	// takes, refused with a byte less
	const Layout layout = block_layout(2, 2, 5, 1);
	device::DeviceSpec dev = o.device;
	dev.sock = device::compute_node.sock;
	device::NetworkSpec net = o.net;
	net.core = dev.core;
	const uint64_t cap = (uint64_t)(device::compute_node.graph_cap_mib * 1048576);
	uint64_t peak = planning::layout_budget(m, layout, net, all, cap, device::Devices(dev)).heaviest().peak();
	for (int k = 0; k < 8; k++) {	// (the layers divided for a memory of just that)
		dev.memory = peak;
		peak = planning::layout_budget(m, layout, net, all, cap, device::Devices(dev)).heaviest().peak();
	}
	o.device.memory = peak;
	CHECK(build(o, 1)->env.set.chunk_len == all.chunk_len);
	o.device.memory = peak - 1;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
	// one kind of the nodes' devices a byte short of the heaviest node, which any node may come to be: refused, and said
	// which nodes'; as much as it takes: built
	o.device.memory = peak + 1000;
	SimulateOptions::Kind small;
	small.name = "small", small.nodes = { 3, 4 };
	small.other.emplace_back([](device::DeviceSpec &d, double x) { d.memory = (uint64_t)x; }, (double)(peak - 1));
	o.kinds = { small };
	std::string why;
	try {
		build(o, 1);
	} catch (const std::invalid_argument &e) {
		why = e.what();
	}
	CHECK(why.find("device small (nodes 3-4)") != std::string::npos && why.find("nominal") == std::string::npos, why);
	o.kinds[0].other[0].second = (double)peak;
	CHECK(build(o, 1)->env.set.chunk_len == all.chunk_len);
	o.kinds.clear();
	// a plan that does not fit is refused, and so is a data of another layout: nothing is built
	o.device.memory = 1000;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
	o.device.memory = 0;
	o.P = 1;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}

// What a recovery's parts are to take is reckoned from the same conditions as the plan's numbers and the model's sections
// (planning/numbers.h, which formulas/ is held against): with nothing lost, the times both have are the same
TEST(run_rates_are_the_plans)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3;
	o.net.loss = o.net.late = 0;
	const Layout layout = layout_of(o);
	const Settings set = wanted(o);
	const planning::Conditions c = conditions_of(o, layout, set);
	const planning::Numbers n = planning::numbers(c, { set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.meet_ms / 1e3 });
	const Rates r = rates_of(o, layout, set);
	const auto same = [](double a, double b) { return std::fabs(a - b) <= 1e-6 * b; };
	CHECK(same(r.timeout_s, set.failure_timeout_ms / 1e3) && same(r.told_s, n.told_s) && same(r.answer_s, n.ask_again_s));
	CHECK(same(r.shard_bytes / r.up, n.pull_s), std::format("a shard pulled in {:.3f} s, by the plan {:.3f}", r.shard_bytes / r.up, n.pull_s));
	CHECK(same(r.storages[0].load_s, c.load_s), std::format("loaded in {:.3f} s, by the plan {:.3f}", r.storages[0].load_s, c.load_s));
	// a step of a token on the slowest stage: its compute and its waits
	const std::vector<double> nominal((size_t)layout.G, 1);
	const Rates::Step::Stage &g = r.token.slowest(nominal);
	CHECK(same(g.compute_s + g.wait_s, c.step_s), std::format("a step in {:.4f} s, by the plan {:.4f}", g.compute_s + g.wait_s, c.step_s));
}

// By when a request's last token is to be made follows the run's pace: with nothing lost it is made within that, and
// not in a third of it; so it is with the asks not kept, which takes longer; and twice the tokens are to take longer
TEST(run_made_within)
{
	SimulateOptions o;	// three stages of three shards, two nodes a shard and four more
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3;
	const double within = made_within(o);
	const RunResult r = run(o, 1, false);
	CHECK(r.ok && r.made - o.start < within && r.made - o.start > within / 3, std::format("made {:.1f} s after its start, within {:.1f}", r.made - o.start, within));
	SimulateOptions off = o;
	off.set.asks_kept = 0;
	const RunResult slower = run(off, 1, false);
	CHECK(slower.ok && slower.made > r.made && slower.made - o.start < made_within(off),
	      std::format("made {:.1f} s after its start, within {:.1f}", slower.made - o.start, made_within(off)));
	SimulateOptions twice = o;
	twice.n_gen *= 2;
	CHECK(made_within(twice) > 1.5 * within);
}

// Nodes of other kinds of device (--kind): each as the others but for what its options say; a slow node (--slow) takes
// three times as long to compute, and is as the others in all else
TEST(run_devices)
{
	SimulateOptions o;
	o.G = 2, o.P = 2, o.replication = 2, o.spares = 0, o.store = 2;
	CHECK(parse(o, { "--kind", "old:1,4-5:mem-gbs=0.25,storage-mbs=10", "--storage-ms", "2", "--slow", "7", "--mem-mb", "200" }));
	const device::Devices d = devices_of(o);
	CHECK(d.kinds.size() == 3 && d.at(0).gbs == 0.5 && d.at(0).storage.mbs == 20 && d.at(0).storage.ms == 2);
	for (int n : { 1, 4, 5 })
		CHECK(d.kinds[(size_t)d.kind(n)].name == "old" && d.at(n).storage.mbs == 10 && d.at(n).storage.ms == 2 && d.at(n).memory == 200ull << 20 &&
		      d.times_slower(d.kind(n)) == 2);
	CHECK(d.kinds[(size_t)d.kind(7)].name == "slow" && d.times_slower(d.kind(7)) == 3 && d.at(7).storage.mbs == 20 && d.at(7).core.in == d.at(0).core.in);
	for (int n : { 0, 2, 3, 6 })
		CHECK(d.kind(n) == 0);
	CHECK(describe(o).find(" kind old:1,4-5:mem-gbs=0.25,storage-mbs=10") != std::string::npos, describe(o));
	for (const char *bad : { "", "old", "old:1", ":1:mem-mb=1", "old:x:mem-mb=1", "old:3-1:mem-mb=1", "old:1:mem-mb", "old:1:mem-mb=1x", "old:1:n-gen=4", "old:1,:mem-mb=1" })
		CHECK(!parse(o, { "--kind", bad }), bad);
	o.kinds.clear();
	CHECK(parse(o, { "--kind", "old:8:mem-mb=100" }));	// (nodes 0 to 7 there are)
	CHECK_THROWS(devices_of(o), std::invalid_argument);
}
