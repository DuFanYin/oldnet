// Tests of a run built (simulator/run/build.h): its settings the options', and with a model's data the planning's budget of the
// run's layout, which refuses it as a real node's plan does; the timeout of the largest layout, none given; by when a
// request is to be made; and a node that comes to take more memory than its device has.
#include <cmath>
#include <filesystem>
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
	const auto small = [](uint64_t bytes) { return std::format("small:3-4:mem-mb={:.17g}", (double)bytes / 1048576); };
	o.kinds = { small(peak - 1) };
	std::string why;
	try {
		build(o, 1);
	} catch (const std::invalid_argument &e) {
		why = e.what();
	}
	CHECK(why.find("device small (nodes 3-4)") != std::string::npos && why.find("nominal") == std::string::npos, why);
	o.kinds = { small(peak) };
	CHECK(build(o, 1)->env.set.chunk_len == all.chunk_len);
	o.kinds.clear();
	// a plan that does not fit is refused, and so is a data of another layout: nothing is built
	o.device.memory = 1000;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
	o.device.memory = 0;
	o.P = 1;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}

// A layout of one shard is refused with a model's data and without, as a real node's plan refuses it
TEST(run_of_one_shard_refused)
{
	SimulateOptions o;
	o.G = 1, o.P = 1, o.spares = 0, o.store = 1;
	for (int nodes : { 1, 3 }) {
		o.replication = nodes;
		CHECK_THROWS(build(o, 1), std::invalid_argument);
	}
	o.G = 2, o.replication = 1;
	CHECK(build(o, 1)->env.layout.N == 2);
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
	const std::vector<int> nominal((size_t)layout.G, 0);
	const Rates::Step::Stage &g = r.token.stages[r.token.slowest(nominal)];
	CHECK(same(g.compute_s[0] + g.wait_s, c.step_s), std::format("a step in {:.4f} s, by the plan {:.4f}", g.compute_s[0] + g.wait_s, c.step_s));
}

// The target layout's plan, of the model's data, has each stage wait at the all-reduces its profile has, which the model's
// own plan of a stage says: as many, of the same bytes, with the same handed on
TEST(plan_waits_where_the_profile_does)
{
	const std::filesystem::path profiles = std::filesystem::path(__FILE__).parent_path() / "../../../simulator/profiles";
	SimulateOptions o;
	CHECK(parse(o, { "--stages", "20", "--P", "16", "--replication", "1", "--spares", "0", "--store", "8", "--profile", (profiles / "qwen4-20x16.txt").string(),
			 "--model-data", (profiles / "qwen4-20x16-data.txt").string() }));
	const Layout layout = layout_of(o);
	const Settings set = wanted(o);
	const planning::Demands plan = planning::demands_of(*o.data, layout, planned(o, layout, set).first, o.device.gbs);
	const ModelOnLayout profile(layout, set, o.config.model);
	for (int g = 0; g < layout.G; g++) {
		const ModelShape::Stage &a = plan.shape.stages[(size_t)g], &b = profile.shape.stages[(size_t)g];
		CHECK(a.allreduces == b.allreduces && a.handoff == b.handoff, std::format("stage {}: {} all-reduces, {} by the profile", g, a.allreduces.size(), b.allreduces.size()));
	}
}

// With no failure timeout given a run's is one its layout can go by, of the largest too: the settings' own where that is
// enough, and the least the layout leaves it where that is more (nodes that meet half as often)
TEST(run_timeout_not_given)
{
	SimulateOptions o;	// 20 stages of 16 shards, five nodes a shard and one more
	o.G = 20, o.P = 16, o.replication = 5, o.spares = 1, o.store = 5;
	const Layout layout = layout_of(o);
	const auto fails = [&](const Settings &set) {
		return planning::numbers(conditions_of(o, layout, set), { set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.meet_ms / 1e3 }).fails;
	};
	CHECK(layout.N == 1601 && wanted(o).failure_timeout_ms == o.set.failure_timeout_ms && fails(wanted(o)).empty());
	o.set.meet_ms *= 2;
	const Settings set = wanted(o);
	CHECK(set.failure_timeout_ms > o.set.failure_timeout_ms && fails(set).empty(), std::format("{} ms", set.failure_timeout_ms));
	Settings given = set;
	given.failure_timeout_ms = o.set.failure_timeout_ms;
	CHECK(!fails(given).empty());
}

// A node whose memory the prompt's steps take it past goes off then, and stays off: the request is done without it, and
// the run is not right for it, and says which node and when. With the memory the others have it is
TEST(run_out_of_memory)
{
	const auto with = [](const char *memory) {
		SimulateOptions o;
		o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3;
		CHECK(parse(o, { "--mem-mb", "200", "--kind", std::string("small:4:mem-mb=") + memory }));
		return run(o, 1, false);
	};
	const RunResult small = with("169.5"), enough = with("200");
	CHECK(enough.ok && enough.done && enough.spare == 22 - 9);
	CHECK(small.done && !small.ok && small.wrong == 0 && small.spare == 21 - 9 && small.problems.size() == 1);
	CHECK(small.problems[0].find("node 4: out of memory") != std::string::npos && std::stod(small.problems[0].substr(3)) > 1, small.problems[0]);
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
		      d.slower(d.kind(n)).reads == 2 && d.slower(d.kind(n)).ops == 1);
	CHECK(d.kinds[(size_t)d.kind(7)].name == "slow" && d.slower(d.kind(7)).reads == 3 && d.slower(d.kind(7)).ops == 3 && d.at(7).storage.mbs == 20 && d.at(7).core.in == d.at(0).core.in);
	for (int n : { 0, 2, 3, 6 })
		CHECK(d.kind(n) == 0);
	CHECK(describe(o).find(" kind old:1,4-5:mem-gbs=0.25,storage-mbs=10") != std::string::npos, describe(o));
	// what no run could go by is refused as the run is built, not taken for another: a kind (device/kinds.h), a node of two,
	// a value of the nominal device; and its memory's speed alone, which would change nothing
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{ { "--kind", "old:1" }, { "--kind", "old:8:mem-mb=100" }, { "--kind", "old:1:slow=2" },
											  { "--kind", "old:1:mem-gbs=0" }, { "--kind", "old:1:mem-mb=100", "--slow", "1" }, { "--slow", "8" } }) {
		SimulateOptions x = o;
		x.kinds.clear();
		x.slow.clear();
		CHECK(parse(x, bad), bad[1]);
		CHECK_THROWS(devices_of(x), std::invalid_argument);
	}
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{ { "--mem-gbs", "0.25" }, { "--storage-mbs", "-1" }, { "--mem-mb", "0" }, { "--kind" } })
		CHECK(!parse(o, bad), bad[0]);
}

// The longest a run may take is of the slowest of its nodes: with every node's memory 25 times as slow a request is done
// yet, later than a run on the nominal device is given
TEST(run_of_slow_nodes_is_given_the_time)
{
	SimulateOptions o;
	o.G = 2, o.P = 2, o.replication = 1, o.spares = 0, o.store = 1, o.n_gen = 40;
	const uint64_t nominal = longest(o, *build(o, 1));
	o.kinds = { "old:0-3:mem-gbs=0.02" };
	const RunResult r = run(o, 1, false);
	CHECK(r.done && r.made > nominal / 1e9, std::format("made at {:.0f} s, a run of the nominal device is given {:.0f} s", r.made, nominal / 1e9));
}
