// Tests of building a run (simulator/run/build.h): its settings; its plan with model data, which can refuse it as a
// real node's plan does; the failure timeout when none is given; when a request is due; its devices; and a node that
// takes more memory than it has.
#include <cmath>
#include <filesystem>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "planning/budget.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace protocol;
using namespace simulator;

TEST(build_refuses_a_plan_that_does_not_fit)
{
	SimulateOptions options;  // two stages of two shards, a node on each and one more
	options.G = 2;
	options.P = 2;
	options.replication = 1;
	options.extra_nodes = 1;
	options.shards_per_node = 1;
	// Without model data it is built, whatever the device's memory.
	options.device.memory_bytes = 1000;
	CHECK(build(options, 1)->env.settings.chunk_len == options.settings.chunk_len);
	options.device.memory_bytes = 0;
	// A made-up model's data of this layout, which fits into the compute node's own memory. The settings are the
	// options'.
	planning::ModelData model_data = make_made_up_data(4, 7);
	model_data.S = 4;
	model_data.n_ctx = options.settings.n_ctx;
	model_data.tokens = options.settings.chunk_len;
	options.model_data = std::make_shared<const planning::ModelData>(model_data);
	const Settings settings = build(options, 1)->env.settings;
	CHECK(settings.n_ctx == options.settings.n_ctx && settings.chunk_len == options.settings.chunk_len);
	// The budget is the one the planning makes for this layout, network and device: with exactly the memory it
	// needs the run is built, and with a byte less it is refused.
	const Layout layout = make_block_layout(2, 2, 5, 1);
	device::DeviceSpec device_spec = options.device;
	device_spec.socket_limits = device::compute_node.socket_limits;
	device::NetworkSpec network = options.network;
	network.core = device_spec.core;
	const uint64_t graph_cap = (uint64_t)(device::compute_node.graph_cap_mib * 1048576);
	uint64_t peak =
		planning::layout_budget(model_data, layout, network, settings, graph_cap, device::Devices(device_spec))
			.heaviest()
			.peak();
	// The layers are divided to fit the memory given, so the peak for exactly that memory has to be approached.
	for (int round = 0; round < 8; round++) {
		device_spec.memory_bytes = peak;
		peak = planning::layout_budget(
			model_data, layout, network, settings, graph_cap, device::Devices(device_spec))
			       .heaviest()
			       .peak();
	}
	options.device.memory_bytes = peak;
	CHECK(build(options, 1)->env.settings.chunk_len == settings.chunk_len);
	options.device.memory_bytes = peak - 1;
	CHECK_THROWS(build(options, 1), std::invalid_argument);
	// One kind of device has a byte less than the heaviest node needs. Any node may come to be the heaviest, so the
	// run is refused, and the reason names the nodes of that kind. With just enough it is built.
	options.device.memory_bytes = peak + 1000;
	const auto small = [](uint64_t bytes) {
		return std::format("small:3-4:mem-mb={:.17g}", (double)bytes / 1048576);
	};
	options.kinds = { small(peak - 1) };
	std::string why;
	try {
		build(options, 1);
	} catch (const std::invalid_argument &error) {
		why = error.what();
	}
	CHECK(why.find("device small (nodes 3-4)") != std::string::npos && why.find("nominal") == std::string::npos,
		why);
	options.kinds = { small(peak) };
	CHECK(build(options, 1)->env.settings.chunk_len == settings.chunk_len);
	options.kinds.clear();
	// A plan that does not fit is refused, and so is data of another layout.
	options.device.memory_bytes = 1000;
	CHECK_THROWS(build(options, 1), std::invalid_argument);
	options.device.memory_bytes = 0;
	options.P = 1;
	CHECK_THROWS(build(options, 1), std::invalid_argument);
}

// A layout of one shard is refused, as a real node's plan refuses it.
TEST(build_refuses_a_layout_of_one_shard)
{
	SimulateOptions options;
	options.G = 1, options.P = 1, options.extra_nodes = 0, options.shards_per_node = 1;
	for (int nodes : { 1, 3 }) {
		options.replication = nodes;
		CHECK_THROWS(build(options, 1), std::invalid_argument);
	}
	options.G = 2, options.replication = 1;
	CHECK(build(options, 1)->env.layout.N == 2);
}

// The rates of a recovery are worked out from the same conditions as the plan's numbers (planning/numbers.h). If
// nothing is lost on the way, the times that both have are the same.
TEST(build_gives_recovery_rates_that_match_the_plans_numbers)
{
	SimulateOptions options = small_layout(16);
	options.network.loss = options.network.late_probability = 0;
	const Layout layout = layout_of(options);
	const Settings settings = run_settings(options);
	const planning::Conditions conditions = conditions_of(options, layout, settings);
	const planning::Numbers numbers = planning::numbers(conditions,
		{ settings.failure_timeout_ms / 1e3, settings.refresh_interval_ms / 1e3,
			settings.gossip_interval_ms / 1e3 });
	const RecoveryRates rates = rates_of(options, layout, settings);
	const auto same = [](double a, double b) { return std::fabs(a - b) <= 1e-6 * b; };
	CHECK(same(rates.timeout_s, settings.failure_timeout_ms / 1e3) &&
		same(rates.spread_s, numbers.gossip_spread_s) && same(rates.first_answer_s, numbers.retry_interval_s));
	CHECK(same(rates.shard_bytes / rates.uplink_bytes_per_s, numbers.pull_s),
		std::format("a shard pulled in {:.3f} s, by the plan {:.3f}",
			rates.shard_bytes / rates.uplink_bytes_per_s, numbers.pull_s));
	CHECK(same(rates.storage_by_device_kind[0].load_s, conditions.load_s),
		std::format("loaded in {:.3f} s, by the plan {:.3f}", rates.storage_by_device_kind[0].load_s,
			conditions.load_s));
	// A step of one token on the slowest stage: its compute and its waits.
	const std::vector<int> nominal((size_t)layout.G, 0);
	const RecoveryRates::Step::Stage &stage = rates.token_step.stages[rates.token_step.slowest_stage(nominal)];
	CHECK(same(stage.compute_s[0] + stage.wait_for_others_s, conditions.step_s),
		std::format("a step in {:.4f} s, by the plan {:.4f}", stage.compute_s[0] + stage.wait_for_others_s,
			conditions.step_s));
}

// At the end of a range, what is missing is asked for again until it has come. Pieces lost in a burst are one loss, and
// late pieces are as many as they are: a range has 586 pieces, and some 58 of them are late if a tenth is. So bursts of
// loss make the wait shorter only for what is lost, and never shorter than what is late takes by itself.
TEST(build_counts_late_pieces_one_by_one_and_lost_ones_by_bursts)
{
	const auto wait_s = [](double loss, double burst_ms, double late_probability) {
		SimulateOptions options = small_layout(16);
		options.network.loss = loss;
		options.network.burst_ms = burst_ms;
		options.network.late_probability = late_probability;
		return rates_of(options, layout_of(options), run_settings(options)).range_retry_s;
	};
	const double lost = wait_s(0.05, 0, 0), lost_in_bursts = wait_s(0.05, 62, 0), late = wait_s(0, 0, 0.1);
	const double both = wait_s(0.05, 0, 0.1), both_in_bursts = wait_s(0.05, 62, 0.1);
	const std::string text =
		std::format("lost {:.3f} s, in bursts {:.3f}, late {:.3f}, both {:.3f}, in bursts {:.3f}", lost,
			lost_in_bursts, late, both, both_in_bursts);
	CHECK(wait_s(0, 62, 0) == 0, text);
	CHECK(lost_in_bursts > 0 && lost_in_bursts < lost / 4, text);
	CHECK(late == wait_s(0, 62, 0.1), text);
	CHECK(both_in_bursts > late && both_in_bursts < both, text);
}

// For the target layout, the plan made from the model's data and the simulator's profile agree on each stage's
// all-reduces: on how many there are, on their bytes, and on the handoff.
TEST(build_plans_the_same_allreduces_as_the_profile)
{
	const std::filesystem::path profiles =
		std::filesystem::path(__FILE__).parent_path() / "../../../simulator/profiles";
	SimulateOptions options;
	CHECK(parse(options,
		{ "--stages", "20", "--shards-per-stage", "16", "--replication", "1", "--extra-nodes", "0",
			"--shards-per-node", "8", "--profile", (profiles / "qwen4-20x16.txt").string(), "--model-data",
			(profiles / "qwen4-20x16-data.txt").string() }));
	const Layout layout = layout_of(options);
	const Settings settings = run_settings(options);
	const planning::Demands plan = planning::demands_of(
		*options.model_data, layout, plan_of(options, layout, settings).first, options.device.memory_gbs);
	const ModelOnLayout profile(layout, settings, options.config.model);
	for (int stage = 0; stage < layout.G; stage++) {
		const ModelShape::StageShape &planned = plan.shape.stages[(size_t)stage],
					     &profiled = profile.shape.stages[(size_t)stage];
		CHECK(planned.allreduces == profiled.allreduces && planned.handoff == profiled.handoff,
			std::format("stage {}: {} all-reduces, {} by the profile", stage, planned.allreduces.size(),
				profiled.allreduces.size()));
	}
}

// If no failure timeout is given, a run gets one that its layout can go by, even the largest: the settings' own if that
// is enough, else the least that the layout allows, here when nodes gossip half as often.
TEST(build_chooses_a_failure_timeout_that_the_layout_allows)
{
	SimulateOptions options;  // 20 stages of 16 shards, five nodes on each and one more
	options.G = 20, options.P = 16, options.replication = 5, options.extra_nodes = 1, options.shards_per_node = 5;
	const Layout layout = layout_of(options);
	const auto broken_premises = [&](const Settings &settings) {
		return planning::numbers(conditions_of(options, layout, settings),
			{ settings.failure_timeout_ms / 1e3, settings.refresh_interval_ms / 1e3,
				settings.gossip_interval_ms / 1e3 })
			.broken_premises;
	};
	CHECK(layout.N == 1601 && run_settings(options).failure_timeout_ms == options.settings.failure_timeout_ms &&
		broken_premises(run_settings(options)).empty());
	options.settings.gossip_interval_ms *= 2;
	const Settings settings = run_settings(options);
	CHECK(settings.failure_timeout_ms > options.settings.failure_timeout_ms && broken_premises(settings).empty(),
		std::format("{} ms", settings.failure_timeout_ms));
	Settings given = settings;
	given.failure_timeout_ms = options.settings.failure_timeout_ms;
	CHECK(!broken_premises(given).empty());
}

// The prompt's steps take one node past its memory. It goes off and stays off, and the request is finished without it.
// The run fails, and says which node and when. With as much memory as the others, it passes.
TEST(build_limits_each_node_to_its_devices_memory)
{
	const auto with = [](const char *memory) {
		SimulateOptions options = small_layout(16);
		CHECK(parse(options, { "--mem-mb", "200", "--kind", std::string("small:4:mem-mb=") + memory }));
		return run(options, 1);
	};
	const RunResult small = with("169.5"), enough = with("200");
	CHECK(enough.is_ok && enough.is_done && enough.extra_node_count == 22 - 9);
	CHECK(small.is_done && !small.is_ok && small.wrong_count == 0 && small.extra_node_count == 21 - 9 &&
		small.problems.size() == 1);
	CHECK(small.problems[0].find("node 4: out of memory") != std::string::npos &&
			std::stod(small.problems[0].substr(3)) > 1,
		small.problems[0]);
}

// When a request is due follows the run's pace. If nothing is lost it is made in that time, but not in a third of it.
// With kept asks off it takes longer, and is still made in time. Twice the tokens get more time.
TEST(build_max_run_s_follows_the_pace_of_the_run)
{
	const SimulateOptions options = small_layout(16);
	const double max_s = longest_unharmed_request_s(options);
	const RunResult result = run(options, 1);
	CHECK(result.is_ok && result.last_request_completed_at_s - options.first_start_s < max_s &&
			result.last_request_completed_at_s - options.first_start_s > max_s / 3,
		std::format("made {:.1f} s after its start, within {:.1f}",
			result.last_request_completed_at_s - options.first_start_s, max_s));
	SimulateOptions without_kept_asks = options;
	without_kept_asks.settings.kept_asks = 0;
	const RunResult slower_result = run(without_kept_asks, 1);
	CHECK(slower_result.is_ok && slower_result.last_request_completed_at_s > result.last_request_completed_at_s &&
			slower_result.last_request_completed_at_s - options.first_start_s <
				longest_unharmed_request_s(without_kept_asks),
		std::format("made {:.1f} s after its start, within {:.1f}",
			slower_result.last_request_completed_at_s - options.first_start_s,
			longest_unharmed_request_s(without_kept_asks)));
	SimulateOptions twice_the_tokens = options;
	twice_the_tokens.n_gen *= 2;
	CHECK(longest_unharmed_request_s(twice_the_tokens) > 1.5 * max_s);
}

// Nodes of other kinds of device (--kind) differ from the others only in what their options say. A slow node (--slow)
// takes three times as long to compute, and is like the others in everything else.
TEST(build_gives_each_node_the_device_of_its_kind)
{
	SimulateOptions options;
	options.G = 2, options.P = 2, options.replication = 2, options.extra_nodes = 0, options.shards_per_node = 2;
	CHECK(parse(options,
		{ "--kind", "old:1,4-5:mem-gbs=0.25,storage-mbs=10", "--storage-ms", "2", "--slow", "7", "--mem-mb",
			"200" }));
	const device::Devices devices = devices_of(options);
	CHECK(devices.kinds.size() == 3 && devices.at(0).memory_gbs == 0.5 && devices.at(0).storage.rate_mbs == 20 &&
		devices.at(0).storage.latency_ms == 2);
	for (int node : { 1, 4, 5 })
		CHECK(devices.kinds[(size_t)devices.kind_or_nominal(node)].name == "old" &&
			devices.at(node).storage.rate_mbs == 10 && devices.at(node).storage.latency_ms == 2 &&
			devices.at(node).memory_bytes == 200ull << 20 &&
			devices.slowdown_of(devices.kind_or_nominal(node)).read_ratio == 2 &&
			devices.slowdown_of(devices.kind_or_nominal(node)).op_ratio == 1);
	CHECK(devices.kinds[(size_t)devices.kind_or_nominal(7)].name == "slow" &&
		devices.slowdown_of(devices.kind_or_nominal(7)).read_ratio == 3 &&
		devices.slowdown_of(devices.kind_or_nominal(7)).op_ratio == 3 && devices.at(7).storage.rate_mbs == 20 &&
		devices.at(7).core.datagram_in_ns == devices.at(0).core.datagram_in_ns);
	for (int node : { 0, 2, 3, 6 })
		CHECK(devices.kind_or_nominal(node) == 0);
	CHECK(describe(options).find(" kind old:1,4-5:mem-gbs=0.25,storage-mbs=10") != std::string::npos,
		describe(options));
	// Building the run refuses what no run could use: a bad kind (device/kinds.h), a node of two kinds, a slow node
	// that does not exist. Parsing refuses bad values for the nominal device, and its memory speed alone, which
	// would change nothing.
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{ { "--kind", "old:1" },
		     { "--kind", "old:8:mem-mb=100" }, { "--kind", "old:1:slow=2" }, { "--kind", "old:1:mem-gbs=0" },
		     { "--kind", "old:1:mem-mb=100", "--slow", "1" }, { "--slow", "8" } }) {
		SimulateOptions refused = options;
		refused.kinds.clear();
		refused.slow_nodes.clear();
		CHECK(parse(refused, bad), bad[1]);
		CHECK_THROWS(devices_of(refused), std::invalid_argument);
	}
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{
		     { "--mem-gbs", "0.25" }, { "--storage-mbs", "-1" }, { "--mem-mb", "0" }, { "--kind" } })
		CHECK(!parse(options, bad), bad[0]);
}

// The time limit follows the slowest node. If every node's memory is 25 times as slow, the request is still finished,
// later than a run on the nominal device may take.
TEST(build_gives_a_run_of_slow_nodes_more_time)
{
	SimulateOptions options;
	options.G = 2, options.P = 2, options.replication = 1, options.extra_nodes = 0, options.shards_per_node = 1,
	options.n_gen = 40;
	const uint64_t nominal = latest_end_at(options, *build(options, 1));
	options.kinds = { "old:0-3:mem-gbs=0.02" };
	const RunResult result = run(options, 1);
	CHECK(result.is_done && result.last_request_completed_at_s > nominal / 1e9,
		std::format("made at {:.0f} s, a run of the nominal device is given {:.0f} s",
			result.last_request_completed_at_s, nominal / 1e9));
}

// A fault that is not valid stops the run before it begins. The error names the fault and the part of it that is wrong.
TEST(build_says_which_fault_is_not_valid_and_what_is_wrong_with_it)
{
	const std::vector<std::pair<std::string, std::string>> refused = {
		{ "nonsense", "no @WHEN" },
		{ "kil:3@2", "\"kil\" is not a kind of fault" },
		{ "kill:3@2x", "\"2x\" is not T, T1-T2 with T2 later, or a moment" },
		{ "stop:3@5-2", "\"5-2\" is not T, T1-T2 with T2 later, or a moment" },
		{ "kill:9999@2", "\"9999\" is not a SET of this run's nodes and requesters" },
		{ "wipe:r0@2-3", "\"r0\" is not a SET of this run's nodes" },
		{ "oneway:3@2", "\"3\" is not SET|SET of this run's nodes and requesters" },
		{ "killrand:1.5@2", "\"1.5\" is not a share of the nodes, 0 to 1" },
		{ "stop:3@2", "stop needs an end (T1-T2)" },
		{ "kill:3@2-3", "kill has no end" },
	};
	for (const auto &[fault, why] : refused) {
		SimulateOptions options;
		CHECK(parse(options, { "--fault", "kill:3@1", "--fault", fault }));
		std::string error;
		try {
			build(options, 1);
		} catch (const std::invalid_argument &thrown) {
			error = thrown.what();
		}
		CHECK(error == std::format("--fault {}: {} (simulator/cluster/faults.h)", fault, why), error);
	}
}
