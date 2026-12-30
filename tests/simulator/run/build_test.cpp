// Tests of building a run (simulator/run/build.h).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"
#include "planning/budget.h"
#include "planning/step_time.h"
#include "protocol/base/reduce.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/check.h"
#include "tests/planning/harness.h"
#include "tests/simulator/harness.h"

using namespace protocol;
using namespace simulator;

namespace {

// Two stages of two shards, a node on each and one more, and a made-up model's data of this layout. Its plan fits into
// the compute node's own memory.
SimulateOptions options_with_model_data()
{
	SimulateOptions options;
	options.G = 2;
	options.P = 2;
	options.replication = 1;
	options.extra_nodes = 1;
	options.shards_per_node = 1;
	planning::ModelData model_data = make_made_up_data(4, 7);
	model_data.S = 4;
	model_data.n_ctx = options.settings.n_ctx;
	model_data.tokens = options.settings.chunk_len;
	options.model_data = std::make_shared<const planning::ModelData>(model_data);
	return options;
}

// The least memory for which the plan of these options fits every node.
uint64_t min_memory_bytes(const SimulateOptions &options)
{
	device::DeviceSpec device_spec = options.device;
	device_spec.socket_limits = device::compute_node.socket_limits;
	device::NetworkSpec network = static_cast<const device::NetworkSpec &>(options.network);
	network.core = device_spec.core;
	const RunFacts facts(options);
	const auto peak_with = [&](const device::DeviceSpec &node) {
		return planning::layout_budget(*options.model_data,
			{ .layout = facts.layout,
				.network = network,
				.devices = device::Devices(node),
				.settings = facts.settings,
				.is_timeout_set = true,
				.graph_cap = device::compute_node.graph_cap_bytes() })
			.heaviest()
			.peak();
	};
	uint64_t peak = peak_with(device_spec);
	// The layers are divided to fit the memory given, so the peak for exactly that memory has to be approached.
	for (int round = 0; round < 8; round++) {
		device_spec.memory_bytes = peak;
		peak = peak_with(device_spec);
	}
	return peak;
}

// What build says as it refuses these options ("": it builds the run).
std::string why_refused(const SimulateOptions &options)
{
	try {
		(void)build(options, 1);
	} catch (const std::invalid_argument &error) {
		return error.what();
	}
	return "";
}

}  // namespace

TEST(build_takes_any_memory_without_model_data)
{
	SimulateOptions options = options_with_model_data();
	options.model_data = nullptr;
	options.device.memory_bytes = 1000;
	CHECK_EQ(build(options, 1)->env.settings.chunk_len, options.settings.chunk_len);
}

TEST(build_refuses_a_plan_that_does_not_fit)
{
	SimulateOptions options = options_with_model_data();
	const Settings settings = build(options, 1)->env.settings;
	CHECK_EQ(settings.n_ctx, options.settings.n_ctx);
	CHECK_EQ(settings.chunk_len, options.settings.chunk_len);
	const uint64_t min_bytes = min_memory_bytes(options);
	options.device.memory_bytes = min_bytes;
	CHECK_EQ(build(options, 1)->env.settings.chunk_len, settings.chunk_len);
	options.device.memory_bytes = min_bytes - 1;
	CHECK_THROWS(build(options, 1), std::invalid_argument);
	options.device.memory_bytes = 1000;
	CHECK_THROWS(build(options, 1), std::invalid_argument);
}

// Any node may come to be the heaviest, so it is enough that one kind of device has a byte less than that one needs.
TEST(build_refuses_a_plan_that_one_kind_of_device_does_not_fit)
{
	SimulateOptions options = options_with_model_data();
	const uint64_t min_bytes = min_memory_bytes(options);
	options.device.memory_bytes = min_bytes + 1000;
	const auto small = [](uint64_t bytes) {
		return std::format("small:3-4:mem-mb={:.17g}", common::ratio(bytes, 1 << 20));
	};
	options.kinds = { small(min_bytes - 1) };
	const std::string why = why_refused(options);
	CHECK(why.contains("device small (nodes 3-4)") && !why.contains("nominal"), why);
	options.kinds = { small(min_bytes) };
	CHECK_EQ(why_refused(options), "");
}

TEST(build_refuses_model_data_of_another_layout)
{
	SimulateOptions options = options_with_model_data();
	options.P = 1;
	CHECK_THROWS(build(options, 1), std::invalid_argument);
}

TEST(build_refuses_a_layout_of_one_shard)
{
	SimulateOptions options;
	options.G = 1;
	options.P = 1;
	options.extra_nodes = 0;
	options.shards_per_node = 1;
	for (int nodes : { 1, 3 }) {
		options.replication = nodes;
		CHECK_THROWS(build(options, 1), std::invalid_argument);
	}
	options.G = 2;
	options.replication = 1;
	CHECK_EQ(build(options, 1)->env.layout.N, 2);
}

// If nothing is lost on the way and no parity is sent, which the plan leaves out, the times that both have are the
// same.
TEST(build_gives_recovery_rates_that_match_the_plans_numbers)
{
	SimulateOptions options = small_layout(16);
	options.network.loss = options.network.late_probability = 0;
	const RecoveryRates with_parities = rates_of(RunFacts(options));
	options.settings.parity = 0;
	const RunFacts facts(options);
	const Settings &settings = facts.settings;
	const planning::Conditions &conditions = facts.conditions;
	const planning::Numbers numbers = planning::numbers(conditions,
		{ settings.failure_timeout_ms / 1e3, settings.refresh_interval_ms / 1e3,
			settings.gossip_interval_ms / 1e3 });
	const RecoveryRates rates = rates_of(facts);
	const auto same = [](double a, double b) { return std::fabs(a - b) <= 1e-6 * b; };
	CHECK(same(rates.timeout_s, settings.failure_timeout_ms / 1e3));
	CHECK(same(rates.spread_s, numbers.gossip_spread_s));
	CHECK(same(rates.first_answer_s, numbers.retry_interval_s));
	// The last piece of a range is not full.
	CHECK(std::fabs(rates.shard_bytes / rates.uplink_bytes_per_s - numbers.pull_s) <= 1e-3 * numbers.pull_s,
		std::format("a shard pulled in {:.3f} s, by the plan {:.3f}",
			rates.shard_bytes / rates.uplink_bytes_per_s, numbers.pull_s));
	CHECK(with_parities.shard_bytes > rates.shard_bytes && with_parities.shard_bytes < 1.05 * rates.shard_bytes);
	CHECK(same(with_parities.core_work.sent_per_weights_piece,
		with_parities.shard_bytes / rates.shard_bytes * rates.core_work.sent_per_weights_piece));
	CHECK(same(rates.storage_by_device_kind[0].load_s, conditions.load_s),
		std::format("loaded in {:.3f} s, by the plan {:.3f}", rates.storage_by_device_kind[0].load_s,
			conditions.load_s));
	// A step of one token on the slowest stage: its compute and its waits.
	const IndexedVector<int> nominal(facts.layout.G, 0);
	const RecoveryRates::Step::Stage &stage = rates.token_step.stages[rates.token_step.slowest_stage(nominal)];
	CHECK(same(stage.compute_s[0] + stage.wait_for_others_s, conditions.step_s),
		std::format("a step in {:.4f} s, by the plan {:.4f}", stage.compute_s[0] + stage.wait_for_others_s,
			conditions.step_s));
}

// A step's log has the values that the protocol logs of it (logged_values), each at its size. Here a stage's output is
// 32784 bytes, a sum or a partial sum 8192, the head's input 8192 and the head's sum 8:
// - the first stage: the sum of its all-reduce, its output, its own partial sum of the handoff;
// - the middle one: the output and the handoff's sum of the stage before as well;
// - the last one: those two of the stage before, the sums of its two all-reduces, the head's sum and the head's input.
TEST(build_reckons_a_steps_log_with_each_value_that_is_logged)
{
	SimulateOptions options = small_layout(16);
	options.device.storage.latency_ms = 0;
	const RunFacts facts(options);
	const RecoveryRates rates = rates_of(facts);
	const double bytes_per_s = rates.storage_by_device_kind[0].bytes_per_s;
	CHECK(bytes_per_s > 0);
	CHECK_EQ(facts.layout.G, 3);
	const auto logged_bytes = [&](int stage) {
		return std::llround(rates.token_step.stages[stage].log_s * bytes_per_s);
	};
	CHECK_EQ(logged_bytes(0), 8192 + 32784 + 8192);
	CHECK_EQ(logged_bytes(1), 32784 + 8192 + 8192 + 32784 + 8192);
	CHECK_EQ(logged_bytes(2), 32784 + 8192 + 2 * 8192 + 8 + 8192);
}

// As many nodes at once as the protocol asks, which goes by its settings and not by the links as they are.
TEST(build_has_as_many_providers_at_once_as_the_settings_say)
{
	SimulateOptions options = small_layout(16);
	CHECK_EQ(rates_of(RunFacts(options)).max_providers, 5);  // 100 down, 20 up
	options.settings.up_mbit = 50;
	options.given.insert("set up_mbit");
	CHECK_EQ(rates_of(RunFacts(options)).max_providers, 2);
}

// The wait at the end of a range is shorter if as much is lost in bursts, which few ranges meet, and never shorter than
// what is late takes by itself: a range has 586 pieces, and some 58 of them are late if a tenth is. So does its window
// wait for lost pieces, mostly for one if there are many, and hardly ever if there are few.
TEST(build_counts_late_pieces_one_by_one_and_lost_ones_by_bursts)
{
	const auto wait_s = [](double loss, double burst_ms, double late_probability) {
		SimulateOptions options = small_layout(16);
		options.network.loss = loss;
		options.network.burst_ms = burst_ms;
		options.network.late_probability = late_probability;
		const RecoveryRates rates = rates_of(RunFacts(options));
		return std::pair(rates.range_retry_s, rates.window_stall_share);
	};
	const auto [lost, stalled] = wait_s(0.05, 0, 0);
	const double lost_in_bursts = wait_s(0.05, 62, 0).first, late = wait_s(0, 0, 0.1).first;
	const double both_in_bursts = wait_s(0.05, 62, 0.1).first;
	const std::string text = std::format("lost {:.3f} s, in bursts {:.3f}, late {:.3f}, late and in bursts {:.3f}",
		lost, lost_in_bursts, late, both_in_bursts);
	CHECK_EQ(wait_s(0, 62, 0).first, 0, text);
	CHECK(lost_in_bursts > 0 && lost_in_bursts < lost / 2, text);
	CHECK_EQ(late, wait_s(0, 62, 0.1).first, text);
	CHECK(both_in_bursts > late, text);
	CHECK(stalled > 0.19 && stalled <= 0.2, std::format("{}", stalled));
	CHECK(wait_s(0.001, 0, 0).second < 0.01 && wait_s(0, 0, 0).second == 0);
}

// What the network brings twice costs the core twice. The head waits for its input to reach every shard: without a loss
// for the ask alone, and with a twentieth lost in bursts of 35 ms, which about one step in four meets, for a quarter of
// a burst and a retry interval of 75 ms more.
TEST(build_reckons_what_arrives_twice_and_what_the_heads_input_loses)
{
	SimulateOptions options = small_layout(16);
	options.network.loss = 0;
	const RecoveryRates rates = rates_of(RunFacts(options));
	options.network.duplicate_probability = 0.5;
	const RecoveryRates twice = rates_of(RunFacts(options));
	const auto same = [](double a, double b) { return std::abs(a - b) < 1e-12; };
	const auto taken_s = [](const RecoveryRates &of) { return of.token_step.stages[1].pieces_core.taken_s; };
	CHECK(same(taken_s(twice), 1.5 * taken_s(rates)));
	CHECK(same(twice.core_work.value_piece_taken_s, 1.5 * rates.core_work.value_piece_taken_s));
	CHECK(same(twice.core_work.piece_given_s, rates.core_work.piece_given_s));
	options.network.duplicate_probability = 0;
	options.network.loss = 0.05;
	options.network.burst_ms = 35;
	const RecoveryRates in_bursts = rates_of(RunFacts(options));
	const double longer_s = in_bursts.token_step.head_waits_s - rates.token_step.head_waits_s;
	CHECK(longer_s > 0.02 && longer_s < 0.04, std::format("{:.3f} s", longer_s));
}

// For the target layout.
TEST(build_plans_the_allreduces_and_the_snapshots_of_the_profile)
{
	const std::filesystem::path profiles =
		std::filesystem::path(__FILE__).parent_path() / "../../../simulator/profiles";
	const SimulateOptions options = with_arguments({},
		{ "--stages", "20", "--shards-per-stage", "16", "--replication", "1", "--extra-nodes", "0",
			"--shards-per-node", "8", "--profile", (profiles / "qwen4-20x16.txt").string(), "--model-data",
			(profiles / "qwen4-20x16-data.txt").string() });
	const RunFacts facts(options);
	const Layout &layout = facts.layout;
	const planning::Demands plan =
		planning::demands_of(*options.model_data, layout, plan_of(facts).first, options.device.memory_gbs);
	for (int stage = 0; stage < layout.G; stage++) {
		const ModelShape::StageShape &planned = plan.shape.stages[stage],
					     &profiled = facts.model.shape.stages[stage];
		CHECK(planned.allreduces == profiled.allreduces && planned.handoff == profiled.handoff,
			std::format("stage {}: {} all-reduces, {} by the profile", stage, planned.allreduces.size(),
				profiled.allreduces.size()));
		CHECK(planned.snapshot_bytes > 0 && planned.snapshot_bytes == profiled.snapshot_bytes &&
				planned.snapshot_position_bytes == profiled.snapshot_position_bytes,
			std::format("stage {}: a snapshot of {} + {} a position, {} + {} by the profile", stage,
				planned.snapshot_bytes, planned.snapshot_position_bytes, profiled.snapshot_bytes,
				profiled.snapshot_position_bytes));
	}
}

// The model of the target layout and the oracle's rates, as formulas/cited.tsv cites them, give the same times: a
// replayed step and one that a node fills its log with (formulas/replay.py), a log written (formulas/log.py), the table
// rows read and what a step's pieces take of the core (formulas/token_time.py).
TEST(build_gives_a_step_and_its_log_the_times_of_the_model)
{
	const std::filesystem::path root = std::filesystem::path(__FILE__).parent_path() / "../../..";
	SimulateOptions options = with_arguments({},
		{ "--stages", "20", "--shards-per-stage", "16", "--replication", "1", "--extra-nodes", "0",
			"--shards-per-node", "8", "--profile",
			(root / "simulator/profiles/qwen4-20x16.txt").string() });
	const RecoveryRates rates = rates_of(RunFacts(options));
	std::map<std::string, std::string> cited;
	std::ifstream lines(root / "formulas/cited.tsv");
	for (std::string line; std::getline(lines, line);) {
		std::istringstream words(line);
		std::string section, key, value;
		if (words >> section >> key >> value &&
			(section == "replay" || section == "token_time" || section == "log"))
			cited[key] = value;
	}
	const auto check_stage = [&](const std::string &key, int stage) {
		CHECK_EQ(std::format("{:.0f}", rates.token_step.stages[stage].replay_s[0] * 1e3), cited[key], key);
	};
	check_stage("replay_stage1_ms", 1);
	check_stage("replay_stage2_ms", 2);
	check_stage("replay_last_ms", 19);
	const auto pieces_core_ms = [](const RecoveryRates::Step &step) {
		const auto total_ms = [&](int stage) {
			const RecoveryRates::Step::Stage::ValuesCore &pieces = step.stages[stage].pieces_core;
			return (pieces.taken_s + pieces.given_in_stage_s + pieces.given_on_s) * 1e3;
		};
		return std::format("{:.1f},{:.1f},{:.1f}", total_ms(0), total_ms(1), total_ms(19));
	};
	CHECK_EQ(pieces_core_ms(rates.token_step), cited["token_pieces_core_ms"]);
	CHECK_EQ(pieces_core_ms(rates.chunk_step), cited["chunk_pieces_core_ms"]);

	// Each value written, and each row read, is an access of the storage.
	const auto in_ms = [](double seconds) { return std::format("{:.1f}", seconds * 1e3); };
	CHECK_EQ(in_ms(rates.token_step.stages[0].rows_s), cited["rows_ms"]);
	CHECK_EQ(in_ms(rates.token_step.stages[0].log_s), cited["written_stage0_ms"]);
	CHECK_EQ(in_ms(rates.token_step.stages[1].log_s), cited["written_middle_ms"]);
	CHECK_EQ(in_ms(rates.token_step.stages[19].log_s), cited["written_last_ms"]);
	// A step of the log filled where nothing is lost, and the same if only the links bound it.
	options.network.loss = 0;
	const RecoveryRates::Step::Stage filled = rates_of(RunFacts(options)).token_step.stages[1];
	CHECK_EQ(in_ms(filled.fill_round_s / rates.max_providers) + "," +
			in_ms((filled.input_bytes + filled.sum_bytes) / rates.downlink_bytes_per_s),
		cited["fill_step_ms"]);
}

TEST(build_gives_each_request_the_prompt_written_down)
{
	SimulateOptions options = small_layout();
	options.requests = 2;
	const std::unique_ptr<SimulatedCluster> sim = build(options, 1);
	const IndexedVector<std::vector<int32_t>> first_tokens = { { 169452, 225714, 40451, 98630 },
		{ 12285, 157724, 6478, 190226 } };
	for (int index = 0; index < 2; index++) {
		const std::vector<int32_t> &prompt = sim->requests[index].process->request().prompt;
		CHECK(std::ranges::equal(prompt | std::views::take(4), first_tokens[index]),
			std::format("request {} begins with {}", index + 1, prompt.at(0)));
	}
}

// The settings' own if that is enough, else the least that the layout allows, here when nodes gossip half as often.
TEST(build_chooses_a_failure_timeout_that_the_layout_allows)
{
	SimulateOptions options;  // 20 stages of 16 shards, five nodes on each and one more
	options.G = 20;
	options.P = 16;
	options.replication = 5;
	options.extra_nodes = 1;
	options.shards_per_node = 5;
	const auto broken_premises = [](const RunFacts &facts) {
		return planning::numbers(facts.conditions, planning::chosen_in(facts.settings)).broken_premises;
	};
	const RunFacts usual(options);
	CHECK_EQ(usual.layout.N, 1601);
	CHECK_EQ(usual.settings.failure_timeout_ms, options.settings.failure_timeout_ms);
	CHECK(broken_premises(usual).empty());
	SimulateOptions slower_gossip = options;
	slower_gossip.settings.gossip_interval_ms *= 2;
	const RunFacts slower(slower_gossip);
	CHECK(slower.settings.failure_timeout_ms > options.settings.failure_timeout_ms &&
			broken_premises(slower).empty(),
		std::format("{} ms", slower.settings.failure_timeout_ms));
	slower_gossip.given.insert("set failure_timeout_ms");
	CHECK(!broken_premises(RunFacts(slower_gossip)).empty());
}

// The prompt's steps take one node past its memory. It goes off and stays off, and the request is finished without it.
TEST(build_limits_each_node_to_its_devices_memory)
{
	const auto with = [](const char *memory) {
		const std::string small_kind = std::string("small:4:mem-mb=") + memory;
		return run(with_arguments(small_layout(16), { "--mem-mb", "200", "--kind", small_kind }), 1);
	};
	const RunResult small = with("169.5"), enough = with("200");
	CHECK(enough.is_ok);
	CHECK(enough.is_done);
	CHECK_EQ(enough.extra_node_count, 22 - 9);
	CHECK(small.is_done);
	CHECK(!small.is_ok);
	CHECK_EQ(small.wrong_count, 0);
	CHECK_EQ(small.extra_node_count, 21 - 9);
	CHECK_EQ(small.problems.size(), 1);
	CHECK(small.problems[0].text.find("node 4: out of memory") != std::string::npos &&
			std::stod(small.problems[0].text.substr(3)) > 1,
		small.problems[0].text);
}

// A request is made in that time, but not in a third of it. With kept asks off it takes longer, and is still made in
// time.
TEST(build_max_run_s_follows_the_pace_of_the_run)
{
	const SimulateOptions options = small_layout(16);
	const double max_s = longest_unharmed_request_s(RunFacts(options));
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
				longest_unharmed_request_s(RunFacts(without_kept_asks)),
		std::format("made {:.1f} s after its start, within {:.1f}",
			slower_result.last_request_completed_at_s - options.first_start_s,
			longest_unharmed_request_s(RunFacts(without_kept_asks))));
	SimulateOptions twice_the_tokens = options;
	twice_the_tokens.n_gen *= 2;
	CHECK(longest_unharmed_request_s(RunFacts(twice_the_tokens)) > 1.5 * max_s);
}

// Nodes of other kinds of device (--kind, --slow) are like the others in all that their options do not say.
TEST(build_gives_each_node_the_device_of_its_kind)
{
	const SimulateOptions options = with_arguments({},
		{ "--stages", "2", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
			"--shards-per-node", "2", "--kind", "old:1,4-5:mem-gbs=0.25,storage-mbs=10", "--storage-ms",
			"2", "--slow", "7", "--mem-mb", "200" });
	const RunFacts facts(options);
	const device::Devices &devices = facts.devices;
	CHECK_EQ(devices.kinds.size(), 3);
	CHECK_EQ(devices.at(0).memory_gbs, 0.5);
	CHECK_EQ(devices.at(0).storage.rate_mbs, 20);
	CHECK_EQ(devices.at(0).storage.latency_ms, 2);
	for (int node : { 1, 4, 5 })
		CHECK(devices.kinds[devices.kind_or_nominal(node)].name == "old" &&
			devices.at(node).storage.rate_mbs == 10 && devices.at(node).storage.latency_ms == 2 &&
			devices.at(node).memory_bytes == 200ull << 20 &&
			devices.slowdown_of(devices.kind_or_nominal(node)).read_ratio == 2 &&
			devices.slowdown_of(devices.kind_or_nominal(node)).op_ratio == 1);
	CHECK_EQ(devices.kinds[devices.kind_or_nominal(7)].name, "slow");
	CHECK_EQ(devices.slowdown_of(devices.kind_or_nominal(7)).read_ratio, 3);
	CHECK_EQ(devices.slowdown_of(devices.kind_or_nominal(7)).op_ratio, 3);
	CHECK_EQ(devices.at(7).storage.rate_mbs, 20);
	const device::CoreCosts &nominal_core = devices.at(0).core, &slow_core = devices.at(7).core;
	CHECK(nominal_core.is_charged());
	CHECK_EQ(slow_core.datagram_in_ns, 3 * nominal_core.datagram_in_ns);
	CHECK_EQ(slow_core.datagram_out_ns, 3 * nominal_core.datagram_out_ns);
	CHECK_EQ(slow_core.instruction_ps, 3 * nominal_core.instruction_ps);
	CHECK_EQ(slow_core.message_instructions, nominal_core.message_instructions);
	for (int node : { 0, 2, 3, 6 })
		CHECK_EQ(devices.kind_or_nominal(node), 0);
	CHECK(describe(options).contains(" kind old:1,4-5:mem-gbs=0.25,storage-mbs=10"), describe(options));
}

// Building the run refuses what no run could use: a bad kind (device/kinds.h), a node of two kinds, a slow node that
// does not exist. Parsing refuses bad values for the nominal device, and its memory speed alone, which would change
// nothing.
TEST(build_refuses_a_kind_of_device_that_no_run_could_use)
{
	const SimulateOptions options = with_arguments({},
		{ "--stages", "2", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
			"--shards-per-node", "2" });
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{ { "--kind", "old:1" },
		     { "--kind", "old:8:mem-mb=100" }, { "--kind", "old:1:slow=2" }, { "--kind", "old:1:mem-gbs=0" },
		     { "--kind", "old:1:mem-mb=100", "--slow", "1" }, { "--slow", "8" } }) {
		const SimulateOptions refused = with_arguments(options, bad);
		CHECK_THROWS(RunFacts{ refused }, std::invalid_argument);
	}
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{
		     { "--mem-gbs", "0.25" }, { "--storage-mbs", "-1" }, { "--mem-mb", "0" }, { "--kind" } }) {
		SimulateOptions refused = options;
		CHECK(!parse(refused, bad), bad[0]);
	}
}

// If every node's memory is 25 times as slow, the request is still finished, later than a run on the nominal device may
// take.
TEST(build_gives_a_run_of_slow_nodes_more_time)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 2;
	options.replication = 1;
	options.extra_nodes = 0;
	options.shards_per_node = 1;
	options.n_gen = 40;
	const Time nominal = latest_end_at(RunFacts(options), *build(options, 1));
	options.kinds = { "old:0-3:mem-gbs=0.02" };
	const RunResult result = run(options, 1);
	CHECK(result.is_done && result.last_request_completed_at_s > common::ns_to_s(nominal.ns()),
		std::format("made at {:.0f} s, a run of the nominal device is given {:.0f} s",
			result.last_request_completed_at_s, common::ns_to_s(nominal.ns())));
}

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
		const SimulateOptions options = with_arguments({}, { "--fault", "kill:3@1", "--fault", fault });
		CHECK_EQ(why_refused(options), std::format("--fault {}: {} (simulator/cluster/faults.h)", fault, why));
	}
}
