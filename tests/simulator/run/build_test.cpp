// Tests of building a run (simulator/run/build.h).
#include <algorithm>
#include <filesystem>
#include <format>
#include <memory>
#include <ranges>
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
