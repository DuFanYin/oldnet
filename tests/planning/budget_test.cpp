// Tests of a layout's budget (planning/budget.h), on made-up data.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "common/indexed_vector.h"
#include "planning/budget.h"
#include "planning/step_time.h"
#include "protocol/optimize/snapshots.h"
#include "protocol/transport/datagram.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace planning;
using namespace protocol;

namespace {

// Four layers, for two stages of two nodes (four shards), with the settings' context and chunk.
ModelData make_data(const Settings &settings)
{
	ModelData data = make_made_up_data(4, 7);
	data.S = 4;
	data.n_ctx = settings.n_ctx;
	data.tokens = settings.chunk_len;
	return data;
}

// Data in which only the last layer takes long to read, so a division is the faster the more layers its first stage
// has. Both stages read a table, whatever the division.
ModelData make_data_with_a_slow_layer(const Settings &settings)
{
	ModelData data = make_data(settings);
	data.ple_layers = { 3 };
	data.layer[3].read = 1000;
	return data;
}

// On the default network, with no cap on the graphs.
Deployment deployment_of(const Layout &layout, const Settings &settings, const device::Devices &devices,
	const common::IndexedVector<int> &division = {})
{
	return {
		.layout = layout, .devices = devices, .settings = settings, .is_timeout_set = true, .division = division
	};
}

// Its budget on two stages of two shards, with a node's memory in bytes (0: unknown).
Budget budget_with(const ModelData &data, uint64_t memory, const common::IndexedVector<int> &division = {})
{
	device::DeviceSpec device;
	device.memory_gbs = 1e-6;
	device.memory_bytes = memory;
	return layout_budget(
		data, deployment_of(make_block_layout(2, 2, 8, 1), Settings{}, device::Devices(device), division));
}

// The same division, and the same items on every stage.
bool is_same_plan(const Budget &plan, const Budget &other)
{
	bool is_same = plan.first == other.first && plan.table_stages == other.table_stages &&
		plan.node_by_stage.size() == other.node_by_stage.size() &&
		plan.kinds[0].udp.receive_bytes == other.kinds[0].udp.receive_bytes &&
		plan.kinds[0].udp.send_bytes == other.kinds[0].udp.send_bytes;
	for (int stage = 0; is_same && stage < plan.node_by_stage.size(); stage++)
		is_same = plan.node_by_stage[stage].first == other.node_by_stage[stage].first &&
			plan.node_by_stage[stage].last == other.node_by_stage[stage].last &&
			plan.node_by_stage[stage].running() == other.node_by_stage[stage].running() &&
			plan.node_by_stage[stage].loading() == other.node_by_stage[stage].loading() &&
			plan.node_by_stage[stage].values_kept == other.node_by_stage[stage].values_kept &&
			plan.node_by_stage[stage].values_in_flight == other.node_by_stage[stage].values_in_flight &&
			plan.node_by_stage[stage].for_peers == other.node_by_stage[stage].for_peers;
	return is_same;
}

}  // namespace

TEST(budget_refuses_a_plan_that_exceeds_the_memory_or_the_socket_limits)
{
	const Layout layout = make_block_layout(2, 2, 8, 1);
	const Settings settings;
	const ModelData data = make_data(settings);
	device::DeviceSpec device;  // no memory given: nothing is refused
	const Budget unlimited = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	CHECK(unlimited.fits());
	CHECK(unlimited.first.size() == 3 && unlimited.first.front() == 0 && unlimited.first.back() == 4 &&
		unlimited.node_by_stage.size() == 2);
	CHECK(unlimited.node_by_stage[0].first == 0 && unlimited.node_by_stage[0].last == unlimited.first[1] - 1 &&
		unlimited.node_by_stage[1].last == 3);
	// Layer 0 and the PLE layer 1 read tables.
	CHECK(unlimited.table_stages == std::vector<int>{ 0 } || unlimited.table_stages == (std::vector<int>{ 0, 1 }));
	// With just enough memory the plan is the same. With a byte less it is refused: no item shrinks to fit.
	device.memory_bytes = unlimited.heaviest().peak();
	const Budget exact =
		layout_budget(data, deployment_of(layout, settings, device::Devices(device), unlimited.first));
	CHECK(exact.fits() && is_same_plan(exact, unlimited));
	device.memory_bytes--;
	const Budget one_byte_less =
		layout_budget(data, deployment_of(layout, settings, device::Devices(device), unlimited.first));
	CHECK(!one_byte_less.fits() && is_same_plan(one_byte_less, unlimited) &&
		one_byte_less.refusal().find("heaviest node") != std::string::npos);
	// socket buffers beyond the device's limits are refused, whatever the memory
	device.memory_bytes = 0;
	device.socket_limits = { 1000, 1000 };
	CHECK(!layout_budget(data, deployment_of(layout, settings, device::Devices(device))).fits());
	device.socket_limits = {};
	// A given division is taken as it is. One that does not divide the data's layers into the layout's stages is
	// refused.
	const common::IndexedVector<int> given = { 0, 3, 4 }, wrong_count = { 0, 2, 3 }, too_short = { 0, 4 };
	CHECK(layout_budget(data, deployment_of(layout, settings, device::Devices(device), given)).first == given);
	CHECK_THROWS(layout_budget(data, deployment_of(layout, settings, device::Devices(device), wrong_count)),
		std::invalid_argument);
	CHECK_THROWS(layout_budget(data, deployment_of(layout, settings, device::Devices(device), too_short)),
		std::invalid_argument);
	// with a cap on the kept graphs a node is lighter
	Deployment capped = deployment_of(layout, settings, device::Devices(device));
	capped.graph_cap = 4;
	CHECK(layout_budget(data, capped).heaviest().peak() < unlimited.heaviest().peak());
	// data made for another layout, context or chunk is refused
	Settings other_settings = settings;
	other_settings.n_ctx = settings.n_ctx / 2;
	CHECK_THROWS(layout_budget(data, deployment_of(layout, other_settings, device::Devices(device))),
		std::invalid_argument);
	other_settings = settings;
	other_settings.chunk_len = settings.chunk_len + 1;
	CHECK_THROWS(layout_budget(data, deployment_of(layout, other_settings, device::Devices(device))),
		std::invalid_argument);
	CHECK_THROWS(
		layout_budget(data, deployment_of(make_block_layout(2, 1, 4, 1), settings, device::Devices(device))),
		std::invalid_argument);
	CHECK_THROWS(
		layout_budget(data, deployment_of(make_block_layout(3, 2, 8, 1), settings, device::Devices(device))),
		std::invalid_argument);
	// data read back from its text gives the same plan, with a memory and without
	const ModelData read_back = model_data_of(model_data_text(data));
	CHECK(is_same_plan(
		layout_budget(read_back, deployment_of(layout, settings, device::Devices(device))), unlimited));
	device.memory_bytes = unlimited.heaviest().peak() - 1;
	CHECK(is_same_plan(layout_budget(read_back, deployment_of(layout, settings, device::Devices(device))),
		layout_budget(data, deployment_of(layout, settings, device::Devices(device)))));
}

// The protocol's memory grows with the all-reduces of the stage that has most. Here the fastest division has seven on a
// stage and the lightest five. Below the memory that the fastest takes there is a range in which it fits with what five
// all-reduces take, but not with what its own seven take. There the two lead to each other in turn. The plan takes the
// lightest: the budget never returns a division that does not fit with its own protocol memory.
TEST(budget_takes_no_division_that_does_not_fit_with_its_own_protocol_memory)
{
	ModelData data = make_data_with_a_slow_layer({});
	for (int layer = 0; layer < 3; layer++)
		data.layer[layer].weights = 5000;  // so the lightest has two layers on each stage
	const common::IndexedVector<int> fastest = { 0, 3, 4 }, lightest = { 0, 2, 4 };
	const Budget of_fastest = budget_with(data, 0, fastest), of_lightest = budget_with(data, 0, lightest);
	const uint64_t enough = of_fastest.heaviest().peak(), least = of_lightest.heaviest().peak();
	// The range: it fits there with the other's protocol memory.
	const uint64_t range_begin =
		enough - (of_fastest.node_by_stage[0].bookkeeping - of_lightest.node_by_stage[0].bookkeeping);
	CHECK(least < range_begin && range_begin + 10000 < enough, std::format("{} {} {}", least, range_begin, enough));
	for (uint64_t memory = least; memory < enough + 2000; memory += 499) {
		const Budget budget = budget_with(data, memory);
		CHECK(budget.first == (memory < enough ? lightest : fastest), std::format("{} below", enough - memory));
		CHECK(budget.fits() && budget.heaviest().peak() <= memory, budget.refusal());
		CHECK(is_same_plan(budget, budget_with(data, memory, budget.first)));
	}
	CHECK(budget_with(data, enough - 1).first == lightest && budget_with(data, enough).first == fastest);
	// Without a memory, or with too little for any division, it is the lightest.
	CHECK(budget_with(data, 0).first == lightest && budget_with(data, 0).fits());
	const Budget too_little = budget_with(data, least - 1);
	CHECK(too_little.first == lightest && too_little.refusal().find("heaviest node") != std::string::npos);
}

// Three divisions that lead to each other in turn. The fastest has seven all-reduces on a stage, the next five and the
// slowest six, and the faster is the heavier. The fastest fits only with what five all-reduces take. The other two fit
// with their own protocol memory, and the plan takes the faster of them.
TEST(budget_takes_the_fastest_division_that_fits_with_its_own_protocol_memory)
{
	ModelData data = make_data_with_a_slow_layer({});
	for (int layer = 0; layer < 4; layer++)
		data.layer[layer].allreduces.assign(layer == 0 ? 3 : 2, AllreduceBytes{ 0, 4 });
	data.layer[0].weights = 30000;
	data.layer[1].weights = 6000;
	data.layer[2].weights = 18000;
	const common::IndexedVector<int> slowest = { 0, 1, 4 }, middle = { 0, 2, 4 }, fastest = { 0, 3, 4 };
	const Budget of_slowest = budget_with(data, 0, slowest), of_middle = budget_with(data, 0, middle),
		     of_fastest = budget_with(data, 0, fastest);
	// What a node takes under the division if the protocol takes what it does under the other one.
	const auto peak_with = [](const Budget &budget, const Budget &other) {
		return budget.heaviest().peak() + other.node_by_stage[0].bookkeeping -
			budget.node_by_stage[0].bookkeeping;
	};
	// Enough for the slowest with any of them.
	const uint64_t memory = peak_with(of_slowest, of_fastest) + 2000;
	CHECK(peak_with(of_fastest, of_middle) < memory && peak_with(of_fastest, of_slowest) > memory + 1000,
		std::format("{} {} {}", peak_with(of_fastest, of_middle), memory, peak_with(of_fastest, of_slowest)));
	CHECK(peak_with(of_middle, of_slowest) < memory && peak_with(of_middle, of_fastest) > memory + 1000,
		std::format("{} {} {}", peak_with(of_middle, of_slowest), memory, peak_with(of_middle, of_fastest)));
	const Budget budget = budget_with(data, memory);
	CHECK(budget.first == middle && budget.fits() && is_same_plan(budget, of_middle), budget.refusal());
	CHECK(budget_with(data, memory, slowest).fits() && !budget_with(data, memory, fastest).fits());
}

// What --set and --division say, of a run or of a plan alone.
TEST(deployment_takes_its_settings_from_the_network_and_then_from_what_is_set)
{
	Deployment deployment;
	deployment.network.delay_ms = 5;
	Settings defaults;
	defaults.n_ctx = 512;
	assign_settings(deployment, defaults, { "tick_ms=20", "loss=0.01" });
	const double from_network = deployment.settings.one_way_delay_ms;
	CHECK(deployment.settings.n_ctx == 512 && deployment.settings.tick_ms == 20 &&
		deployment.settings.loss == 0.01 && !deployment.is_timeout_set);
	assign_settings(deployment, defaults, { "one_way_delay_ms=99", "failure_timeout_ms=5000" });
	CHECK(deployment.settings.one_way_delay_ms == 99 && from_network < 99 &&
		deployment.settings.failure_timeout_ms == 5000 && deployment.is_timeout_set);
	for (const char *wrong : { "x=1", "x", "n_ctx=a", "=1" })
		CHECK_THROWS(assign_settings(deployment, defaults, { wrong }), std::invalid_argument);
}

TEST(division_is_read_from_the_first_layers_of_the_stages_after_the_first)
{
	CHECK(read_division("1,3", 4) == make_division({ 1, 3 }, 4));
	CHECK(!parse_division("0,1") && !parse_division("2,2") && !parse_division("1,,2") && !parse_division("1,x"));
	CHECK_THROWS(read_division("3,1", 4), std::invalid_argument);
	CHECK_THROWS(read_division("1,4", 4), std::invalid_argument);
}

TEST(budget_uses_a_division_that_is_given_whole_and_no_other)
{
	CHECK(make_division({ 1, 3 }, 4) == common::IndexedVector<int>({ 0, 1, 3, 4 }) &&
		make_division({}, 4) == common::IndexedVector<int>({ 0, 4 }));
	CHECK_THROWS(make_division({ 1, 4 }, 4), std::invalid_argument);
	const ModelData data = make_data(Settings{});
	const common::IndexedVector<int> given = make_division({ 3 }, 4), of_three_stages = make_division({ 1, 2 }, 4),
					 of_another_model = make_division({ 3 }, 5);
	CHECK(budget_with(data, 0, given).first == given);
	CHECK_THROWS(budget_with(data, 0, of_three_stages), std::invalid_argument);
	CHECK_THROWS(budget_with(data, 0, of_another_model), std::invalid_argument);
}

// Where nodes gossip seldom, a live node's news gets older than the default failure timeout allows. A plan whose
// timeout no one set takes a longer one, and can run. One that is set too short by hand is kept, and refused.
TEST(budget_lengthens_a_failure_timeout_that_no_one_set)
{
	Settings settings;
	settings.gossip_interval_ms = 3000;
	Deployment deployment = deployment_of(make_block_layout(2, 2, 8, 1), settings, device::Devices());
	const ModelData data = make_data(settings);
	const Budget kept = layout_budget(data, deployment);
	CHECK(kept.settings.failure_timeout_ms == 4000 && kept.refusal().starts_with("failure_timeout_ms: "),
		kept.refusal());
	deployment.is_timeout_set = false;
	const Budget lengthened = layout_budget(data, deployment);
	CHECK(lengthened.fits() &&
			lengthened.settings.failure_timeout_ms == std::ceil(kept.numbers.timeout_s.min * 1e3),
		lengthened.refusal());
	// Where the default is long enough it stays.
	deployment.settings.gossip_interval_ms = 250;
	CHECK(layout_budget(data, deployment).settings.failure_timeout_ms == 4000);
}

// The fullest storage (Budget::kinds, KindBudget::stored) holds the shards assigned to a node, their stages' tables and
// a longest request's logs. A device with less storage refuses the plan.
TEST(budget_refuses_a_plan_that_exceeds_the_storage)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);  // two blocks of two shards: stage 0's and stage 1's
	Settings settings;
	const ModelData data = make_data(settings);
	device::DeviceSpec device;  // no storage given: nothing is refused for it
	const Budget budget = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	const NodeStored &stored = budget.kinds[0].stored;
	const uint64_t block0 = 2 * budget.node_by_stage[0].stage.weights + budget.node_by_stage[0].stage.tables,
		       block1 = 2 * budget.node_by_stage[1].stage.weights + budget.node_by_stage[1].stage.tables;
	CHECK(budget.fits() && budget.kinds[0].storage == 0 && stored.shards == 2 && stored.logs > 0 &&
		budget.node_by_stage[0].stage.tables > 0);
	CHECK(stored.logs == static_cast<uint64_t>(settings.n_ctx) * stored.logs_token);
	// Nodes 0 and 2 are the first of the two blocks.
	CHECK(stored.weights + stored.tables == std::max(block0, block1) && stored.node == (block0 >= block1 ? 0 : 2));
	// one block with every shard: all weights, and every stage's tables
	const NodeStored every_shard =
		layout_budget(data, deployment_of(make_block_layout(2, 2, 8, 4), settings, device::Devices(device)))
			.kinds[0]
			.stored;
	CHECK(every_shard.shards == 4 &&
		every_shard.weights ==
			2 * (budget.node_by_stage[0].stage.weights + budget.node_by_stage[1].stage.weights) &&
		every_shard.tables == budget.node_by_stage[0].stage.tables + budget.node_by_stage[1].stage.tables &&
		every_shard.logs == stored.logs);
	// a storage just larger fits, one just smaller refuses the plan
	device.storage.size_gb = static_cast<double>(stored.all()) * 1.001 / 1e9;
	const Budget fitting = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	CHECK(fitting.fits() && fitting.kinds[0].storage == device.storage.size_bytes());
	device.storage.size_gb = static_cast<double>(stored.all()) * 0.999 / 1e9;
	const Budget refused = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	CHECK(!refused.fits() && refused.refusal().find("storage") != std::string::npos &&
		refused.kinds[0].stored.all() == stored.all());
}

// A layout of one shard is refused, however many nodes are on it. One of two shards is not.
TEST(budget_refuses_a_layout_of_one_shard)
{
	const Settings settings;
	const auto refusal = [&](int G, int nodes) {
		ModelData data = make_made_up_data(4, 7);
		data.P = 1;
		data.S = G;
		data.n_ctx = settings.n_ctx;
		data.tokens = settings.chunk_len;
		return layout_budget(data,
			deployment_of(
				make_block_layout(G, 1, nodes, 1), settings, device::Devices(device::DeviceSpec{})))
			.refusal();
	};
	for (int nodes : { 1, 2, 5 })
		CHECK(refusal(1, nodes).starts_with("a layout of 1 shard"), refusal(1, nodes));
	CHECK(refusal(2, 2).empty(), refusal(2, 2));
}

// Nodes of several kinds of device. A node of any kind must hold the heaviest stage, wherever its home is, since it may
// move there. Of the storage it must hold only what is assigned to the nodes of its kind. A refusal names the kind and
// its nodes.
TEST(budget_checks_each_kind_of_device_against_its_own_limits)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	const Settings settings;
	const ModelData data = make_data(settings);
	device::DeviceSpec device;
	device.memory_gbs = 1e-6;
	device.storage = { 20, 0.5, 0 };
	const Budget nominal = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	const uint64_t peak = nominal.heaviest().peak();
	const auto budget_with = [&](auto &&change, const std::vector<int> &nodes) {
		device::DeviceSpec other = device;
		change(other);
		device::Devices devices(device);
		devices.add("other", other, nodes);
		return layout_budget(data, deployment_of(layout, settings, devices));
	};
	// Its home is on the lighter stage: it must hold the heavier one all the same.
	const int light_node = nominal.heaviest().stage_index == 0 ? 2 : 0;
	const Budget small_memory = budget_with([&](device::DeviceSpec &spec) { spec.memory_bytes = peak - 1; },
		{ light_node, light_node + 1, light_node + 4 });
	const std::string refusal = small_memory.refusal();
	CHECK(small_memory.first == nominal.first && small_memory.kinds.size() == 2 && !small_memory.kinds[0].memory &&
		small_memory.kinds[1].memory == peak - 1);
	CHECK(refusal.starts_with(std::format("device other (nodes {}-{}, {}): the plan's heaviest node takes",
		      light_node, light_node + 1, light_node + 4)),
		refusal);
	CHECK(budget_with([&](device::DeviceSpec &spec) { spec.memory_bytes = peak; }, { light_node }).fits());
	// a kind that no node is of asks for nothing
	CHECK(budget_with([&](device::DeviceSpec &spec) { spec.memory_bytes = 1; }, {}).fits());
	// Only the kind's own nodes count for its storage: nodes 0 and 2 store different blocks, and a storage between
	// the two sizes fits one of them.
	const auto stored_bytes = [&](int node) {
		const Budget budget = budget_with([](device::DeviceSpec &) {}, { node });
		return budget.kinds[1].stored.all();
	};
	const int fuller_node = stored_bytes(0) > stored_bytes(2) ? 0 : 2, emptier_node = 2 - fuller_node;
	const auto set_storage_between = [&](device::DeviceSpec &spec) {
		spec.storage.size_gb = static_cast<double>(stored_bytes(0) + stored_bytes(2)) / 2 / 1e9;
	};
	CHECK(stored_bytes(fuller_node) > stored_bytes(emptier_node) &&
		budget_with(set_storage_between, { emptier_node }).fits());
	const std::string storage_refusal = budget_with(set_storage_between, { emptier_node, fuller_node }).refusal();
	CHECK(storage_refusal.starts_with(
		      std::format("device other (nodes 0, 2): node {}'s storage holds", fuller_node)),
		storage_refusal);
	// The socket limits are the kind's own.
	CHECK(budget_with([](device::DeviceSpec &spec) { spec.socket_limits = { 1000, 1000 }; }, { 5 })
			.refusal()
			.starts_with("device other (nodes 5): a UDP socket's"));
}

// What Budget::print writes.
static std::string printed(const Budget &budget)
{
	std::FILE *file = std::tmpfile();
	budget.print(file);
	if (std::fseek(file, 0, SEEK_SET) != 0)
		throw std::runtime_error("cannot read what was printed");
	std::string text;
	for (int c; (c = std::fgetc(file)) != EOF;)
		text += static_cast<char>(c);
	std::fclose(file);
	return text;
}

// What programs read of a budget: a line a stage with its items in bytes, the log bytes of a token among the figures,
// and the refusal of one that is refused.
TEST(budget_prints_for_programs_its_bytes_its_figures_and_its_refusal)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	const Settings settings{ .snapshot_every = 0 };
	const ModelData data = make_data(settings);
	device::DeviceSpec device;
	const Budget budget = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	const std::string text = printed(budget);
	for (const NodeBudget &node : budget.node_by_stage) {
		CHECK(text.contains(std::format("\nstage_bytes: stage {} first {} last {} weights {} ",
			      node.stage_index, node.first, node.last, node.stage.weights)),
			text);
		CHECK(text.contains(std::format(" running {} loading {} peak {} read {} tables {}\n", node.running(),
			      node.loading(), node.peak(), node.stage.read, node.stage.tables)),
			text);
	}
	CHECK(budget.kinds[0].stored.logs_token > 0 &&
			text.contains(std::format(" logs_token_bytes {}\n", budget.kinds[0].stored.logs_token)),
		text);
	CHECK(text.contains(std::format("\nrecovery: detect_s {:.3f} pull_s {:.3f} max_pulls {} load_s ",
		      budget.recovery.detect_s, budget.recovery.pull_and_write_s, budget.recovery.max_pulls)),
		text);
	CHECK(budget.recovery.detect_s > 0 && budget.recovery.pull_and_write_s > 0 && budget.recovery.token_s > 0 &&
			budget.recovery.chunk_s > budget.recovery.token_s && budget.recovery.stages == layout.G,
		text);
	CHECK(!text.contains("refused: "), text);

	device.memory_bytes = 1000;
	const Budget refused = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	CHECK(printed(refused).ends_with(std::format("\nrefused: {}\n", refused.refusal())), printed(refused));
}

// All nodes must come to the same division and the same group id (make_group_id), whatever kinds of device they are and
// whichever nodes are of them. So both follow from the nominal device and the least memory. A node that took its own
// device for the nominal one would divide the layers differently and be of another group.
TEST(budget_gives_every_node_the_same_division_and_group_id)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	const Settings settings;
	ModelData data = make_made_up_data(7, 7);
	data.S = 4;
	data.n_ctx = settings.n_ctx;
	data.tokens = settings.chunk_len;
	const auto group_id_with = [&](const device::Devices &devices) {
		const Budget budget = layout_budget(data, deployment_of(layout, settings, devices));
		Layout layout_with_tables = layout;
		layout_with_tables.table_stages = budget.table_stages;
		return make_group_id(layout_with_tables,
			make_group_config(
				settings, demands_of(data, layout, budget.first, devices.nominal().memory_gbs).shape),
			make_timing(settings));
	};
	device::DeviceSpec nominal, other;
	nominal.memory_gbs = 1e-7;
	other.memory_gbs = 1e-3;
	nominal.memory_bytes = other.memory_bytes = 1ull << 40;  // any division fits, so the speed decides
	other.core = { 1000, 1000, 1000, 1000 };
	other.storage = { 5, 1, 0 };
	const uint32_t nominal_group_id = group_id_with(device::Devices(nominal));
	for (const std::vector<int> &nodes : { std::vector<int>{ 0 }, { 1, 3, 6 }, { 0, 1, 2, 3, 4, 5, 6, 7 } }) {
		device::Devices devices(nominal);
		devices.add("other", other, nodes);
		CHECK(group_id_with(devices) == nominal_group_id);
	}
	// With the other device as the nominal one the group is another: the test would see a node that takes its own.
	CHECK(group_id_with(device::Devices(other)) != nominal_group_id);
}

// A group that takes snapshots plans for them: on their way into a node's storage the one that it saved, of whichever
// stage, and the ranges of one that it pulls; the one that its compute side makes a KV cache from; and in the storage
// those kept of each shard assigned to it with the partial sums pulled with them. A group that takes none plans for
// none of it.
TEST(budget_of_a_group_that_takes_snapshots_has_them_in_memory_and_in_the_storage)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	Settings settings{ .snapshot_every = 0 };
	const ModelData data = make_data(settings);
	const device::DeviceSpec device;
	const Budget without = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	settings.snapshot_every = 32;
	const Budget with = layout_budget(data, deployment_of(layout, settings, device::Devices(device)));
	CHECK(without.kinds[0].stored.snapshots == 0 && without.kinds[0].stored.snapshots_text().empty());
	uint64_t largest_snapshot = 0;
	for (const NodeBudget &node : with.node_by_stage)
		largest_snapshot = std::max(largest_snapshot, snapshot_bytes(node.stage).at(settings.n_ctx));
	for (int stage = 0; stage < with.node_by_stage.size(); stage++) {
		const NodeBudget &node = with.node_by_stage[stage];
		const uint64_t snapshot = snapshot_bytes(node.stage).at(settings.n_ctx);
		CHECK(without.node_by_stage[stage].snapshot_install == 0 && node.snapshot_install == snapshot);
		CHECK(snapshot > node.stage.kv_cache);
		CHECK(node.to_storage > without.node_by_stage[stage].to_storage + largest_snapshot);
		if (node.first == without.node_by_stage[stage].first &&
			node.last == without.node_by_stage[stage].last) {
			CHECK(node.running() > without.node_by_stage[stage].running() + largest_snapshot + snapshot);
			CHECK(node.loading() > without.node_by_stage[stage].loading() + largest_snapshot);
		}
	}
	const NodeStored &stored = with.kinds[0].stored;
	CHECK(stored.shards == 2 && stored.all() == stored.weights + stored.tables + stored.logs + stored.snapshots);
	CHECK(stored.snapshots ==
		2 *
				(protocol::Snapshots::kept_count * largest_snapshot +
					static_cast<uint64_t>(settings.n_ctx) * data.max_partial_sum_bytes_per_token) +
			2 * largest_snapshot);
	// a shorter request's are bounded by its tokens: the longest one's so, and one of a token far below it
	CHECK(stored.snapshots_fixed + static_cast<uint64_t>(settings.n_ctx) * stored.snapshots_token >=
		stored.snapshots);
	CHECK(stored.snapshots_fixed > 0 && stored.snapshots_fixed + stored.snapshots_token < stored.snapshots / 2);
	CHECK(stored.snapshots_text().starts_with(", snapshots "));
	// Storing the shards of both stages it keeps the log of the one it is not on, too: of each step the sums and
	// one output.
	const Layout both_stages = make_block_layout(2, 2, 8, 4);
	CHECK(stages_kept_beside(layout, 0) == 0 && stages_kept_beside(both_stages, 0) == 1);
	const Budget keeps_a_log = layout_budget(data, deployment_of(both_stages, settings, device::Devices(device)));
	const ModelShape shape = demands_of(data, both_stages, keeps_a_log.first, 1).shape;
	const uint64_t kept_log = std::max(kept_log_bytes(shape, 0), kept_log_bytes(shape, 1));
	CHECK(keeps_a_log.first == with.first && kept_log > data.stage_output_bytes_per_token);
	const uint64_t of_two_shards = stored.snapshots - 2 * largest_snapshot;
	CHECK(keeps_a_log.kinds[0].stored.snapshots ==
		2 * of_two_shards + 2 * largest_snapshot + static_cast<uint64_t>(settings.n_ctx) * kept_log);
	for (const NodeBudget &node : with.node_by_stage)
		CHECK(printed(with).contains(
			std::format(" to_storage {} snapshot_install {} ", node.to_storage, node.snapshot_install)));
	// what programs read of it: a group that takes none says nothing of those in the storage
	CHECK(printed(with).contains(std::format(
		" logs_token_bytes {} snapshots_bytes {} snapshots_fixed_bytes {} snapshots_token_bytes {}\n",
		stored.logs_token, stored.snapshots, stored.snapshots_fixed, stored.snapshots_token)));
	CHECK(!printed(without).contains("snapshots_bytes"));
}
