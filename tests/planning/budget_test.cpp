// Tests of a layout's budget (planning/budget.h), on made-up data.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "planning/budget.h"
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

// Its budget on two stages of two shards, with a node's memory in bytes (0: unknown).
Budget budget_with(const ModelData &data, uint64_t memory, const std::vector<int> *given = nullptr)
{
	device::DeviceSpec device;
	device.memory_gbs = 1e-6;
	device.memory_bytes = memory;
	return layout_budget(data, make_block_layout(2, 2, 8, 1), device::NetworkSpec{}, Settings{}, UINT64_MAX,
		device::Devices(device), given);
}

// The same division, and the same items on every stage.
bool is_same_plan(const Budget &plan, const Budget &other)
{
	bool is_same = plan.first == other.first && plan.table_stages == other.table_stages &&
		plan.node.size() == other.node.size() &&
		plan.kinds[0].udp.receive_bytes == other.kinds[0].udp.receive_bytes &&
		plan.kinds[0].udp.send_bytes == other.kinds[0].udp.send_bytes;
	for (size_t stage = 0; is_same && stage < plan.node.size(); stage++)
		is_same = plan.node[stage].first == other.node[stage].first &&
			plan.node[stage].last == other.node[stage].last &&
			plan.node[stage].running() == other.node[stage].running() &&
			plan.node[stage].loading() == other.node[stage].loading() &&
			plan.node[stage].values_kept == other.node[stage].values_kept &&
			plan.node[stage].values_in_flight == other.node[stage].values_in_flight &&
			plan.node[stage].for_peers == other.node[stage].for_peers;
	return is_same;
}

}  // namespace

TEST(budget_refuses_a_plan_that_exceeds_the_memory_or_the_socket_limits)
{
	const Layout layout = make_block_layout(2, 2, 8, 1);
	const Settings settings;
	const ModelData data = make_data(settings);
	const device::NetworkSpec network;
	device::DeviceSpec device;  // no memory given: nothing is refused
	const Budget unlimited = layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device));
	CHECK(unlimited.fits());
	CHECK(unlimited.first.size() == 3 && unlimited.first.front() == 0 && unlimited.first.back() == 4 &&
		unlimited.node.size() == 2);
	CHECK(unlimited.node[0].first == 0 && unlimited.node[0].last == unlimited.first[1] - 1 &&
		unlimited.node[1].last == 3);
	// Layer 0 and the PLE layer 1 read tables.
	CHECK(unlimited.table_stages == std::vector<int>{ 0 } || unlimited.table_stages == (std::vector<int>{ 0, 1 }));
	// With just enough memory the plan is the same. With a byte less it is refused: no item shrinks to fit.
	device.memory_bytes = unlimited.heaviest().peak();
	const Budget exact =
		layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device), &unlimited.first);
	CHECK(exact.fits() && is_same_plan(exact, unlimited));
	device.memory_bytes--;
	const Budget one_byte_less =
		layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device), &unlimited.first);
	CHECK(!one_byte_less.fits() && is_same_plan(one_byte_less, unlimited) &&
		one_byte_less.refusal().find("heaviest node") != std::string::npos);
	// socket buffers beyond the device's limits are refused, whatever the memory
	device.memory_bytes = 0;
	device.socket_limits = { 1000, 1000 };
	CHECK(!layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device)).fits());
	device.socket_limits = {};
	// A given division is taken as it is. One that does not divide the data's layers into the layout's stages is
	// refused.
	const std::vector<int> given = { 0, 3, 4 }, wrong_count = { 0, 2, 3 }, too_short = { 0, 4 };
	CHECK(layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device), &given).first ==
		given);
	CHECK_THROWS(layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device), &wrong_count),
		std::invalid_argument);
	CHECK_THROWS(layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device), &too_short),
		std::invalid_argument);
	// with a cap on the kept graphs a node is lighter
	CHECK(layout_budget(data, layout, network, settings, 4, device::Devices(device)).heaviest().peak() <
		unlimited.heaviest().peak());
	// data made for another layout, context or chunk is refused
	Settings other_settings = settings;
	other_settings.n_ctx = settings.n_ctx / 2;
	CHECK_THROWS(layout_budget(data, layout, network, other_settings, UINT64_MAX, device::Devices(device)),
		std::invalid_argument);
	other_settings = settings;
	other_settings.chunk_len = settings.chunk_len + 1;
	CHECK_THROWS(layout_budget(data, layout, network, other_settings, UINT64_MAX, device::Devices(device)),
		std::invalid_argument);
	CHECK_THROWS(layout_budget(data, make_block_layout(2, 1, 4, 1), network, settings, UINT64_MAX,
			     device::Devices(device)),
		std::invalid_argument);
	CHECK_THROWS(layout_budget(data, make_block_layout(3, 2, 8, 1), network, settings, UINT64_MAX,
			     device::Devices(device)),
		std::invalid_argument);
	// data read back from its text gives the same plan, with a memory and without
	const ModelData read_back = model_data_of(model_data_text(data));
	CHECK(is_same_plan(
		layout_budget(read_back, layout, network, settings, UINT64_MAX, device::Devices(device)), unlimited));
	device.memory_bytes = unlimited.heaviest().peak() - 1;
	CHECK(is_same_plan(layout_budget(read_back, layout, network, settings, UINT64_MAX, device::Devices(device)),
		layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device))));
}

// The protocol's memory grows with the all-reduces of the stage that has most. Here the fastest division has seven on a
// stage and the lightest five. Below the memory that the fastest takes there is a range in which it fits with what five
// all-reduces take, but not with what its own seven take. There the two lead to each other in turn. The plan takes the
// lightest: the budget never returns a division that does not fit with its own protocol memory.
TEST(budget_takes_no_division_that_does_not_fit_with_its_own_protocol_memory)
{
	ModelData data = make_data_with_a_slow_layer({});
	for (int layer = 0; layer < 3; layer++)
		data.layer[(size_t)layer].weights = 5000;  // so the lightest has two layers on each stage
	const std::vector<int> fastest = { 0, 3, 4 }, lightest = { 0, 2, 4 };
	const Budget of_fastest = budget_with(data, 0, &fastest), of_lightest = budget_with(data, 0, &lightest);
	const uint64_t enough = of_fastest.heaviest().peak(), least = of_lightest.heaviest().peak();
	// The range: it fits there with the other's protocol memory.
	const uint64_t range_begin = enough - (of_fastest.node[0].bookkeeping - of_lightest.node[0].bookkeeping);
	CHECK(least < range_begin && range_begin + 10000 < enough, std::format("{} {} {}", least, range_begin, enough));
	for (uint64_t memory = least; memory < enough + 2000; memory += 499) {
		const Budget budget = budget_with(data, memory);
		CHECK(budget.first == (memory < enough ? lightest : fastest), std::format("{} below", enough - memory));
		CHECK(budget.fits() && budget.heaviest().peak() <= memory, budget.refusal());
		CHECK(is_same_plan(budget, budget_with(data, memory, &budget.first)));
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
		data.layer[(size_t)layer].allreduces.assign(layer == 0 ? 3 : 2, AllreduceBytes{ 0, 4 });
	data.layer[0].weights = 30000;
	data.layer[1].weights = 6000;
	data.layer[2].weights = 13000;
	const std::vector<int> slowest = { 0, 1, 4 }, middle = { 0, 2, 4 }, fastest = { 0, 3, 4 };
	const Budget of_slowest = budget_with(data, 0, &slowest), of_middle = budget_with(data, 0, &middle),
		     of_fastest = budget_with(data, 0, &fastest);
	// What a node takes under the division if the protocol takes what it does under the other one.
	const auto peak_with = [](const Budget &budget, const Budget &other) {
		return budget.heaviest().peak() + other.node[0].bookkeeping - budget.node[0].bookkeeping;
	};
	// Enough for the slowest with any of them.
	const uint64_t memory = peak_with(of_slowest, of_fastest) + 2000;
	CHECK(peak_with(of_fastest, of_middle) < memory && peak_with(of_fastest, of_slowest) > memory + 1000);
	CHECK(peak_with(of_middle, of_slowest) < memory && peak_with(of_middle, of_fastest) > memory + 1000);
	const Budget budget = budget_with(data, memory);
	CHECK(budget.first == middle && budget.fits() && is_same_plan(budget, of_middle), budget.refusal());
	CHECK(budget_with(data, memory, &slowest).fits() && !budget_with(data, memory, &fastest).fits());
}

TEST(budget_uses_a_division_that_is_given_whole_and_no_other)
{
	CHECK(make_division({ 1, 3 }, 4) == std::vector<int>({ 0, 1, 3, 4 }) &&
		make_division({}, 4) == std::vector<int>({ 0, 4 }));
	CHECK_THROWS(make_division({ 1, 4 }, 4), std::invalid_argument);
	const ModelData data = make_data(Settings{});
	const std::vector<int> given = make_division({ 3 }, 4), of_three_stages = make_division({ 1, 2 }, 4),
			       of_another_model = make_division({ 3 }, 5);
	CHECK(budget_with(data, 0, &given).first == given);
	CHECK_THROWS(budget_with(data, 0, &of_three_stages), std::invalid_argument);
	CHECK_THROWS(budget_with(data, 0, &of_another_model), std::invalid_argument);
}

// The fullest storage (Budget::kinds, KindBudget::stored) holds the shards assigned to a node, their stages' tables and
// a longest request's logs. A device with less storage refuses the plan.
TEST(budget_refuses_a_plan_that_exceeds_the_storage)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);  // two blocks of two shards: stage 0's and stage 1's
	Settings settings;
	const ModelData data = make_data(settings);
	const device::NetworkSpec network;
	device::DeviceSpec device;  // no storage given: nothing is refused for it
	const Budget budget = layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device));
	const NodeStored &stored = budget.kinds[0].stored;
	const uint64_t block0 = 2 * budget.node[0].stage.weights + budget.node[0].stage.tables,
		       block1 = 2 * budget.node[1].stage.weights + budget.node[1].stage.tables;
	CHECK(budget.fits() && budget.kinds[0].storage == 0 && stored.shards == 2 && stored.logs > 0 &&
		budget.node[0].stage.tables > 0);
	CHECK(stored.logs == (uint64_t)settings.n_ctx * stored.logs_token);
	// Nodes 0 and 2 are the first of the two blocks.
	CHECK(stored.weights + stored.tables == std::max(block0, block1) && stored.node == (block0 >= block1 ? 0 : 2));
	// one block with every shard: all weights, and every stage's tables
	const NodeStored every_shard = layout_budget(
		data, make_block_layout(2, 2, 8, 4), network, settings, UINT64_MAX, device::Devices(device))
					       .kinds[0]
					       .stored;
	CHECK(every_shard.shards == 4 &&
		every_shard.weights == 2 * (budget.node[0].stage.weights + budget.node[1].stage.weights) &&
		every_shard.tables == budget.node[0].stage.tables + budget.node[1].stage.tables &&
		every_shard.logs == stored.logs);
	// a storage just larger fits, one just smaller refuses the plan
	device.storage.size_gb = (double)stored.all() * 1.001 / 1e9;
	const Budget fitting = layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device));
	CHECK(fitting.fits() && fitting.kinds[0].storage == device.storage.size_bytes());
	device.storage.size_gb = (double)stored.all() * 0.999 / 1e9;
	const Budget refused = layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device));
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
		return layout_budget(data, make_block_layout(G, 1, nodes, 1), device::NetworkSpec{}, settings,
			UINT64_MAX, device::Devices(device::DeviceSpec{}))
			.refusal();
	};
	for (int nodes : { 1, 2, 5 })
		CHECK(refusal(1, nodes).starts_with("a layout of 1 shard"), refusal(1, nodes));
	CHECK(refusal(2, 2).empty(), refusal(2, 2));
}

// Nodes of several kinds of device. A node of any kind must hold the heaviest stage, wherever its home is, since it may
// move there. Of the storage it must hold only what is assigned to the nodes of its kind. A refusal names the kind and
// its nodes. Each condition follows from the kind it is hardest on.
TEST(budget_checks_each_kind_of_device_against_its_own_limits)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	const Settings settings;
	const ModelData data = make_data(settings);
	const device::NetworkSpec network;
	device::DeviceSpec device;
	device.memory_gbs = 1e-6;
	device.storage = { 20, 0.5, 0 };
	const Budget nominal = layout_budget(data, layout, network, settings, UINT64_MAX, device::Devices(device));
	const uint64_t peak = nominal.heaviest().peak();
	const auto budget_with = [&](auto &&change, const std::vector<int> &nodes) {
		device::DeviceSpec other = device;
		change(other);
		device::Devices devices(device);
		devices.add("other", other, nodes);
		return layout_budget(data, layout, network, settings, UINT64_MAX, devices);
	};
	// Its home is on the lighter stage: it must hold the heavier one all the same.
	const int light_node = nominal.heaviest().stage_index == 0 ? 2 : 0;
	const Budget small_memory = budget_with([&](device::DeviceSpec &device) { device.memory_bytes = peak - 1; },
		{ light_node, light_node + 1, light_node + 4 });
	const std::string refusal = small_memory.refusal();
	CHECK(small_memory.first == nominal.first && small_memory.kinds.size() == 2 && !small_memory.kinds[0].memory &&
		small_memory.kinds[1].memory == peak - 1);
	CHECK(refusal.starts_with(std::format("device other (nodes {}-{}, {}): the plan's heaviest node takes",
		      light_node, light_node + 1, light_node + 4)),
		refusal);
	CHECK(budget_with([&](device::DeviceSpec &device) { device.memory_bytes = peak; }, { light_node }).fits());
	// a kind that no node is of asks for nothing
	CHECK(budget_with([&](device::DeviceSpec &device) { device.memory_bytes = 1; }, {}).fits());
	// Only the kind's own nodes count for its storage: nodes 0 and 2 store different blocks, and a storage between
	// the two sizes fits one of them.
	const auto stored_bytes = [&](int node) {
		const Budget budget = budget_with([](device::DeviceSpec &) {}, { node });
		return budget.kinds[1].stored.all();
	};
	const int fuller_node = stored_bytes(0) > stored_bytes(2) ? 0 : 2, emptier_node = 2 - fuller_node;
	const auto set_storage_between = [&](device::DeviceSpec &device) {
		device.storage.size_gb = (double)(stored_bytes(0) + stored_bytes(2)) / 2 / 1e9;
	};
	CHECK(stored_bytes(fuller_node) > stored_bytes(emptier_node) &&
		budget_with(set_storage_between, { emptier_node }).fits());
	const std::string storage_refusal = budget_with(set_storage_between, { emptier_node, fuller_node }).refusal();
	CHECK(storage_refusal.starts_with(
		      std::format("device other (nodes 0, 2): node {}'s storage holds", fuller_node)),
		storage_refusal);
	// The socket limits are the kind's own. A storage half as fast doubles the load. A memory half as fast makes a
	// step longer.
	CHECK(budget_with([](device::DeviceSpec &device) { device.socket_limits = { 1000, 1000 }; }, { 5 })
			.refusal()
			.starts_with("device other (nodes 5): a UDP socket's"));
	const auto conditions_with = [&](const device::DeviceSpec &other) {
		device::Devices devices(device);
		devices.add("other", other, { 5 });
		return conditions(
			demands_of(data, layout, nominal.first, device.memory_gbs), layout, network, settings, devices);
	};
	const Conditions same = conditions_with(device);
	device::DeviceSpec slow = device, fast = device;
	slow.storage.rate_mbs = 10, slow.storage.latency_ms = 1, slow.memory_gbs /= 2;
	fast.storage.rate_mbs = 40, fast.memory_gbs *= 2;
	const Conditions slower = conditions_with(slow), faster = conditions_with(fast);
	CHECK(std::abs(slower.load_s - 2 * same.load_s) < 1e-8 && slower.step_s > same.step_s &&
		slower.one_way_delay_s == same.one_way_delay_s && slower.pull_s == same.pull_s);
	CHECK(faster.load_s == same.load_s && faster.step_s == same.step_s);
	// a core slower at each datagram makes the all-reduces, and so a step, take longer
	device::DeviceSpec busy = device;
	busy.core.datagram_in_ns = busy.core.datagram_out_ns = 1000000;
	CHECK(conditions_with(busy).step_s > same.step_s && conditions_with(busy).load_s == same.load_s);
}

// The figures give each amount beside its limit, for the kind of device that comes closest to it, and 0 0 if no limit
// is known. They also give the log bytes of a token.
TEST(budget_figures_give_each_amount_beside_its_limit)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	const Settings settings;
	const ModelData data = make_data(settings);
	device::DeviceSpec device, small;
	device.memory_gbs = small.memory_gbs = 1e-6;
	device.memory_bytes = 1ull << 40, small.memory_bytes = 1000;
	device.socket_limits = { 1 << 20, 1 << 30 };
	small.storage.size_gb = 2e-6;
	device::Devices devices(device);
	devices.add("small", small, { 5 });
	const Budget budget = layout_budget(data, layout, device::NetworkSpec{}, settings, UINT64_MAX, devices);
	const auto has_figure = [&](const std::string &name, uint64_t value) {
		return (" " + budget.figures() + " ").find(std::format(" {} {} ", name, value)) != std::string::npos;
	};
	CHECK(budget.kinds[0].stored.logs_token > 0 &&
			has_figure("logs_token_bytes", budget.kinds[0].stored.logs_token),
		budget.figures());
	CHECK(has_figure("shards", 4) && has_figure("shards_least", 2) &&
			has_figure("peak_bytes", budget.heaviest().peak()) && has_figure("memory_bytes", 1000),
		budget.figures());
	CHECK(has_figure("stored_bytes", budget.kinds[1].stored.all()) && has_figure("storage_bytes", 2000),
		budget.figures());
	CHECK(has_figure("receive_bytes", (uint64_t)budget.kinds[0].udp.receive_bytes / 2) &&
			has_figure("rmem_max", 1 << 20) && has_figure("wmem_max", 1 << 30),
		budget.figures());
	const Budget without_limits = layout_budget(
		data, layout, device::NetworkSpec{}, settings, UINT64_MAX, device::Devices(device::DeviceSpec{}));
	CHECK(without_limits.figures().ends_with(
		      "peak_bytes 0 memory_bytes 0 stored_bytes 0 storage_bytes 0 receive_bytes 0 rmem_max 0 send_bytes 0 wmem_max 0"),
		without_limits.figures());
}

// Each all-reduce of a stage's layers is counted once. The last one of a stage with a handoff is the handoff, at which
// the stage does not wait. The last stage has no handoff.
TEST(budget_demands_count_each_allreduce_once)
{
	const Settings settings;
	ModelData data = make_data(settings);
	data.handoff_bytes_per_token = 9;
	// Layers 0 and 1, the PLE layer, have two and three all-reduces.
	const std::vector<int> first_layers{ 0, 2, data.n_layer() };
	const Demands demands = demands_of(data, make_block_layout(2, 2, 8, 2), first_layers, 1e-6);
	CHECK(demands.shape.stages[0].allreduces.size() == 4 && demands.shape.stages[0].handoff.added == 9);
	CHECK(demands.shape.stages[1].allreduces.size() == 4 && demands.shape.stages[1].handoff == AllreduceBytes{});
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
	device::NetworkSpec network;
	const auto group_id_with = [&](const device::Devices &devices) {
		const Budget budget = layout_budget(data, layout, network, settings, UINT64_MAX, devices);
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
