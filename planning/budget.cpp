#include "planning/budget.h"

#include <format>
#include <print>
#include <stdexcept>

#include "protocol/base/allreduce_load.h"
#include "protocol/base/names.h"
#include "protocol/node/memory.h"
#include "protocol/transport/datagram.h"

using namespace protocol;

namespace planning {

namespace {

// The most bytes of table rows per token that a stage reads: one stage may read both tables.
uint64_t max_rows(const ModelData &data) { return data.rows_raw_embd + data.rows_raw_ple; }

// rows: the bytes of table rows per token that a node of the stage asks other nodes for or reads itself (0: its stage
// reads no tables).
BytesPerToken value_bytes(const ModelData &data, uint64_t rows)
{
	return BytesPerToken{ data.sums_bytes_per_token, data.allreduces_layer, data.ple_sum_bytes_per_token,
		data.max_partial_sum_bytes_per_token, data.stage_output_bytes_per_token, data.handoff_bytes_per_token,
		rows };
}

// Bytes of table rows per token that the node's stage reads: layer 0's and the PLE layer's. layout_with_tables: the
// layout with its table stages set.
uint64_t rows_read(const ModelData &data, const Layout &layout_with_tables, const NodeBudget &node)
{
	return layout_with_tables.reads_tables(node.stage_index)
		? (node.first == 0 ? data.rows_raw_embd : 0) + (node.stage.ple ? data.rows_raw_ple : 0)
		: 0;
}

// The fullest storage among these nodes. It takes the division, the table stages and the stages' items from the budget.
NodeStored find_fullest_storage(const ModelData &data, const Layout &layout, const Settings &settings,
	const Budget &budget, const std::vector<int> &nodes)
{
	Layout layout_with_tables = layout;
	layout_with_tables.table_stages = budget.table_stages;
	NodeStored fullest;
	for (const NodeBudget &stage_node : budget.node) {
		const RunValuesBudget step_values = step_values_budget(
			layout_with_tables, 1, value_bytes(data, rows_read(data, layout_with_tables, stage_node)));
		fullest.logs_token = std::max(fullest.logs_token,
			step_values.bytes_on_stage((uint64_t)stage_node.stage.layers, stage_node.stage.ple));
	}
	fullest.logs = (uint64_t)settings.n_ctx * fullest.logs_token;
	for (int node : nodes) {
		NodeStored stored;
		stored.node = node;
		stored.shards = (int)layout.assigned_shards_by_node[(size_t)node].size();
		for (int shard : layout.assigned_shards_by_node[(size_t)node])
			stored.weights += budget.node.at((size_t)layout.stage(shard)).stage.weights;
		for (int stage : layout_with_tables.assigned_tables(node))
			stored.tables += budget.node.at((size_t)stage).stage.tables;
		stored.logs = fullest.logs;
		stored.logs_token = fullest.logs_token;
		if (stored.all() > fullest.all() || fullest.node < 0)
			fullest = stored;
	}
	return fullest;
}

// What the budget follows from besides the model's data, the layout and the settings. network_bytes: what a node's
// network takes (network_bound). memory: the least of any kind of device (0: unknown).
struct World {
	uint64_t network_bytes;
	uint64_t memory;
	Speeds speeds;
	uint64_t graph_cap;
};

// The model's shape under a division: each stage's stored bytes, which set how many ranges a pull marks, and its
// all-reduces, which set how much a node asks for and keeps of what others ask for.
ModelShape shape_of(const ModelData &data, const std::vector<int> &first, uint64_t graph_cap)
{
	ModelShape shape((int)first.size() - 1);
	for (size_t stage = 0; stage + 1 < first.size(); stage++) {
		const StageCost cost = stage_cost(data, first[stage], first[stage + 1], graph_cap);
		shape.stages[stage].weights_bytes = cost.weights;
		shape.stages[stage].tables_bytes = cost.tables;
		for (int layer = first[stage]; layer < first[stage + 1]; layer++)
			shape.stages[stage].allreduces.append_range(data.layer[(size_t)layer].allreduces);
	}
	return shape;
}

// What a node takes besides the items of StageCost, on a model of this shape. The protocol's memory is reckoned as if
// every stage read tables, which is the most, so that it does not depend on which stages do.
MemoryOverhead overhead_of(const ModelData &data, const Layout &layout, const Settings &settings, const World &world,
	const ModelShape &shape)
{
	Layout layout_all_tables = layout;
	layout_all_tables.table_stages.clear();
	for (int stage = 0; stage < layout.G; stage++)
		layout_all_tables.table_stages.push_back(stage);
	const MemoryBudget protocol_memory = max_memory_bytes(layout_all_tables, make_group_config(settings, shape),
		make_timing(settings), settings.chunk_len, value_bytes(data, max_rows(data)));
	const RunValuesBudget &run_values = protocol_memory.run_values;
	MemoryOverhead overhead;
	overhead.per_layer = run_values.whole_per_layer + run_values.current_step_per_layer;
	overhead.ple = run_values.whole_ple + run_values.current_step_ple;
	overhead.running = run_values.whole_rest + run_values.current_step_rest + world.network_bytes +
		protocol_memory.for_peers + protocol_memory.bookkeeping + protocol_memory.pulled_ranges + fixed_running;
	overhead.loading =
		world.network_bytes + protocol_memory.bookkeeping + protocol_memory.pulled_ranges + fixed_loading;
	return overhead;
}

// Divides the layers among the stages. A division has to be right for the protocol's memory, and that memory follows
// from the model's shape under the division. So each division leads to a next one, the one that divide_layers makes for
// its memory, until one comes back. There are finitely many, so one does.
//
// If it leads to itself, it is the plan's. Otherwise the divisions since it lead to each other in turn. Then the plan
// takes the fastest of them that fits with its own memory.
std::vector<int> find_division(
	const ModelData &data, const Layout &layout, const Settings &settings, const World &world)
{
	struct Round {
		std::vector<int> first;
		MemoryOverhead made_for;  // what divide_layers was given
		MemoryOverhead own;       // what a node takes under this division
	};
	const auto fits = [&](const Round &round) {
		for (size_t stage = 0; stage + 1 < round.first.size(); stage++)
			if (node_peak(stage_cost(data, round.first[stage], round.first[stage + 1], world.graph_cap),
				    round.own) > world.memory)
				return false;
		return true;
	};
	std::vector<Round> rounds;
	MemoryOverhead overhead = overhead_of(data, layout, settings, world, ModelShape{});
	for (;;) {
		Round round{ .first = divide_layers(
				     data, layout.G, overhead, world.speeds, world.graph_cap, world.memory),
			.made_for = overhead,
			.own = {} };
		const auto came_back = std::ranges::find(rounds, round.first, &Round::first);
		// One of several that lead to each other always fits. The one with the least memory of its own was made
		// for at least as much. If it fitted that, it fits its own. If nothing did, it is the lightest of all,
		// and the next one, which is another, fits its memory, so it does too.
		//
		// The less memory a division was made for, the more divisions there were to choose from, so the faster
		// it is. (The shape changes `running` and `loading` by the same amount, and nothing else.)
		if (came_back != rounds.end())
			return std::ranges::min_element(came_back, rounds.end(), {}, [&](const Round &candidate) {
				return std::pair(!fits(candidate), candidate.made_for.running);
			})->first;
		round.own = overhead =
			overhead_of(data, layout, settings, world, shape_of(data, round.first, world.graph_cap));
		rounds.push_back(std::move(round));
	}
}

// The part of the budget that all kinds of device share: the division, the table stages and the stages' items.
Budget budget_as_set(const ModelData &data, const Layout &layout, const Settings &settings, const World &world,
	const std::vector<int> *given)
{
	const Timing timing = make_timing(settings);
	const int tokens = settings.chunk_len;
	const auto cost = [&](int first_layer, int end_layer) {
		return stage_cost(data, first_layer, end_layer, world.graph_cap);
	};
	Budget budget;
	budget.first = given ? *given : find_division(data, layout, settings, world);
	const int G = (int)budget.first.size() - 1;
	Layout layout_with_tables = layout;  // with the stages that read tables by this division
	for (int stage = 0; stage < G; stage++)
		if (cost(budget.first[stage], budget.first[stage + 1]).tables > 0)
			budget.table_stages.push_back(stage);
	layout_with_tables.table_stages = budget.table_stages;
	const GroupConfig shaped_config = make_group_config(settings, shape_of(data, budget.first, world.graph_cap));
	for (int stage = 0; stage < layout.G; stage++) {
		NodeBudget node;
		node.stage_index = stage;
		node.first = budget.first[stage];
		node.last = budget.first[stage + 1] - 1;
		node.stage = cost(node.first, node.last + 1);
		const MemoryBudget protocol_memory = max_memory_bytes(layout_with_tables, shaped_config, timing, tokens,
			value_bytes(data, rows_read(data, layout_with_tables, node)));
		const RunValuesBudget &run_values = protocol_memory.run_values;
		node.values_kept = (uint64_t)node.stage.layers * run_values.whole_per_layer +
			(node.stage.ple ? run_values.whole_ple : 0) + run_values.whole_rest;
		node.values_in_flight = (uint64_t)node.stage.layers * run_values.current_step_per_layer +
			(node.stage.ple ? run_values.current_step_ple : 0) + run_values.current_step_rest;
		node.graphs = node.stage.graphs;
		node.network = world.network_bytes;
		node.for_peers = protocol_memory.for_peers;
		node.bookkeeping = protocol_memory.bookkeeping;
		node.pulling = protocol_memory.pulled_ranges;
		budget.node.push_back(node);
	}
	return budget;
}

}  // namespace

std::string layout_refusal(const Layout &layout)
{
	if (layout.S >= min_shards)
		return "";
	return std::format(
		"a layout of {} shard: a node alone on it begins no request, for it has no other to hear how far the requests' numbers "
		"are; the protocol is of a model over two shards at the least",
		layout.S);
}

std::vector<int> make_division(const std::vector<int> &first_layers, int layer_count)
{
	if (!first_layers.empty() && first_layers.back() >= layer_count)
		throw std::invalid_argument(
			std::format("a division of {} layers: first layers below {}", layer_count, layer_count));
	std::vector<int> division = { 0 };
	division.append_range(first_layers);
	division.push_back(layer_count);
	return division;
}

Budget layout_budget(const ModelData &data, const Layout &layout, const device::NetworkSpec &network,
	const Settings &settings, uint64_t graph_cap, const device::Devices &devices, const std::vector<int> *given)
{
	if (data.P != layout.P || data.S != layout.S || data.n_ctx != settings.n_ctx ||
		data.tokens != std::max(settings.chunk_len, 1))
		throw std::invalid_argument(std::format(
			"the model's data is of {} nodes a stage, {} shards, n_ctx {} and steps of {} tokens: the layout "
			"and the settings say {}, {}, {} and {}",
			data.P, data.S, data.n_ctx, data.tokens, layout.P, layout.S, settings.n_ctx,
			std::max(settings.chunk_len, 1)));
	if (given && (int)given->size() != layout.G + 1)
		throw std::invalid_argument(
			std::format("a division in {} stages: the layout has {}", given->size() - 1, layout.G));
	if (given && (given->front() != 0 || given->back() != data.n_layer()))
		throw std::invalid_argument(std::format("a division of layers {} to {}: the model has layers 0 to {}",
			given->front(), given->back() - 1, data.n_layer() - 1));
	const std::map<int, std::vector<int>> kinds = devices.nodes_by_kind(layout.N);
	uint64_t min_memory = 0;  // the least memory known
	for (const auto &[kind, nodes] : kinds)
		if (const uint64_t memory = devices.kinds[(size_t)kind].spec.memory_bytes;
			memory && (!min_memory || memory < min_memory))
			min_memory = memory;
	const double memory_gbs = devices.nominal().memory_gbs;
	const World world{ network_bound(udp_room(network, settings, layout, {})), min_memory,
		Speeds{ network, memory_gbs }, graph_cap };
	Budget budget = budget_as_set(data, layout, settings, world, given);
	budget.shards = layout.S;
	budget.layout_refused = layout_refusal(layout);
	budget.graph_cap = graph_cap;
	budget.chosen = Chosen{ settings.failure_timeout_ms / 1e3, settings.refresh_interval_ms / 1e3,
		settings.gossip_interval_ms / 1e3 };
	budget.numbers = numbers(
		conditions(demands_of(data, layout, budget.first, memory_gbs), layout, network, settings, devices),
		budget.chosen);
	for (const auto &[kind, nodes] : kinds) {
		const auto &[name, device] = devices.kinds[(size_t)kind];
		budget.kinds.push_back({ kinds.size() > 1 ? name : "", nodes, device.memory_bytes,
			device.storage.size_bytes(), find_fullest_storage(data, layout, settings, budget, nodes),
			udp_room(network, settings, layout, device.socket_limits) });
	}
	return budget;
}

Demands demands_of(const ModelData &data, const Layout &layout, const std::vector<int> &first, double memory_gbs)
{
	const Speeds speeds{ {}, memory_gbs };
	Demands demands;
	demands.shape = ModelShape(layout.G);
	for (int stage = 0; stage < layout.G; stage++) {
		const int first_layer = first[(size_t)stage], end_layer = first[(size_t)stage + 1];
		const StageCost cost = stage_cost(data, first_layer, end_layer);
		ModelShape::StageShape &stage_shape = demands.shape.stages[(size_t)stage];
		for (int layer = first_layer; layer < end_layer; layer++)
			stage_shape.allreduces.append_range(data.layer[(size_t)layer].allreduces);
		// The last all-reduce of such a stage is the handoff. The stage does not wait for its sum.
		if (layout.P > 1 && stage + 1 < layout.G) {
			stage_shape.allreduces.pop_back();
			stage_shape.handoff.added = data.handoff_bytes_per_token;
		}
		stage_shape.output_bytes_per_token =
			stage + 1 < layout.G ? data.stage_output_bytes_per_token : data.embd_bytes_per_token;
		stage_shape.weights_bytes = cost.weights;
		stage_shape.tables_bytes = cost.tables;
		demands.reads_s.push_back(read_ms(speeds,
						  cost.read - data.head_rows.read -
							  (end_layer == data.n_layer() ? data.head_mix.read : 0)) /
			1e3);
	}
	return demands;
}

StageStep stage_step(const ModelShape &shape, int stage, double compute_s, int token_count, int P,
	const device::NetworkSpec &network, const Settings &settings)
{
	GroupConfig group_config = make_group_config(settings, shape);
	group_config.link.up_mbit = network.up_mbit;
	group_config.link.one_way_delay_ns = (uint64_t)std::llround(network.one_way_delay_ms() * 1e6);
	StageStep step{ compute_s + (network.one_way_delay_ms() / 1e3 + settings.tick_ms / 1e3),
		protocol::step_uplink_bytes(P, group_config, stage, token_count) };
	const ModelShape::StageShape &stage_shape = shape.stages[(size_t)stage];
	AllreduceWay way{ .may_be_sliced = group_config.allreduce_slices };
	for (const AllreduceBytes &allreduce : stage_shape.allreduces)
		step.duration_s += allreduce_ms(network, P, allreduce, token_count, way) / 1e3;
	way.is_handoff = true;
	if (stage_shape.handoff != AllreduceBytes{})
		step.duration_s += allreduce_ms(network, P, stage_shape.handoff, token_count, way) / 1e3;
	return step;
}

Conditions conditions(const Demands &demands, const Layout &layout, const device::NetworkSpec &network,
	const Settings &settings, const device::Devices &devices)
{
	Conditions result;
	result.N = layout.N;
	result.G = layout.G;
	result.P = layout.P;
	result.one_way_delay_s = network.one_way_delay_ms() / 1e3;
	result.tick_s = settings.tick_ms / 1e3;
	result.up_mbit = network.up_mbit;
	result.loss = settings.loss;
	const std::map<int, std::vector<int>> kinds = devices.nodes_by_kind(layout.N);
	for (int stage = 0; stage < layout.G; stage++) {
		const ModelShape::StageShape &stage_shape = demands.shape.stages[(size_t)stage];
		for (const auto &[kind, nodes] : kinds) {
			const device::DeviceSpec &device = devices.kinds[(size_t)kind].spec;
			device::NetworkSpec own_network = network;
			own_network.core = device.core;
			const device::DeviceSlowdown device_slowdown = devices.slowdown_of(kind);
			const double compute_s = device_slowdown.read_ratio * demands.reads_s[(size_t)stage] +
				(demands.ops_s.empty() ? 0 : device_slowdown.op_ratio * demands.ops_s[(size_t)stage]);
			result.step_s = std::max(result.step_s,
				stage_step(demands.shape, stage, compute_s, 1, layout.P, own_network, settings)
					.duration_s);
			result.load_s = std::max(
				result.load_s, (double)device.storage.duration_ns(1, stage_shape.weights_bytes) / 1e9);
		}
		result.pull_s = std::max(result.pull_s, pull_s((double)stage_shape.weights_bytes, network.up_mbit));
	}
	return result;
}

const NodeBudget &Budget::heaviest() const
{
	size_t heaviest_stage = 0;
	for (size_t stage = 1; stage < node.size(); stage++)
		if (node[stage].peak() > node[heaviest_stage].peak())
			heaviest_stage = stage;
	return node.at(heaviest_stage);
}

const KindBudget &Budget::kind_of(int node) const
{
	return *std::find_if(kinds.begin(), kinds.end(), [&](const KindBudget &kind) {
		return std::find(kind.nodes.begin(), kind.nodes.end(), node) != kind.nodes.end();
	});
}

std::string KindBudget::who() const
{
	if (name.empty())
		return "";
	std::string node_ranges;
	for (size_t begin = 0, end; begin < nodes.size(); begin = end) {
		for (end = begin + 1; end < nodes.size() && nodes[end] == nodes[end - 1] + 1; end++)
			;
		node_ranges += std::format("{}{}{}", node_ranges.empty() ? "" : ", ", nodes[begin],
			end > begin + 1 ? std::format("-{}", nodes[end - 1]) : "");
	}
	return std::format("device {} (nodes {}): ", name, node_ranges);
}

std::string Budget::refusal() const
{
	if (!layout_refused.empty())
		return layout_refused;
	for (const KindBudget &kind : kinds)
		if (kind.memory && heaviest().peak() > kind.memory)
			return std::format(
				"{}the plan's heaviest node takes {:.2f} MiB, more than its memory, {:.2f} MiB",
				kind.who(), heaviest().peak() / 1048576.0, kind.memory / 1048576.0);
	for (const KindBudget &kind : kinds)
		if (const NodeStored &stored = kind.stored; kind.storage && stored.all() > kind.storage)
			return std::format(
				"{}node {}'s storage holds {:.2f} GB by the layout (the weights of its {} shards {:.2f}, tables {:.2f}, a longest "
				"request's logs {:.2f}), more than the device's storage, {:.2f} GB",
				kind.who(), stored.node, stored.all() / 1e9, stored.shards, stored.weights / 1e9,
				stored.tables / 1e9, stored.logs / 1e9, kind.storage / 1e9);
	if (!numbers.broken_premises.empty())
		return std::format(
			"{}: {}", numbers.broken_premises.front().setting, numbers.broken_premises.front().why);
	for (const KindBudget &kind : kinds)
		if (const std::string sockets_refusal = buffers_refusal(kind.udp); !sockets_refusal.empty())
			return kind.who() + sockets_refusal;
	return "";
}

void Budget::print(FILE *file) const
{
	auto mib = [](uint64_t bytes) { return bytes / 1048576.0; };
	std::println(file,
		"# stage layers  weights kv_cache kept flight graphs network serving nodes pulled scratch fixed pages  running  "
		"loading(+buffers +fixed)  peak  (MiB); read a token (MiB); tables stored (GiB)");
	for (const NodeBudget &stage_node : node)
		std::println(file,
			"stage {} {}-{}  {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}  {:.2f}  {:.2f} ({:.2f} {:.2f})  "
			"{:.2f}  read {:.2f}  tables {:.2f}",
			stage_node.stage_index, stage_node.first, stage_node.last, mib(stage_node.stage.weights),
			mib(stage_node.stage.kv_cache), mib(stage_node.values_kept), mib(stage_node.values_in_flight),
			mib(stage_node.graphs), mib(stage_node.network), mib(stage_node.for_peers),
			mib(stage_node.bookkeeping), mib(stage_node.pulling), mib(stage_node.stage.scratch),
			mib(fixed_running), mib(stage_node.page_tables_bytes()), mib(stage_node.running()),
			mib(stage_node.loading()), mib(stage_node.stage.load_bytes()), mib(fixed_loading),
			mib(stage_node.peak()), mib(stage_node.stage.read), stage_node.stage.tables / 1073741824.0);
	if (!layout_refused.empty())
		std::println(file, "layout: DOES NOT FIT: {}", layout_refused);
	const NodeBudget &heaviest_node = heaviest();
	std::println(file, "graphs: what they need, at most the cap ({}): the heaviest stage's {:.2f} MiB",
		graph_cap == UINT64_MAX ? "none" : std::format("{:.2f} MiB", mib(graph_cap)),
		mib(heaviest_node.stage.graphs_needed));
	for (const KindBudget &kind : kinds) {
		const std::string prefix = kind.who();
		// what one socket requests: half of what the kernel counts
		const std::string sockets_refusal = buffers_refusal(kind.udp);
		const std::string verdict = !kind.udp.limits.is_given() ? "the plan says no limits (socket_max)"
			: sockets_refusal.empty()
			? std::format("the device's net.core.rmem_max {}, wmem_max {}: fit",
				  kind.udp.limits.max_receive_bytes, kind.udp.limits.max_send_bytes)
			: "DOES NOT FIT: " + sockets_refusal;
		std::println(file, "{}sockets: a UDP socket asks at most {} bytes to receive, {} to send; {}", prefix,
			kind.udp.receive_bytes / 2, kind.udp.send_bytes / 2, verdict);
		if (kind.memory) {
			const bool fits = heaviest_node.peak() <= kind.memory;
			std::println(file, "{}heaviest stage {}: {:.2f} MiB of {:.2f}: {} by {:.2f} MiB", prefix,
				heaviest_node.stage_index, mib(heaviest_node.peak()), mib(kind.memory),
				fits ? "fits" : "DOES NOT FIT",
				fits ? mib(kind.memory - heaviest_node.peak())
				     : mib(heaviest_node.peak() - kind.memory));
		} else
			std::println(file, "{}heaviest stage {}: {:.2f} MiB", prefix, heaviest_node.stage_index,
				mib(heaviest_node.peak()));
		const NodeStored &stored = kind.stored;
		const bool fits = stored.all() <= kind.storage;
		std::println(file,
			"{}storage: node {} holds the most, {:.2f} GB: the weights of its {} shards {:.2f}, tables {:.2f}, a longest request's logs {:.2f}{}",
			prefix, stored.node, stored.all() / 1e9, stored.shards, stored.weights / 1e9,
			stored.tables / 1e9, stored.logs / 1e9,
			!kind.storage
				? std::string()
				: std::format("; of the device's {:.2f} GB: {} by {:.2f} GB", kind.storage / 1e9,
					  fits ? "fits" : "DOES NOT FIT",
					  (fits ? kind.storage - stored.all() : stored.all() - kind.storage) / 1e9));
	}
	numbers.print(file, chosen);
	std::println(file, "figures: {}", figures());
}

std::string Budget::figures() const
{
	uint64_t logs_token = 0;
	for (const KindBudget &kind : kinds)
		logs_token = std::max(logs_token, kind.stored.logs_token);
	// What a node takes and what its device has, for the kind that comes closest to its limit (0 0: no limit is
	// known).
	const auto hardest = [&](const char *amount_name, const char *limit_name, auto &&amount_and_limit) {
		std::pair<uint64_t, uint64_t> tightest;
		for (const KindBudget &kind : kinds)
			if (const std::pair<uint64_t, uint64_t> candidate = amount_and_limit(kind); candidate.second &&
				(!tightest.second ||
					(double)candidate.first / candidate.second >
						(double)tightest.first / tightest.second))
				tightest = candidate;
		return std::format(" {} {} {} {}", amount_name, tightest.first, limit_name, tightest.second);
	};
	const uint64_t peak = heaviest().peak();
	return std::format("{} logs_token_bytes {} shards {} shards_least {}", numbers.figures(chosen), logs_token,
		       shards, min_shards) +
		hardest("peak_bytes", "memory_bytes", [&](const KindBudget &kind) {
		return std::pair{ peak, kind.memory };
	}) + hardest("stored_bytes", "storage_bytes", [](const KindBudget &kind) {
		return std::pair{ kind.stored.all(), kind.storage };
	}) + hardest("receive_bytes", "rmem_max", [](const KindBudget &kind) {
		return std::pair{ (uint64_t)kind.udp.receive_bytes / 2, (uint64_t)kind.udp.limits.max_receive_bytes };
	}) + hardest("send_bytes", "wmem_max", [](const KindBudget &kind) {
		return std::pair{ (uint64_t)kind.udp.send_bytes / 2, (uint64_t)kind.udp.limits.max_send_bytes };
	});
}

}  // namespace planning
