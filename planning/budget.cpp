#include "planning/budget.h"

#include <format>
#include <print>
#include <stdexcept>

#include "common/numbers.h"
#include "common/parse_number.h"
#include "planning/step_time.h"
#include "protocol/base/names.h"
#include "protocol/node/memory.h"
#include "protocol/optimize/snapshots.h"
#include "protocol/transport/datagram.h"

using namespace protocol;

namespace planning {

namespace {

double mib(uint64_t bytes) { return common::ratio(bytes, 1 << 20); }
double gb(uint64_t bytes) { return common::ratio(bytes, 1'000'000'000); }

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
	if (!layout_with_tables.reads_tables(node.stage_index))
		return 0;
	const uint64_t embedding_row = node.first == 0 ? data.rows_raw_embd : 0;
	const uint64_t ple_rows = node.stage.ple ? data.rows_raw_ple : 0;
	return embedding_row + ple_rows;
}

// The fullest storage among these nodes. It takes the division, the table stages and the stages' items from the budget.
NodeStored find_fullest_storage(const ModelData &data, const Layout &layout, const Settings &settings,
	const Budget &budget, const ModelShape &shape, const std::vector<int> &nodes)
{
	Layout layout_with_tables = layout;
	layout_with_tables.table_stages = budget.table_stages;
	NodeStored fullest;
	for (const NodeBudget &stage_node : budget.node_by_stage) {
		const RunValuesBudget step_values = step_values_budget(
			layout_with_tables, 1, value_bytes(data, rows_read(data, layout_with_tables, stage_node)));
		fullest.logs_token = std::max(
			fullest.logs_token, step_values.bytes_on_stage(stage_node.stage.layers, stage_node.stage.ple));
	}
	fullest.logs = static_cast<uint64_t>(settings.n_ctx) * fullest.logs_token;
	uint64_t largest_snapshot = 0;
	SnapshotBytes largest_parts;
	for (const NodeBudget &stage_node : budget.node_by_stage) {
		const SnapshotBytes snapshot = snapshot_bytes(stage_node.stage);
		largest_snapshot = std::max(largest_snapshot, snapshot.at(settings.n_ctx));
		largest_parts.fixed = std::max(largest_parts.fixed, snapshot.fixed);
		largest_parts.per_position = std::max(largest_parts.per_position, snapshot.per_position);
	}
	const uint64_t snapshots_of_shard = Snapshots::kept_count * largest_snapshot +
		static_cast<uint64_t>(settings.n_ctx) * data.max_partial_sum_bytes_per_token;
	uint64_t largest_kept_log = 0;  // of a step
	for (int stage = 0; stage < layout.G; stage++)
		largest_kept_log = std::max(largest_kept_log, kept_log_bytes(shape, stage));
	for (int node : nodes) {
		NodeStored stored;
		stored.node = node;
		stored.shards = common::narrow<int>(layout.assigned_shards(node).size());
		if (settings.snapshot_every > 0) {
			const uint64_t shards = layout.assigned_shards(node).size(),
				       count = Snapshots::kept_count * shards + 2;
			const uint64_t kept_logs_token =
				static_cast<uint64_t>(stages_kept_beside(layout, node)) * largest_kept_log;
			stored.snapshots = shards * snapshots_of_shard + 2 * largest_snapshot +
				static_cast<uint64_t>(settings.n_ctx) * kept_logs_token;
			stored.snapshots_fixed = count * largest_parts.fixed;
			stored.snapshots_token = count * largest_parts.per_position +
				shards * data.max_partial_sum_bytes_per_token + kept_logs_token;
		}
		for (int shard : layout.assigned_shards(node))
			stored.weights += budget.node_by_stage[layout.stage(shard)].stage.weights;
		for (int stage : layout_with_tables.assigned_tables(node))
			stored.tables += budget.node_by_stage[stage].stage.tables;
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
	std::optional<uint64_t> graph_cap;
};

// The most positions that a snapshot has (0: the group takes no snapshots).
int snapshot_positions(const Settings &settings) { return settings.snapshot_every > 0 ? settings.n_ctx : 0; }

// The model's shape under a division: each stage's stored bytes, which set how many ranges a pull marks, and its
// all-reduces, which set how much a node asks for and keeps of what others ask for.
ModelShape shape_of(const ModelData &data, const common::IndexedVector<int> &first, const Settings &settings,
	std::optional<uint64_t> graph_cap)
{
	ModelShape shape(first.size() - 1);
	for (int stage = 0; stage + 1 < first.size(); stage++) {
		const StageCost cost = stage_cost(data, first[stage], first[stage + 1], graph_cap);
		ModelShape::StageShape &stage_shape = shape.stages[stage];
		set_stored_sizes(stage_shape, cost);
		if (settings.snapshot_every > 0)
			set_snapshot_sizes(stage_shape, cost);
		for (int layer = first[stage]; layer < first[stage + 1]; layer++)
			stage_shape.allreduces.append_range(data.layer[layer].allreduces);
		stage_shape.output_bytes_per_token =
			stage + 2 < first.size() ? data.stage_output_bytes_per_token : data.embd_bytes_per_token;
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
		protocol_memory.for_peers + protocol_memory.bookkeeping + protocol_memory.to_storage + fixed_running;
	overhead.loading =
		world.network_bytes + protocol_memory.bookkeeping + protocol_memory.to_storage + fixed_loading;
	overhead.snapshot_positions = snapshot_positions(settings);
	return overhead;
}

// Divides the layers among the stages. A division has to be right for the protocol's memory, and that memory follows
// from the model's shape under the division. So each division leads to a next one, the one that divide_layers makes for
// its memory, until one comes back. There are finitely many, so one does.
//
// If it leads to itself, it is the plan's. Otherwise the divisions since it lead to each other in turn. Then the plan
// takes the fastest of them that fits with its own memory.
common::IndexedVector<int> find_division(
	const ModelData &data, const Layout &layout, const Settings &settings, const World &world)
{
	struct Round {
		common::IndexedVector<int> first;
		MemoryOverhead made_for;  // what divide_layers was given
		MemoryOverhead own;       // what a node takes under this division
	};
	const auto fits = [&](const Round &round) {
		for (int stage = 0; stage + 1 < round.first.size(); stage++)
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
		round.own = overhead = overhead_of(
			data, layout, settings, world, shape_of(data, round.first, settings, world.graph_cap));
		rounds.push_back(std::move(round));
	}
}

// The part of the budget that all kinds of device share: the division, the table stages and the stages' items.
// division: the one to use (empty: find_division's).
Budget budget_as_set(const ModelData &data, const Layout &layout, const Settings &settings, const World &world,
	const common::IndexedVector<int> &division)
{
	const Timing timing = make_timing(settings);
	const int tokens = settings.chunk_len;
	const auto cost = [&](int first_layer, int end_layer) {
		return stage_cost(data, first_layer, end_layer, world.graph_cap);
	};
	Budget budget;
	budget.first = division.empty() ? find_division(data, layout, settings, world) : division;
	const int G = budget.first.size() - 1;
	Layout layout_with_tables = layout;  // with the stages that read tables by this division
	for (int stage = 0; stage < G; stage++)
		if (cost(budget.first[stage], budget.first[stage + 1]).tables > 0)
			budget.table_stages.push_back(stage);
	layout_with_tables.table_stages = budget.table_stages;
	const GroupConfig shaped_config =
		make_group_config(settings, shape_of(data, budget.first, settings, world.graph_cap));
	for (int stage = 0; stage < layout.G; stage++) {
		NodeBudget node;
		node.stage_index = stage;
		node.first = budget.first[stage];
		node.last = budget.first[stage + 1] - 1;
		node.stage = cost(node.first, node.last + 1);
		const MemoryBudget protocol_memory = max_memory_bytes(layout_with_tables, shaped_config, timing, tokens,
			value_bytes(data, rows_read(data, layout_with_tables, node)));
		const RunValuesBudget &run_values = protocol_memory.run_values;
		node.values_kept = node.stage.layers * run_values.whole_per_layer +
			(node.stage.ple ? run_values.whole_ple : 0) + run_values.whole_rest;
		node.values_in_flight = node.stage.layers * run_values.current_step_per_layer +
			(node.stage.ple ? run_values.current_step_ple : 0) + run_values.current_step_rest;
		node.graphs = node.stage.graphs;
		node.network = world.network_bytes;
		node.for_peers = protocol_memory.for_peers;
		node.bookkeeping = protocol_memory.bookkeeping;
		node.to_storage = protocol_memory.to_storage;
		node.snapshot_install = snapshot_install_bytes(node.stage, snapshot_positions(settings));
		budget.node_by_stage.push_back(node);
	}
	return budget;
}

// Throws unless the data is of this layout and these settings, and the division, if one is given, of the data's layers.
void require_match(const ModelData &data, const Deployment &deployment)
{
	const Layout &layout = deployment.layout;
	const int n_ctx = deployment.settings.n_ctx, tokens = std::max(deployment.settings.chunk_len, 1);
	const bool is_of_layout = data.P == layout.P && data.S == layout.S;
	if (!is_of_layout || data.n_ctx != n_ctx || data.tokens != tokens)
		throw std::invalid_argument(std::format(
			"the model's data is of {} nodes a stage, {} shards, n_ctx {} and steps of {} tokens: the layout "
			"and the settings say {}, {}, {} and {}",
			data.P, data.S, data.n_ctx, data.tokens, layout.P, layout.S, n_ctx, tokens));
	const common::IndexedVector<int> &division = deployment.division;
	if (division.empty())
		return;
	if (division.size() != layout.G + 1)
		throw std::invalid_argument(
			std::format("a division in {} stages: the layout has {}", division.size() - 1, layout.G));
	if (division.front() != 0 || division.back() != data.n_layer())
		throw std::invalid_argument(std::format("a division of layers {} to {}: the model has layers 0 to {}",
			division.front(), division.back() - 1, data.n_layer() - 1));
}

World world_of(const Deployment &deployment, const Settings &settings)
{
	const device::Devices &devices = deployment.devices;
	uint64_t min_memory = 0;  // the least memory known
	for (const auto &[kind, nodes] : devices.nodes_by_kind(deployment.layout.N)) {
		const uint64_t memory = devices.kinds[kind].spec.memory_bytes;
		if (memory && (!min_memory || memory < min_memory))
			min_memory = memory;
	}
	return { network_bound(udp_room(deployment.network, settings, deployment.layout, {})), min_memory,
		deployment.speeds(), deployment.graph_cap };
}

// The budget at these settings, which it takes as they are.
Budget budget_at(const ModelData &data, const Deployment &deployment, const Settings &settings)
{
	const Layout &layout = deployment.layout;
	const device::NetworkSpec &network = deployment.network;
	const device::Devices &devices = deployment.devices;
	Budget budget = budget_as_set(data, layout, settings, world_of(deployment, settings), deployment.division);
	budget.layout_refused = layout_refusal(layout);
	budget.graph_cap = deployment.graph_cap;
	budget.settings = settings;
	const Demands demands = demands_of(data, layout, budget.first, devices.nominal().memory_gbs);
	budget.conditions = conditions(demands, layout, network, settings, devices);
	budget.numbers = numbers(budget.conditions, chosen_in(settings));
	budget.recovery = recovery_bound(budget.conditions, chosen_in(settings), layout.shards_per_node,
		plan_recovery_costs(demands, budget.conditions, settings));
	const std::map<int, std::vector<int>> kinds = devices.nodes_by_kind(layout.N);
	for (const auto &[kind, nodes] : kinds) {
		const auto &[name, device] = devices.kinds[kind];
		budget.kinds.push_back(
			{ kinds.size() > 1 ? name : "", nodes, device.memory_bytes, device.storage.size_bytes(),
				find_fullest_storage(data, layout, settings, budget, demands.shape, nodes),
				udp_room(network, settings, layout, device.socket_limits) });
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

void assign_settings(Deployment &deployment, const Settings &defaults, const std::vector<std::string> &assignments)
{
	deployment.settings = defaults;
	set_from_network(deployment.settings, deployment.network);
	for (const std::string &assignment : assignments) {
		const size_t equals = assignment.find('=');
		const std::string name = assignment.substr(0, equals);
		if (equals == std::string::npos ||
			!set_setting(deployment.settings, name, assignment.substr(equals + 1)))
			throw std::invalid_argument(
				std::format("--set {}: no such setting, or not a value of it", assignment));
		deployment.is_timeout_set |= name == "failure_timeout_ms";
	}
}

std::optional<std::vector<int>> parse_division(std::string_view text) { return common::parse_rising(text, 1); }

common::IndexedVector<int> make_division(const std::vector<int> &first_layers, int layer_count)
{
	if (!first_layers.empty() && first_layers.back() >= layer_count)
		throw std::invalid_argument(
			std::format("a division of {} layers: first layers below {}", layer_count, layer_count));
	common::IndexedVector<int> division = { 0 };
	division.append_range(first_layers);
	division.push_back(layer_count);
	return division;
}

common::IndexedVector<int> read_division(const std::string &text, int layer_count)
{
	const std::optional<std::vector<int>> first_layers = parse_division(text);
	if (!first_layers)
		throw std::invalid_argument(
			std::format("--division {}: the first layers of stages 1 to G - 1, rising", text));
	return make_division(*first_layers, layer_count);
}

Budget layout_budget(const ModelData &data, const Deployment &deployment)
{
	require_match(data, deployment);
	Budget budget = budget_at(data, deployment, deployment.settings);
	const Settings settings = run_settings(deployment.settings, deployment.is_timeout_set, budget.conditions);
	return settings.failure_timeout_ms == deployment.settings.failure_timeout_ms
		? budget
		: budget_at(data, deployment, settings);
}

const NodeBudget &Budget::heaviest() const { return *std::ranges::max_element(node_by_stage, {}, &NodeBudget::peak); }

const KindBudget &Budget::kind_of(int node_id) const
{
	return *std::ranges::find_if(
		kinds, [&](const KindBudget &kind) { return std::ranges::contains(kind.nodes, node_id); });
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

std::string NodeStored::snapshots_text() const
{
	return snapshots > 0 ? std::format(", snapshots {:.2f}", gb(snapshots)) : "";
}

std::string Budget::refusal() const
{
	if (!layout_refused.empty())
		return layout_refused;
	for (const KindBudget &kind : kinds)
		if (kind.memory && heaviest().peak() > kind.memory)
			return std::format(
				"{}the plan's heaviest node takes {:.2f} MiB, more than its memory, {:.2f} MiB",
				kind.who(), mib(heaviest().peak()), mib(kind.memory));
	for (const KindBudget &kind : kinds)
		if (const NodeStored &stored = kind.stored; kind.storage && stored.all() > kind.storage)
			return std::format(
				"{}node {}'s storage holds {:.2f} GB by the layout (the weights of its {} shards {:.2f}, tables {:.2f}, a longest "
				"request's logs {:.2f}{}), more than the device's storage, {:.2f} GB",
				kind.who(), stored.node, gb(stored.all()), stored.shards, gb(stored.weights),
				gb(stored.tables), gb(stored.logs), stored.snapshots_text(), gb(kind.storage));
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
	std::string names;
	for (const NodeBudget::Item &item : NodeBudget{}.running_items())
		names += std::format(" {}", item.name);
	std::println(file,
		"# stage layers {} pages  running  loading(+buffers +fixed)  peak  (MiB); read a token (MiB); tables stored (GiB)",
		names);
	for (const NodeBudget &stage_node : node_by_stage) {
		std::string items;
		for (const NodeBudget::Item &item : stage_node.running_items())
			items += std::format(" {:.2f}", mib(item.bytes));
		std::println(file,
			"stage {} {}-{} {} {:.2f}  {:.2f}  {:.2f} ({:.2f} {:.2f})  {:.2f}  read {:.2f}  tables {:.2f}",
			stage_node.stage_index, stage_node.first, stage_node.last, items,
			mib(stage_node.page_tables_bytes()), mib(stage_node.running()), mib(stage_node.loading()),
			mib(stage_node.stage.load_bytes()), mib(fixed_loading), mib(stage_node.peak()),
			mib(stage_node.stage.read), common::ratio(stage_node.stage.tables, 1 << 30));
	}
	if (!layout_refused.empty())
		std::println(file, "layout: DOES NOT FIT: {}", layout_refused);
	const NodeBudget &heaviest_node = heaviest();
	std::println(file, "graphs: what they need, at most the cap ({}): the heaviest stage's {:.2f} MiB",
		graph_cap ? std::format("{:.2f} MiB", mib(*graph_cap)) : "none",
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
			"{}storage: node {} holds the most, {:.2f} GB: the weights of its {} shards {:.2f}, tables {:.2f}, a longest request's logs {:.2f}{}{}",
			prefix, stored.node, gb(stored.all()), stored.shards, gb(stored.weights), gb(stored.tables),
			gb(stored.logs), stored.snapshots_text(),
			!kind.storage ? std::string()
				      : std::format("; of the device's {:.2f} GB: {} by {:.2f} GB", gb(kind.storage),
						fits ? "fits" : "DOES NOT FIT",
						gb(fits ? kind.storage - stored.all() : stored.all() - kind.storage)));
	}
	numbers.print(file, chosen_in(settings));

	print_stage_bytes(file);
	uint64_t logs_token = 0, snapshots = 0, snapshots_fixed = 0, snapshots_token = 0;
	for (const KindBudget &kind : kinds) {
		logs_token = std::max(logs_token, kind.stored.logs_token);
		snapshots = std::max(snapshots, kind.stored.snapshots);
		snapshots_fixed = std::max(snapshots_fixed, kind.stored.snapshots_fixed);
		snapshots_token = std::max(snapshots_token, kind.stored.snapshots_token);
	}
	std::println(file, "figures: {} logs_token_bytes {}{}", numbers.figures(chosen_in(settings)), logs_token,
		snapshots > 0 ? std::format(" snapshots_bytes {} snapshots_fixed_bytes {} snapshots_token_bytes {}",
					snapshots, snapshots_fixed, snapshots_token)
			      : "");
	std::println(file,
		"recovery: detect_s {:.3f} pull_s {:.3f} max_pulls {} load_s {:.3f} token_s {:.3f} chunk_s {:.3f}",
		recovery.detect_s, recovery.pull_and_write_s, recovery.max_pulls, recovery.load_s, recovery.token_s,
		recovery.chunk_s);
	if (const std::string why = refusal(); !why.empty())
		std::println(file, "refused: {}", why);
}

void Budget::print_stage_bytes(FILE *file) const
{
	for (const NodeBudget &stage_node : node_by_stage) {
		const StageCost &stage = stage_node.stage;
		std::string line = std::format("stage_bytes: stage {} first {} last {}", stage_node.stage_index,
			stage_node.first, stage_node.last);
		const auto put = [&](std::string_view name, uint64_t value) {
			line += std::format(" {} {}", name, value);
		};
		for (const NodeBudget::Item &item : stage_node.running_items()) {
			put(item.name, item.bytes);
			if (item.name == "weights")
				put("experts", stage.experts);  // of them
		}
		put("pages", stage_node.page_tables_bytes());
		put("load_buffers", stage.load_bytes());
		put("fixed_loading", fixed_loading);
		put("load_pages", stage_node.loading_page_tables_bytes());
		put("running", stage_node.running());
		put("loading", stage_node.loading());
		put("peak", stage_node.peak());
		put("read", stage.read);
		put("tables", stage.tables);
		std::println(file, "{}", line);
	}
}

}  // namespace planning
