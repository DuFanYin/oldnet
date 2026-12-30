#include "simulator/run/build.h"

#include <algorithm>
#include <cmath>
#include <expected>
#include <format>
#include <stdexcept>
#include <string>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"
#include "device/kinds.h"
#include "planning/step_time.h"
#include "protocol/base/graph.h"
#include "protocol/base/reduce.h"
#include "protocol/base/request_steps.h"
#include "simulator/cluster/faults.h"

using namespace protocol;

namespace simulator {

// ---- the layout, the devices, the settings

// A real node refuses the same layouts.
static Layout layout_of(const SimulateOptions &options)
{
	const int nodes = options.G * options.P * options.replication + options.extra_nodes;
	const Layout layout = make_block_layout(options.G, options.P, nodes, options.shards_per_node);
	if (const std::string why = planning::layout_refusal(layout); !why.empty())
		throw std::invalid_argument(why);
	return layout;
}

// --slow: how many times slower the device's CPU, memory and core are (device/kinds.h). Chosen by hand: no
// measured device stands behind it. A real run says its own (--kind ...:slow=X).
static constexpr double slow_node_times = 3;

static void add_slow_nodes(
	device::Devices &devices, const std::vector<int> &slow, int nodes, const device::DeviceSpec &nominal)
{
	if (slow.empty())
		return;
	for (int node : slow) {
		if (node < 0 || node >= nodes)
			throw std::invalid_argument(std::format("--slow {}: nodes 0 to {}", node, nodes - 1));
		if (devices.kind_or_nominal(node))
			throw std::invalid_argument(std::format("--slow {}: it is of a --kind already", node));
	}
	device::DeviceSpec spec = nominal;
	spec.memory_gbs /= slow_node_times;
	// ops is what the device takes beyond the host's CPU, for each ns that the host takes.
	spec.extra_ns_per_op_ns = (1 + spec.extra_ns_per_op_ns) * slow_node_times - 1;
	// The core: the kernel's work on a datagram and each instruction of the protocol. A message has as many
	// instructions.
	const auto slowed = [](uint64_t cost) {
		return static_cast<uint64_t>(std::llround(static_cast<double>(cost) * slow_node_times));
	};
	spec.core.datagram_in_ns = slowed(spec.core.datagram_in_ns);
	spec.core.datagram_out_ns = slowed(spec.core.datagram_out_ns);
	spec.core.instruction_ps = slowed(spec.core.instruction_ps);
	devices.add("slow", spec, slow);
}

// A message costs a core what the model counts for it (InputInstructions), so that the plan and the conditions reckon
// with what the nodes are charged.
static device::Devices devices_of(const SimulateOptions &options, int nodes)
{
	device::DeviceSpec nominal = options.device;
	nominal.core.message_instructions = options.config.model.input_instructions.message;
	device::Devices devices(nominal);
	for (const device::KindOption &kind : device::parse_kinds(options.kinds, nodes, device::SlowOption::refused)) {
		device::DeviceSpec spec = nominal;
		for (const auto &[option, value] : kind.options)
			option->set(spec, value);
		devices.add(kind.name, spec, kind.nodes);
	}
	add_slow_nodes(devices, options.slow_nodes, nodes, nominal);
	return devices;
}

// Of a step with this many tokens on a stage, without its waits.
static double compute_s(
	const ModelOnLayout &model, int stage, int tokens, const device::DeviceSlowdown &device_slowdown = {})
{
	return model.compute_stretch_ns(stage, tokens, device_slowdown) * model.compute_stretch_count(stage) / 1e9;
}

static device::NetworkSpec network_of(const SimulateOptions &options, const device::Devices &devices)
{
	device::NetworkSpec network = static_cast<const device::NetworkSpec &>(options.network);
	network.core = devices.nominal().core;
	return network;
}

// The conditions that the plan of a real run would have, by the made-up model's times.
static planning::Conditions conditions_of(
	const ModelOnLayout &model, const device::NetworkSpec &network, const device::Devices &devices)
{
	planning::Demands demands;
	demands.shape = model.shape;
	// Only the reading of the weights, then only the ops.
	for (int stage = 0; stage < model.layout.G; stage++) {
		demands.reads_s.push_back(compute_s(model, stage, 1, { .read_ratio = 1, .op_ratio = 0 }));
		demands.ops_s.push_back(compute_s(model, stage, 1, { .read_ratio = 0, .op_ratio = 1 }));
	}
	return planning::conditions(demands, model.layout, network, model.settings, devices);
}

static Settings run_settings(const SimulateOptions &options, const Layout &layout, const device::NetworkSpec &network,
	const device::Devices &devices)
{
	const auto is_given = [&](const std::string &setting) { return options.given.contains("set " + setting); };
	Settings settings = options.settings;
	Settings derived = settings;
	set_from_network(derived, options.network);
	if (!is_given("one_way_delay_ms"))
		settings.one_way_delay_ms = derived.one_way_delay_ms;
	if (!is_given("up_mbit"))
		settings.up_mbit = derived.up_mbit;
	if (!is_given("down_mbit"))
		settings.down_mbit = derived.down_mbit;
	const ModelOnLayout model(layout, settings, options.config.model);
	return planning::run_settings(settings, is_given("failure_timeout_ms"), conditions_of(model, network, devices));
}

RunFacts::RunFacts(const SimulateOptions &run_options)
	: options(run_options),
	  layout(layout_of(options)),
	  devices(devices_of(options, layout.N)),
	  network(network_of(options, devices)),
	  settings(run_settings(options, layout, network, devices)),
	  model(layout, settings, options.config.model),
	  conditions(conditions_of(model, network, devices))
{
}

double RunFacts::lost_share() const
{
	// Any value well above the loss of a run that can finish does. Chosen by hand.
	constexpr double max_lost_share = 0.9;
	return std::min(max_lost_share, options.network.loss + options.network.late_probability);
}

double RunFacts::lost_ask_share() const { return planning::unanswered_share(lost_share()); }

// As a real node's plan is made (planning/budget.h). The memory (--mem-mb) and the socket limits that are not given,
// and the limit on the graphs, are the compute node's (device/spec.h).
planning::Budget plan_of(const RunFacts &facts)
{
	const device::DeviceFacts &node = device::compute_node;
	device::Devices devices = facts.devices;
	for (device::DeviceKind &kind : devices.kinds) {
		if (!kind.spec.memory_bytes)
			kind.spec.memory_bytes = common::mib_to_bytes(node.memory_mib);
		if (!kind.spec.socket_limits.is_given())
			kind.spec.socket_limits = node.socket_limits;
	}
	return planning::layout_budget(*facts.options.model_data,
		{ .layout = facts.layout,
			.network = facts.network,
			.devices = devices,
			.settings = facts.settings,
			.is_timeout_set = true,
			.graph_cap = node.graph_cap_bytes() });
}

// ---- how long a step takes

// The same step with its waits, if its compute takes compute_s.
static planning::StageStep stage_step(
	const ModelOnLayout &model, const device::NetworkSpec &network, int stage, int tokens, double compute_s)
{
	return planning::stage_step(model.shape, stage, compute_s, tokens, model.layout.P, network, model.settings);
}

static int waits_per_step(const ModelOnLayout &model, int stage)
{
	constexpr int input_wait = 1;
	constexpr int table_rows_wait = 1;
	const int head_wait = stage == model.layout.G - 1 ? 1 : 0;
	return model.stage_allreduce_count(stage) + input_wait + table_rows_wait + head_wait;
}

template <class TimeOn> static double max_over_device_kinds(const device::Devices &devices, int nodes, TimeOn time_on)
{
	double max_s = 0;
	for (const auto &[kind, of_kind] : devices.nodes_by_kind(nodes))
		max_s = std::max(max_s, time_on(devices.slowdown_of(kind)));
	return max_s;
}

// How large a value of a step with this many tokens is, by the model's shape: a stage's output, a sum, a partial sum.
static uint64_t value_bytes(const Graph &graph, const ValueName &name, int tokens)
{
	const auto token_count = common::narrow<uint64_t>(tokens);
	if (name.kind == ValueKind::stage_output)  // the last stage's is the head's input, of the last token alone
		return graph.stage_shape(name.stage()).output_bytes_per_token *
			(name.stage() < graph.last_stage() ? token_count : 1);
	if (name.allreduce_number == head_allreduce)
		return local_argmax_bytes;
	const int32_t stage = name.kind == ValueKind::sum ? name.stage() : graph.layout().stage(name.shard());
	const AllreduceBytes allreduce = graph.partial_sum_bytes_per_token(stage, name.allreduce_number);
	return (allreduce.own + allreduce.added) * token_count;
}

// The values that the protocol logs of a step with this many tokens (logged_values). It yields a token, so the last
// stage's has the head's sum.
static std::vector<ValueName> values_of_step(const RunFacts &facts, const Graph &graph, int stage, int tokens)
{
	const RequestId request{ .requester = facts.layout.N, .number = 1 };
	const RequestSteps steps(tokens, tokens, 1);  // its prompt is this one step
	const int32_t shard = facts.layout.shard(stage, 0);
	const StepInputsOutputs inputs_outputs =
		graph.step_inputs_outputs(request, steps, shard, facts.layout.home_node(shard, 0), {}, 0);
	return logged_values(facts.layout, shard, inputs_outputs);
}

// What it adds to a node's log, without its table rows, which are small.
static double logged_bytes(const RunFacts &facts, const Graph &graph, int stage, int tokens)
{
	uint64_t bytes = 0;
	for (const ValueName &name : values_of_step(facts, graph, stage, tokens))
		if (name.kind != ValueKind::table_rows)
			bytes += value_bytes(graph, name, tokens);
	return static_cast<double>(bytes);
}

// What a node takes of a step from others: its input, and its sums.
struct TakenBytes {
	uint64_t input = 0, sums = 0, largest = 0;  // largest: of its values
};
static TakenBytes taken_bytes(const RunFacts &facts, const Graph &graph, int stage, int tokens)
{
	TakenBytes taken;
	for (const ValueName &name : values_of_step(facts, graph, stage, tokens)) {
		const bool is_sum = name.kind == ValueKind::sum && name.allreduce_number != head_allreduce;
		const bool is_input = name.kind == ValueKind::stage_output && name.stage() == stage - 1;
		if (!is_sum && !is_input)
			continue;
		const uint64_t bytes = value_bytes(graph, name, tokens);
		(is_sum ? taken.sums : taken.input) += bytes;
		taken.largest = std::max(taken.largest, bytes);
	}
	return taken;
}

// ---- what a recovery takes

// Of the values of a stage's step, on the slowest storage of the nodes.
static double write_and_read_s(const RunFacts &facts, int waits, double bytes)
{
	const auto accesses = common::narrow<uint64_t>(waits);
	const auto whole_bytes = static_cast<uint64_t>(bytes);
	uint64_t max_ns = 0;
	for (const auto &[kind, nodes] : facts.devices.nodes_by_kind(facts.layout.N))
		max_ns =
			std::max(max_ns, 2 * facts.devices.kinds[kind].spec.storage.duration_ns(accesses, whole_bytes));
	return common::ns_to_s(max_ns);
}

// How many rounds of asking again it takes until the last of these pieces has come: after
// log(pieces) / -log(ask_lost) rounds about one is still missing, and that one takes ask_lost / (1 - ask_lost) more on
// average.
static double asking_rounds(const RunFacts &facts, double pieces)
{
	const double ask_lost = facts.lost_ask_share();
	return ask_lost > 0 ? ask_lost / (1 - ask_lost) + std::log(pieces) / -std::log(ask_lost) : 0;
}

// On this stage, as recovery_bound_of explains.
static double recovery_stage_step_s(const RunFacts &facts, int stage, int tokens)
{
	const SimulateOptions &options = facts.options;
	const int nodes = facts.layout.N;
	const double computed_s =
		max_over_device_kinds(facts.devices, nodes, [&](const device::DeviceSlowdown &device_slowdown) {
		return compute_s(facts.model, stage, tokens, device_slowdown);
	});
	const planning::StageStep step = stage_step(facts.model, facts.network, stage, tokens, computed_s);
	const double rounds = asking_rounds(facts, std::max(1.0, step.uplink_bytes / piece_bytes));
	const int waits = waits_per_step(facts.model, stage);
	double takes_s = step.duration_s +
		(facts.conditions.nodes_per_shard() - 1) * step.uplink_bytes * 8 / (facts.network.up_mbit * 1e6) +
		waits * rounds * (retry_interval_ms(facts.settings) + options.network.burst_ms) / 1e3;
	takes_s += write_and_read_s(facts, waits, step.uplink_bytes);
	if (stage == facts.layout.G - 1) {
		const double head_slower = max_over_device_kinds(facts.devices, nodes,
			[](const device::DeviceSlowdown &device_slowdown) { return device_slowdown.read_ratio; });
		takes_s += options.config.model.head_ms / 1e3 * head_slower + facts.conditions.one_way_delay_s +
			facts.conditions.tick_s;
	}
	return takes_s;
}

static double max_recovery_step_s(const RunFacts &facts, int tokens)  // on the slowest stage
{
	double max_s = 0;
	for (int stage = 0; stage < facts.layout.G; stage++)
		max_s = std::max(max_s, recovery_stage_step_s(facts, stage, tokens));
	return max_s;
}

// The bound (planning/recovery_bound.h) by what the simulation knows of the run. A step, token_s and chunk_s, is a
// bound too: on the slowest stage and the slowest device, its compute and its waits; what it sends, to each node of
// the shard that takes it; its values written and read; and at each wait, asking again until the last piece has
// come.
RecoveryBound recovery_bound_of(const RunFacts &facts, const RecoveryRates &rates)
{
	return planning::recovery_bound(facts.conditions, planning::chosen_in(facts.settings),
		facts.layout.shards_per_node,
		{ .lost_share = facts.lost_share(),
			.range_retries_s = rates.shard_bytes / rates.range_bytes * rates.range_retry_s,
			.token_s = max_recovery_step_s(facts, 1),
			.chunk_s = max_recovery_step_s(facts, facts.settings.chunk_len) });
}

// ---- the rates of a recovery

// The time of asking again until the last missing piece has come, on average. first_loss_chance: that any piece has to
// be asked for again. missing_count: how many are missing before that.
static double asking_again_s(const RunFacts &facts, double first_loss_chance, double missing_count)
{
	const double ask_lost = facts.lost_ask_share();
	if (ask_lost <= 0)
		return 0;
	const double later_rounds = std::max(0.0, std::log(std::max(1.0, missing_count)) / -std::log(ask_lost));
	return (first_loss_chance / (1 - ask_lost) + later_rounds) * retry_interval_ms(facts.settings) / 1e3;
}

// How much longer a wait for this many pieces takes on average because some are lost. A parity repairs one loss.
static double retry_s(const RunFacts &facts, double pieces, bool has_parity)
{
	const double lost = facts.lost_share();  // a piece is lost
	const double none_lost = std::pow(1 - lost, pieces);
	const double one_lost = pieces * lost * std::pow(1 - lost, pieces - 1);
	return asking_again_s(facts, 1 - none_lost - (has_parity ? one_lost : 0), pieces * lost);
}

// Weights are sent without parity. The pieces lost in one burst count as one loss. Each piece is late by itself, in a
// burst or not.
static double range_retry_s(const RunFacts &facts, double range_bytes)
{
	const NetworkConfig &network = facts.options.network;
	const double pieces = range_bytes / piece_bytes;
	const double burst_bytes = facts.network.up_mbit * 1e3 / 8 * network.burst_ms;
	const double bursts = range_bytes / std::max<double>(piece_bytes, burst_bytes);
	const double losses = bursts * network.loss + pieces * network.late_probability;
	return planning::rounds_asked_again(losses, facts.lost_share()) * retry_interval_ms(facts.settings) / 1e3;
}

// By kind of device.
static IndexedVector<RecoveryRates::Storage> storage_rates(const RunFacts &facts)
{
	IndexedVector<RecoveryRates::Storage> storages;
	for (const device::DeviceKind &kind : facts.devices.kinds) {
		uint64_t load_ns = 0;
		for (const ModelShape::StageShape &stage_shape : facts.model.shape.stages)
			load_ns = std::max(load_ns, kind.spec.storage.duration_ns(1, stage_shape.weights_bytes));
		storages.push_back(
			{ .bytes_per_s = kind.spec.storage.rate_mbs * 1e6, .load_s = common::ns_to_s(load_ns) });
	}
	return storages;
}

// The bytes sent for each byte of a value: with the headers of each piece, and with lost pieces sent again.
static double sent_per_byte(const RunFacts &facts)
{
	return static_cast<double>(piece_bytes + piece_header_bytes + device::ip_udp_header_bytes) / piece_bytes /
		(1 - facts.lost_share());
}

// log_bytes_per_s: the slowest storage's (0: no limit).
static RecoveryRates::Step step_rates(const RunFacts &facts, int tokens, double log_bytes_per_s)
{
	const ModelOnLayout &model = facts.model;
	const Graph graph(facts.layout, make_group_config(facts.settings, model.shape));
	const int kinds = facts.devices.kinds.size();
	const planning::ProtocolWork work{ .answer_instructions = model.fake_model.input_instructions.answer,
		.tick_instructions = model.fake_model.input_instructions.tick,
		.answer_delay_s = model.fake_model.max_callback_delay_ms / 2 / 1e3,
		.piece_instructions = model.fake_model.input_instructions.piece,
		.sent_piece_instructions = model.fake_model.input_instructions.sent_piece };
	RecoveryRates::Step step;
	step.ask_s = facts.conditions.one_way_delay_s + facts.conditions.tick_s;
	for (int kind = 0; kind < kinds; kind++)
		step.head_s.push_back(
			facts.options.config.model.head_ms / 1e3 * facts.devices.slowdown_of(kind).read_ratio);
	for (int stage = 0; stage < facts.layout.G; stage++) {
		const bool is_last = stage == facts.layout.G - 1;
		IndexedVector<double> computed_s, replay_s;  // by kind of device
		for (int kind = 0; kind < kinds; kind++) {
			computed_s.push_back(compute_s(model, stage, tokens, facts.devices.slowdown_of(kind)));
			replay_s.push_back(planning::replay_step_s(model.shape, stage, facts.layout.P,
				computed_s[kind] + (is_last ? step.head_s[kind] : 0),
				facts.devices.kinds[kind].spec.core, work, facts.settings));
		}
		const double nominal_s = computed_s[0];
		const planning::StageStep planned = stage_step(model, facts.network, stage, tokens, nominal_s);
		const int waits = waits_per_step(model, stage);
		const double pieces_per_wait =
			facts.layout.P * std::max(1.0, planned.uplink_bytes / piece_bytes / waits);
		const double retries_s = waits * retry_s(facts, pieces_per_wait, facts.settings.parity);
		// With kept asks off, a value that is not there yet is asked for again every retry interval, so it
		// leaves half of one late on average.
		const double asked_late_s =
			facts.settings.kept_asks ? 0 : waits * retry_interval_ms(facts.settings) / 2 / 1e3;
		const TakenBytes taken = taken_bytes(facts, graph, stage, tokens);
		const AllreduceBytes &handoff = model.shape.stages[stage].handoff;
		const double sent = sent_per_byte(facts);
		const double rows_bytes = facts.layout.reads_tables(stage)
			? static_cast<double>(facts.options.config.model.rows_bytes(tokens))
			: 0;
		const auto on_storage_s = [&](double bytes) {
			return log_bytes_per_s > 0 ? bytes / log_bytes_per_s : 0;
		};
		const planning::StepPiecesCore pieces =
			planning::step_pieces_core(graph, stage, tokens, facts.devices.nominal().core, work);
		const double lost_pieces =
			static_cast<double>(taken.input + taken.sums) / piece_bytes * facts.lost_share();
		const double log_s = on_storage_s(logged_bytes(facts, graph, stage, tokens));
		const double fill_round_s = facts.conditions.tick_s / 2 + 2 * facts.conditions.one_way_delay_s +
			sent * static_cast<double>(taken.largest) * 8 / (facts.network.up_mbit * 1e6) +
			planning::rounds_asked_again(lost_pieces, facts.lost_share()) *
				retry_interval_ms(facts.settings) / 1e3 +
			log_s;
		step.stages.push_back({ .compute_s = std::move(computed_s),
			.replay_s = std::move(replay_s),
			.wait_for_others_s = planned.duration_s + retries_s + asked_late_s - nominal_s,
			.rows_s = on_storage_s(rows_bytes),
			.log_s = log_s,
			.read_s = on_storage_s(static_cast<double>(taken.input + taken.sums)),
			.input_bytes = sent * static_cast<double>(taken.input),
			.sum_bytes = sent * static_cast<double>(taken.sums),
			.partial_sum_bytes = sent * tokens * static_cast<double>(handoff.own + handoff.added),
			.fill_round_s = fill_round_s,
			.pieces_core = { .taken_s = pieces.taken_s,
				.given_in_stage_s = pieces.given_in_stage_s,
				.given_on_s = pieces.given_on_s } });
	}
	return step;
}

RecoveryRates rates_of(const RunFacts &facts)
{
	const Layout &layout = facts.layout;
	const Settings &settings = facts.settings;
	const FakeModel &model = facts.options.config.model;
	const double shard_bytes = model.shard_mb * 1e6;
	const double range_bytes = std::min(settings.range_kb * 1024.0, shard_bytes);
	RecoveryRates rates;
	rates.sent_per_byte = sent_per_byte(facts);
	rates.timeout_s = settings.failure_timeout_ms / 1e3;
	rates.spread_s = planning::gossip_spread_s(
		layout.N, settings.gossip_interval_ms / 1e3, facts.conditions.one_way_delay_s);
	rates.shard_bytes = shard_bytes * rates.sent_per_byte;
	rates.range_bytes = range_bytes * rates.sent_per_byte;
	rates.table_bytes = model.tables_mb * 1e6 * rates.sent_per_byte;
	rates.range_retry_s = range_retry_s(facts, range_bytes);
	rates.tick_s = facts.conditions.tick_s;
	rates.uplink_bytes_per_s = facts.network.up_mbit * 1e6 / 8;
	rates.downlink_bytes_per_s = facts.network.down_mbit * 1e6 / 8;
	rates.storage_by_device_kind = storage_rates(facts);
	double log_bytes_per_s = 0;  // of the slowest storage (0: no limit)
	for (const auto &[kind, nodes] : facts.devices.nodes_by_kind(layout.N)) {
		rates.max_storage_turn_s = std::max(rates.max_storage_turn_s,
			common::ns_to_s(device::max_storage_turn_ns(facts.devices.kinds[kind].spec.storage)));
		const double rate = rates.storage_by_device_kind[kind].bytes_per_s;
		if (rate > 0 && (log_bytes_per_s == 0 || rate < log_bytes_per_s))
			log_bytes_per_s = rate;
	}
	rates.first_answer_s = 2 * facts.conditions.one_way_delay_s + facts.conditions.tick_s;
	rates.stage_count = layout.G;
	rates.max_providers = make_group_config(settings, {}).link.max_providers();  // as the protocol goes by it
	// The nodes of two stages may have the value. The one that asks is one of them.
	const double candidates = 2.0 * layout.N / layout.G;
	const double ask_round_s = (candidates - 1) * retry_interval_ms(settings) / 1e3;
	rates.lone_value_delay_s = settings.kept_asks ? 0 : ask_round_s / 2;
	rates.token_step = step_rates(facts, 1, log_bytes_per_s);
	rates.chunk_step = step_rates(facts, settings.chunk_len, log_bytes_per_s);
	return rates;
}

double longest_unharmed_request_s(const RunFacts &facts)
{
	const SimulateOptions &options = facts.options;
	const Layout &layout = facts.layout;
	const RecoveryRates rates = rates_of(facts);
	IndexedVector<std::set<int>> kinds(layout.S);  // by shard: the kinds of the nodes that start on it
	for (int node = 0; node < layout.N; node++)
		kinds[layout.home_shard(node)].insert(facts.devices.kind_or_nominal(node));
	const IndexedVector<int> device_kind_by_stage = rates.token_step.pacing_device_kinds(kinds);
	const RequestSteps steps(options.prompt, facts.settings.chunk_len, options.n_gen);
	double through_s = 0;
	for (int32_t step = 0; step < steps.step_count(); step++) {
		const bool is_chunk = steps.token_count(step) > 1;
		through_s += (is_chunk ? rates.chunk_step : rates.token_step).all_stages_s(device_kind_by_stage);
	}
	return max_ratio_of(RecoveryPart::steady) * through_s;
}

// ---- the run

std::unique_ptr<SimulatedCluster> build(const RunFacts &facts, uint64_t seed)
{
	const SimulateOptions &options = facts.options;
	// A real node refuses the same plans.
	if (options.model_data)
		if (const std::string why = plan_of(facts).refusal(); !why.empty())
			throw std::invalid_argument(std::format("--model-data: {}", why));
	auto cluster = std::make_unique<SimulatedCluster>(
		facts.layout, facts.settings, facts.devices, options.network, options.config, seed);
	const bool is_regular = options.gap_after_start_s >= 0;
	for (int request = 0; request < options.requests; request++) {
		std::vector<int32_t> prompt;
		for (int i = 0; i < options.prompt; i++)
			prompt.push_back(below(
				mix64(1000 + common::narrow<uint64_t>(request), i), options.config.model.vocab_size));
		SimulatedCluster::RequestPlan plan{
			.prompt = std::move(prompt), .n_gen = options.n_gen, .start_s = options.first_start_s
		};
		if (is_regular)
			plan.start_s += request * options.gap_after_start_s;
		else if (options.gap_after_done_s >= 0)
			plan.gap_s = options.gap_after_done_s;
		if (options.one_requester && request > 0)
			plan.requester = 0;
		cluster->add_request(std::move(plan));
	}
	for (const std::string &fault : options.faults)
		if (const std::expected<void, std::string> scheduled = schedule_fault(cluster.get(), fault); !scheduled)
			throw std::invalid_argument(
				std::format("--fault {}: {} (simulator/cluster/faults.h)", fault, scheduled.error()));
	return cluster;
}

// A step of one token through every stage and the head, on the slowest kind of device, with one exchange for each
// all-reduce and one for the stage output.
static double slowest_step_s(const SimulateOptions &options, const SimulationEnvironment &env)
{
	const FakeModel &model = options.config.model;
	const auto max_over_kinds = [&](auto time_on) {
		return max_over_device_kinds(env.devices, env.layout.N, time_on);
	};
	const double exchange_s = (options.network.delay_ms + 2 * options.network.jitter_ms +
					  retry_interval_ms(env.settings) + 2 * env.settings.tick_ms) /
		1e3;
	double step_s = model.head_ms / 1e3 * max_over_kinds([](const device::DeviceSlowdown &device_slowdown) {
		return device_slowdown.read_ratio;
	}) + exchange_s;
	constexpr bool yields_token = false;  // the head's time is counted above
	for (int stage = 0; stage < env.layout.G; stage++) {
		const int exchange_count = env.model.allreduce_count(env.layout.shard(stage, 0), yields_token) + 1;
		step_s += max_over_kinds([&](const device::DeviceSlowdown &device_slowdown) {
			return model.step_duration_ms(stage, 1, device_slowdown);
		}) / 1e3 +
			exchange_count * exchange_s;
	}
	return step_s;
}

// For each request: the gap before it, and steps_margin times its steps. For each fault: failure timeouts, a shard
// pulled at a fraction of the slower link and read, and the steps of the longest request again. All of this counts from
// the last fault, which moves later when a fault aimed at a moment falls due.
Time latest_end_at(const RunFacts &facts, const SimulatedCluster &cluster)
{
	// It only ends a run that would not end by itself, so what is too much costs only the time until such a run is
	// given up, and what is too little fails a good one. Each is chosen by hand, and generous.
	constexpr int steps_margin = 6;        // a step waits for lost pieces, for others and for storages
	constexpr int pull_margin = 5;         // the provider's uplink carries other pulls and the steps too
	constexpr int timeouts_per_fault = 2;  // one until the loss is found, and one to spare
	const SimulateOptions &options = facts.options;
	const SimulationEnvironment &env = cluster.env;
	const double step_s = slowest_step_s(options, env);
	const double link_mbit = std::max(1.0, std::min(options.network.up_mbit, options.network.down_mbit));
	const double load_s = facts.conditions.load_s + options.config.model.shard_mb * 8 / link_mbit * pull_margin;
	double longest_s = options.first_start_s + load_s;
	int32_t max_steps = 0;
	for (const auto &[request, reference] : env.references) {
		const int32_t steps = reference.last_step() + 1;
		longest_s +=
			std::max(options.gap_after_done_s, options.gap_after_start_s) + steps_margin * steps * step_s;
		max_steps = std::max(max_steps, steps);
	}
	longest_s += static_cast<double>(options.faults.size()) *
		(timeouts_per_fault * env.settings.failure_timeout_ms / 1e3 + load_s + max_steps * step_s);
	return cluster.last_fault_at + Duration::from_s(longest_s);
}

}  // namespace simulator
