#include "simulator/run/build.h"

#include <algorithm>
#include <cmath>
#include <expected>
#include <format>
#include <stdexcept>
#include <string>

#include "device/kinds.h"
#include "simulator/cluster/faults.h"

using namespace protocol;

namespace simulator {

// ---- the layout, the devices, the settings

Layout layout_of(const SimulateOptions &options)
{
	const int nodes = options.G * options.P * options.replication + options.extra_nodes;
	return make_block_layout(options.G, options.P, nodes, options.shards_per_node);
}

// --slow: these nodes get a kind of their own, whose memory and CPU take this many times as long.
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
	devices.add("slow", spec, slow);
}

// A message costs a core what the model counts for it (InputInstructions), so that the plan and the conditions reckon
// with what the nodes are charged. The model's times are for the nominal device. Another device takes longer by as much
// as its memory and its CPU are slower (Devices::slower).
device::Devices devices_of(const SimulateOptions &options)
{
	device::DeviceSpec nominal = options.device;
	nominal.core.message_instructions = options.config.model.input_instructions.message;
	device::Devices devices(nominal);
	const int nodes = layout_of(options).N;
	for (const device::KindOption &kind : device::parse_kinds(options.kinds, nodes, false)) {
		device::DeviceSpec spec = nominal;
		for (const auto &[option, value] : kind.options)
			option->set(spec, value);
		devices.add(kind.name, spec, kind.nodes);
	}
	add_slow_nodes(devices, options.slow_nodes, nodes, nominal);
	return devices;
}

// With the nominal device's core, as in the plan of a real run.
static device::NetworkSpec network_of(const SimulateOptions &options)
{
	device::NetworkSpec network = options.network;
	network.core = devices_of(options).nominal().core;
	return network;
}

Settings run_settings(const SimulateOptions &options)
{
	const auto is_given = [&](const std::string &setting) { return options.given.contains("set " + setting); };
	Settings settings = options.settings;
	Settings derived = settings;
	set_from_network(derived, options.network);
	if (!is_given("retry_interval_ms"))
		settings.retry_interval_ms = derived.retry_interval_ms;
	if (!is_given("up_mbit"))
		settings.up_mbit = derived.up_mbit;
	if (!is_given("down_mbit"))
		settings.down_mbit = derived.down_mbit;
	if (!is_given("failure_timeout_ms")) {
		const planning::Conditions conditions = conditions_of(options, layout_of(options), settings);
		settings.failure_timeout_ms = planning::failure_timeout_ms(conditions, settings.failure_timeout_ms,
			settings.refresh_interval_ms, settings.gossip_interval_ms);
	}
	return settings;
}

// As a real node's plan is made (planning/budget.h). A device without a memory limit of its own (--mem-mb) gets what
// the compute node may use (device/spec.h). Socket limits that are not given, and the limit on the graphs, are the
// compute node's too.
planning::Budget plan_of(const SimulateOptions &options, const Layout &layout, const Settings &settings)
{
	const device::DeviceFacts &node = device::compute_node;
	device::Devices devices = devices_of(options);
	for (device::DeviceKind &kind : devices.kinds) {
		if (!kind.spec.memory_bytes)
			kind.spec.memory_bytes = (uint64_t)(node.memory_mib * 1048576);
		if (!kind.spec.socket_limits.is_given())
			kind.spec.socket_limits = node.socket_limits;
	}
	const uint64_t graph_cap = node.graph_cap_mib < 0 ? UINT64_MAX : (uint64_t)(node.graph_cap_mib * 1048576);
	return planning::layout_budget(*options.model_data, layout, network_of(options), settings, graph_cap, devices);
}

// Throws what build throws: a real node refuses the same layouts and plans.
static Settings settings_or_throw(const SimulateOptions &options, const Layout &layout)
{
	if (const std::string why = planning::layout_refusal(layout); !why.empty())
		throw std::invalid_argument(why);
	const Settings settings = run_settings(options);
	if (!options.model_data)
		return settings;
	if (const std::string why = plan_of(options, layout, settings).refusal(); !why.empty())
		throw std::invalid_argument(std::format("--model-data: {}", why));
	return settings;
}

// ---- how long a step takes

// All compute stretches of a step with this many tokens on a stage. slower: the device against the nominal one.
static double compute_s(
	const ModelOnLayout &model, int stage, int tokens, const device::DeviceSlowdown &device_slowdown = {})
{
	return model.compute_stretch_ns(stage, tokens, device_slowdown) * model.compute_stretch_count(stage) / 1e9;
}

// The same step with its waits, if its compute takes this long (planning/budget.h).
static planning::StageStep stage_step(
	const ModelOnLayout &model, const device::NetworkSpec &network, int stage, int tokens, double compute_s)
{
	return planning::stage_step(model.shape, stage, compute_s, tokens, model.layout.P, network, model.settings);
}

// How often a step waits on a stage: at each of its all-reduces, for its input, for its table rows, and on the last
// stage for the head.
static int waits_per_step(const ModelOnLayout &model, int stage)
{
	constexpr int input_wait = 1;
	constexpr int table_rows_wait = 1;
	const int head_wait = stage == model.layout.G - 1 ? 1 : 0;
	return model.stage_allreduce_count(stage) + input_wait + table_rows_wait + head_wait;
}

// The largest `time_on` over the kinds of device that the nodes are of.
template <class TimeOn> static double max_over_device_kinds(const device::Devices &devices, int nodes, TimeOn time_on)
{
	double max_s = 0;
	for (const auto &[kind, of_kind] : devices.nodes_by_kind(nodes))
		max_s = std::max(max_s, (double)time_on(devices.slowdown_of(kind)));
	return max_s;
}

// What a step with this many tokens adds to a node's log (protocol::is_logged). The table rows are left out: they are
// small.
static double logged_bytes(const ModelOnLayout &model, int stage, int tokens)
{
	const std::vector<ModelShape::StageShape> &stages = model.shape.stages;
	const double stage_output_bytes = (double)(model.output_bytes_per_token() * (size_t)tokens);
	// The size of an all-reduce's sum, and of a node's partial sum.
	const auto bytes_of = [&](const AllreduceBytes &allreduce) {
		return (double)((allreduce.own + allreduce.added) * (size_t)tokens);
	};
	double bytes = 0;
	for (const AllreduceBytes &allreduce : stages[(size_t)stage].allreduces)
		bytes += bytes_of(allreduce);
	if (stage > 0)
		bytes += stage_output_bytes +
			(model.waits_for_handoff(stage) ? bytes_of(stages[(size_t)stage - 1].handoff) : 0);
	if (stage < model.layout.G - 1)
		bytes += stage_output_bytes + (model.has_handoff(stage) ? bytes_of(stages[(size_t)stage].handoff) : 0);
	return bytes;
}

planning::Conditions conditions_of(const SimulateOptions &options, const Layout &layout, const Settings &settings)
{
	const ModelOnLayout model(layout, settings, options.config.model);
	planning::Demands demands;
	demands.shape = model.shape;
	// Counts only the reading of the weights, then only the ops: each is the part of a step that slows down with
	// the memory or with the CPU.
	for (int stage = 0; stage < layout.G; stage++) {
		demands.reads_s.push_back(compute_s(model, stage, 1, { .read_ratio = 1, .op_ratio = 0 }));
		demands.ops_s.push_back(compute_s(model, stage, 1, { .read_ratio = 0, .op_ratio = 1 }));
	}
	return planning::conditions(demands, layout, network_of(options), settings, devices_of(options));
}

// ---- what a recovery takes

namespace {

// What the times of a run are worked out from.
struct RunFacts {
	const SimulateOptions &options;
	const Layout &layout;
	const Settings &settings;
	const ModelOnLayout model;
	const planning::Conditions conditions;
	const device::NetworkSpec network;
	const device::Devices devices;

	RunFacts(const SimulateOptions &options, const Layout &layout, const Settings &settings)
		: options(options),
		  layout(layout),
		  settings(settings),
		  model(layout, settings, options.config.model),
		  conditions(conditions_of(options, layout, settings)),
		  network(network_of(options)),
		  devices(devices_of(options))
	{
	}
	// The share of datagrams that are lost, or so late that they are asked for again. It stays below 1, because
	// times are divided by the share that arrives.
	static constexpr double max_lost_share = 0.9;
	double lost_share() const
	{
		return std::min(max_lost_share, options.network.loss + options.network.late_probability);
	}
	int nodes_a_shard() const { return (layout.N + layout.S - 1) / layout.S; }
};

}  // namespace

// The time to write and then read the values of a stage's step, on the slowest storage of the nodes.
static double write_and_read_s(const RunFacts &facts, int waits, double bytes)
{
	double max_s = 0;
	for (const auto &[kind, nodes] : facts.devices.nodes_by_kind(facts.layout.N))
		max_s = std::max(max_s,
			2 * facts.devices.kinds[(size_t)kind].spec.storage.duration_ns(waits, (size_t)bytes) / 1e9);
	return max_s;
}

// A step on the slowest stage, as the bound on a recovery counts it (recovery_bound_of).
static double recovery_step_s(const RunFacts &facts, int tokens)
{
	const SimulateOptions &options = facts.options;
	const int nodes = facts.layout.N;
	// That an ask or its answer is lost. (retry_s uses a product for this, and the last bit may differ.)
	const double ask_lost = 1 - std::pow(1 - facts.lost_share(), 2);
	double max_s = 0;
	for (int stage = 0; stage < facts.layout.G; stage++) {
		const double computed_s =
			max_over_device_kinds(facts.devices, nodes, [&](const device::DeviceSlowdown &device_slowdown) {
			return compute_s(facts.model, stage, tokens, device_slowdown);
		});
		const planning::StageStep step = stage_step(facts.model, facts.network, stage, tokens, computed_s);
		// The rounds of asking again. After log(pieces) / -log(ask_lost) of them about one piece is still
		// missing. That one takes ask_lost / (1 - ask_lost) more on average.
		const double pieces = std::max(1.0, step.uplink_bytes / piece_bytes);
		const double rounds =
			ask_lost > 0 ? ask_lost / (1 - ask_lost) + std::log(pieces) / -std::log(ask_lost) : 0;
		const int waits = waits_per_step(facts.model, stage);
		double takes_s = step.duration_s +
			(facts.nodes_a_shard() - 1) * step.uplink_bytes * 8 / (facts.network.up_mbit * 1e6) +
			waits * rounds * (facts.settings.retry_interval_ms + options.network.burst_ms) / 1e3;
		takes_s += write_and_read_s(facts, waits, step.uplink_bytes);
		if (stage == facts.layout.G - 1) {
			const double head_slower = max_over_device_kinds(
				facts.devices, nodes, [](const device::DeviceSlowdown &device_slowdown) {
				return device_slowdown.read_ratio;
			});
			takes_s += options.config.model.head_ms / 1e3 * head_slower + facts.conditions.one_way_delay_s +
				facts.conditions.tick_s;
		}
		max_s = std::max(max_s, takes_s);
	}
	return max_s;
}

// Bounds, not estimates:
// - detect_s: a shard is found lost a failure timeout after its nodes were last heard, and the node that moves to it
//   needs another node's word. It may leave its own shard with no node, and another has to follow. An unrelated node
//   may fail meanwhile, and every node has to be heard again. Five timeouts and four refresh intervals are more than
//   all of this.
// - pull_s: a single node is left that has the shard, and it provides it to every other node that has to store it. Lost
//   pieces are sent again. At the end of each range, asking again goes on until its last piece has come. The shard is
//   written as fast as it is read.
// - load_s: the shard is read after the read that the storage is at.
// - token_s, chunk_s: a step on the slowest stage and the slowest device: its compute and its waits; what it sends, to
//   each node of the shard that takes it; its values written and read; and at each wait, asking again until the last
//   piece has come.
RecoveryBound recovery_bound_of(const SimulateOptions &options, const Layout &layout, const Settings &settings)
{
	const RunFacts facts(options, layout, settings);
	const RecoveryRates rates = rates_of(options, layout, settings);
	const double timeout_s = settings.failure_timeout_ms / 1e3;
	const double refresh_interval_s = settings.refresh_interval_ms / 1e3;
	const double load_s = facts.conditions.load_s;
	constexpr int max_timeouts_to_detect = 5;
	constexpr int max_refreshes_to_detect = 4;
	constexpr int loads_with_one_ahead = 2;
	RecoveryBound recovery;
	recovery.detect_s = max_timeouts_to_detect * timeout_s + max_refreshes_to_detect * refresh_interval_s;
	recovery.pull_s = facts.conditions.pull_s / (1 - facts.lost_share()) +
		rates.shard_bytes / rates.range_bytes * rates.range_retry_s + load_s;
	recovery.max_pulls = facts.nodes_a_shard() * layout.shards_per_node - 1;
	recovery.load_s = loads_with_one_ahead * load_s;
	recovery.stages = layout.G;
	recovery.token_s = recovery_step_s(facts, 1);
	recovery.chunk_s = recovery_step_s(facts, settings.chunk_len);
	return recovery;
}

// ---- the rates of a recovery

// The time of asking again until the last missing piece has come, on average. first_loss_chance: how likely it is that
// any has to be asked for again. missing_count: how many are missing before that. More of them need more rounds, and a
// round is lost with its ask or its answer.
static double asking_again_s(const RunFacts &facts, double first_loss_chance, double missing_count)
{
	const double lost = facts.lost_share();
	if (lost <= 0)
		return 0;
	const double ask_lost = 1 - (1 - lost) * (1 - lost);
	const double later_rounds = std::max(0.0, std::log(std::max(1.0, missing_count)) / -std::log(ask_lost));
	return (first_loss_chance / (1 - ask_lost) + later_rounds) * facts.settings.retry_interval_ms / 1e3;
}

// How much longer a wait for this many pieces takes on average because some are lost. The first loss costs a round of
// asking again, unless a parity repairs it (one piece in each group).
static double retry_s(const RunFacts &facts, double pieces, bool has_parity)
{
	const double lost = facts.lost_share();  // a piece is lost
	const double none_lost = std::pow(1 - lost, pieces);
	const double one_lost = pieces * lost * std::pow(1 - lost, pieces - 1);
	return asking_again_s(facts, 1 - none_lost - (has_parity ? one_lost : 0), pieces * lost);
}

// At the end of a range, the time of asking again until its last piece has come. Weights are sent without parity. The
// pieces lost in one burst count as one loss. Each piece is late by itself, in a burst or not.
static double range_retry_s(const RunFacts &facts, double range_bytes)
{
	const NetworkConfig &network = facts.options.network;
	const double pieces = range_bytes / piece_bytes;
	const double burst_bytes = facts.network.up_mbit * 1e3 / 8 * network.burst_ms;
	const double bursts = range_bytes / std::max((double)piece_bytes, burst_bytes);
	const double none_missing = std::pow(1 - network.loss, bursts) * std::pow(1 - network.late_probability, pieces);
	return asking_again_s(facts, 1 - none_missing, bursts * network.loss + pieces * network.late_probability);
}

// By kind of device.
static std::vector<RecoveryRates::Storage> storage_rates(const RunFacts &facts)
{
	std::vector<RecoveryRates::Storage> storages;
	for (const device::DeviceKind &kind : facts.devices.kinds) {
		uint64_t load_ns = 0;
		for (const ModelShape::StageShape &stage_shape : facts.model.shape.stages)
			load_ns = std::max(load_ns, kind.spec.storage.duration_ns(1, stage_shape.weights_bytes));
		storages.push_back({ .bytes_per_s = kind.spec.storage.rate_mbs * 1e6, .load_s = load_ns / 1e9 });
	}
	return storages;
}

// What a step with this many tokens takes, by stage. log_bytes_per_s: the slowest storage's (0: no limit).
static RecoveryRates::Step step_rates(
	const RunFacts &facts, int tokens, double uplink_bytes_per_s, double log_bytes_per_s)
{
	const ModelOnLayout &model = facts.model;
	const int kinds = (int)facts.devices.kinds.size();
	RecoveryRates::Step step;
	step.ask_s = facts.conditions.one_way_delay_s + facts.conditions.tick_s;
	for (int kind = 0; kind < kinds; kind++)
		step.head_s.push_back(
			facts.options.config.model.head_ms / 1e3 * facts.devices.slowdown_of(kind).read_ratio);
	for (int stage = 0; stage < facts.layout.G; stage++) {
		std::vector<double> computed_s;  // by kind of device
		for (int kind = 0; kind < kinds; kind++)
			computed_s.push_back(compute_s(model, stage, tokens, facts.devices.slowdown_of(kind)));
		const double nominal_s = computed_s[0];
		const planning::StageStep planned = stage_step(model, facts.network, stage, tokens, nominal_s);
		const int waits = waits_per_step(model, stage);
		const double pieces_a_wait = facts.layout.P * std::max(1.0, planned.uplink_bytes / piece_bytes / waits);
		const double retries_s = waits * retry_s(facts, pieces_a_wait, facts.settings.parity);
		step.stages.push_back({ .compute_s = std::move(computed_s),
			.wait_for_others_s = planned.duration_s + retries_s - nominal_s,
			.log_s = log_bytes_per_s > 0 ? logged_bytes(model, stage, tokens) / log_bytes_per_s : 0,
			.uplink_s = planned.uplink_bytes / uplink_bytes_per_s });
	}
	return step;
}

RecoveryRates rates_of(const SimulateOptions &options, const Layout &layout, const Settings &settings)
{
	const RunFacts facts(options, layout, settings);
	const FakeModel &model = options.config.model;
	const double shard_bytes = model.shard_mb * 1e6;
	const double range_bytes = std::min(settings.range_kb * 1024.0, shard_bytes);
	// The bytes sent for each byte of a value: with the headers of each piece, and with lost pieces sent again.
	const double sent_per_byte = (double)(piece_bytes + piece_header_bytes + device::ip_udp_header_bytes) /
		piece_bytes / (1 - facts.lost_share());
	RecoveryRates rates;
	rates.timeout_s = settings.failure_timeout_ms / 1e3;
	rates.spread_s = planning::gossip_spread_s(
		layout.N, settings.gossip_interval_ms / 1e3, facts.conditions.one_way_delay_s);
	rates.shard_bytes = shard_bytes * sent_per_byte;
	rates.range_bytes = range_bytes * sent_per_byte;
	rates.table_bytes = model.tables_mb * 1e6 * sent_per_byte;
	rates.range_retry_s = range_retry_s(facts, range_bytes);
	rates.uplink_bytes_per_s = facts.network.up_mbit * 1e6 / 8;
	rates.downlink_bytes_per_s = facts.network.down_mbit * 1e6 / 8;
	rates.storage_by_device_kind = storage_rates(facts);
	double log_bytes_per_s = 0;  // of the slowest storage, bytes per second (0: no limit)
	for (const auto &[kind, nodes] : facts.devices.nodes_by_kind(layout.N)) {
		rates.max_storage_turn_s = std::max(rates.max_storage_turn_s,
			device::max_storage_turn_ns(facts.devices.kinds[(size_t)kind].spec.storage) / 1e9);
		const double rate = rates.storage_by_device_kind[(size_t)kind].bytes_per_s;
		if (rate > 0 && (log_bytes_per_s == 0 || rate < log_bytes_per_s))
			log_bytes_per_s = rate;
	}
	rates.first_answer_s = 2 * facts.conditions.one_way_delay_s + facts.conditions.tick_s;
	rates.stage_count = layout.G;
	rates.max_providers =
		Link{ .up_mbit = facts.network.up_mbit, .down_mbit = facts.network.down_mbit }.max_providers();
	// The nodes of two stages may have the value. The one that asks is one of them.
	const double candidates = 2.0 * layout.N / layout.G;
	const double ask_round_s = (candidates - 1) * settings.retry_interval_ms / 1e3;
	rates.lone_value_delay_s = settings.kept_asks ? 0 : ask_round_s / 2;
	rates.token_step = step_rates(facts, 1, rates.uplink_bytes_per_s, log_bytes_per_s);
	rates.chunk_step = step_rates(facts, settings.chunk_len, rates.uplink_bytes_per_s, log_bytes_per_s);
	return rates;
}

double longest_unharmed_request_s(const SimulateOptions &options)
{
	const Settings settings = run_settings(options);
	const Layout layout = layout_of(options);
	const RecoveryRates rates = rates_of(options, layout, settings);
	const device::Devices devices = devices_of(options);
	std::vector<std::set<int>> kinds((size_t)layout.S);  // by shard: the kinds of the nodes that start on it
	for (int node = 0; node < layout.N; node++)
		kinds[(size_t)layout.home_shard(node)].insert(devices.kind_or_nominal(node));
	const std::vector<int> device_kind_by_stage = rates.token_step.pacing_device_kinds(kinds);
	const RequestSteps steps(options.prompt, settings.chunk_len, options.n_gen);
	double through_s = 0;
	for (int32_t step = 0; step < steps.step_count(); step++) {
		const bool is_chunk = steps.token_count(step) > 1;
		through_s += (is_chunk ? rates.chunk_step : rates.token_step).all_stages_s(device_kind_by_stage);
	}
	return max_ratio_of(RecoveryPart::steady) * through_s;
}

// ---- the run

// The oracle is attached later (run.cpp). The same seed gives the same run.
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &options, uint64_t seed)
{
	const Layout layout = layout_of(options);
	const Settings settings = settings_or_throw(options, layout);
	auto cluster = std::make_unique<SimulatedCluster>(
		layout, settings, devices_of(options), options.network, options.config, seed);
	// The first request starts at first_start_s. Each next one starts gap_after_done_s after the one before is
	// done, or gap_after_start_s after it started. Each has a requester of its own, or one requester asks all of
	// them.
	const bool is_regular = options.gap_after_start_s >= 0;
	for (int request = 0; request < options.requests; request++) {
		std::vector<int32_t> prompt;
		for (int i = 0; i < options.prompt; i++)
			prompt.push_back((int32_t)(mix64(1000 + (uint64_t)request, (uint64_t)i) %
				(uint64_t)options.config.model.vocab_size));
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

// Generous on purpose. For each request: the gap before it, and six times its steps, each through every stage on the
// slowest kind of device, with one exchange for each all-reduce and one for the stage output. An exchange takes the
// link's delay, twice its jitter, one retry and two ticks. For each fault: two failure timeouts, a shard pulled at a
// fifth of the slower link and read, and the steps of the longest request again. All of this counts from the last
// fault, which moves later when a fault aimed at a moment falls due.
uint64_t latest_end_at(const SimulateOptions &options, const SimulatedCluster &cluster)
{
	constexpr int steps_margin = 6;
	constexpr int pull_margin = 5;
	constexpr int timeouts_per_fault = 2;
	const SimulationEnvironment &env = cluster.env;
	const FakeModel &model = options.config.model;
	const auto max_over_kinds = [&](auto time_on) {
		return max_over_device_kinds(env.devices, env.layout.N, time_on);
	};
	const double exchange_s = (options.network.delay_ms + 2 * options.network.jitter_ms +
					  env.settings.retry_interval_ms + 2 * env.settings.tick_ms) /
		1e3;
	double step_s = model.head_ms / 1e3 * max_over_kinds([](const device::DeviceSlowdown &device_slowdown) {
		return device_slowdown.read_ratio;
	}) + exchange_s;
	for (int stage = 0; stage < env.layout.G; stage++) {
		const int exchange_count = env.model.allreduce_count(stage * env.layout.P, false) + 1;
		step_s += max_over_kinds([&](const device::DeviceSlowdown &device_slowdown) {
			return model.step_duration_ms(stage, 1, device_slowdown);
		}) / 1e3 +
			exchange_count * exchange_s;
	}
	const double link_mbit = std::max(1.0, std::min(options.network.up_mbit, options.network.down_mbit));
	const double load_s =
		conditions_of(options, env.layout, env.settings).load_s + model.shard_mb * 8 / link_mbit * pull_margin;
	double longest_s = options.first_start_s + load_s;
	int32_t max_steps = 0;
	for (const auto &[request, reference] : env.references) {
		const int32_t steps = reference.last_step() + 1;
		longest_s +=
			std::max(options.gap_after_done_s, options.gap_after_start_s) + steps_margin * steps * step_s;
		max_steps = std::max(max_steps, steps);
	}
	longest_s += (double)options.faults.size() *
		(timeouts_per_fault * env.settings.failure_timeout_ms / 1e3 + load_s + max_steps * step_s);
	return cluster.last_fault_at + s_to_ns(longest_s);
}

}  // namespace simulator
