#include "simulator/run/run_rates.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "device/storage.h"
#include "planning/step_time.h"
#include "protocol/base/graph.h"
#include "protocol/base/reduce.h"
#include "protocol/base/request_steps.h"

using namespace protocol;

namespace simulator {

// ---- how long a step takes

// A step with this many tokens on a stage, with its waits, if its compute takes compute_s.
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

// To write what it adds to a node's log, without its table rows, which are small (formulas/log.py). Each value is an
// access.
static double log_s(
	const RunFacts &facts, const Graph &graph, int stage, int tokens, const device::StorageSpec &storage)
{
	uint64_t values = 0, bytes = 0;
	for (const ValueName &name : values_of_step(facts, graph, stage, tokens)) {
		if (name.kind == ValueKind::table_rows)
			continue;
		values++;
		bytes += value_bytes(graph, name, tokens);
	}
	return common::ns_to_s(storage.duration_ns(values, bytes));
}

static int max_parity_group(const RunFacts &facts)  // 0: no parity is sent
{
	const Link link = make_group_config(facts.settings, facts.model.shape).link;
	return facts.settings.parity ? common::narrow<int>(make_timing(facts.settings).max_parity_group(link)) : 0;
}

constexpr double beside_piece = piece_header_bytes + device::ip_udp_header_bytes;  // in its datagram

// A value as it is sent (formulas/link.py's sent_bytes): its pieces, a datagram each, and a parity a run of them. Lost
// pieces are sent again.
static double sent_bytes(const RunFacts &facts, uint64_t bytes)
{
	const double pieces = count_pieces(bytes);
	const double parities = facts.settings.parity ? std::ceil(pieces / max_parity_group(facts)) : 0;
	const auto whole = static_cast<double>(bytes);
	const double parity_bytes = std::min<double>(whole, piece_bytes) + beside_piece;
	return (whole + pieces * beside_piece + parities * parity_bytes) / (1 - facts.lost_share());
}

// Of pieces that are lost one by one: in a burst everything is, for as long as it goes on.
static double lone_loss_share(const RunFacts &facts)
{
	const NetworkConfig &network = facts.options.network;
	return network.burst_ms > 0 ? network.late_probability : facts.lost_share();
}

// A range of weights or tables as it is sent. A lost piece that no parity makes up for, because its run lost another,
// is asked for by itself and so goes with a parity of its own.
static double sent_range_bytes(const RunFacts &facts, double range_bytes)
{
	const auto bytes = static_cast<uint64_t>(range_bytes);
	const double lost = lone_loss_share(facts);
	const double asked_again = count_pieces(bytes) * lost * (1 - std::pow(1 - lost, max_parity_group(facts)));
	return sent_bytes(facts, bytes) + asked_again * (piece_bytes + beside_piece) / (1 - facts.lost_share());
}

// What a node takes of a step from others: its input, and its sums.
struct TakenBytes {
	uint64_t input = 0, sums = 0, largest = 0;  // largest: of its values
	double sent_input = 0, sent_sums = 0;       // as they are sent
	int values = 0;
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
		(is_sum ? taken.sent_sums : taken.sent_input) += sent_bytes(facts, bytes);
		taken.largest = std::max(taken.largest, bytes);
		taken.values++;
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

// On this stage, as recovery_bound_of explains.
static double recovery_stage_step_s(const RunFacts &facts, int stage, int tokens)
{
	const SimulateOptions &options = facts.options;
	const double computed_s = facts.max_over_device_kinds([&](const device::DeviceSlowdown &device_slowdown) {
		return facts.model.compute_s(stage, tokens, device_slowdown);
	});
	const planning::StageStep step = stage_step(facts.model, facts.network, stage, tokens, computed_s);
	// Each piece is asked for once, and comes unless the ask or it is lost.
	const double pieces = std::max(1.0, step.uplink_bytes / piece_bytes);
	const double rounds = planning::rounds_asked_again(pieces * facts.lost_ask_share(), facts.lost_share());
	const int waits = waits_per_step(facts.model, stage);
	double takes_s = step.duration_s +
		(facts.conditions.nodes_per_shard() - 1) * step.uplink_bytes * 8 / (facts.network.up_mbit * 1e6) +
		waits * rounds * (retry_interval_ms(facts.settings) + options.network.burst_ms) / 1e3;
	takes_s += write_and_read_s(facts, waits, step.uplink_bytes);
	if (stage == facts.layout.G - 1) {
		const double head_slower = facts.max_over_device_kinds(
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
planning::RecoveryBound recovery_bound_of(const RunFacts &facts, const RecoveryRates &rates)
{
	return planning::recovery_bound(facts.conditions, planning::chosen_in(facts.settings),
		facts.layout.shards_per_node,
		{ .lost_share = facts.lost_share(),
			.range_retries_s = rates.shard_bytes / rates.range_bytes * rates.range_retry_s,
			.token_s = max_recovery_step_s(facts, 1),
			.chunk_s = max_recovery_step_s(facts, facts.settings.chunk_len) });
}

// ---- the rates of a recovery

// At the first tick after the retry interval.
static double asked_again_after_s(const Settings &settings)
{
	return std::ceil(retry_interval_ms(settings) / settings.tick_ms) * settings.tick_ms / 1e3;
}

// That a run of so many pieces lacks one still once its parity is there, or should be: two of them are lost.
static double run_lost_share(const RunFacts &facts, double run_pieces)
{
	const double lost = lone_loss_share(facts);
	const double arrive = std::pow(1 - lost, run_pieces);
	const double one_lost = facts.settings.parity ? (run_pieces + 1) * lost * arrive : 0;
	return 1 - (facts.settings.parity ? arrive * (1 - lost) : arrive) - one_lost;
}

static double pieces_in_a_run(const RunFacts &facts, double value_pieces)
{
	return std::clamp<double>(value_pieces, 1, std::max(max_parity_group(facts), 1));
}

// How much longer a wait for these pieces takes on average because some are lost, value_pieces of them of each value. A
// value goes in runs of pieces with a parity each, which makes up for one that is lost; a value of one piece goes
// twice. A node that has a run's parity and still lacks a piece asks at once, a round trip. With no parity it asks a
// retry interval after its first ask. An ask that brings nothing is repeated a retry interval later. In a burst
// everything is lost that one of the senders sends meanwhile, the parity too.
static double lost_pieces_s(const RunFacts &facts, double pieces, double value_pieces, int senders)
{
	const Settings &settings = facts.settings;
	const NetworkConfig &network = facts.options.network;
	const double retry_s = retry_interval_ms(settings) / 1e3;
	const double burst_s = network.burst_ms / 1e3;
	const auto waited_s = [&](double losses, double first_s) {
		const double any = 1 - std::exp(-losses);
		const double rounds = planning::rounds_asked_again(losses, facts.lost_share());
		return any * first_s + (rounds - any) * retry_s;
	};
	const double run_pieces = pieces_in_a_run(facts, value_pieces);
	const double first_s = settings.parity && settings.kept_asks ? 2 * facts.conditions.one_way_delay_s : retry_s;
	double all_s = waited_s(pieces / run_pieces * run_lost_share(facts, run_pieces), first_s);
	if (burst_s > 0) {
		// Of each sender: a burst begins before the last of its pieces has left, or is under way.
		const double sent_s = pieces / senders * piece_bytes * 8 / (facts.network.up_mbit * 1e6);
		all_s += waited_s(senders * network.loss * (1 + sent_s / burst_s), burst_s + retry_s);
	}
	return all_s;
}

// A range is asked for a window at a time, from the first piece that is missing on, and again whenever half a window
// has come: a window is what the uplink sends in two round trips (Timing::window_bytes). A lost piece is asked for
// again with the next half, half a round trip later on average, and holds the window where it is until it has come,
// that much after the uplink has run out.
static double window_stall_share(const RunFacts &facts, double range_pieces)
{
	constexpr double round_trips = 2, stalled_round_trips = 0.5;
	const double round_trip_s = 2 * facts.conditions.one_way_delay_s;
	const double window_pieces =
		std::min(range_pieces, round_trips * round_trip_s * facts.network.up_mbit * 1e6 / 8 / piece_bytes);
	const double run_pieces = pieces_in_a_run(facts, window_pieces);
	const double any_lost = 1 - std::pow(1 - run_lost_share(facts, run_pieces), window_pieces / run_pieces);
	return any_lost * stalled_round_trips / (round_trips + stalled_round_trips);
}

// With kept asks off, a value that is not there yet is asked for again every retry interval, of one candidate after
// another. So it comes half a round of asking late on average.
static double half_round_of_asking_s(const RunFacts &facts, double candidates)
{
	return facts.settings.kept_asks ? 0 : candidates * retry_interval_ms(facts.settings) / 1e3 / 2;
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

static planning::ProtocolWork protocol_work_of(const FakeModel &fake_model)
{
	return { .answer_instructions = fake_model.input_instructions.answer,
		.tick_instructions = fake_model.input_instructions.tick,
		.answer_delay_s = fake_model.max_callback_delay_ms / 2 / 1e3,
		.piece_instructions = fake_model.input_instructions.piece,
		.sent_piece_instructions = fake_model.input_instructions.sent_piece };
}

// What the step takes of a nominal core, whose compute of the stage and of the head's rows takes so long.
static double times_arriving(const RunFacts &facts) { return 1 + facts.options.network.duplicate_probability; }

static void add_core_work(RecoveryRates::Step::Stage &on_stage, const RunFacts &facts, const Graph &graph, int stage,
	int tokens, double computed_s, double head_s)
{
	const device::CoreCosts &core = facts.devices.nominal().core;
	const planning::ProtocolWork work = protocol_work_of(facts.model.fake_model);
	const planning::StepCallsCore calls = planning::step_calls_core(facts.model.shape, stage, core, work);
	// A partial sum of the head is asked for from the last all-reduce before it on. The stage computes on, its
	// output goes to the other shards, and they compute the head's rows and send the sum.
	const double head_wait_s = computed_s / (facts.model.stage_allreduce_count(stage) + 1) + head_s +
		2 * facts.conditions.one_way_delay_s;
	const int head_asks = 1 + static_cast<int>(head_wait_s / asked_again_after_s(facts.settings));
	const planning::StepAsksCore asks =
		planning::step_asks_core(graph, stage, tokens, core, work, max_parity_group(facts), head_asks);
	const planning::StepPiecesCore pieces = planning::step_pieces_core(graph, stage, tokens, core, work);
	on_stage.calls_core_s = calls.step_s;
	on_stage.replay_calls_core_s = calls.replay_s;
	on_stage.asks_core = {
		.taken_s = asks.taken_s, .given_in_stage_s = asks.given_in_stage_s, .given_on_s = asks.given_on_s
	};
	on_stage.pieces_core = { .taken_s = pieces.taken_s * times_arriving(facts),
		.given_in_stage_s = pieces.given_in_stage_s,
		.given_on_s = pieces.given_on_s };
	on_stage.head_taken_core_s = asks.head_taken_s;
	on_stage.head_given_core_s = asks.head_given_s;
}

// Each node of the last stage gives the head's input, its output, to a node of every other shard, and the head waits
// for what each of those makes of it.
static double head_input_retries_s(const RunFacts &facts, const Graph &graph)
{
	const int last_stage = facts.layout.G - 1;
	double pieces = 0;
	for (const ValueName &name : values_of_step(facts, graph, last_stage, 1))
		if (graph.is_head_input(name))
			pieces += count_pieces(value_bytes(graph, name, 1));
	return lost_pieces_s(facts, facts.layout.P * (facts.layout.S - 1) * pieces, pieces, facts.layout.P);
}

static RecoveryRates::Step step_rates(const RunFacts &facts, int tokens, const device::StorageSpec &slowest_storage)
{
	const ModelOnLayout &model = facts.model;
	const Graph graph(facts.layout, make_group_config(facts.settings, model.shape));
	const int kinds = facts.devices.kinds.size();
	const planning::ProtocolWork work = protocol_work_of(model.fake_model);
	RecoveryRates::Step step;
	step.head_waits_s =
		facts.conditions.one_way_delay_s + facts.conditions.tick_s + head_input_retries_s(facts, graph);
	for (int kind = 0; kind < kinds; kind++)
		step.head_s.push_back(
			facts.options.config.model.head_ms / 1e3 * facts.devices.slowdown_of(kind).read_ratio);
	for (int stage = 0; stage < facts.layout.G; stage++) {
		const bool is_last = stage == facts.layout.G - 1;
		IndexedVector<double> computed_s, replay_s;  // by kind of device
		for (int kind = 0; kind < kinds; kind++) {
			computed_s.push_back(model.compute_s(stage, tokens, facts.devices.slowdown_of(kind)));
			replay_s.push_back(planning::replay_step_s(model.shape, stage, facts.layout.P,
				computed_s[kind] + (is_last ? step.head_s[kind] : 0),
				facts.devices.kinds[kind].spec.core, work, facts.settings));
		}
		const double nominal_s = computed_s[0];
		const planning::StageStep planned = stage_step(model, facts.network, stage, tokens, nominal_s);
		const int waits = waits_per_step(model, stage);
		const double pieces_per_wait =
			facts.layout.P * std::max(1.0, planned.uplink_bytes / piece_bytes / waits);
		// Each of the P nodes waits for a value of each of the others.
		const double values_per_wait = facts.layout.P * std::max(1, facts.layout.P - 1);
		const double retries_s = waits *
			lost_pieces_s(facts, pieces_per_wait, pieces_per_wait / values_per_wait, facts.layout.P);
		const double asked_late_s = waits * half_round_of_asking_s(facts, 1);
		const TakenBytes taken = taken_bytes(facts, graph, stage, tokens);
		const AllreduceBytes &handoff = model.shape.stages[stage].handoff;
		const double sent = sent_per_byte(facts);
		const auto on_storage_s = [&](uint64_t accesses, uint64_t bytes) {
			return common::ns_to_s(slowest_storage.duration_ns(accesses, bytes));
		};
		const FakeModel &fake_model = facts.options.config.model;
		const double rows_s = facts.layout.reads_tables(stage)
			? on_storage_s(fake_model.row_count(tokens), fake_model.rows_bytes(tokens))
			: 0;
		const double taken_on_storage_s =
			on_storage_s(common::narrow<uint64_t>(taken.values), taken.input + taken.sums);
		const double lost_pieces =
			static_cast<double>(taken.input + taken.sums) / piece_bytes * facts.lost_share();
		// As formulas/replay.py's backfill_s reckons it, and beside that what is lost.
		const double fill_round_s = facts.conditions.tick_s / 2 + 2 * facts.conditions.one_way_delay_s +
			on_storage_s(1, taken.largest) +
			sent_bytes(facts, taken.largest) * 8 / (facts.network.up_mbit * 1e6) +
			planning::rounds_asked_again(lost_pieces, facts.lost_share()) *
				retry_interval_ms(facts.settings) / 1e3 +
			taken_on_storage_s;
		step.stages.push_back({ .compute_s = std::move(computed_s),
			.replay_s = std::move(replay_s),
			.wait_for_others_s = planned.duration_s + retries_s + asked_late_s - nominal_s,
			.rows_s = rows_s,
			.log_s = log_s(facts, graph, stage, tokens, slowest_storage),
			.read_s = taken_on_storage_s,
			.input_bytes = taken.sent_input,
			.sum_bytes = taken.sent_sums,
			.partial_sum_bytes = sent * tokens * static_cast<double>(handoff.own + handoff.added),
			.uplink_bytes = sent * planned.uplink_bytes,
			.fill_round_s = fill_round_s });
		add_core_work(step.stages.back(), facts, graph, stage, tokens, nominal_s, step.head_s[0]);
	}
	return step;
}

// With as many nodes on every shard. Each message that a node takes in goes with one that it sends.
static RecoveryRates::CoreWork core_work_of(const RunFacts &facts)
{
	const device::CoreCosts &core = facts.devices.nominal().core;
	const InputInstructions &instructions = facts.options.config.model.input_instructions;
	const Settings &settings = facts.settings;
	const Layout &layout = facts.layout;
	const double message_s =
		common::ns_to_s(core.message_in_ns()) * times_arriving(facts) + common::ns_to_s(core.datagram_out_ns);
	const double tick_s = facts.conditions.tick_s;
	// A gossip: a digest, and each side's column of nodes.
	const double gossip_messages = 1 + 2 * std::ceil(static_cast<double>(layout.N) / piece_bytes);
	RecoveryRates::CoreWork work;
	work.always_share = common::ns_to_s(core.ns_of(instructions.tick)) / tick_s +
		gossip_messages * message_s / (settings.gossip_interval_ms / 1e3);
	const double retried_every_s = asked_again_after_s(settings);
	const double asked_every_s = settings.kept_asks ? settings.refresh_interval_ms / 1e3 : retried_every_s;
	work.asks_while_waiting = asked_every_s / retried_every_s;
	// A node asks one of each other shard of its stage and of each shard of the stage before; the first stage asks
	// for the token. With kept asks off, it also asks one node of its stage for the sums, one for those of the
	// stage before, and one of that stage for the output: whichever may hold them already.
	const bool asks_holders = settings.kept_asks == 0;
	const double output_alone = asks_holders ? 1 : 0;
	for (int stage = 0; stage < layout.G; stage++) {
		const double asked_before = stage > 0 ? layout.P + output_alone : 1;
		const double asked_after = stage < layout.G - 1 ? layout.P + output_alone : 1;
		const double sums = asks_holders && layout.P > 1 ? (stage > 0 ? 2 : 1) : 0;
		const double of_stage = layout.P - 1 + sums;
		work.asks_share.push_back((of_stage + asked_before) * message_s / asked_every_s);
		work.asked_share.push_back((of_stage + asked_after) * message_s / asked_every_s);
	}
	work.pull_asks_share = work.requester_asks_share = message_s / retried_every_s;
	work.value_ask_s = message_s;
	work.value_read_s = common::ns_to_s(core.ns_of(protocol_work_of(facts.model.fake_model).answer_instructions));
	// A piece that is lost is asked for again.
	const double asked_again_s = facts.lost_share() * message_s;
	work.value_piece_taken_s =
		common::ns_to_s(core.datagram_in_ns + core.ns_of(instructions.piece)) * times_arriving(facts) +
		asked_again_s;
	work.weights_piece_taken_s =
		common::ns_to_s(core.datagram_in_ns + core.ns_of(instructions.bulk_piece)) * times_arriving(facts) +
		asked_again_s;
	work.piece_given_s =
		common::ns_to_s(core.datagram_out_ns + core.ns_of(instructions.sent_piece)) + asked_again_s;
	const double arriving = 1 - facts.lost_share();
	const Graph graph(layout, make_group_config(settings, facts.model.shape));
	double pieces = 0, parities = 0;  // of what a node backfills its log with, a step of each stage
	for (int stage = 0; stage < layout.G; stage++)
		for (const ValueName &name : values_of_step(facts, graph, stage, 1)) {
			if (name.kind == ValueKind::table_rows)
				continue;
			const double of_value = count_pieces(value_bytes(graph, name, 1));
			pieces += of_value;
			parities += settings.parity ? std::ceil(of_value / max_parity_group(facts)) : 0;
		}
	work.sent_per_value_piece = (1 + parities / pieces) / arriving;
	return work;
}

// An outage is longer than this once in 1,000. A value lost whole in it is asked for again when the ask that its node
// keeps is repeated, and a node that did not answer in it when it is heard again: mostly within a refresh interval.
static double longest_outage_s(const RunFacts &facts)
{
	constexpr double longer_once_in = 1000;  // chosen by hand: a run hardly has as many steps
	const double burst_s = facts.options.network.burst_ms / 1e3;
	return burst_s > 0 ? burst_s * std::log(longer_once_in) + facts.settings.refresh_interval_ms / 1e3 : 0;
}

RecoveryRates rates_of(const RunFacts &facts)
{
	const Layout &layout = facts.layout;
	const Settings &settings = facts.settings;
	const FakeModel &model = facts.options.config.model;
	const double shard_bytes = model.shard_mb * 1e6;
	const double range_bytes = std::min(settings.range_kb * 1024.0, shard_bytes);
	const double range_pieces = range_bytes / piece_bytes;
	const double sent_per_range_byte = sent_range_bytes(facts, range_bytes) / range_bytes;
	RecoveryRates rates;
	rates.sent_per_byte = sent_per_byte(facts);
	rates.core_work = core_work_of(facts);
	rates.core_work.sent_per_weights_piece = sent_per_range_byte * piece_bytes / (piece_bytes + beside_piece);
	rates.timeout_s = settings.failure_timeout_ms / 1e3;
	rates.spread_s = planning::gossip_spread_s(
		layout.N, settings.gossip_interval_ms / 1e3, facts.conditions.one_way_delay_s);
	rates.shard_bytes = shard_bytes * sent_per_range_byte;
	rates.range_bytes = range_bytes * sent_per_range_byte;
	rates.table_bytes = model.tables_mb * 1e6 * sent_per_range_byte;
	rates.range_retry_s = lost_pieces_s(facts, range_pieces, range_pieces, 1);
	rates.window_stall_share = window_stall_share(facts, range_pieces);
	rates.longest_outage_s = longest_outage_s(facts);
	rates.tick_s = facts.conditions.tick_s;
	rates.uplink_bytes_per_s = facts.network.up_mbit * 1e6 / 8;
	rates.downlink_bytes_per_s = facts.network.down_mbit * 1e6 / 8;
	rates.storage_by_device_kind = storage_rates(facts);
	device::StorageSpec slowest_storage;
	for (const auto &[kind, nodes] : facts.devices.nodes_by_kind(layout.N)) {
		rates.max_storage_turn_s = std::max(rates.max_storage_turn_s,
			common::ns_to_s(device::max_storage_turn_ns(facts.devices.kinds[kind].spec.storage)));
		const device::StorageSpec &storage = facts.devices.kinds[kind].spec.storage;
		if (storage.duration_ns(1, piece_bytes) > slowest_storage.duration_ns(1, piece_bytes))
			slowest_storage = storage;
	}
	rates.first_answer_s = 2 * facts.conditions.one_way_delay_s + facts.conditions.tick_s;
	rates.stage_count = layout.G;
	rates.max_providers = make_group_config(settings, {}).link.max_providers();  // as the protocol goes by it
	// The nodes of two stages may have the value. The one that asks is one of them.
	const double candidates = 2.0 * layout.N / layout.G - 1;
	rates.lone_value_delay_s = half_round_of_asking_s(facts, candidates);
	rates.token_step = step_rates(facts, 1, slowest_storage);
	rates.chunk_step = step_rates(facts, settings.chunk_len, slowest_storage);
	return rates;
}

double longest_unharmed_request_s(const RunFacts &facts)
{
	const SimulateOptions &options = facts.options;
	const Layout &layout = facts.layout;
	const RecoveryRates rates = rates_of(facts);
	NodesByShard<int> kinds(layout.S);  // of the nodes that start on it
	for (int node = 0; node < layout.N; node++)
		kinds[layout.home_shard(node)].push_back(facts.devices.kind_or_nominal(node));
	const IndexedVector<int> device_kind_by_stage = rates.token_step.pacing_device_kinds(kinds);
	const RequestSteps steps(options.prompt, facts.settings.chunk_len, options.n_gen);
	double through_s = 0;
	for (int32_t step = 0; step < steps.step_count(); step++) {
		const bool is_chunk = steps.token_count(step) > 1;
		through_s += (is_chunk ? rates.chunk_step : rates.token_step).all_stages_s(device_kind_by_stage);
	}
	return unharmed_request_margin * through_s;
}

}  // namespace simulator
