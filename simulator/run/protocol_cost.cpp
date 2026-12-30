#include "simulator/run/protocol_cost.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <print>
#include <string>
#include <vector>

#include "common/numbers.h"

using namespace protocol;

namespace simulator {

namespace {

using InputKind = WorkMeter::Input;
constexpr size_t kinds = WorkMeter::input_kind_count;  // by WorkMeter::Input
constexpr const char *input_names[kinds] = { "message", "piece", "bulk piece", "tick", "call", "link call", "note" };
constexpr double min_inputs_to_judge = 100;  // fewer of a kind give no average to judge by

}  // namespace

common::Line max_input_work_line(const SimulatedDevice &device)
{
	common::Line line("counts inputs");
	uint64_t max_instructions = 0;
	for (size_t kind = 0; kind < kinds; kind++) {
		std::string name = input_names[kind];
		std::replace(name.begin(), name.end(), ' ', '_');
		const uint64_t instructions = device.meter.work.items[kind].max_instructions;
		line.put(name, instructions);
		max_instructions = std::max(max_instructions, instructions);
	}
	return line.put("core_ns", device.spec.core.ns_of(max_instructions));
}

// ---- the whole run

namespace {

// The inputs of one kind, over all devices.
struct KindWork {
	double instructions = 0;
	double input_count = 0;
	double sent_piece_count = 0;  // sent in them, each alone in its datagram
	double max_instructions = 0;  // of one input
	int max_at_device = no_node;
};

struct MeasuredWork {
	std::array<KindWork, kinds> by_kind;
	const KindWork &for_kind(InputKind kind) const { return by_kind[std::to_underlying(kind)]; }
	// The instructions of a piece sent: the calls for the uplink only send pieces, so they give it (0: they sent
	// none).
	double a_sent_piece() const
	{
		const KindWork &link = for_kind(InputKind::link);
		return link.sent_piece_count > 0 ? link.instructions / link.sent_piece_count : 0;
	}
	// The instructions of an input of the kind, without the pieces sent in it (0: none came).
	double an_input(InputKind kind) const
	{
		const KindWork &of_kind = for_kind(kind);
		return of_kind.input_count > 0
			? (of_kind.instructions - of_kind.sent_piece_count * a_sent_piece()) / of_kind.input_count
			: 0;
	}
	double instructions = 0;
	double cycles = 0;
	// Shares of a device's core over the run, by the work as counted; the last by the work as charged.
	double core_share_sum = 0;
	double max_core_share = 0;
	int busiest_device = no_node;
	double charged_share_sum = 0;
	double max_instructions_per_s = 0;
	double max_input_ms = 0;
};

}  // namespace

static MeasuredWork measured_work(const SimulatedCluster &cluster)
{
	const double run_ns = static_cast<double>(cluster.env.queue.now.ns());
	const auto of_the_run = [&](double ns) { return run_ns > 0 ? ns / run_ns : 0; };
	MeasuredWork all;
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const SimulatedDevice &device = simulated_node.device;
		const double instruction_ps = static_cast<double>(device.spec.core.instruction_ps);
		double instructions = 0;
		for (size_t kind = 0; kind < kinds; kind++) {
			const WorkMeter::WorkTotals &work = device.meter.work.items[kind];
			KindWork &total = all.by_kind[kind];
			instructions += static_cast<double>(work.instructions);
			all.cycles += static_cast<double>(work.cycles);
			total.instructions += static_cast<double>(work.instructions);
			total.input_count += static_cast<double>(work.input_count);
			total.sent_piece_count += static_cast<double>(work.sent_piece_count);
			const double max_instructions = static_cast<double>(work.max_instructions);
			all.max_input_ms = std::max(all.max_input_ms, max_instructions * instruction_ps / 1e9);
			if (max_instructions > total.max_instructions) {
				total.max_instructions = max_instructions;
				total.max_at_device = device.id;
			}
		}
		const double share = of_the_run(instructions * instruction_ps / 1000);
		if (share > all.max_core_share) {
			all.max_core_share = share;
			all.busiest_device = device.id;
		}
		all.core_share_sum += share;
		all.charged_share_sum += of_the_run(static_cast<double>(device.meter.charged_ns));
		all.instructions += instructions;
		const double a_second = run_ns > 0 ? instructions / (run_ns / 1e9) : 0;
		all.max_instructions_per_s = std::max(all.max_instructions_per_s, a_second);
	}
	return all;
}

// The averages are what a profile takes (InputInstructions). These numbers depend on the host.
static void print_totals(const SimulatedCluster &cluster, const MeasuredWork &work)
{
	const double run_s = common::ns_to_s(cluster.env.queue.now.ns());
	const double devices = cluster.nodes.size();
	int32_t steps = 0;
	for (const auto &[request, reference] : cluster.env.references)
		steps += reference.last_step() + 1;
	// Per device.
	const auto a_second = [&](InputKind kind) {
		return run_s > 0 ? work.for_kind(kind).input_count / devices / run_s : 0;
	};
	std::println(
		"protocol-cost: a device's core {:.2f}% at most (device {}), {:.2f}% on average (charged {:.2f}%); {:.2f} M "
		"instructions a second at most, {:.0f} k a step on average, {:.2f} cycles an instruction; the instructions on "
		"average (ProtocolWork): message {:.0f}, tick {:.0f}, call {:.0f}, piece_in {:.0f}, bulk_in {:.0f}, bulk_out {:.0f}, "
		"noted {:.0f}; a device's inputs a second on average: messages {:.0f}, pieces {:.0f}, bulk pieces {:.0f}, ticks "
		"{:.1f}, calls {:.1f}, link calls {:.1f}, notes {:.1f}",
		100 * work.max_core_share, work.busiest_device, 100 * work.core_share_sum / devices,
		100 * work.charged_share_sum / devices, work.max_instructions_per_s / 1e6,
		steps > 0 ? work.instructions / devices / steps / 1e3 : 0,
		work.instructions > 0 ? work.cycles / work.instructions : 0, work.an_input(InputKind::message),
		work.an_input(InputKind::tick), work.an_input(InputKind::answer), work.an_input(InputKind::piece),
		work.an_input(InputKind::bulk_piece), work.a_sent_piece(), work.an_input(InputKind::noted_answer),
		a_second(InputKind::message), a_second(InputKind::piece), a_second(InputKind::bulk_piece),
		a_second(InputKind::tick), a_second(InputKind::answer), a_second(InputKind::link),
		a_second(InputKind::noted_answer));
	std::string at_most;
	for (size_t kind = 0; kind < kinds; kind++) {
		const KindWork &of_kind = work.by_kind[kind];
		at_most += std::format(" a {} {:.0f} (device {}){}", input_names[kind], of_kind.max_instructions,
			of_kind.max_at_device, kind + 1 < kinds ? "," : ";");
	}
	std::println("protocol-cost at the most: an input's instructions,{} on a device's core {:.2f} ms at the most",
		at_most, work.max_input_ms);
}

// ---- from the first tokens to the last (SimulatedCluster::work_so_far_by_second)

namespace {

struct Average {
	double instructions = 0;  // per input
	bool is_enough = false;   // enough inputs to judge by
};

}  // namespace

static Average average_between(const WorkMeter::WorkTotals &from, const WorkMeter::WorkTotals &to)
{
	const uint64_t inputs = to.input_count - from.input_count;
	if (inputs == 0)
		return {};
	return { .instructions = common::ratio(to.instructions - from.instructions, inputs),
		.is_enough = static_cast<double>(inputs) >= min_inputs_to_judge };
}

namespace {

struct KindGrowth {
	size_t kind = 0;  // by WorkMeter::Input
	Average first;    // over the first eighth of the requests' tokens
	Average last;     // over the last eighth
};

}  // namespace

// Only of the kinds that came at all. Empty if there are too few tokens to compare.
static std::vector<KindGrowth> growth_by_kind(const SimulatedCluster &cluster)
{
	const std::vector<SimulatedCluster::WorkSample> &seconds = cluster.work_so_far_by_second;
	constexpr int min_tokens = 16;
	if (seconds.empty() || seconds.back().tokens < min_tokens)
		return {};
	const int tokens = seconds.back().tokens;
	const auto with_tokens = [&](int count) -> const SimulatedCluster::WorkSample & {
		return *std::find_if(seconds.begin(), seconds.end(),
			[&](const SimulatedCluster::WorkSample &second) { return second.tokens >= count; });
	};
	const SimulatedCluster::WorkSample &first_from = with_tokens(1);
	const SimulatedCluster::WorkSample &first_to = with_tokens(tokens / 8);
	const SimulatedCluster::WorkSample &last_from = with_tokens(tokens - tokens / 8);
	const SimulatedCluster::WorkSample &last_to = seconds.back();
	std::vector<KindGrowth> by_kind;
	for (size_t kind = 0; kind < kinds; kind++) {
		const KindGrowth growth{ .kind = kind,
			.first = average_between(first_from.by_input.items[kind], first_to.by_input.items[kind]),
			.last = average_between(last_from.by_input.items[kind], last_to.by_input.items[kind]) };
		if (growth.first.instructions != 0 || growth.last.instructions != 0)
			by_kind.push_back(growth);
	}
	return by_kind;
}

static void print_growth(const SimulatedCluster &cluster)
{
	const std::vector<KindGrowth> by_kind = growth_by_kind(cluster);
	if (by_kind.empty())
		return;
	std::string line = std::format(
		"protocol-cost as the request goes on: an input's instructions on average, the first eighth of the {} "
		"tokens and the last, by kind:",
		cluster.work_so_far_by_second.back().tokens);
	for (const auto &[kind, first, last] : by_kind)
		line += std::format(" {} {:.0f} {:.0f}", input_names[kind], first.instructions, last.instructions);
	std::println("{}", line);
}

// "": none.
static std::string grown_input_kinds(const SimulatedCluster &cluster)
{
	std::string grown;
	for (const auto &[kind, first, last] : growth_by_kind(cluster)) {
		const bool is_enough = first.is_enough && last.is_enough && first.instructions > 0;
		if (is_enough && last.instructions > 1.25 * first.instructions)
			grown += std::format("{}{} {:.0f}%", grown.empty() ? "" : ", ", input_names[kind],
				100 * (last.instructions / first.instructions - 1));
	}
	return grown;
}

std::vector<std::string> check_charged_work(const SimulatedCluster &cluster, double max_percent_apart)
{
	if (max_percent_apart < 0)
		return {};
	if (!cluster.env.counters)
		return { "what an input is charged is not compared with its work: the host gives no counters" };
	const MeasuredWork work = measured_work(cluster);
	const InputInstructions &charged = cluster.env.config.model.input_instructions;
	std::vector<std::string> problems;
	const auto compare = [&](const char *name, uint64_t charged_instructions, double counted, double count) {
		const double apart = std::abs(static_cast<double>(charged_instructions) - counted);
		if (count >= min_inputs_to_judge && apart > max_percent_apart / 100 * counted)
			problems.push_back(std::format(
				"a {} is charged {} instructions and took {:.0f} on average, more than {:g}% apart",
				name, charged_instructions, counted, max_percent_apart));
	};
	for (InputKind kind : { InputKind::message, InputKind::piece, InputKind::bulk_piece, InputKind::tick,
		     InputKind::answer, InputKind::noted_answer })
		compare(input_names[std::to_underlying(kind)], charged_work(charged, kind), work.an_input(kind),
			work.for_kind(kind).input_count);
	compare("piece sent", charged.sent_piece, work.a_sent_piece(), work.for_kind(InputKind::link).sent_piece_count);
	return problems;
}

void print_protocol_cost(const SimulatedCluster &cluster)
{
	if (!cluster.env.counters) {
		std::println("protocol-cost: not counted (the host gives no counters)");
		return;
	}
	print_totals(cluster, measured_work(cluster));
	print_growth(cluster);
}

std::vector<std::string> check_protocol_cost(const SimulatedCluster &cluster, double max_core_percent, bool has_faults)
{
	if (!cluster.env.counters || max_core_percent <= 0)
		return {};
	std::vector<std::string> problems;
	const std::string grown = has_faults ? "" : grown_input_kinds(cluster);
	if (!grown.empty())
		problems.push_back(std::format(
			"an input takes over a quarter more instructions in the last eighth of the tokens than in the first: {}",
			grown));
	const double mean_percent = 100 * measured_work(cluster).core_share_sum / cluster.nodes.size();
	if (mean_percent > max_core_percent)
		problems.push_back(
			std::format("the protocol takes {:.2f}% of a device's core on average, more than {:g}%",
				mean_percent, max_core_percent));
	return problems;
}

}  // namespace simulator
