#include "simulator/run/protocol_cost.h"

#include <algorithm>
#include <array>
#include <format>
#include <print>
#include <string>
#include <vector>

using namespace protocol;

namespace simulator {

namespace {

using InputKind = WorkMeter::Input;
constexpr int kinds = WorkMeter::input_kind_count;  // by WorkMeter::Input
constexpr const char *input_names[kinds] = { "message", "piece", "bulk piece", "tick", "call", "link call", "note" };

}  // namespace

common::Line max_input_work_line(const SimulatedDevice &device)
{
	common::Line line("counts inputs");
	uint64_t max_instructions = 0;
	for (int kind = 0; kind < kinds; kind++) {
		std::string name = input_names[kind];
		std::replace(name.begin(), name.end(), ' ', '_');
		const uint64_t instructions = device.meter.work[kind].max_instructions;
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
	double sent_piece_count = 0;  // pieces sent in them, each alone in its datagram
	double max_instructions = 0;  // the most one input took
	int max_at_device = no_node;  // the device where that was
};

struct MeasuredWork {
	std::array<KindWork, kinds> by_kind;
	const KindWork &for_kind(InputKind kind) const { return by_kind[(size_t)kind]; }
	double instructions = 0;
	double cycles = 0;
	// Shares of a device's core over the run: of the work counted, the sum over the devices and the largest; of the
	// work charged, the sum.
	double core_share_sum = 0;
	double max_core_share = 0;
	int busiest_device = no_node;
	double charged_share_sum = 0;
	double max_instructions_per_second = 0;
	double max_input_ms = 0;
};

}  // namespace

static MeasuredWork measured_work(const SimulatedCluster &cluster)
{
	const double run_ns = (double)cluster.env.queue.now;
	const auto of_the_run = [&](double ns) { return run_ns > 0 ? ns / run_ns : 0; };
	MeasuredWork all;
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		const SimulatedDevice &device = simulated_node.device;
		const double instruction_ps = (double)device.spec.core.instruction_ps;
		double instructions = 0;
		for (int kind = 0; kind < kinds; kind++) {
			const WorkMeter::WorkTotals &work = device.meter.work[kind];
			KindWork &total = all.by_kind[(size_t)kind];
			instructions += (double)work.instructions;
			all.cycles += (double)work.cycles;
			total.instructions += (double)work.instructions;
			total.input_count += (double)work.input_count;
			total.sent_piece_count += (double)work.sent_piece_count;
			all.max_input_ms =
				std::max(all.max_input_ms, (double)work.max_instructions * instruction_ps / 1e9);
			if ((double)work.max_instructions > total.max_instructions) {
				total.max_instructions = (double)work.max_instructions;
				total.max_at_device = device.id;
			}
		}
		const double share = of_the_run(instructions * instruction_ps / 1000);
		if (share > all.max_core_share) {
			all.max_core_share = share;
			all.busiest_device = device.id;
		}
		all.core_share_sum += share;
		all.charged_share_sum += of_the_run((double)device.meter.charged_ns);
		all.instructions += instructions;
		const double a_second = run_ns > 0 ? instructions / (run_ns / 1e9) : 0;
		all.max_instructions_per_second = std::max(all.max_instructions_per_second, a_second);
	}
	return all;
}

// Averages are given in the form a profile has them (InputInstructions). Cycles are counted on the host, at the
// device's clock. These numbers are no part of the run's record: they depend on the host.
static void print_totals(const SimulatedCluster &cluster, const MeasuredWork &work)
{
	const double run_s = (double)cluster.env.queue.now / 1e9;
	const double devices = (double)cluster.nodes.size();
	int32_t steps = 0;
	for (const auto &[request, reference] : cluster.env.references)
		steps += reference.last_step() + 1;
	// The calls for the uplink only send pieces, so they give the cost of sending one. The averages of the other
	// kinds leave out the pieces that were sent in them.
	const KindWork &link = work.for_kind(InputKind::link);
	const double a_piece_given = link.sent_piece_count > 0 ? link.instructions / link.sent_piece_count : 0;
	const auto mean = [&](InputKind kind) {
		const KindWork &of_kind = work.for_kind(kind);
		return of_kind.input_count > 0
			? (of_kind.instructions - of_kind.sent_piece_count * a_piece_given) / of_kind.input_count
			: 0;
	};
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
		100 * work.charged_share_sum / devices, work.max_instructions_per_second / 1e6,
		steps > 0 ? work.instructions / devices / steps / 1e3 : 0,
		work.instructions > 0 ? work.cycles / work.instructions : 0, mean(InputKind::message),
		mean(InputKind::tick), mean(InputKind::answer), mean(InputKind::piece), mean(InputKind::bulk_piece),
		a_piece_given, mean(InputKind::noted_answer), a_second(InputKind::message), a_second(InputKind::piece),
		a_second(InputKind::bulk_piece), a_second(InputKind::tick), a_second(InputKind::answer),
		a_second(InputKind::link), a_second(InputKind::noted_answer));
	std::string at_most;
	for (int kind = 0; kind < kinds; kind++) {
		const KindWork &of_kind = work.by_kind[(size_t)kind];
		at_most += std::format(" a {} {:.0f} (device {}){}", input_names[kind], of_kind.max_instructions,
			of_kind.max_at_device, kind + 1 < kinds ? "," : ";");
	}
	std::println("protocol-cost at the most: an input's instructions,{} on a device's core {:.2f} ms at the most",
		at_most, work.max_input_ms);
}

// How the instructions of a kind's inputs are spread (WorkMeter::work_by_octave): for each octave, the share of the
// inputs and of the instructions. Two humps show that a kind has two sorts of input.
static void print_spread(const SimulatedCluster &cluster, int kind)
{
	struct Octave {
		double inputs = 0;
		double instructions = 0;
	};
	std::array<Octave, WorkMeter::octave_count> octaves;
	Octave all;
	for (const SimulatedNode &simulated_node : cluster.nodes)
		for (int octave = 0; octave < WorkMeter::octave_count; octave++) {
			const auto &[inputs, instructions] = simulated_node.device.meter.work_by_octave[kind][octave];
			octaves[(size_t)octave].inputs += (double)inputs;
			octaves[(size_t)octave].instructions += (double)instructions;
			all.inputs += (double)inputs;
			all.instructions += (double)instructions;
		}
	if (all.inputs == 0 || all.instructions == 0)
		return;
	std::string line = std::format(
		"protocol-cost spread: a {}'s instructions by the octave, from (k): the inputs' share, their instructions' share;",
		input_names[kind]);
	for (int octave = 0; octave < WorkMeter::octave_count; octave++) {
		const auto &[inputs, instructions] = octaves[(size_t)octave];
		if (inputs >= 0.005 * all.inputs || instructions >= 0.005 * all.instructions)
			line += std::format(" {:g}k: {:.0f}% {:.0f}%;", (double)(1ULL << octave) / 1024,
				100 * inputs / all.inputs, 100 * instructions / all.instructions);
	}
	std::println("{}", line);
}

// ---- second by second (SimulatedCluster::work_so_far_by_second)

static uint64_t received_datagram_count(const SimulatedCluster::WorkSample &work)
{
	uint64_t messages = 0;
	for (InputKind kind : { InputKind::message, InputKind::piece, InputKind::bulk_piece })
		messages += work.by_input[(int)kind].input_count;
	return messages;
}

// The share of the nominal device's core that the work took (as counted, not as charged), the messages, and the tokens
// so far. This shows where in a request the work falls.
static void print_by_second(const SimulatedCluster &cluster)
{
	const std::vector<SimulatedCluster::WorkSample> &seconds = cluster.work_so_far_by_second;
	if (seconds.size() <= 1)
		return;
	const double devices = (double)cluster.nodes.size();
	const double nominal_ps = (double)cluster.env.devices.nominal().core.instruction_ps;
	std::string line = "protocol-cost by the second, a device's core % and messages on average, the tokens so far:";
	for (size_t second = 1; second < seconds.size(); second++) {
		const SimulatedCluster::WorkSample &before = seconds[second - 1];
		const SimulatedCluster::WorkSample &now = seconds[second];
		double instructions = 0;
		for (int kind = 0; kind < kinds; kind++)
			instructions += (double)(now.by_input[kind].instructions - before.by_input[kind].instructions);
		line += std::format(" {:.1f} {:.0f} {};", 100 * instructions / devices * nominal_ps / 1e12,
			(double)(received_datagram_count(now) - received_datagram_count(before)) / devices, now.tokens);
	}
	std::println("{}", line);
}

namespace {

struct Average {
	double instructions = 0;  // per input
	bool is_enough = false;   // false: too few inputs to judge by
};

}  // namespace

static Average average_between(const WorkMeter::WorkTotals &from, const WorkMeter::WorkTotals &to)
{
	const uint64_t inputs = to.input_count - from.input_count;
	if (inputs == 0)
		return {};
	return { .instructions = (double)(to.instructions - from.instructions) / (double)inputs,
		.is_enough = inputs >= 100 };
}

namespace {

// How the instructions of a kind's inputs change as a request goes on.
struct KindGrowth {
	int kind = 0;
	Average first;  // over the first eighth of the requests' tokens
	Average last;   // over the last eighth
};

}  // namespace

// By kind of input, for the kinds that came at all. Empty if there are too few tokens to compare.
static std::vector<KindGrowth> growth_by_kind(const SimulatedCluster &cluster)
{
	const std::vector<SimulatedCluster::WorkSample> &seconds = cluster.work_so_far_by_second;
	constexpr size_t min_tokens = 16;
	if (seconds.empty() || seconds.back().tokens < min_tokens)
		return {};
	const size_t tokens = seconds.back().tokens;
	// The first second in which the requesters had this many tokens.
	const auto with_tokens = [&](size_t count) -> const SimulatedCluster::WorkSample & {
		return *std::find_if(seconds.begin(), seconds.end(),
			[&](const SimulatedCluster::WorkSample &second) { return second.tokens >= count; });
	};
	const SimulatedCluster::WorkSample &first_from = with_tokens(1);
	const SimulatedCluster::WorkSample &first_to = with_tokens(tokens / 8);
	const SimulatedCluster::WorkSample &last_from = with_tokens(tokens - tokens / 8);
	const SimulatedCluster::WorkSample &last_to = seconds.back();
	std::vector<KindGrowth> by_kind;
	for (int kind = 0; kind < kinds; kind++) {
		const KindGrowth growth{ .kind = kind,
			.first = average_between(first_from.by_input[kind], first_to.by_input[kind]),
			.last = average_between(last_from.by_input[kind], last_to.by_input[kind]) };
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

// An input must not take more as a request goes on. Returns the kinds that grew by more than a quarter, and by how much
// ("": none).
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

void print_protocol_cost(const SimulatedCluster &cluster)
{
	if (!cluster.env.counters) {
		std::println("protocol-cost: not counted (the host gives no counters)");
		return;
	}
	print_totals(cluster, measured_work(cluster));
	for (int kind = 0; kind < kinds; kind++)
		print_spread(cluster, kind);
	print_by_second(cluster);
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
	const double mean_percent = 100 * measured_work(cluster).core_share_sum / (double)cluster.nodes.size();
	if (mean_percent > max_core_percent)
		problems.push_back(
			std::format("the protocol takes {:.2f}% of a device's core on average, more than {:g}%",
				mean_percent, max_core_percent));
	return problems;
}

}  // namespace simulator
