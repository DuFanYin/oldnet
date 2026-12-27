#include "simulator/run/protocol_cost.h"

#include <algorithm>
#include <format>
#include <print>
#include <string>
#include <vector>

using namespace protocol;

namespace simulator {

static const char *const input_names[WorkMeter::inputs] = { "message", "piece", "bulk piece", "tick", "call", "link call", "note" };

device::Line inputs_most(const Machine &m)
{
	device::Line l("counts inputs");
	uint64_t most = 0;
	for (int k = 0; k < WorkMeter::inputs; k++) {
		std::string name = input_names[k];
		std::replace(name.begin(), name.end(), ' ', '_');
		l.put(name, m.meter.work[k].most);
		most = std::max(most, m.meter.work[k].most);
	}
	return l.put("core_ns", m.dev.core.of(most));
}

// The protocol's own work (WorkMeter::Work), on its line: of each device, its cycles on its core (a host core at the
// device's clock) over the run, the most and the mean; its instructions a second at the most, a step's on average (every
// device's, over the requests' steps), the cycles an instruction; the instructions on average, as a profile gives them
// (ProtocolWork), and an input's at the most by its kind. Not in the run's record: it is the host's, not the run's. Past the limit (above 0), a problem; and in a run
// with no faults, an input of a kind that takes a quarter more in the last eighth of the tokens than in the first
void protocol_cost(const SimulatedCluster &sim, double limit, bool steady, RunResult &r, bool print)
{
	if (!sim.env.counters) {
		if (print)
			std::println("protocol-cost: not counted (the host gives no counters)");
		return;
	}
	using In = WorkMeter::Input;
	constexpr int K = WorkMeter::inputs;
	const auto &inputs = input_names;
	const double t = (double)sim.env.queue.now, nominal_ps = (double)sim.env.devices.nominal().core.instruction_ps;
	double longest_ms = 0;	// an input's, on its device's core
	double most = 0, sum = 0, ips = 0, instr = 0, cycles = 0, charged = 0;
	int top = -1;
	double by[K][3] = {};	// instructions, inputs, the pieces given alone in them: by WorkMeter::Input
	double most_by[K] = {};
	int most_at[K];
	std::fill(most_at, most_at + K, -1);
	for (const SimulatedNode &nd : sim.nodes) {
		const double ps = (double)nd.machine.dev.core.instruction_ps;
		double i = 0, c = 0;
		for (int k = 0; k < K; k++) {
			const WorkMeter::Work &wk = nd.machine.meter.work[k];
			i += (double)wk.instructions;
			c += (double)wk.cycles;
			by[k][0] += (double)wk.instructions;
			by[k][1] += (double)wk.inputs;
			by[k][2] += (double)wk.given;
			longest_ms = std::max(longest_ms, (double)wk.most * ps / 1e9);
			if ((double)wk.most > most_by[k]) {
				most_by[k] = (double)wk.most;
				most_at[k] = nd.machine.id;
			}
		}
		const double share = t > 0 ? i * ps / 1000 / t : 0;
		if (share > most) {
			most = share;
			top = nd.machine.id;
		}
		sum += share;
		charged += t > 0 ? (double)nd.machine.meter.charged_work / t : 0;
		ips = std::max(ips, t > 0 ? i / (t / 1e9) : 0);
		instr += i;
		cycles += c;
	}
	int32_t steps = 0;
	for (const auto &[k, ref] : sim.env.refs)
		steps += ref.last() + 1;
	const double devs = (double)sim.nodes.size();
	// a piece given alone, by the calls for the link up, which do nothing else; and an input, less the pieces it gave so
	const double *link = by[(int)In::link];
	const double given = link[2] > 0 ? link[0] / link[2] : 0;
	auto mean = [&](In k) { return by[(int)k][1] > 0 ? (by[(int)k][0] - by[(int)k][2] * given) / by[(int)k][1] : 0; };
	auto rate = [&](In k) { return t > 0 ? by[(int)k][1] / devs / (t / 1e9) : 0; };	// a device's, a second
	if (print) {
		std::println("protocol-cost: a device's core {:.2f}% at most (device {}), {:.2f}% on average (charged {:.2f}%); {:.2f} M "
			     "instructions a second at most, {:.0f} k a step on average, {:.2f} cycles an instruction; the instructions on "
			     "average (ProtocolWork): message {:.0f}, tick {:.0f}, call {:.0f}, piece_in {:.0f}, bulk_in {:.0f}, bulk_out {:.0f}, "
			     "noted {:.0f}; a device's inputs a second on average: messages {:.0f}, pieces {:.0f}, bulk pieces {:.0f}, ticks "
			     "{:.1f}, calls {:.1f}, link calls {:.1f}, notes {:.1f}",
			     100 * most, top, 100 * sum / devs, 100 * charged / devs, ips / 1e6, steps > 0 ? instr / devs / steps / 1e3 : 0,
			     instr > 0 ? cycles / instr : 0, mean(In::message), mean(In::tick), mean(In::call), mean(In::piece), mean(In::bulk), given,
			     mean(In::noted), rate(In::message), rate(In::piece), rate(In::bulk), rate(In::tick), rate(In::call), rate(In::link),
			     rate(In::noted));
		std::string at_most;
		for (int k = 0; k < K; k++)
			at_most += std::format(" a {} {:.0f} (device {}){}", inputs[k], most_by[k], most_at[k], k + 1 < K ? "," : ";");
		std::println("protocol-cost at the most: an input's instructions,{} on a device's core {:.2f} ms at the most", at_most,
			     longest_ms);
		// how a kind's inputs spread (WorkMeter::spread): by the octave of an input's instructions, from 2^b (in 1024s), the
		// share of the inputs and the share of the kind's instructions. A kind of two sorts shows two humps
		for (int k = 0; k < K; k++) {
			double of[WorkMeter::octaves][2] = {}, n = 0, i = 0;
			for (const SimulatedNode &nd : sim.nodes)
				for (int b = 0; b < WorkMeter::octaves; b++) {
					of[b][0] += (double)nd.machine.meter.spread[k][b][0];
					of[b][1] += (double)nd.machine.meter.spread[k][b][1];
					n += (double)nd.machine.meter.spread[k][b][0];
					i += (double)nd.machine.meter.spread[k][b][1];
				}
			if (n == 0 || i == 0)
				continue;
			std::string line = std::format("protocol-cost spread: a {}'s instructions by the octave, from (k): the inputs' share, their instructions' share;",
						       inputs[k]);
			for (int b = 0; b < WorkMeter::octaves; b++)
				if (of[b][0] >= 0.005 * n || of[b][1] >= 0.005 * i)
					line += std::format(" {:g}k: {:.0f}% {:.0f}%;", (double)(1ULL << b) / 1024, 100 * of[b][0] / n, 100 * of[b][1] / i);
			std::println("{}", line);
		}
	}
	const std::vector<SimulatedCluster::WorkAt> &ws = sim.work_by_second;
	// second by second: the nominal device's core the protocol took (the instructions counted, not what was charged), its messages,
	// and the tokens the requesters had: where in a request the work falls (a prompt's steps carry several tokens each)
	if (print && ws.size() > 1) {
		auto messages = [](const SimulatedCluster::WorkAt &w) { return w.by_input[(int)In::message].inputs + w.by_input[(int)In::piece].inputs + w.by_input[(int)In::bulk].inputs; };
		std::string line = "protocol-cost by the second, a device's core % and messages on average, the tokens so far:";
		for (size_t s = 1; s < ws.size(); s++) {
			double i = 0;
			for (int k = 0; k < K; k++)
				i += (double)(ws[s].by_input[k].instructions - ws[s - 1].by_input[k].instructions);
			line += std::format(" {:.1f} {:.0f} {};", 100 * i / devs * nominal_ps / 1e12,
					    (double)(messages(ws[s]) - messages(ws[s - 1])) / devs, ws[s].tokens);
		}
		std::println("{}", line);
	}
	// an input's instructions on average, by its kind, in the first eighth of the requests' tokens and in the last (every
	// second's totals): what a node does on an input of a kind must not grow as a request goes on, as what it keeps does not
	if (!ws.empty() && ws.back().tokens >= 16) {
		const size_t T = ws.back().tokens, eighth = T / 8;
		auto at = [&](size_t tokens) {	// the first second the requesters had so many
			return (size_t)(std::find_if(ws.begin(), ws.end(), [&](const SimulatedCluster::WorkAt &w) { return w.tokens >= tokens; }) - ws.begin());
		};
		const size_t a0 = at(1), a1 = at(eighth), b0 = at(T - eighth), b1 = ws.size() - 1;
		auto avg = [](const WorkMeter::Work &from, const WorkMeter::Work &to, double &m) {	// false: too few inputs to tell
			const uint64_t n = to.inputs - from.inputs;
			m = n ? (double)(to.instructions - from.instructions) / (double)n : 0;
			return n >= 100;
		};
		std::string line = std::format("protocol-cost as the request goes on: an input's instructions on average, the first eighth of the {} "
					       "tokens and the last, by kind:", T);
		std::vector<std::string> grew;
		for (int k = 0; k < K; k++) {
			double first = 0, last = 0;
			const bool enough = avg(ws[a0].by_input[k], ws[a1].by_input[k], first) & avg(ws[b0].by_input[k], ws[b1].by_input[k], last);
			if (first == 0 && last == 0)
				continue;
			line += std::format(" {} {:.0f} {:.0f}", inputs[k], first, last);
			if (enough && first > 0 && last > 1.25 * first)
				grew.push_back(std::format("{} {:.0f}%", inputs[k], 100 * (last / first - 1)));
		}
		if (print)
			std::println("{}", line);
		if (limit > 0 && steady && !grew.empty()) {
			std::string g;
			for (const std::string &x : grew)
				g += (g.empty() ? "" : ", ") + x;
			r.problems.push_back(std::format("the protocol's work an input of a kind grew from the first eighth of the tokens to the last: {}", g));
			r.ok = false;
			if (print)
				std::println("  PROBLEM: {}", r.problems.back());
		}
	}
	if (const double mean_share = 100 * sum / devs; limit > 0 && mean_share > limit) {
		r.problems.push_back(std::format("the protocol takes {:.2f}% of a device's core on average, more than {:g}%", mean_share, limit));
		r.ok = false;
		if (print)
			std::println("  PROBLEM: {}", r.problems.back());
	}
}

}	// namespace simulator
