// A run: its simulation built, an oracle attached, run until every request is done (or the time a run may take),
// judged (Oracle::verify), reported, and then, a while on, the nodes' letting go checked (Oracle::let_go).
#include <algorithm>
#include <array>
#include <cstdio>
#include <format>
#include <map>
#include <print>
#include <stdexcept>
#include <string>
#include <tuple>

#include "planning/budget.h"
#include "planning/numbers.h"
#include "protocol/transport/datagram.h"
#include "simulator/run.h"
#include "simulator/cluster/faults.h"
#include "simulator/oracle/oracle.h"

using namespace protocol;

namespace simulator {

namespace {

Layout layout_of(const SimulateOptions &o)
{
	return block_layout(o.G, o.P, o.G * o.P * o.replication + o.spares, o.store);
}

// the settings wanted: the options', the times that follow from the network (derive_times), but those the options set
Settings wanted(const SimulateOptions &o)
{
	Settings set = o.set;
	Settings derived = set;
	derive_times(derived, o.net);
	if (!o.given.count("set ask_again_ms"))
		set.ask_again_ms = derived.ask_again_ms;
	if (!o.given.count("set up_mbit"))
		set.up_mbit = derived.up_mbit;
	if (!o.given.count("set down_mbit"))
		set.down_mbit = derived.down_mbit;
	return set;
}

// The plan of a run with a model's data (SimulateOptions::data): the layout's budget by the planning, as a real node's
// plan has it (planning/budget.h), of the settings wanted, on the run's network (the device's core its core, as a run's
// plan gives it) and the run's device: its memory the options' (--mem-mb), else what the compute node may use of its own
// (device/spec.h); its sockets' limits and its graphs' cap the compute node's. Throws if the data is of another layout
planning::Budget planned(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const device::DeviceFacts &node = device::compute_node;
	device::DeviceSpec dev = o.host.device;
	if (!dev.memory)
		dev.memory = (uint64_t)(node.memory_mib * 1048576);
	if (!dev.sock.said())
		dev.sock = node.sock;
	device::NetworkSpec net = o.net;
	net.core = dev.core;
	const uint64_t graph_cap = node.graph_cap_mib < 0 ? UINT64_MAX : (uint64_t)(node.graph_cap_mib * 1048576);
	return planning::layout_budget(*o.data, layout, net, set, graph_cap, dev);
}

// A run's settings: those wanted, and with a model's data the steps in flight and kept that its plan decides. A plan
// whose heaviest node does not fit is refused, as a real node refuses it: nothing runs
Settings settings_of(const SimulateOptions &o, const Layout &layout)
{
	const Settings set = wanted(o);
	if (!o.data)
		return set;
	const planning::Budget b = planned(o, layout, set);
	if (const std::string why = b.refusal(); !why.empty())
		throw std::invalid_argument(std::format("--model-data: {}", why));
	return b.settings(set);
}

// The conditions of a run (planning/numbers.h), as its simulation has them: the layout, the network, the device, and the
// model's times on the layout by its profile. A step of a token on a stage: its compute, each all-reduce's and the
// handoff's time on the link and its trips, and the ask that starts it (a trip and a tick)
planning::Conditions conditions_of(const SimulateOptions &o, const Layout &layout, const Settings &set)
{
	const World w(layout, set, o.host, 0);
	const FakeModel &m = o.host.model;
	planning::Conditions c;
	c.N = layout.N;
	c.G = layout.G;
	c.P = layout.P;
	c.copies = planning::copies_a_giver(layout);
	c.trip_s = o.net.trip_ms() / 1e3;
	c.tick_s = set.tick_ms / 1e3;
	c.up_mbit = o.net.up_mbit;
	c.loss = set.loss;
	c.poll_s = std::max((double)(header_most + device::ip_udp_header_bytes) * 8 / (o.net.up_mbit * 1e6),
			    (double)(o.host.message_in_ns() + o.host.device.core.out) / 1e9);
	c.storage_mbs = o.host.device.storage.mbs;
	c.load_s = m.load_ms / 1e3;
	c.pull_s = device::wire_bytes((size_t)(m.shard_mb * 1e6)) * 8 / (o.net.up_mbit * 1e6);
	c.checkpoint_bytes = w.checkpoint_most();
	const double ask = c.trip_s + c.tick_s;
	auto up = [&](const AllreduceBytes &a, bool handoff) {
		const size_t bytes = a.own + a.added;
		return device::allreduce_load(layout.P, bytes, device::allreduce_in_slices(o.net.up_mbit, o.net.trip_ms(), layout.P, bytes, a.own, handoff),
					      a.own, handoff).up;
	};
	for (int g = 0; g < layout.G; g++) {
		double step = w.stretch_ns(g, 1) * (w.own_allreduces(g) + (w.hands_off(g) ? 1 : 0) + 1) / 1e9 + ask, bytes = 0;
		for (const AllreduceBytes &a : w.shape.stages[(size_t)g].allreduces) {
			step += device::allreduce_ms_as_sent(o.net, layout.P, a.own + a.added, a.own) / 1e3;
			bytes += up(a, false);
		}
		if (w.hands_off(g)) {
			const AllreduceBytes a = w.shape.stages[(size_t)g].handoff;
			step += device::allreduce_ms_as_sent(o.net, layout.P, a.own + a.added, a.own, true) / 1e3;
			bytes += up(a, true);
		} else
			bytes += device::wire_bytes(w.handed_bytes());
		c.step_s = std::max(c.step_s, step);
		c.token_s += step;
		c.step_up_bytes = std::max(c.step_up_bytes, bytes);
	}
	c.token_s += m.head_ms / 1e3 + ask;
	return c;
}

}	// namespace

// The simulation of a run: its nodes, its requesters, its faults on the queue (run attaches the oracle). All of it here:
// the same seed, the same run.
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &o, uint64_t seed, bool *bad)
{
	const Layout layout = layout_of(o);
	const Settings set = settings_of(o, layout);
	auto sim = std::make_unique<SimulatedCluster>(layout, set, o.net, o.host, seed);
	if (!o.slow.empty()) {
		sim->world.slow.assign((size_t)layout.N, 1.0);
		for (int n : o.slow)
			if (n >= 0 && n < layout.N)
				sim->world.slow[(size_t)n] = 3.0;
	}
	// the requests: the first at `start`; each next `stagger` after the one before is done, or `every` after it started
	for (int k = 0; k < o.requests; k++) {
		std::vector<int32_t> prompt((size_t)o.prompt);
		for (int i = 0; i < o.prompt; i++)
			prompt[(size_t)i] = (int32_t)(mix64(1000 + (uint64_t)k, (uint64_t)i) % (uint64_t)o.host.model.vocab);
		sim->add_requester(prompt, o.n_gen, o.start + (o.every >= 0 ? k * o.every : 0), o.every >= 0 ? -1 : o.stagger);
	}
	sim->feasible = [truth = GroundTruth(*sim)](const std::set<int> &nodes) { return truth.feasible(nodes); };
	for (const std::string &f : o.faults)
		if (!schedule(sim.get(), f) && bad)
			*bad = true;
	return sim;
}

// The longest a run may take: generous, from the run's facts. Each request's steps six times over, a step through every
// stage (its compute, a trip for each all-reduce it waits at and one for its hand-on: the link's delay, its jitter
// twice, an ask again and two ticks) and the head's; the gap before it. Each fault: two failure timeouts, a shard
// loaded (read, and pulled at a fifth of the slower link) and a checkpoint's steps again. From the last fault's time (later
// as one aimed at a moment comes to be due)
static uint64_t longest(const SimulateOptions &o, const SimulatedCluster &sim)
{
	const World &w = sim.world;
	const double trip = (o.net.delay_ms + 2 * o.net.jitter_ms + w.set.ask_again_ms + 2 * w.set.tick_ms) / 1e3;
	double step = o.host.model.head_ms / 1e3 + trip;
	for (int g = 0; g < w.layout.G; g++)
		step += o.host.model.ms_of(g) / 1e3 + (w.n_allreduces(g * w.layout.P, false) + 1) * trip;
	const double link = std::max(1.0, std::min(o.net.up_mbit, o.net.down_mbit));
	const double load = o.host.model.load_ms / 1e3 + o.host.model.shard_mb * 8 / link * 5;
	double s = o.start + load;
	int32_t steps = 0;
	for (const auto &[k, ref] : w.refs) {
		s += std::max(o.stagger, o.every) + 6 * (ref.last() + 1) * step;
		steps = std::max(steps, ref.last() + 1);
	}
	const int32_t again = w.set.checkpoint_every > 0 ? std::min(steps, w.set.checkpoint_every) : steps;
	s += (double)o.faults.size() * (2 * w.set.failure_timeout_ms / 1e3 + load + again * step);
	return sim.faults_until + s_ns(s);
}

// The protocol's own work (Machine::Work), on its line: of each device, its cycles on its core (a host core at the
// device's clock) over the run, the most and the mean; its instructions a second at the most, a step's on average (every
// device's, over the requests' steps), the cycles an instruction; the instructions on average, as a profile gives them
// (ProtocolWork), and an input's at the most by its kind. Not in the run's record: it is the host's, not the run's. Past the limit (above 0), a problem; and in a run
// with no faults, an input of a kind that takes a quarter more in the last eighth of the tokens than in the first
static void protocol_cost(const SimulatedCluster &sim, double limit, bool steady, RunResult &r, bool print)
{
	if (!sim.world.counters) {
		if (print)
			std::println("protocol-cost: not counted (the host gives no counters)");
		return;
	}
	using In = Machine::Input;
	constexpr int K = Machine::inputs;
	static const char *inputs[K] = { "message", "piece alone", "tick", "call", "link call" };
	const double t = (double)sim.world.queue.now, ps = (double)sim.world.host.device.core.instruction_ps;
	double most = 0, sum = 0, ips = 0, instr = 0, cycles = 0, charged = 0;
	int top = -1;
	double by[K][3] = {};	// instructions, inputs, the pieces given alone in them: by Machine::Input
	double most_by[K] = {};
	int most_at[K] = { -1, -1, -1, -1, -1 };
	for (const SimulatedCluster::SimulatedNode &nd : sim.nodes) {
		double i = 0, c = 0;
		for (int k = 0; k < K; k++) {
			const Machine::Work &wk = nd.machine.work[k];
			i += (double)wk.instructions;
			c += (double)wk.cycles;
			by[k][0] += (double)wk.instructions;
			by[k][1] += (double)wk.inputs;
			by[k][2] += (double)wk.given;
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
		charged += t > 0 ? (double)nd.machine.charged_work / t : 0;
		ips = std::max(ips, t > 0 ? i / (t / 1e9) : 0);
		instr += i;
		cycles += c;
	}
	int32_t steps = 0;
	for (const auto &[k, ref] : sim.world.refs)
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
			     "average (ProtocolWork): message {:.0f}, tick {:.0f}, call {:.0f}, bulk_in {:.0f}, bulk_out {:.0f}; a device's "
			     "inputs a second on average: messages {:.0f}, pieces alone {:.0f}, ticks {:.1f}, calls {:.1f}, link calls {:.1f}",
			     100 * most, top, 100 * sum / devs, 100 * charged / devs, ips / 1e6, steps > 0 ? instr / devs / steps / 1e3 : 0,
			     instr > 0 ? cycles / instr : 0, mean(In::message), mean(In::tick), mean(In::call), mean(In::bulk), given, rate(In::message),
			     rate(In::bulk), rate(In::tick), rate(In::call), rate(In::link));
		std::string at_most;
		for (int k = 0; k < K; k++)
			at_most += std::format(" a {} {:.0f} (device {}){}", inputs[k], most_by[k], most_at[k], k + 1 < K ? "," : ";");
		std::println("protocol-cost at the most: an input's instructions,{} on a device's core {:.2f} ms at the most", at_most,
			     *std::max_element(most_by, most_by + K) * ps / 1e9);
		// how a kind's inputs spread (Machine::spread): by the octave of an input's instructions, from 2^b (in 1024s), the
		// share of the inputs and the share of the kind's instructions. A kind of two sorts shows two humps
		for (int k = 0; k < K; k++) {
			double of[Machine::octaves][2] = {}, n = 0, i = 0;
			for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
				for (int b = 0; b < Machine::octaves; b++) {
					of[b][0] += (double)nd.machine.spread[k][b][0];
					of[b][1] += (double)nd.machine.spread[k][b][1];
					n += (double)nd.machine.spread[k][b][0];
					i += (double)nd.machine.spread[k][b][1];
				}
			if (n == 0 || i == 0)
				continue;
			std::string line = std::format("protocol-cost spread: a {}'s instructions by the octave, from (k): the inputs' share, their instructions' share;",
						       inputs[k]);
			for (int b = 0; b < Machine::octaves; b++)
				if (of[b][0] >= 0.005 * n || of[b][1] >= 0.005 * i)
					line += std::format(" {:g}k: {:.0f}% {:.0f}%;", (double)(1ULL << b) / 1024, 100 * of[b][0] / n, 100 * of[b][1] / i);
			std::println("{}", line);
		}
	}
	const std::vector<SimulatedCluster::WorkAt> &ws = sim.work_by_second;
	// second by second: a device's core the protocol took (the instructions counted, not what was charged), its messages,
	// and the tokens the requesters had: where in a request the work falls (a prompt's steps carry several tokens each)
	if (print && ws.size() > 1) {
		auto messages = [](const SimulatedCluster::WorkAt &w) { return w.by_input[(int)In::message].inputs + w.by_input[(int)In::bulk].inputs; };
		std::string line = "protocol-cost by the second, a device's core % and messages on average, the tokens so far:";
		for (size_t s = 1; s < ws.size(); s++) {
			double i = 0;
			for (int k = 0; k < K; k++)
				i += (double)(ws[s].by_input[k].instructions - ws[s - 1].by_input[k].instructions);
			line += std::format(" {:.1f} {:.0f} {};", 100 * i / devs * ps / 1e12,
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
		auto avg = [](const Machine::Work &from, const Machine::Work &to, double &m) {	// false: too few inputs to tell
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

// --account: where a request's time goes, on the steps that ended last on each stage (World::StepTimes; with one node
// a shard those are the steps every other waits for). A decode step is a chain: stage 0 goes on from the token of the
// step before, each stage from the stage before. Of a step on a stage, in order: from the end of what it goes on from
// to its being asked of the compute side (what the stage before hands on, or the token, known, queued, carried and
// flown); its wait for the handoff's sum; then, in the step, its waits at its own all-reduces (the head's too) and the
// rest, computing or waiting for the core (the model's own time of it said beside: the profile's). The prompt's steps
// overlap from stage to stage, so they are said one step on one stage at a time, with how often a step leaves the last
// stage
// --account: what each endpoint sent, read as it is sent (Network::on_send). A piece by the value it is of, and whether
// its sender is the receiver's counterpart for that value by the layout (Graph::counterpart: the pairing that has each
// link up carry one asker's share; a sum whole has none); a datagram by what else it carries
struct Sent {
	enum Class { part_paired, part_other, slice_paired, slice_other, sum_whole, handed_paired, handed_other, snapshot, rest, classes };
	static constexpr const char *class_names[classes] = { "parts of the receiver's counterpart", "parts of another", "a sum's slices of the counterpart",
							      "a sum's slices of another", "sums whole", "handed of the counterpart", "handed of another",
							      "snapshots", "the rest" };
	static constexpr const char *kind_names[9] = { "", "the request", "tokens", "handed", "parts", "sums", "snapshots", "weights", "rows" };
	struct Of {
		std::array<uint64_t, classes> bytes{};	// its pieces' bytes
		uint64_t datagrams = 0, with_piece = 0, asking = 0, with_asks = 0, got = 0, got_asking = 0, got_with_asks = 0;
		std::array<uint64_t, 9> asks{}, got_asks{};	// the asks it sent and those sent to it, by the kind of value
	};
	std::vector<Of> of;				// by endpoint
	std::unordered_map<uint64_t, uint64_t> to;	// (from, to): bytes
	uint64_t unread = 0;
	// one node's datagrams in a window (--account-node): its asks and those sent to it as they are; a value's pieces to
	// or from one peer together, from the first to the last of them
	int node = -1;
	uint64_t node_from = 0, node_to = 0;
	struct Pieces { uint64_t first = 0, last = 0, n = 0, bytes = 0; };
	std::map<std::tuple<bool, int, protocol::Name>, Pieces> node_pieces;	// by (sent by it, the peer, the value)
	std::vector<std::pair<uint64_t, std::string>> node_asks;
	static bool off_pairing(int c) { return c == part_other || c == slice_other || c == sum_whole || c == handed_other; }
};

static void account(const SimulatedCluster &sim, const Sent &sent)
{
	const World &w = sim.world;
	if (sent.node >= 0) {	// the one node's datagrams, in the order they began
		std::vector<std::pair<uint64_t, std::string>> lines = sent.node_asks;
		for (const auto &[k, r] : sent.node_pieces)
			lines.push_back({ r.first, std::format("{} {}: pieces of {} until {:.3f}, {} of them, {} bytes", std::get<0>(k) ? "to" : "from",
								std::get<1>(k), std::get<2>(k).str(), (double)r.last / 1e9, r.n, r.bytes) });
		std::stable_sort(lines.begin(), lines.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
		for (const auto &[t, l] : lines)
			std::println("account: {:.3f} node {} {}", (double)t / 1e9, sent.node, l);
	}
	const size_t G = (size_t)w.layout.G;
	for (const auto &[k, ref] : w.refs) {
		const Requester *q = sim.requester_of(k);
		const int32_t M = ref.steps.M();
		auto of = [&](int32_t i) -> const std::vector<World::StepTimes> * {
			const auto it = w.step_times.find({ k, i });
			if (it == w.step_times.end() || it->second.size() != G)
				return nullptr;
			for (const World::StepTimes &t : it->second)
				if (!t.ended)
					return nullptr;
			return &it->second;
		};
		struct Sum {
			double n = 0, between = 0, in = 0, waits = 0, n_waits = 0, rest = 0, model = 0;
			void add(const World::StepTimes &t, double from, double model_ms)
			{
				n++;
				between += ((double)t.asked - from) / 1e9;
				in += (double)t.waited_in / 1e9;
				waits += (double)t.waited / 1e9;
				n_waits += t.waits;
				rest += (double)(t.ended - t.asked - t.waited_in - t.waited) / 1e9;
				model += model_ms / 1e3;
			}
		};
		auto model_ms = [&](size_t g, int32_t i) { return w.host.model.ms_of((int)g, ref.steps.T(i)); };
		Sum d;
		double tokens = 0, period = 0, longest = 0;
		int32_t longest_at = -1;
		std::string each;
		for (int32_t i = M; i <= ref.last(); i++) {
			const std::vector<World::StepTimes> *a = of(i), *b = of(i - 1);
			if (!a || !b)
				continue;
			tokens++;
			period += (double)((*a)[G - 1].ended - (*b)[G - 1].ended) / 1e9;
			const double took = (double)((*a)[G - 1].ended - (*b)[G - 1].ended) / 1e9;
			each += std::format(" {}:{:.2f}", i, took);
			if (took > longest) {
				longest = took;
				longest_at = i;
			}
			for (size_t g = 0; g < G; g++)
				d.add((*a)[g], (double)(g ? (*a)[g - 1].ended : (*b)[G - 1].ended), model_ms(g, i));
		}
		if (tokens > 0)
			std::println("account: request {}, a decode step on average of {:.0f}: {:.3f} s from the step before's end to its own, through {} "
				     "stages; from one stage's end to the next's step asked {:.3f} s; waiting for the handoff's sum {:.3f} s; at its "
				     "own all-reduces {:.3f} s ({:.0f} of them); the rest of its steps, computing or waiting for the core, {:.3f} s "
				     "(the model's own {:.3f} s)",
				     k, tokens, period / tokens, G, d.between / tokens, d.in / tokens, d.waits / tokens, d.n_waits / tokens, d.rest / tokens,
				     d.model / tokens);
		if (tokens > 0)		// ... and each of them (step:seconds): where a pause is
			std::println("account: request {}, each decode step, s from the step before's end to its own:{}", k, each);
		if (longest_at >= 0) {	// ... and the longest of them, a stage at a time, the steps beside it too (a wait shows where it began)
			for (int32_t i = longest_at - 1; i <= longest_at + 1; i++) {
				const std::vector<World::StepTimes> *a = of(i), *b = of(i - 1);
				if (!a || !b)
					continue;
				std::string by;
				for (size_t g = 0; g < G; g++) {
					const World::StepTimes &t = (*a)[g];
					const double from = (double)(g ? (*a)[g - 1].ended : (*b)[G - 1].ended);
					by += std::format("; stage {}: asked {:.3f} s after what it goes on from, at {:.3f}, the handoff's sum {:.3f}, its all-reduces {:.3f}, "
							  "the rest {:.3f}, ended at {:.3f}",
							  g, ((double)t.asked - from) / 1e9, (double)t.asked / 1e9, (double)t.waited_in / 1e9, (double)t.waited / 1e9,
							  (double)(t.ended - t.asked - t.waited_in - t.waited) / 1e9, (double)t.ended / 1e9);
				}
				std::println("account: request {}, step {}{}{}", k, i, i == longest_at ? " (the longest)" : "", by);
			}
		}
		// the prompt's steps, and the first decode step's way to the first token
		Sum p;
		for (int32_t i = 0; i < M; i++)
			if (const std::vector<World::StepTimes> *a = of(i))
				for (size_t g = 0; g < G; g++)	// from: the later of what it goes on from, the stage before's step and its own stage's step before
					p.add((*a)[g], (double)std::max(g ? (*a)[g - 1].ended : (q ? q->started() : 0),
									i > 0 && of(i - 1) ? (*of(i - 1))[g].ended : 0), model_ms(g, i));
		const std::vector<World::StepTimes> *first = of(0), *last = of(M - 1);
		if (p.n > 0 && first && last && q)
			std::println("account: request {}, the prompt's {} steps: the first leaves the last stage {:.3f} s after the request began, the "
				     "last {:.3f} s; a step on a stage on average: asked {:.3f} s after what it goes on from (the stage before's "
				     "step, or its own stage's step before, the later); waiting for the handoff's sum {:.3f} s; at its own all-reduces "
				     "{:.3f} s ({:.1f} of them); the rest {:.3f} s (the model's own {:.3f} s)",
				     k, M, (double)((*first)[G - 1].ended - q->started()) / 1e9, (double)((*last)[G - 1].ended - q->started()) / 1e9,
				     p.between / p.n, p.in / p.n, p.waits / p.n, p.n_waits / p.n, p.rest / p.n, p.model / p.n);
		// ... each of them, when it ends on the first stage and on the last: a pipeline held up shows where
		{
			std::string each;
			for (int32_t i = 0; i < M; i++)
				if (const std::vector<World::StepTimes> *a = of(i))
					each += std::format(" {}:{:.2f}/{:.2f}", i, (double)(*a)[0].ended / 1e9, (double)(*a)[G - 1].ended / 1e9);
			if (!each.empty())
				std::println("account: request {}, each of the prompt's steps, s when it ends on the first stage / on the last:{}", k, each);
		}
		// ... a stage at a time: a pipeline goes at the pace of its slowest
		std::string stages;
		for (size_t g = 0; g < G && M > 1; g++) {
			Sum at;
			for (int32_t i = 1; i < M; i++)
				if (const std::vector<World::StepTimes> *a = of(i), *b = of(i - 1); a && b)
					at.add((*a)[g], (double)std::max(g ? (*a)[g - 1].ended : 0, (*b)[g].ended), model_ms(g, i));
			if (at.n > 0)
				stages += std::format("; {}: {:.3f} + {:.3f} + {:.3f} + {:.3f}", g, at.between / at.n, at.in / at.n, at.waits / at.n, at.rest / at.n);
		}
		if (!stages.empty())
			std::println("account: request {}, the prompt's steps after the first on each stage, s on average (asked after what it goes on "
				     "from + waiting for the handoff's sum + at its all-reduces + the rest){}", k, stages);
	}
	// the links up, a stage at a time (a node by the shard it is on at the end; those on none together): what share of the
	// run each carried what it sent
	const double run_ns = (double)std::max<uint64_t>(w.queue.now, 1);
	auto busy = [&](int x) { return (size_t)x < sim.net.up_busy.size() ? (double)sim.net.up_busy[(size_t)x] / run_ns : 0; };
	auto stage_of = [&](int x) {
		const protocol::Node *n = sim.nodes[(size_t)x].machine.node.get();
		return n && !n->role() && n->shard() >= 0 ? w.layout.stage(n->shard()) : -1;
	};
	std::string links;
	for (int g = -1; g < (int)G; g++) {
		double sum = 0, most = 0;
		int n = 0, at = -1;
		for (int x = 0; x < w.layout.N; x++)
			if (stage_of(x) == g) {
				n++;
				sum += busy(x);
				if (at < 0 || busy(x) > most) {
					most = busy(x);
					at = x;
				}
			}
		if (n > 0)
			links += std::format("; {}: {:.1f}%, node {} {:.1f}%", g < 0 ? std::string("on no shard") : std::to_string(g), 100 * sum / n, at, 100 * most);
	}
	std::println("account: the links up by stage, busy of the run on average and the busiest node's{}", links);
	// ... and the pieces sent, by what they are: a model of a step's time knows no number of nodes a shard holds while each
	// value is taken of the asker's counterpart, so that each link up carries its own pairing's alone
	const double mib = 1024.0 * 1024.0;
	{
		std::array<double, Sent::classes> all{};
		std::vector<double> off(G), every(G);
		for (int x = 0; x < w.layout.N && (size_t)x < sent.of.size(); x++)
			for (int c = 0; c < Sent::classes; c++) {
				const double b = (double)sent.of[(size_t)x].bytes[(size_t)c];
				all[(size_t)c] += b;
				if (stage_of(x) >= 0) {
					every[(size_t)stage_of(x)] += b;
					if (Sent::off_pairing(c))
						off[(size_t)stage_of(x)] += b;
				}
			}
		std::string by, stages;
		for (int c = 0; c < Sent::classes; c++)
			by += std::format("{}{} {:.0f}", c ? ", " : "", Sent::class_names[c], all[(size_t)c] / mib);
		for (size_t g = 0; g < G; g++)
			stages += std::format("; {}: {:.0f} of {:.0f}", g, off[g] / mib, every[g] / mib);
		std::println("account: the pieces the nodes sent, MiB: {} ({} datagrams not read); of another than the counterpart or a sum whole, by the "
			     "sender's stage{}", by, sent.unread, stages);
	}
	// ... the three busiest, and those on no shard (a coordinator): whom each sent to, and what
	std::vector<int> by_busy((size_t)w.layout.N);
	for (int x = 0; x < w.layout.N; x++)
		by_busy[(size_t)x] = x;
	std::stable_sort(by_busy.begin(), by_busy.end(), [&](int a, int b) { return busy(a) > busy(b); });
	std::vector<int> shown(by_busy.begin(), by_busy.begin() + (ptrdiff_t)std::min<size_t>(3, by_busy.size()));
	for (int x = 0; x < w.layout.N; x++)
		if (stage_of(x) < 0 && std::find(shown.begin(), shown.end(), x) == shown.end())
			shown.push_back(x);
	for (const int x : shown) {
		const int g = stage_of(x);
		const protocol::Node *n = sim.nodes[(size_t)x].machine.node.get();
		double all = 0, own_shard = 0, own_stage = 0, after = 0, before = 0, rest = 0;
		int to_n = 0;
		for (const auto &[key, bytes] : sent.to) {
			if ((int)(key >> 32) != x)
				continue;
			const int to = (int)(uint32_t)key, tg = w.layout.is_node(to) ? stage_of(to) : -1;
			const protocol::Node *t = w.layout.is_node(to) ? sim.nodes[(size_t)to].machine.node.get() : nullptr;
			all += (double)bytes;
			to_n++;
			(g >= 0 && tg == g && t->shard() == n->shard() ? own_shard : tg < 0 || g < 0 ? rest : tg == g ? own_stage : tg == g + 1 ? after : tg == g - 1 ? before : rest) += (double)bytes;
		}
		const Sent::Of none, &of = (size_t)x < sent.of.size() ? sent.of[(size_t)x] : none;
		std::string pieces, asks, got;
		for (int c = 0; c < Sent::classes; c++)
			if (of.bytes[(size_t)c])
				pieces += std::format("{}{} {:.1f}", pieces.empty() ? "" : ", ", Sent::class_names[c], (double)of.bytes[(size_t)c] / mib);
		for (size_t k = 1; k < 9; k++) {
			if (of.asks[k])
				asks += std::format(", {} {}", Sent::kind_names[k], of.asks[k]);
			if (of.got_asks[k])
				got += std::format(", {} {}", Sent::kind_names[k], of.got_asks[k]);
		}
		const double s = run_ns / 1e9;
		std::println("account: node {} ({}), its link up busy {:.1f}% of the run: {:.1f} MiB sent to {} others: {:.1f} to its shard's, {:.1f} to "
			     "its stage's other, {:.1f} to the stage after's, {:.1f} to the stage before's, {:.1f} to the rest; its pieces, MiB: {}; "
			     "{} datagrams sent ({:.0f} a second): {} with a piece, {} asking, {} with asks{}; {} sent to it ({:.0f} a second): {} asking, "
			     "{} with asks{}; pieces taken {}, of them not used {}; its core at the protocol's and the kernel's work {:.1f}% of the "
			     "run, {} inputs waited for it, {:.1f} ms on average, {:.1f} at the most",
			     x, g < 0 ? std::string("on no shard") : std::format("shard {} of stage {}", n->shard(), g), 100 * busy(x), all / mib, to_n,
			     own_shard / mib, own_stage / mib, after / mib, before / mib, rest / mib, pieces.empty() ? "none" : pieces, of.datagrams,
			     (double)of.datagrams / s, of.with_piece, of.asking, of.with_asks, asks, of.got, (double)of.got / s, of.got_asking, of.got_with_asks,
			     got, n ? n->counts().pieces_in : 0, n ? n->counts().pieces_unused : 0,
			     100 * (double)sim.nodes[(size_t)x].machine.core_charged / run_ns, sim.nodes[(size_t)x].machine.waited_n,
			     sim.nodes[(size_t)x].machine.waited_n ? (double)sim.nodes[(size_t)x].machine.waited_ns / (double)sim.nodes[(size_t)x].machine.waited_n / 1e6 : 0,
			     (double)sim.nodes[(size_t)x].machine.waited_most / 1e6);
	}
}

RunResult run(const SimulateOptions &o, uint64_t seed, bool print)
{
	RunResult r;
	bool bad = false;
	if (print && o.data) {	// what the plan decides, before anything runs (one that does not fit: build says why)
		const Settings set = wanted(o);
		const planning::Budget b = planned(o, layout_of(o), set);
		const Settings fit = b.settings(set);
		if (b.fits())
			std::println("plan: steps_in_flight {} (wanted {}), retention_steps {} (wanted {}), checkpoint_every {} (wanted {}): what fits a "
				     "node of {:.2f} MiB, its heaviest stage {} at {:.2f} MiB (planning/budget.h)",
				     fit.steps_in_flight, set.steps_in_flight, fit.retention_steps, set.retention_steps, fit.checkpoint_every,
				     set.checkpoint_every, b.memory / 1048576.0, b.heaviest().g, b.heaviest().peak() / 1048576.0);
	}
	std::unique_ptr<SimulatedCluster> built = build(o, seed, &bad);
	SimulatedCluster &sim = *built;
	if (bad) {
		r.problems.push_back("bad fault spec");
		return r;
	}
	sim.world.verbose = o.verbose && print;
	if (o.moments)
		sim.moments.each = [&sim](const Moment &m) { sim.world.note(m.str()); };
	sim.world.account = o.account && print;
	Sent sent;
	const protocol::Graph graph(sim.world.layout, protocol::terms_of(sim.world.set, sim.world.shape));
	if (sim.world.account) {
		const uint32_t group = protocol::group_identity(sim.world.layout, protocol::terms_of(sim.world.set, sim.world.shape), protocol::timing_of(sim.world.set));
		sent.node = o.account_node;
		sent.node_from = s_ns(o.account_from);
		sent.node_to = s_ns(o.account_to);
		sim.net.on_send = [&sent, &sim, &graph, group](int from, int to, const std::vector<char> &bytes) {
			const size_t most = (size_t)std::max(from, to) + 1;
			if (sent.of.size() < most)
				sent.of.resize(most);
			sent.to[(uint64_t)(uint32_t)from << 32 | (uint32_t)to] += bytes.size();
			protocol::Datagram d;
			if (protocol::Piece p; protocol::decode_bulk(bytes, group, p))
				d.piece = std::move(p);	// (a datagram of a piece alone: counted as one that carries it and nothing else)
			else if (!protocol::decode(bytes, group, d)) {
				sent.unread++;
				return;
			}
			Sent::Of &a = sent.of[(size_t)from], &b = sent.of[(size_t)to];
			a.datagrams++;
			b.got++;
			a.asking += d.asking;
			b.got_asking += d.asking;
			a.with_asks += !d.asks.empty();
			b.got_with_asks += !d.asks.empty();
			for (const protocol::Ask &k : d.asks) {
				a.asks[(size_t)k.name.kind % 9]++;
				b.got_asks[(size_t)k.name.kind % 9]++;
			}
			if (const uint64_t now = sim.world.queue.now; (from == sent.node || to == sent.node) && now >= sent.node_from && now < sent.node_to) {
				const bool out = from == sent.node;
				const int peer = out ? to : from;
				if (d.asking || !d.asks.empty()) {
					std::string l = std::format("{} {}{}:", out ? "to" : "from", peer, d.asking ? " asking" : "");
					for (const protocol::Ask &k : d.asks)
						l += std::format(" {}[{}+{}]", k.name.str(), k.off, k.len);
					sent.node_asks.push_back({ now, l });
				}
				if (d.piece) {
					Sent::Pieces &r = sent.node_pieces[{ out, peer, d.piece->name }];
					if (!r.n)
						r.first = now;
					r.last = now;
					r.n++;
					r.bytes += d.piece->bytes.size();
				}
			}
			if (!d.piece)
				return;
			a.with_piece++;
			const protocol::Name &n = d.piece->name;
			const protocol::Node *t = sim.world.layout.is_node(to) ? sim.nodes[(size_t)to].machine.node.get() : nullptr;
			const bool paired = t && !t->role() && t->shard() >= 0 && graph.counterpart(n, t->shard(), to) == from;
			using protocol::Kind;
			const Sent::Class c = n.kind == Kind::part ? (paired ? Sent::part_paired : Sent::part_other)
					      : n.kind == Kind::sum ? (n.slice < 0 ? Sent::sum_whole : paired ? Sent::slice_paired : Sent::slice_other)
					      : n.kind == Kind::handed ? (paired ? Sent::handed_paired : Sent::handed_other)
					      : n.kind == Kind::snapshot ? Sent::snapshot : Sent::rest;
			a.bytes[(size_t)c] += d.piece->bytes.size();
		};
	}
	if (print) {
		// The numbers the run goes by against its conditions (planning/numbers.h): with one that fails a premise of the
		// rules there, nothing runs, as a real node refuses such a plan; but one the options set, which is said and
		// run (a run may be made to see what that does)
		const Settings &set = sim.world.set;
		const planning::Chosen chosen{ set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.checkpoint_every, set.steps_in_flight, set.retention_steps };
		const planning::Numbers n = planning::numbers(conditions_of(o, sim.world.layout, set), chosen);
		if (o.account)
			n.print(stdout, chosen);
		for (const planning::Numbers::Out &f : n.fails)
			if (o.given.count("set " + f.setting))
				std::println("numbers: {} as set: {}", f.setting, f.why);
			else
				r.problems.push_back(std::format("the settings do not suit the run's conditions: {} (--set {}=... to run so all the same)", f.why,
								 f.setting));
		if (!r.problems.empty())
			return r;
	}
	if (o.protocol_cost >= 0 && device::thread_counters().on())
		sim.world.counters = &device::thread_counters();
	Oracle::RunAgain run_again;
	if (o.self_check)
		run_again = [&](int attempts) {
			SimulateOptions other = o;
			other.set.attempts_most = attempts;
			return build(other, seed);
		};
	Oracle oracle(sim, run_again);
	sim.watcher = &oracle;
	const auto limit = [&] { return o.seconds > 0 ? s_ns(o.seconds) : longest(o, sim); };
	// it ends once every request is done, or its requester gone, looked at every tick
	const uint64_t tick = ms_ns(sim.world.set.tick_ms);
	uint64_t next = 0;
	auto all_done = [&] {
		for (const auto &[k, ref] : sim.world.refs)
			if (const Requester *q = sim.requester_of(k); !q || (!q->done() && sim.alive(q->id)))
				return false;
		return true;
	};
	do {
		sim.run_until(limit(), [&] {
			if (sim.world.queue.now < next)
				return false;
			next = sim.world.queue.now + tick;
			return all_done();
		});
	} while (!all_done() && sim.world.queue.now < limit());
	r.done = all_done();
	Oracle::Verdict verdict = oracle.verify();
	r.problems = std::move(verdict.problems);
	r.wrong = verdict.wrong;
	r.ok = r.problems.empty();
	r.hash = sim.world.hash;
	r.t_end = sim.world.queue.now / 1e9;
	r.delivered = sim.delivered;
	r.bytes = (double)sim.bytes;
	const Node::Counts c = sim.counts();
	r.moves = c.moves;
	r.take_overs = c.take_overs;
	r.needless = oracle.needless.size();
	for (const auto &[k, at] : oracle.made)
		r.made = std::max(r.made, at / 1e9);
	r.admissions = c.admissions;
	r.checkpoints_completed = c.checkpoints_completed;
	r.rows_remote = sim.world.rows_remote;
	// what the user saw of each request: each token when its requester had it, from when it sent the request
	for (const auto &[k, ref] : sim.world.refs) {
		const auto b = oracle.begun.find(k);
		r.attempts[k] = b != oracle.begun.end() ? b->second : 0;
		r.recomputations += r.attempts[k];
		const Requester *q = sim.requester_of(k);
		if (!q || !q->on())
			continue;
		r.tokens[k] = q->tokens().out();
		const std::vector<uint64_t> &seen_at = q->tokens().came_at();
		const uint64_t t0 = q->started();
		if (!seen_at.empty()) {
			r.first = std::max(r.first, (seen_at[0] - t0) / 1e9);
			r.total = std::max(r.total, (seen_at.back() - t0) / 1e9);
		}
		for (size_t t = 1; t < seen_at.size(); t++)
			r.pause = std::max(r.pause, (seen_at[t] - seen_at[t - 1]) / 1e9);
	}
	if (print)
		report(sim, oracle, r, o.requests, seed);
	if (sim.world.account)
		account(sim, sent);
	if (o.protocol_cost >= 0)
		protocol_cost(sim, o.protocol_cost, o.faults.empty(), r, print);
	// two failure timeouts and four polls on from its end (the coordinator tells every node it reaches that the request is
	// done: one still cut off or stopped is told once it is reached again), every node that takes part has let every
	// request done go; and as long on from the last fault, once another has the role if that took the coordinator: a
	// timeout to miss it, and one more for the one next in the order, gone with it
	if (r.done) {
		const uint64_t timeout = ms_ns(sim.world.set.failure_timeout_ms), poll = ms_ns(sim.world.set.poll_ms), told = 2 * timeout + 4 * poll;
		const uint64_t end = sim.world.queue.now;
		const auto until = [&] { return std::max(end + told, sim.faults_until + 2 * (timeout + poll) + told); };
		while (sim.world.queue.now < until())
			sim.run_until(until());
		for (const std::string &s : oracle.let_go()) {
			r.problems.push_back(s);
			r.ok = false;
			if (print)
				std::println("  PROBLEM: {}", s);
		}
	}
	r.feasible = oracle.truth.feasible(oracle.truth.there());	// (every fault that ends has)
	r.spare = (int)oracle.truth.there().size() - (sim.world.layout.S + 1);
	return r;
}

}	// namespace simulator
