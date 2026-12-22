// A run: its simulation built, an oracle attached, run until every request is done (or the time a run may take),
// judged (Oracle::verify), reported, and then, a while on, the nodes' letting go checked (Oracle::let_go).
#include <algorithm>
#include <cstdio>
#include <format>
#include <print>
#include <stdexcept>
#include <string>

#include "planning/budget.h"
#include "planning/numbers.h"
#include "protocol/datagram.h"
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
		for (const AllreduceBytes &a : w.allreduce_bytes[(size_t)g]) {
			step += device::allreduce_ms_as_sent(o.net, layout.P, a.own + a.added, a.own) / 1e3;
			bytes += up(a, false);
		}
		if (w.hands_off(g)) {
			const AllreduceBytes a = w.handoff_bytes(g);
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
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &o, uint64_t seed, double *last_fault, bool *bad)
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
	double last = 0;
	for (const std::string &f : o.faults)
		if (!schedule(sim.get(), f, last) && bad)
			*bad = true;
	if (last_fault)
		*last_fault = last;
	return sim;
}

// The longest a run may take: generous, from the run's facts. Each request's steps six times over, a step through every
// stage (its compute, a trip for each all-reduce it waits at and one for its hand-on: the link's delay, its jitter
// twice, an ask again and two ticks) and the head's; the gap before it. Each fault: two failure timeouts, a shard
// loaded (read, and pulled at a fifth of the slower link) and a checkpoint's steps again. From the last fault's time
static uint64_t longest(const SimulateOptions &o, const SimulatedCluster &sim, double last)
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
	return s_ns(last + s);
}

// The protocol's own work (Machine::Work), on its line: of each device, its cycles on its core (a host core at the
// device's clock) over the run, the most and the mean; its instructions a second at the most, a step's on average (every
// device's, over the requests' steps), the cycles an instruction; an input's instructions by its kind, on average and at
// the most. Not in the run's record: it is the host's, not the run's. Past the limit (above 0), a problem; and in a run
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
	static const char *inputs[K] = { "message", "tick", "call", "link call" };
	const double t = (double)sim.world.queue.now, ps = (double)sim.world.host.device.core.instruction_ps;
	double most = 0, sum = 0, ips = 0, instr = 0, cycles = 0, charged = 0;
	int top = -1;
	double by[K][2] = {};	// instructions, inputs: by Machine::Input
	double most_by[K] = {};
	int most_at[K] = { -1, -1, -1, -1 };
	for (const SimulatedCluster::SimulatedNode &nd : sim.nodes) {
		double i = 0, c = 0;
		for (int k = 0; k < K; k++) {
			const Machine::Work &wk = nd.machine.work[k];
			i += (double)wk.instructions;
			c += (double)wk.cycles;
			by[k][0] += (double)wk.instructions;
			by[k][1] += (double)wk.inputs;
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
	auto mean = [&](In k) { return by[(int)k][1] > 0 ? by[(int)k][0] / by[(int)k][1] : 0; };
	auto rate = [&](In k) { return t > 0 ? by[(int)k][1] / devs / (t / 1e9) : 0; };	// a device's, a second
	if (print) {
		std::println("protocol-cost: a device's core {:.2f}% at most (device {}), {:.2f}% on average (charged {:.2f}%); {:.2f} M "
			     "instructions a second at most, {:.0f} k a step on average, {:.2f} cycles an instruction; an input's instructions "
			     "on average: a message {:.0f}, a tick {:.0f}, a call {:.0f}, a link call {:.0f}; a device's inputs a second on "
			     "average: messages {:.0f}, ticks {:.1f}, calls {:.1f}, link calls {:.1f}",
			     100 * most, top, 100 * sum / devs, 100 * charged / devs, ips / 1e6, steps > 0 ? instr / devs / steps / 1e3 : 0,
			     instr > 0 ? cycles / instr : 0, mean(In::message), mean(In::tick), mean(In::call), mean(In::link), rate(In::message),
			     rate(In::tick), rate(In::call), rate(In::link));
		std::println("protocol-cost at the most: an input's instructions, a message {:.0f} (device {}), a tick {:.0f} (device {}), a call "
			     "{:.0f} (device {}), a link call {:.0f} (device {}); on a device's core {:.2f} ms at the most",
			     most_by[0], most_at[0], most_by[1], most_at[1], most_by[2], most_at[2], most_by[3], most_at[3],
			     *std::max_element(most_by, most_by + K) * ps / 1e9);
		for (int k = 0; k < K; k++) {
			for (int k = 0; k < K; k++)
	}
	// an input's instructions on average, by its kind, in the first eighth of the requests' tokens and in the last (every
	// second's totals): what a node does on an input of a kind must not grow as a request goes on, as what it keeps does not
	const std::vector<SimulatedCluster::WorkAt> &ws = sim.work_by_second;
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

	// the links up, of the first node of each shard, of the second, ...: what share of the run each carried what it sent
	const double run_ns = (double)std::max<uint64_t>(w.queue.now, 1);
	for (int first = 0; first < w.layout.N; first += w.layout.S) {
		double sum = 0, most = 0;
		int at = first;
		const int end = std::min(first + w.layout.S, w.layout.N);
		for (int x = first; x < end; x++) {
			const double b = (size_t)x < sim.net.up_busy.size() ? (double)sim.net.up_busy[(size_t)x] / run_ns : 0;
			sum += b;
			if (b > most) {
				most = b;
				at = x;
			}
		}
		std::println("account: the links up of nodes {} to {}: busy {:.1f}% of the run on average, the busiest {:.1f}% (node {})", first, end - 1,
			     100 * sum / (end - first), 100 * most, at);
	}
RunResult run(const SimulateOptions &o, uint64_t seed, bool print)
{
	RunResult r;
	double last = 0;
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
	std::unique_ptr<SimulatedCluster> built = build(o, seed, &last, &bad);
	SimulatedCluster &sim = *built;
	if (bad) {
		r.problems.push_back("bad fault spec");
		return r;
	}
	sim.world.verbose = o.verbose && print;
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
	Oracle oracle(sim, [&](int attempts) {
		SimulateOptions other = o;
		other.set.attempts_most = attempts;
		return build(other, seed, nullptr, nullptr);
	});
	sim.watcher = &oracle;
	const uint64_t limit = o.seconds > 0 ? s_ns(o.seconds) : longest(o, sim, last);
	// it ends once every request is done, looked at every tick
	const uint64_t tick = ms_ns(sim.world.set.tick_ms);
	uint64_t next = 0;
	auto all_done = [&] {
		for (const auto &[k, ref] : sim.world.refs)
			if (const Requester *q = sim.requester_of(k); !q || !q->done())
				return false;
		return true;
	};
	sim.run_until(limit, [&] {
		if (sim.world.queue.now < next)
			return false;
		next = sim.world.queue.now + tick;
		return all_done();
	});
	r.done = all_done();
	r.problems = oracle.verify();
	r.ok = r.problems.empty();
	r.hash = sim.world.hash;
	r.t_end = sim.world.queue.now / 1e9;
	r.delivered = sim.delivered;
	r.bytes = (double)sim.bytes;
	const Node::Counts c = sim.counts();
	r.moves = c.moves;
	r.take_overs = c.take_overs;
	r.needless = oracle.needless.size();
	r.admissions = c.admissions;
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
	if (o.protocol_cost >= 0)
		protocol_cost(sim, o.protocol_cost, o.faults.empty(), r, print);
	// two failure timeouts and four polls on from the later of its end and the last fault's (the coordinator tells every
	// node it reaches that the request is done: one still cut off or stopped is told once it is reached again), every node
	// that takes part has let every request done go
	if (r.done) {
		sim.run_until(std::max(sim.world.queue.now, s_ns(last)) + 2 * ms_ns(sim.world.set.failure_timeout_ms) + 4 * ms_ns(sim.world.set.poll_ms));
		for (const std::string &s : oracle.let_go()) {
			r.problems.push_back(s);
			r.ok = false;
			if (print)
				std::println("  PROBLEM: {}", s);
		}
	}
	return r;
}

}	// namespace simulator
