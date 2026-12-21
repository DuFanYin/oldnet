// A run: its simulation built, an oracle attached, run until it has settled (Oracle::settled), judged (Oracle::verify),
// reported, and then the nodes' letting go checked (Oracle::let_go).
#include <algorithm>
#include <cstdio>
#include <format>
#include <map>
#include <numeric>
#include <print>

#include "protocol/succession.h"
#include "simulator/run.h"
#include "simulator/cluster/faults.h"
#include "simulator/oracle/oracle.h"

using namespace protocol;

namespace simulator {

// The simulation of a run: its nodes, its requesters, its faults on the queue (run attaches the oracle). All of it
// here: a counterfactual is this function again with the same seed, and must be the same run up to the moment it
// stops at.
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &o, uint64_t seed, double *last_fault, bool *bad)
{
	const Layout layout = block_layout(o.G, o.P, o.G * o.P * o.replication + o.spares, o.store);
	Link link;	// the protocol knows its link: the simulated network's facts, its device's core's costs
	static_cast<device::NetworkSpec &>(link) = o.net;
	link.core = o.host.device.core;
	Settings set = o.set;	// the times that follow from the link (derive_times), but those the options set
	Settings derived = set;
	derive_times(derived, link, layout.P);
	auto given = [&](const char *name) { return o.given.count(std::string("set ") + name) > 0; };
	if (!given("missing_timeout_ms"))
		set.missing_timeout_ms = derived.missing_timeout_ms;
	if (!given("trip_ms"))
		set.trip_ms = derived.trip_ms;
	if (!given("trip_mbit"))
		set.trip_mbit = derived.trip_mbit;
	auto sim = std::make_unique<SimulatedCluster>(layout, link, set, o.net, o.host, seed);
	sim->coordinator_simulation = protocol::Coordinator::Simulation{ o.no_recompute ? 0 : -1, !o.done_at_once };
	if (!o.slow.empty()) {
		sim->world.slow.assign(layout.N, 1.0);
		for (int n : o.slow)
			if (n >= 0 && n < layout.N)
				sim->world.slow[n] = 3.0;
	}
	for (int k = 0; k < o.requests; k++) {
		std::vector<int32_t> prompt(o.prompt);
		for (int i = 0; i < o.prompt; i++)
			prompt[i] = (int32_t)(mix64(1000 + k, i) % (uint64_t)o.host.model.vocab);
		sim->add_requester(k + 1, prompt, o.n_gen, 1.0 + k * o.stagger);
	}
	double last = 0;
	for (const std::string &f : o.faults)
		if (!schedule(sim.get(), f, last) && bad)
			*bad = true;
	if (last_fault)
		*last_fault = last;
	return sim;
}

// what a trace's check (spec/conformance/trace.py) takes as the model's constants: the layout, the settings retention
// and the checkpoints follow from, each request's steps and its order of succession
static void trace_constants(FILE *f, const SimulatedCluster &sim, uint64_t seed)
{
	std::println(f, "# seed {}", seed);
	std::println(f, "# layout G={} P={} N={}", sim.world.layout.G, sim.world.layout.P, sim.world.layout.N);
	std::println(f, "# settings retention_steps={} retention_chunks={} checkpoint_every={} prompt_checkpoints={}",
		     sim.world.set.retention_steps, sim.world.set.retention_chunks, sim.world.set.checkpoint_every, (int)sim.world.set.prompt_checkpoints);
	for (const auto &[id, ref] : sim.world.refs) {
		std::println(f, "# request req={} prompt_steps={} gen={} steps={}", id, ref.steps.M(), ref.n_gen, ref.last() + 1);
		std::vector<int> order(sim.world.layout.N);
		std::iota(order.begin(), order.end(), 0);
		std::sort(order.begin(), order.end(), [id = id](int a, int b) { return protocol::succession_before(id, a, b); });
		std::string s;
		for (int n : order)
			s += (s.empty() ? "" : ",") + std::to_string(n);
		std::println(f, "# order req={} nodes={}", id, s);
	}
}

// The protocol's own work (Machine::Work), on its line: of each device, its cycles on its core (a host core at the
// device's clock) over the run, the most and the mean; its instructions a second at the most, a step's on average (every
// device's, over the requests' steps), the cycles an instruction; an input's instructions by its kind, on average. Not
// in the run's record: it is the host's, not the run's. Past the limit (above 0), a problem
static void protocol_cost(const SimulatedCluster &sim, double limit, RunResult &r, bool print)
{
	if (!sim.world.counters) {
		if (print)
			std::println("protocol-cost: not counted (the host gives no counters)");
		return;
	}
	// a device's core takes an instruction of the protocol's code instruction_ps (CoreCosts), whatever the host's load
	const double t = (double)sim.world.queue.now, ps = (double)sim.world.host.device.core.instruction_ps;
	double most = 0, sum = 0, ips = 0, instr = 0, cycles = 0, charged = 0;
	int top = -1;
	double by[4][2] = {};	// instructions, inputs: by Machine::Input
	for (const SimulatedCluster::SimulatedNode &nd : sim.nodes) {
		double i = 0, c = 0;
		for (int k = 0; k < 4; k++) {
			i += (double)nd.machine.work[k].instructions;
			c += (double)nd.machine.work[k].cycles;
			by[k][0] += (double)nd.machine.work[k].instructions;
			by[k][1] += (double)nd.machine.work[k].inputs;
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
	auto mean = [&](int k) { return by[k][1] > 0 ? by[k][0] / by[k][1] : 0; };
	auto rate = [&](int k) { return t > 0 ? by[k][1] / (double)sim.nodes.size() / (t / 1e9) : 0; };	// a device's, a second
	if (print)
		std::println("protocol-cost: a device's core {:.2f}% at most (device {}), {:.2f}% on average (charged {:.2f}%); {:.2f} M "
		     "instructions a second at most, {:.0f} k a step on average, {:.2f} cycles an instruction; an input's instructions "
		     "on average: a message {:.0f}, a tick {:.0f}, a wake {:.0f}, a call {:.0f}; a device's inputs a second on average: "
		     "messages {:.0f}, ticks {:.1f}, wakes {:.1f}, calls {:.1f}",
		     100 * most, top, 100 * sum / (double)sim.nodes.size(), 100 * charged / (double)sim.nodes.size(), ips / 1e6,
		     steps > 0 ? instr / (double)sim.nodes.size() / steps / 1e3 : 0, instr > 0 ? cycles / instr : 0,
		     mean((int)Machine::Input::message), mean((int)Machine::Input::tick), mean((int)Machine::Input::wake),
		     mean((int)Machine::Input::call), rate((int)Machine::Input::message), rate((int)Machine::Input::tick),
		     rate((int)Machine::Input::wake), rate((int)Machine::Input::call));
	if (print) {	// the same work by its kind, and a message's by the message's kind; the messages lost at a node that was off
		std::map<uint16_t, Machine::Work> msgs;
		for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
			for (const auto &[k, w] : nd.machine.by_message) {
				msgs[k].instructions += w.instructions;
				msgs[k].inputs += w.inputs;
			}
		auto pct = [&](double i) { return instr > 0 ? 100 * i / instr : 0; };
		const double devs = (double)sim.nodes.size(), secs = t / 1e9;
		std::string line = std::format("protocol-cost by kind, of its instructions: message {:.1f}%, tick {:.1f}%, wake {:.1f}%, call {:.1f}%; "
					       "a message's kind: its share, instructions each, a device's a second:", pct(by[(int)Machine::Input::message][0]),
					       pct(by[(int)Machine::Input::tick][0]), pct(by[(int)Machine::Input::wake][0]), pct(by[(int)Machine::Input::call][0]));
		for (const auto &[k, w] : msgs)
			line += std::format(" {} {:.1f}% {:.0f} {:.1f};", protocol::msg_kind_name(k), pct((double)w.instructions),
					    w.inputs ? (double)w.instructions / (double)w.inputs : 0, secs > 0 ? (double)w.inputs / devs / secs : 0);
		line += " lost at a node that was off, a device's a second:";
		for (const auto &[k, n] : sim.net.to_down)
			line += std::format(" {} {:.1f}", protocol::msg_kind_name(k), secs > 0 ? (double)n / devs / secs : 0);
		std::println("{}", line);
	}
	if (const double mean_share = 100 * sum / (double)sim.nodes.size(); limit > 0 && mean_share > limit) {
		r.problems.push_back(std::format("the protocol takes {:.2f}% of a device's core on average, more than {:g}%", mean_share, limit));
		r.ok = false;
		if (print)
			std::println("  PROBLEM: {}", r.problems.back());
	}
}

RunResult run(const SimulateOptions &o, uint64_t seed, bool print)
{
	RunResult r;
	double last = 0;
	bool bad = false;
	std::unique_ptr<SimulatedCluster> built = build(o, seed, &last, &bad);
	SimulatedCluster &sim = *built;
	if (bad) {
		r.problems.push_back("bad fault spec");
		return r;
	}
	sim.world.verbose = o.verbose && print;
	sim.checks = o.checks;
	if (o.protocol_cost >= 0 && device::thread_counters().on())
		sim.world.counters = &device::thread_counters();
	std::unique_ptr<FILE, int (*)(FILE *)> trace(nullptr, fclose);
	if (!o.trace.empty()) {
		trace.reset(fopen(o.trace.c_str(), "a"));
		sim.trace_file = trace.get();
		if (trace)
			trace_constants(trace.get(), sim, seed);
	}
	Oracle oracle(sim, o.oracle, [o, seed] { return build(o, seed); });
	sim.watcher = &oracle;
	const GroundTruth::OracleTimes tm = oracle.truth.times();
	// The longest a run may take (--seconds: as given): from its last fault or its last requester's start, a chain broken
	// recomputed, one whole moving again, the requests computed once, and once more for a chain to move
	uint64_t limit = s_ns(o.seconds);
	if (!limit) {
		limit = s_ns(last);
		for (const auto &q : sim.requesters)
			limit = std::max(limit, q.t_start);
		limit += tm.broken + 2 * tm.can_progress + tm.pass;
	}
	// It ends once every request is done and nothing is left that would change the checks (Oracle::settled), looked at
	// each poll period from when the protocol has seen the last fault (OracleTimes::find: a failure found; heal: an end)
	const uint64_t poll = ms_ns(sim.world.set.poll_ms), seen = std::max(tm.find, tm.heal);
	uint64_t t_done = 0, next = 0;
	sim.run_until(limit, [&] {
		if (sim.world.queue.now < next)
			return false;
		next = sim.world.queue.now + poll;
		if (!t_done) {
			for (const auto &[k, ref] : sim.world.refs)
				if (const Requester *q = sim.requester_of(k); !q || !q->done())
					return false;
			t_done = sim.world.queue.now;
		}
		return sim.world.queue.now >= std::max(s_ns(last), sim.last_fault) + seen && oracle.settled();
	});
	r.problems = oracle.verify();
	r.ok = r.problems.empty();
	r.done = t_done != 0;
	r.hash = sim.world.hash;
	r.t_end = sim.world.queue.now / 1e9;
	r.delivered = sim.delivered;
	r.bytes = (double)sim.bytes;
	for (int n = 0; n < sim.world.layout.N; n++)
		if (const Node *p = (sim.nodes[n].machine.device ? &sim.nodes[n].machine.device->node : nullptr)) {
			r.prompts_held_most = std::max(r.prompts_held_most, p->counts().prompts_held_most);
			if (sim.world.layout.stage(sim.world.layout.home(n)) == 0)
				r.prompts_held_most_stage0 = std::max(r.prompts_held_most_stage0, p->counts().prompts_held_most);
		}
	r.ended_broken = (int)oracle.ended_broken().size();
	r.moves = sim.moves();
	r.rows_remote = sim.world.rows_remote;
	r.refused = sim.refused();
	for (const auto &v : oracle.verdicts)
		r.why[v.why]++;
	// what the user saw of each request: each token when its requester had it, from when it sent the request; what its
	// coordinators did, all it had
	for (const auto &[k, ref] : sim.world.refs) {
		const SimulatedCluster::CoordinatorTally ct = sim.coordinator_tally(k);
		r.recomputations += (int)ct.begun.size();
		r.assigns += ct.assigns;
		r.coordinators += ct.coordinators;
		r.attempts[k] = ct.attempt;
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
		protocol_cost(sim, o.protocol_cost, r, print);
	// the coordinators that have every token say so now (--done-at-once: they said so at once); within three and a half
	// poll periods (the coordinator's next poll, and lost ones) of when its word can have come (two trips, through a
	// node), every node a coordinator gets to has let the request go
	if (t_done) {
		sim.coordinator_simulation.hold_done = false;
		sim.run_until(sim.world.queue.now + 3 * poll + poll / 2 + 2 * tm.trip);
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
