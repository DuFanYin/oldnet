// A run: its simulation built, an oracle attached, run until it has settled (Oracle::settled), judged (Oracle::verify),
// reported, and then the nodes' letting go checked (Oracle::let_go).
#include <algorithm>
#include <cstdio>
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
	const Layout layout = ring_layout(o.G, o.P, o.G * o.P * o.replication + o.spares, o.store);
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
		sim->slow.assign(layout.N, 1.0);
		for (int n : o.slow)
			if (n >= 0 && n < layout.N)
				sim->slow[n] = 3.0;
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
	std::println(f, "# layout G={} P={} N={}", sim.layout.G, sim.layout.P, sim.layout.N);
	std::println(f, "# settings retention_steps={} retention_chunks={} checkpoint_every={} prompt_checkpoints={}",
		     sim.set.retention_steps, sim.set.retention_chunks, sim.set.checkpoint_every, (int)sim.set.prompt_checkpoints);
	for (const auto &[id, ref] : sim.refs) {
		std::println(f, "# request req={} prompt_steps={} gen={} steps={}", id, ref.steps.M(), ref.n_gen, ref.last() + 1);
		std::vector<int> order(sim.layout.N);
		std::iota(order.begin(), order.end(), 0);
		std::sort(order.begin(), order.end(), [id = id](int a, int b) { return protocol::succession_before(id, a, b); });
		std::string s;
		for (int n : order)
			s += (s.empty() ? "" : ",") + std::to_string(n);
		std::println(f, "# order req={} nodes={}", id, s);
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
	sim.verbose = o.verbose && print;
	sim.checks = o.checks;
	std::unique_ptr<FILE, int (*)(FILE *)> trace(nullptr, fclose);
	if (!o.trace.empty()) {
		trace.reset(fopen(o.trace.c_str(), "a"));
		sim.trace_file = trace.get();
		if (trace)
			trace_constants(trace.get(), sim, seed);
	}
	Oracle oracle(sim, o.oracle, [o, seed] { return build(o, seed); });
	sim.watcher = &oracle;
	const GroundTruth::OracleTimes tm = oracle.times();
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
	const uint64_t poll = ms_ns(sim.set.poll_ms), seen = std::max(tm.find, tm.heal);
	uint64_t t_done = 0, next = 0;
	sim.run_until(limit, [&] {
		if (sim.now < next)
			return false;
		next = sim.now + poll;
		if (!t_done) {
			for (const auto &[k, ref] : sim.refs)
				if (const Requester *q = sim.requester_of(k); !q || !q->done())
					return false;
			t_done = sim.now;
		}
		return sim.now >= std::max(s_ns(last), sim.last_fault) + seen && oracle.settled();
	});
	r.problems = oracle.verify();
	r.ok = r.problems.empty();
	r.done = t_done != 0;
	r.hash = sim.hash;
	r.t_end = sim.now / 1e9;
	r.delivered = sim.delivered;
	r.bytes = (double)sim.bytes;
	for (int n = 0; n < sim.layout.N; n++)
		if (const Node *p = sim.nodes[n].protocol.get()) {
			r.prompts_held_most = std::max(r.prompts_held_most, p->counts().prompts_held_most);
			if (sim.layout.stage(sim.layout.home(n)) == 0)
				r.prompts_held_most_stage0 = std::max(r.prompts_held_most_stage0, p->counts().prompts_held_most);
		}
	r.ended_broken = (int)oracle.ended_broken().size();
	r.moves = sim.moves();
	r.rows_remote = sim.rows_remote;
	r.refused = sim.refused();
	for (const auto &v : oracle.verdicts)
		r.why[v.why]++;
	// what the user saw of each request: each token when its requester had it, from when it sent the request; what its
	// coordinators did, all it had
	for (const auto &[k, ref] : sim.refs) {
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
	// the coordinators that have every token say so now (--done-at-once: they said so at once); within three and a half
	// poll periods (the coordinator's next poll, and lost ones) of when its word can have come (two trips, through a
	// node), every node a coordinator gets to has let the request go
	if (t_done) {
		sim.coordinator_simulation.hold_done = false;
		sim.run_until(sim.now + 3 * poll + poll / 2 + 2 * tm.trip);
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
