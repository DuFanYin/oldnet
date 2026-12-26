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

#include "simulator/oracle/oracle.h"
#include "simulator/run/account.h"
#include "simulator/run/build.h"
#include "simulator/run/protocol_cost.h"
#include "simulator/run/run.h"

using namespace protocol;

namespace simulator {

namespace {

// --whereabouts: how long the nodes take to know where each other is. Looked at every tick, of the nodes that run and
// are not cut off: whether each takes every other to be on the shard it is on (its tables, which say whom it asks);
// and whether their rosters are all the same. The spans of the run in which they did not, said at its end
struct Whereabouts {
	struct Spans {
		std::vector<std::pair<uint64_t, uint64_t>> spans;	// from when, for how long
		bool open = false;
		void look(bool holds, uint64_t now)
		{
			if (!holds && !open)
				spans.emplace_back(now, 0);
			if (open)
				spans.back().second = now - spans.back().first;
			open = !holds;
		}
		std::string str() const
		{
			uint64_t longest = 0;
			std::string each;
			for (const auto &[from, lasted] : spans) {
				longest = std::max(longest, lasted);
				each += std::format(" {:.3f}+{:.3f}", from / 1e9, lasted / 1e9);
			}
			return std::format("{} spans, the longest {:.3f} s; each from when, for how long (s):{}{}", spans.size(), longest / 1e9, each,
					   open ? " (the last not over)" : "");
		}
	};
	Spans places, rosters;
	void look(const SimulatedCluster &sim)
	{
		const Layout &l = sim.env.layout;
		std::vector<int> there;
		for (int x = 0; x < l.N; x++)
			if (sim.running(x) && !sim.net.cut_off(x))
				there.push_back(x);
		bool known = true, same = true;
		for (int x : there) {
			const Node &nx = *sim.nodes[(size_t)x].machine.node;
			const int32_t q = nx.role() || nx.self().shard == l.home(x) ? -1 : nx.self().shard;
			for (int y : there)
				known = known && (y == x || sim.nodes[(size_t)y].machine.node->guest_on(x) == q);
			same = same && nx.roster().digest() == sim.nodes[(size_t)there.front()].machine.node->roster().digest();
		}
		places.look(known, sim.env.queue.now);
		rosters.look(same, sim.env.queue.now);
	}
	void print() const
	{
		std::println("whereabouts: a node not taken to be where it is by every other, {}", places.str());
		std::println("whereabouts: the rosters not all the same, {}", rosters.str());
	}
};

}	// namespace

RunResult run(const SimulateOptions &o, uint64_t seed, bool print)
{
	RunResult r;
	bool bad = false;
	if (print && o.data) {	// what the plan says, before anything runs (one that does not fit: build says why)
		const planning::Budget b = planned(o, layout_of(o), wanted(o));
		if (b.fits())
			std::println("plan: fits a node of {:.2f} MiB, its heaviest stage {} at {:.2f} MiB (planning/budget.h)",
				     b.memory / 1048576.0, b.heaviest().g, b.heaviest().peak() / 1048576.0);
	}
	std::unique_ptr<SimulatedCluster> built = build(o, seed, &bad);
	SimulatedCluster &sim = *built;
	if (bad) {
		r.problems.push_back("bad fault spec");
		return r;
	}
	sim.env.record.verbose = o.verbose && print;
	if (o.moments)
		sim.moments.each = [&sim](const Moment &m) { sim.env.record.note(m.str()); };
	Account account;
	if (o.account && print)
		account.attach(sim, o);
	if (print) {
		// The numbers the run goes by against its conditions (planning/numbers.h): with one that fails a premise of the
		// rules there, nothing runs, as a real node refuses such a plan; but one the options set, which is said and
		// run (a run may be made to see what that does)
		const Settings &set = sim.env.set;
		const planning::Chosen chosen{ set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.checkpoint_every };
		const planning::Numbers n = planning::numbers(conditions_of(o, sim.env.layout, set), chosen);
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
		sim.env.counters = &device::thread_counters();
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
	// it ends once every request is done, or given up, or its requester gone, looked at every tick
	const uint64_t tick = ms_ns(sim.env.set.tick_ms);
	uint64_t next = 0;
	Whereabouts whereabouts;
	auto all_done = [&] {
		for (const auto &[k, ref] : sim.env.refs)
			if (const Requester *q = sim.requester_of(k); !q || (!q->done() && sim.alive(q->id) && !sim.given_up(k)))
				return false;
		return true;
	};
	do {
		sim.run_until(limit(), [&] {
			if (sim.env.queue.now < next)
				return false;
			next = sim.env.queue.now + tick;
			if (o.whereabouts)
				whereabouts.look(sim);
			return all_done();
		});
	} while (!all_done() && sim.env.queue.now < limit());
	r.done = all_done();
	// as the run ends, of each node up and each lane with a request: how far its KV cache is, and its stage's log
	if (o.verbose && print)
		for (const SimulatedNode &nd : sim.nodes)
			if (nd.machine.power == Power::up && nd.machine.node)
				for (int l = 0; l < nd.machine.node->lanes(); l++)
					if (const protocol::Node &k = *nd.machine.node; k.told(l).live())
						std::println("  node {} lane {}: shard {}, KV cache after step {}, log put through step {}, its parts through {}", nd.machine.id, l, k.self().shard,
							     k.record(l).cache, k.record(l).log_to.shared, k.record(l).log_to.parts);
	Oracle::Verdict verdict = oracle.verify();
	r.problems = std::move(verdict.problems);
	r.wrong = verdict.wrong;
	// what its budget counts of the steps' values (request_values_most), held to over the whole run
	const Terms terms = terms_of(sim.env.set, {});
	if (const int most = terms.lanes * steps_held_most(terms.link); sim.steps_unwritten_most > most)
		r.problems.push_back(std::format("a node held the values of {} steps its storage had not written, more than the {} its budget counts",
						 sim.steps_unwritten_most, most));
	r.ok = r.problems.empty();
	r.hash = sim.env.record.hash;
	r.t_end = sim.env.queue.now / 1e9;
	r.delivered = sim.delivered;
	r.bytes = (double)sim.bytes;
	const Node::Counts c = sim.counts();
	r.moves = c.moves;
	r.steps_held_back = c.steps_held_back;
	r.steps_unwritten = sim.steps_unwritten_most;
	r.take_overs = c.take_overs;
	r.needless = oracle.needless.size();
	for (const auto &[k, at] : oracle.made)
		r.made = std::max(r.made, at / 1e9);
	r.admissions = c.admissions;
	r.checkpoints_completed = c.checkpoints_completed;
	r.rows_remote = part_counts(sim).rows_remote;
	r.replayed = oracle.replayed;
	r.taken_back = oracle.taken_back;
	r.emptied = sim.storages_emptied;
	// what the user saw of each request: each token when its requester had it, from when it sent the request
	for (const auto &[k, ref] : sim.env.refs) {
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
	if (sim.env.step_account)
		account.print(sim);
	if (o.protocol_cost >= 0)
		protocol_cost(sim, o.protocol_cost, o.faults.empty(), r, print);
	if (o.whereabouts && print)
		whereabouts.print();
	// two failure timeouts and four polls on from its end (the coordinator tells every node it reaches that the request is
	// done: one still cut off or stopped is told once it is reached again), every node that takes part has let every
	// request done go; and as long on from the last fault, once another has the role if that took the coordinator: a
	// timeout to miss it, and one more for the one next in the order, gone with it
	if (r.done) {
		const uint64_t timeout = ms_ns(sim.env.set.failure_timeout_ms), poll = ms_ns(sim.env.set.poll_ms), told = 2 * timeout + 4 * poll;
		const uint64_t end = sim.env.queue.now;
		const auto until = [&] { return std::max(end + told, sim.faults_until + 2 * (timeout + poll) + told); };
		while (sim.env.queue.now < until())
			sim.run_until(until());
		for (const std::string &s : oracle.let_go()) {
			r.problems.push_back(s);
			r.ok = false;
			if (print)
				std::println("  PROBLEM: {}", s);
		}
	}
	r.feasible = sim.feasible(sim.there());	// (every fault that ends has)
	r.spare = (int)sim.there().size() - (sim.env.layout.S + 1);
	return r;
}

}	// namespace simulator
