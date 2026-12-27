// A run: its simulation built, an oracle attached, run until every request is done (or the time a run may take),
// judged (Oracle::verify), reported, and then, a while on, the nodes' letting go checked (Oracle::let_go); with
// --events, its events written to a file as they happen (base/record.h): the first says what the run is (run), the
// last its result (end).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

#include "protocol/node/node.h"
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
			const int32_t q = nx.self().shard == l.home(x) ? -1 : nx.self().shard;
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

// --ages: how long ago each node that runs knew each other node alive (Hearsay::alive_at, of its own clock; at most as
// long as it hears others: Hearsay::hears_since), looked at ten times a second.
// Of every pair of nodes that run and are not cut off: the oldest, the median and what one pair in a thousand is past,
// the most of each second; and how many of the pairs take the other as gone, at the most. Of those that do not run: how
// many pairs do not take the other as gone yet
struct Ages {
	static constexpr uint64_t every = 100000000, bucket = 25000000;
	struct Second {
		uint64_t oldest = 0, median = 0, thousandth = 0;
		size_t mistaken = 0, unnoticed = 0;
	};
	std::map<uint64_t, Second> seconds;
	uint64_t next = 0;
	void look(const SimulatedCluster &sim)
	{
		const uint64_t now = sim.env.queue.now;
		if (now < next)
			return;
		next = now + every;
		const int N = sim.env.layout.N;
		std::vector<char> runs((size_t)N);
		for (int x = 0; x < N; x++)
			runs[(size_t)x] = sim.running(x) && !sim.net.cut_off(x);
		std::vector<size_t> by(1024);
		size_t pairs = 0;
		Second s;
		for (int x = 0; x < N; x++) {
			if (!runs[(size_t)x])
				continue;
			const Machine &m = sim.nodes[(size_t)x].machine;
			const Evidence &ev = m.node->evidence();
			const Hearsay &hearsay = m.node->hearsay();
			const uint64_t clock = m.clock();
			for (int y = 0; y < N; y++) {
				if (y == x)
					continue;
				const bool gone = hearsay.gone(y, clock);
				if (!runs[(size_t)y]) {
					s.unnoticed += !gone;
					continue;
				}
				const uint64_t age = clock - std::min(clock, std::max({ hearsay.alive_at(y), ev.born, hearsay.hears_since }));
				s.oldest = std::max(s.oldest, age);
				s.mistaken += gone;
				by[std::min<size_t>(age / bucket, by.size() - 1)]++;
				pairs++;
			}
		}
		size_t past = 0;
		for (size_t b = by.size(); b-- > 0;) {
			past += by[b];
			if (s.thousandth == 0 && past * 1000 >= pairs)
				s.thousandth = (b + 1) * bucket;
			if (past * 2 >= pairs) {
				s.median = (b + 1) * bucket;
				break;
			}
		}
		Second &m = seconds[now / 1000000000];
		m.oldest = std::max(m.oldest, s.oldest);
		m.median = std::max(m.median, s.median);
		m.thousandth = std::max(m.thousandth, s.thousandth);
		m.mistaken = std::max(m.mistaken, s.mistaken);
		m.unnoticed = std::max(m.unnoticed, s.unnoticed);
	}
	void print() const
	{
		for (const auto &[t, s] : seconds)
			std::println("ages: second {}: the oldest {:.3f} s, one in a thousand past {:.3f}, the median {:.3f}; {} pairs mistaken, {} not noticed yet", t,
				     s.oldest / 1e9, s.thousandth / 1e9, s.median / 1e9, s.mistaken, s.unnoticed);
	}
};

// --pace: the parts of the run's recoveries added to the file, a line each: the part, how many times what it was to take it
// took, both times (s), when it was over, the node, the shard, the request; and the run, by its seed, its conditions and its faults.
// And one line of the copies asking a value of one node after another cost, over all the nodes (Fetch::Copies): the pieces
// that came once more from a node gone from, over what they may come to, the pieces of the windows those nodes were asked
// for and the datagrams the network brought twice (1 at the least); those two numbers; when the run was over; how many
// times a node was gone from so; the pieces that came once more from any other node; the datagrams brought twice.
void add_pace(const Pace &pace, const SimulatedCluster &sim, const SimulateOptions &o, uint64_t seed)
{
	std::ofstream out(o.pace, std::ios::app);
	std::string of = std::format(" ({})", describe(o));
	for (const std::string &f : o.faults)
		of += " " + f;
	for (const Pace::Took &t : pace.took)
		std::println(out, "{} {:.4f} {:.3f} {:.3f} {:.3f} {} {} {} seed {}{}", name_of(t.part), t.times(), t.took_s, t.due_s, t.at_s, t.node, t.shard,
			     t.request, seed, of);
	const Node::Counts c = sim.counts();
	const uint64_t may = c.pieces_owed + sim.net.twice;
	std::println(out, "copies {:.4f} {} {} {:.3f} {} {} {} seed {}{}", (double)c.pieces_again / (double)std::max<uint64_t>(may, 1), c.pieces_again, may,
		     sim.env.queue.now / 1e9, c.asks_moved, c.pieces_again_other, sim.net.twice, seed, of);
	if (!out)
		throw std::runtime_error(std::format("--pace {}: not written", o.pace));
}

}	// namespace

RunResult run(const SimulateOptions &o, uint64_t seed, bool print)
{
	RunResult r;
	bool bad = false;
	std::unique_ptr<std::FILE, int (*)(std::FILE *)> events(nullptr, std::fclose);	// (it outlives the simulation, which writes there as it goes)
	if (print && o.data) {	// what the plan says, before anything runs (one that does not fit: build says why)
		const planning::Budget b = planned(o, layout_of(o), wanted(o));
		if (b.fits())
			for (const planning::KindBudget &k : b.kinds)
				std::println("plan: {}fits a node of {:.2f} MiB, its heaviest stage {} at {:.2f} MiB (planning/budget.h)", k.who(),
					     k.memory / 1048576.0, b.heaviest().g, b.heaviest().peak() / 1048576.0);
	}
	std::unique_ptr<SimulatedCluster> built = build(o, seed, &bad);
	SimulatedCluster &sim = *built;
	if (bad) {
		r.problems.push_back("bad fault spec");
		return r;
	}
	sim.env.record.verbose = o.verbose && print;
	if (print && !o.events.empty()) {
		events.reset(std::fopen(o.events.c_str(), "w"));
		if (!events)
			throw std::runtime_error(std::format("--events {}: cannot be written", o.events));
		sim.env.record.events = events.get();
	}
	// The run's first event, what it is: the layout, the most shards a storage holds at the start, the requests, a
	// request's tokens and its prompt's, the tokens of a step of the prompt, the seed, and the arguments it was given
	// (but where its output goes, which is nothing of the run)
	if (sim.env.record.read()) {
		const Layout &l = sim.env.layout;
		std::string command;
		for (size_t i = 0; i < o.args.size(); i++)
			if (o.args[i] == "--events" || o.args[i] == "--pace")
				i++;
			else
				command += (command.empty() ? "" : " ") + o.args[i];
		sim.env.record.event("run", device::Line("run")
						    .put("version", device::events_version)
						    .put("source", "simulator")
						    .put("stages", l.G)
						    .put("shards_per_stage", l.P)
						    .put("nodes", l.N)
						    .put("store", l.store)
						    .put("requests", o.requests)
						    .put("tokens", o.n_gen)
						    .put("prompt", o.prompt)
						    .put("chunk", sim.env.set.chunk_len)
						    .put("seed", seed)
						    .put("command", command));
	}
	if (o.moments)	// the moments, said with --moments
		sim.moments.each = [&sim](const Moment &m) { sim.env.record.note(m.str()); };
	Account account;
	if (o.account && print)
		account.attach(sim, o);
	if (print) {
		// The numbers the run goes by against its conditions (planning/numbers.h): with one that fails a premise of the
		// rules there, nothing runs and why is said, as a real node refuses such a plan; but one the options set, which
		// is said and run (a run may be made to see what that does)
		const Settings &set = sim.env.set;
		const planning::Chosen chosen{ set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.meet_ms / 1e3 };
		const planning::Numbers n = planning::numbers(conditions_of(o, sim.env.layout, set), chosen);
		if (o.account)
			n.print(stdout, chosen);
		for (const planning::Numbers::Out &f : n.fails)
			if (o.given.count("set " + f.setting))
				std::println("numbers: {} as set: {}", f.setting, f.why);
			else
				throw std::invalid_argument(std::format("the settings do not suit the run's conditions: {} (--set {}=... to run so all the same)",
									f.why, f.setting));
	}
	if (o.protocol_cost >= 0 && device::thread_counters().on())
		sim.env.counters = &device::thread_counters();
	Oracle oracle(sim, recovery_of(o, sim.env.layout, sim.env.set), rates_of(o, sim.env.layout, sim.env.set));
	sim.watcher = &oracle;
	// what goes on a link up ahead of weights, or with them: all but the weights and the tables themselves
	sim.net.on_send = [&pace = oracle.pace, group = sim.env.model.group, also = std::move(sim.net.on_send)](int from, int to, const std::vector<char> &d) {
		if (Piece p; !decode_piece(d, group, p) || (p.name.kind != Kind::weights && p.name.kind != Kind::tables))
			pace.sent(from, d.size() + device::ip_udp_header_bytes);
		if (also)
			also(from, to, d);
	};
	const auto limit = [&] { return o.seconds > 0 ? s_ns(o.seconds) : longest(o, sim); };
	// it ends once every request is over, looked at every tick
	const uint64_t tick = ms_ns(sim.env.set.tick_ms);
	uint64_t next = 0;
	Whereabouts whereabouts;
	Ages ages;
	auto all_done = [&] {
		return std::all_of(sim.env.refs.begin(), sim.env.refs.end(), [&](const auto &r) { return oracle.over(r.first); });
	};
	do {
		sim.run_until(limit(), [&] {
			if (sim.env.queue.now < next)
				return false;
			next = sim.env.queue.now + tick;
			if (o.whereabouts)
				whereabouts.look(sim);
			if (o.ages)
				ages.look(sim);
			return all_done();
		});
	} while (!all_done() && sim.env.queue.now < limit());
	r.done = all_done();
	// as the run ends, of each node up with a request in its lane: how far its KV cache is, and its stage's log
	if (o.verbose && print)
		for (const SimulatedNode &nd : sim.nodes)
			if (nd.machine.power == Power::up && nd.machine.node && nd.machine.node->request()) {
				const protocol::Node &k = *nd.machine.node;
				std::println("  node {}: shard {}, KV cache after step {}, log put through step {}, its parts through {}", nd.machine.id, k.self().shard,
					     k.record().cache, k.record().log_to.shared, k.record().log_to.parts);
			}
	oracle.pace.end();
	Oracle::Verdict verdict = oracle.verify();
	r.problems = std::move(verdict.problems);
	r.wrong = verdict.wrong;
	// what its budget counts of the steps' values (request_values_most), held to over the whole run
	const Terms terms = terms_of(sim.env.set, {});
	if (const int most = steps_held_most(terms.link); sim.steps_unwritten_most > most)
		r.problems.push_back(std::format("a node held the values of {} steps its storage had not written, more than the {} its budget counts",
						 sim.steps_unwritten_most, most));
	// ... and of the names a node asks for at once (Asker::names_most)
	if (const uint64_t most = Node::names_asked_most(sim.env.layout, terms_of(sim.env.set, sim.env.model.shape), sim.env.set.chunk_len); sim.names_asked_most > most)
		r.problems.push_back(std::format("a node asked for {} names at once, more than the {} its budget counts", sim.names_asked_most, most));
	// The core says no word of an optimization: none of an optimization that is off, and with those a node sets for
	// itself both off, none at all (that a piece is taken as lost is a word of either).
	const auto counted = sim.counts();
	if (counted.kept_ask_words > 0 && !sim.env.set.asks_kept)
		r.problems.push_back(std::format("the nodes said {} words of the asks kept, with those off", counted.kept_ask_words));
	if (counted.parity_words > 0 && !sim.env.set.parity)
		r.problems.push_back(std::format("the nodes sent {} parities, with those off", counted.parity_words));
	if (counted.optimization_words > 0 && !sim.env.set.asks_kept && !sim.env.set.parity)
		r.problems.push_back(std::format("the nodes said {} words of the optimizations, with none of them on", counted.optimization_words));
	r.ok = r.problems.empty();
	r.hash = sim.env.record.hash;
	if (!o.pace.empty())
		add_pace(oracle.pace, sim, o, seed);
	r.t_end = sim.env.queue.now / 1e9;
	r.delivered = sim.delivered;
	r.bytes = (double)sim.bytes;
	const Node::Counts c = sim.counts();
	r.moves = c.moves;
	r.steps_held_back = c.steps_held_back;
	r.steps_unwritten = sim.steps_unwritten_most;
	for (const auto &[k, at] : oracle.made)
		r.made = std::max(r.made, at / 1e9);
	if (const auto first = oracle.made.find(sim.env.refs.begin()->first); first != oracle.made.end())
		r.made_first = first->second / 1e9;
	r.evicted = sim.moments.times(Decision::evict);
	const PartCounts parts = part_counts(sim);
	r.rows_remote = parts.rows_remote;
	r.replayed = oracle.replayed;
	r.taken_back = oracle.taken_back;
	r.emptied = sim.storages_emptied;
	// what the user saw of each request: each token when its requester had it, from when it sent the request
	for (const auto &[k, ref] : sim.env.refs) {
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
	if (print) {
		const Result result = result_of(sim, r, o.requests, seed);
		// The run's last lines of the form programs read: the steps each node's compute side computed to their end,
		// as a real node's counts say them; and the run's last event, its result line name by name, each value as
		// the text it is there, and how often the oracle saw a KV cache go back (Oracle::taken_back), which who reads
		// the events counts of them (playback/timeline.py). What the nodes do while their letting go is checked is
		// said no more
		if (sim.env.record.read())
			for (const SimulatedNode &nd : sim.nodes) {
				sim.env.record.event(nd.machine.name(), device::Line("counts steps").put("steps", nd.compute.counts.steps));
				if (sim.env.counters)
					sim.env.record.event(nd.machine.name(), inputs_most(nd.machine));
			}
		device::Line end("end");
		for (const auto &[name, value] : result)
			end.put(name, value);
		end.put("taken_back", oracle.taken_back).put("taken_back_for_others", oracle.taken_back_for_others.size());
		sim.env.record.event("run", end);
		sim.env.record.verbose = false;
		sim.env.record.events = nullptr;
		report(oracle, r, result);
	}
	if (sim.env.step_account)
		account.print(sim);
	if (o.protocol_cost >= 0)
		protocol_cost(sim, o.protocol_cost, o.faults.empty(), r, print);
	if (o.whereabouts && print)
		whereabouts.print();
	if (o.ages && print)
		ages.print();
	// two failure timeouts and four polls on from its end (the requester says to its node that it has every token, and the
	// nodes tell each other: one still cut off or stopped once it is reached again), every node that takes part has let
	// every request that ended go; and as long on from the last fault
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
	if (events)
		std::println(stderr, "events: {} in {}", sim.env.record.written, o.events);
	r.feasible = sim.feasible(sim.there());	// (every fault that ends has)
	r.spare = (int)sim.there().size() - sim.env.layout.S;
	return r;
}

}	// namespace simulator
