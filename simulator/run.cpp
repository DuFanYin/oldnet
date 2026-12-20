// A run: its simulation built, an oracle attached, run until it has settled, judged (Oracle::verify), its line of
// results.
#include <algorithm>
#include <cstdio>
#include <format>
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
	SimulationConfig host = o.host;
	if (o.load_ms > 0)
		host.model.load_ms = o.load_ms;
	if (o.fetch_ms > 0)
		host.model.fetch_ms = o.fetch_ms;
	Link link;	// the protocol knows its link: the simulated network's facts, its device's core's costs
	static_cast<device::NetworkSpec &>(link) = o.net;
	link.core = host.device.core;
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
	auto sim = std::make_unique<SimulatedCluster>(layout, link, set, o.net, host, seed);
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

// The longest a run may take when --seconds is not given, from its facts: after its last fault or its last
// coordinator's start, a chain broken recomputed (OracleTimes::broken), one whole moving again (OracleTimes::can_progress), the requests
// computed once from their start (OracleTimes::pass), and the settling
static uint64_t longest(const SimulatedCluster &sim, double last, uint64_t settle)
{
	const GroundTruth::OracleTimes tm = GroundTruth(sim).times();
	uint64_t t = s_ns(last);
	for (const auto &q : sim.requesters)
		t = std::max(t, q.t_start);
	return t + tm.broken + tm.can_progress + tm.pass + settle;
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
		if (trace) {
			// what a trace's check (spec/conformance/trace.py) takes as the model's constants: the layout, the settings
			// retention and the checkpoints follow from, and each request's steps
			std::println(trace.get(), "# seed {}", seed);
			std::println(trace.get(), "# layout G={} P={} N={}", sim.layout.G, sim.layout.P, sim.layout.N);
			std::println(trace.get(), "# settings retention_steps={} retention_chunks={} checkpoint_every={} prompt_checkpoints={}",
				sim.set.retention_steps, sim.set.retention_chunks, sim.set.checkpoint_every, (int)sim.set.prompt_checkpoints);
			for (const auto &[id, ref] : sim.refs) {
				std::println(trace.get(), "# request req={} prompt_steps={} gen={} steps={}", id, ref.steps.M(), ref.n_gen,
					ref.last() + 1);
				std::vector<int> order(sim.layout.N);	// the nodes in the request's order of succession
				std::iota(order.begin(), order.end(), 0);
				std::sort(order.begin(), order.end(),
					  [id = id](int a, int b) { return protocol::succession_before(id, a, b); });
				std::string s;
				for (int n : order)
					s += (s.empty() ? "" : ",") + std::to_string(n);
				std::println(trace.get(), "# order req={} nodes={}", id, s);
			}
		}
	}
	Oracle oracle(sim, o.oracle, [o, seed] { return build(o, seed); });
	sim.watcher = &oracle;
	auto request_done = [&](uint32_t k) {
		const Requester *q = sim.requester_of(k);
		return q && q->done();
	};
	const GroundTruth::OracleTimes tm = oracle.times();
	const uint64_t settle = o.settle > 0 ? s_ns(o.settle) : tm.can_progress;
	uint64_t t_done = 0;
	sim.run_until(o.seconds > 0 ? s_ns(o.seconds) : longest(sim, last, settle), [&] {
		if (!t_done) {
			for (const auto &[k, ref] : sim.refs)
				if (!request_done(k))
					return false;
			t_done = sim.now;
		}
		// the checks come when nothing has happened for the oracle's time for a chain that can progress
		// (--settle: as given): no fault, no step or shard load ended on any node, none being read (a
		// shard assigned after the requests ended: its node is not ready for a shard's read)
		for (int n = 0; n < sim.layout.N; n++)
			if (sim.alive(n) && sim.nodes[n].compute.loading)
				return false;
		return sim.now >= std::max({ t_done, sim.last_fault, s_ns(last), sim.last_work }) + settle;
	});
	r.problems = oracle.verify();
	// no node has a record of another of an earlier life of it (its storage wiped since: its records would
	// not be taken): newer than its own, or of its version and not the same (another shard or readiness, or told
	// more times than it has told it); and a node learns its incarnation from others only after a wipe
	for (int y = 0, k = 0; y < sim.layout.N && k < 8; y++)
		for (int x = 0; x < sim.layout.N && k < 8; x++) {
			if (x == y || !sim.running(x) || !sim.running(y) || !sim.nodes[x].protocol || !sim.nodes[y].protocol)
				continue;
			const DirectoryEntry &e = sim.nodes[y].protocol->directory()[x];
			const Node &p = *sim.nodes[x].protocol;
			if (e.version > p.assignment().version() ||
			    (e.version == p.assignment().version() && (e.shard != p.assignment().shard() || e.ready != p.assignment().ready() || e.counter > p.own_record().counter()))) {
				r.problems.push_back(std::format("node {} has a record of node {} of an earlier life ({:x}, told {} times; its own {:x}, {})",
					 y, x, e.version, e.counter, p.assignment().version(), p.own_record().counter()));
				k++;
			}
		}
	if (sim.incarnations_learnt && !sim.storages_wiped)
		r.problems.push_back("a node learnt its incarnation from others, no storage having been wiped");
	r.ok = r.problems.empty();
	r.done = t_done != 0;
	r.hash = sim.hash;
	r.t_end = sim.now / 1e9;
	r.delivered = sim.delivered;
	r.bytes = (double)sim.bytes;
	for (int n = 0; n < sim.layout.N; n++)
		if (sim.nodes[n].protocol) {
			r.prompts_held_most = std::max(r.prompts_held_most, sim.nodes[n].protocol->counts().prompts_held_most);
			if (sim.layout.stage(sim.layout.home(n)) == 0)	// by its home shard
				r.prompts_held_most_stage0 = std::max(r.prompts_held_most_stage0, sim.nodes[n].protocol->counts().prompts_held_most);
		}
	r.ended_broken = (int)oracle.ended_broken().size();
	r.moves = sim.moves();
	r.rows_remote = sim.rows_remote;
	r.refused = sim.refused();
	for (const auto &v : oracle.verdicts)
		r.why[v.why]++;
	// what the user saw of each request: each token when its requester had it, from when it sent the request; what its
	// coordinators did, all it had (SimulatedCluster::coordinator_tally)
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
		const std::vector<uint64_t> &seen = q->tokens().came_at();
		const uint64_t t0 = q->started();
		if (!seen.empty()) {
			r.first = std::max(r.first, (seen[0] - t0) / 1e9);
			r.total = std::max(r.total, (seen.back() - t0) / 1e9);
		}
		for (size_t t = 1; t < seen.size(); t++)
			r.pause = std::max(r.pause, (seen[t] - seen[t - 1]) / 1e9);
	}
	if (print) {
		if (!r.done)
			for (const std::string &s : oracle.waiting())
				std::println("  waiting: {}", s);
		for (const std::string &s : r.problems)
			std::println("  PROBLEM: {}", s);
		std::string cnt;
		for (const auto &[k, v] : sim.counts)
			cnt += " \"" + k + "\"=" + std::to_string(v);
		std::println("counts:{}", cnt);
		static const char *names[] = { "request", "value", "pull", "record", "poll", "assign", "kv_cache_ask", "kv_cache", "relay", "checkpoint" };
		std::string kinds;
		for (const auto &[k, v] : sim.by_kind)
			kinds += std::string(" ") + (k >= 100 && k < 110 ? names[k - 100] : "?") + "=" + std::to_string(v);
		std::println("messages:{}", kinds);
		static const char *whys[] = { "periodic", "poll", "no", "refuse", "of", "versions", "versions2", "digest", "ready" };
		std::string recs;
		for (const auto &[k, v] : sim.records)
			recs += std::string(" ") + (k < 9 ? whys[k] : "?") + "=" + std::to_string(v.first) + "/" +
				std::to_string(v.second) + "B";
		std::println("records:{}", recs);
		std::println("directories: stale {:.3f}% on average, {:.3f}% at most (looked at {} times)",
		       sim.stale_looks ? 100 * sim.stale_sum / (double)sim.stale_looks : 0.0, 100 * sim.stale_most,
		       sim.stale_looks);
		std::string why;
		for (const auto &[k, v] : r.why)
			why += " \"" + k + "\"=" + std::to_string(v);
		// What is left at the end, as the simulation sees it: the nodes that take part (on, and not cut off from
		// every other endpoint for good; takes_part, as the end checks), the shards
		// none of them stores, the most shards one of them stores. The requests can be completed if and only if
		// there is a node for every shard, every shard is still stored, and a node that takes part holds the
		// tables of every stage that reads some (Layout::holds_tables: the simulation's stage 0 reads their rows).
		int alive = 0, unstored = 0;
		std::vector<char> held_by(sim.layout.G, 0);
		size_t most = 0;
		std::vector<char> has(sim.layout.S, 0);
		for (int n = 0; n < sim.layout.N; n++)
			if (sim.takes_part(n)) {
				alive++;
				for (int g : sim.layout.table_stages)
					held_by[g] = held_by[g] || sim.layout.holds_tables(n, g);
				most = std::max(most, sim.nodes[n].store.shards.size());
				for (int q : sim.nodes[n].store.shards)
					has[q] = 1;
			}
		for (int q = 0; q < sim.layout.S; q++)
			unstored += !has[q];
		bool tables = true;
		for (int g : sim.layout.table_stages)
			tables = tables && held_by[g];
		// anything wrong, whether or not the run completed: a line logged WRONG, a token a requester or a coordinator
		// has that is not the reference's
		int wrong = (int)sim.wrong.size();
		auto count_wrong = [&](uint32_t k, const std::vector<int32_t> &out) {
			const auto &ref = sim.refs.at(k).tokens;
			for (size_t i = 0; i < out.size(); i++)
				wrong += i >= ref.size() || out[i] != ref[i];
		};
		for (const auto &q : sim.requesters)
			if (q.r)
				count_wrong(q.r->request_id, q.r->tokens().out());
		for (const Coordinator *c : sim.all_coordinators())
			count_wrong(c->request_id, c->tokens().out());
		// the most bytes of values a node's protocol kept at one time: of all its requests, of one
		uint64_t held = 0, held1 = 0;
		NodeCounts cs;	// what the protocols at the end sent of values and pulled (node.h)
		for (int n = 0; n < sim.layout.N; n++)
			if (const Node *k = sim.nodes[n].protocol.get()) {
				held = std::max(held, k->counts().held_most), held1 = std::max(held1, k->counts().held_most_request);
				cs.pushed += k->counts().pushed, cs.pushed_late += k->counts().pushed_late;
				cs.answered += k->counts().answered, cs.pulls += k->counts().pulls, cs.said_no += k->counts().said_no;
				cs.asked += k->counts().asked, cs.pulled_pieces += k->counts().pulled_pieces, cs.repaired += k->counts().repaired;
				cs.pieces_again += k->counts().pieces_again;
				cs.shown_late += k->counts().shown_late, cs.answered_bytes += k->counts().answered_bytes;
				cs.partials_whole_bytes += k->counts().partials_whole_bytes;
				cs.allreduce_in_bytes += k->counts().allreduce_in_bytes, cs.allreduce_sums += k->counts().allreduce_sums;
				cs.pieces_taken += k->counts().pieces_taken, cs.pieces_not_taken += k->counts().pieces_not_taken;
				cs.asked_say += k->counts().asked_say, cs.catch_ups += k->counts().catch_ups;
				cs.promises_fulfilled += k->counts().promises_fulfilled, cs.missing_by_order += k->counts().missing_by_order;
				cs.checkpoints_pushed_bytes += k->counts().checkpoints_pushed_bytes;
				cs.checkpoints_answered_bytes += k->counts().checkpoints_answered_bytes;
				cs.kv_caches_given_bytes += k->counts().kv_caches_given_bytes, cs.repaired_bytes += k->counts().repaired_bytes;
				cs.bulk_asks += k->counts().bulk_asks;
			}
		// said only when there were any: the pieces the nodes took and those that came for a value no longer taken;
		// the names asked only to say; the times a node began catching up; the nodes told of a value made that they
		// asked about before; the values pulled as missing by what came after them from their senders, the missing timeout not passed
		std::string waits;
		if (cs.pieces_not_taken)
			waits += " taken=" + std::to_string(cs.pieces_taken) + " not_taken=" + std::to_string(cs.pieces_not_taken);
		if (cs.asked_say)
			waits += " asked_say=" + std::to_string(cs.asked_say);
		if (cs.catch_ups)
			waits += " catch_ups=" + std::to_string(cs.catch_ups);
		if (cs.promises_fulfilled)
			waits += " promised=" + std::to_string(cs.promises_fulfilled);
		if (cs.missing_by_order)
			waits += " by_order=" + std::to_string(cs.missing_by_order);
		// the bulk: checkpoints sent (to their storage locations and when asked), KV caches given, pieces given again by piece
		// or asked again, and how often a taker asked a checkpoint's or a KV cache's pieces
		if (cs.checkpoints_pushed_bytes || cs.checkpoints_answered_bytes || cs.kv_caches_given_bytes || cs.repaired_bytes) {
			waits += std::format(" checkpoints_mb={:.1f} kv_caches_mb={:.1f} repaired_mb={:.1f} bulk_asks={}",
				 (cs.checkpoints_pushed_bytes + cs.checkpoints_answered_bytes) / 1e6, cs.kv_caches_given_bytes / 1e6,
				 cs.repaired_bytes / 1e6, cs.bulk_asks);
		}
		std::string storage;	// fetches cut, the storage's checkpoints, what no coordinator was sent: said only when there were any
		if (sim.net.fetches_cut || sim.checkpoints_lost || sim.checkpoints_refused || sim.read_back_ns) {
			storage = std::format(" fetches_cut={} checkpoints_lost={} checkpoints_refused={} read_back_s={:.3f}",
				 sim.net.fetches_cut, sim.checkpoints_lost,
				 sim.checkpoints_refused, sim.read_back_ns / 1e9);
		}
		if (sim.storage_waited_ns)	// the storages' pieces, waiting for others'
			storage += std::format(" storage_waited_s={:.3f}", sim.storage_waited_ns / 1e9);
		if (sim.rows_remote || sim.rows_none)	// steps of stage 0 whose rows came from another node, or from none
			storage += " rows_remote=" + std::to_string(sim.rows_remote) + " rows_none=" + std::to_string(sim.rows_none);
		if (sim.net.to_unknown)	// what nodes could not send a requester whose address they had not learnt
			storage += " to_unknown=" + std::to_string(sim.net.to_unknown);
		if (sim.storages_wiped) {
			uint64_t told = 0;
			for (int n = 0; n < sim.layout.N; n++)
				if (const Node *k = sim.nodes[n].protocol.get())
					told += k->counts().told_older;
			storage += " wiped=" + std::to_string(sim.storages_wiped) + " learnt=" + std::to_string(sim.incarnations_learnt) +
				   " told_older=" + std::to_string(told);
		}
		std::println("simulation-result: ok={:d} seed={} nodes={} shards={} requests={} done={:d} t_end={:.3f} first={:.3f} total={:.3f} pause={:.3f} "
		       "coordinators={} recomputations={} assigns={} moves={} refused={} delivered={} dropped={} mbytes={:.1f} events={} hash={:016x} "
		       "alive={} unstored={} possible={:d} most_stored={} wrong={} held_mb={:.2f} held_request_mb={:.2f} prompts_held_most={} prompts_held_most_stage0={} "
		       "forgotten_answers={} mem_mb={:.1f} pushed={} pushed_late={} answered={} pulls={} said_no={} asked={} "
		       "by_piece={} repaired={} again={} shown_late={} answered_mb={:.1f} partials_whole_mb={:.1f} allreduce_in_kb={:.2f}{}{}{}",
		       r.ok, seed, sim.layout.N, sim.layout.S, o.requests, r.done, r.t_end, r.first, r.total, r.pause,
		       r.coordinators, r.recomputations, r.assigns, r.moves, r.refused,
		       sim.delivered, sim.net.dropped, sim.bytes / 1e6, sim.events(),
		       sim.hash, alive, unstored, alive >= sim.layout.S && unstored == 0 && tables, most, wrong, held / 1e6, held1 / 1e6,
		       r.prompts_held_most, r.prompts_held_most_stage0, sim.forgotten_answers, sim.mem_most, cs.pushed,
		       cs.pushed_late, cs.answered, cs.pulls,
		       cs.said_no, cs.asked, cs.pulled_pieces,
		       cs.repaired, cs.pieces_again, cs.shown_late, cs.answered_bytes / 1e6,
		       cs.partials_whole_bytes / 1e6, cs.allreduce_sums ? cs.allreduce_in_bytes / 1e3 / cs.allreduce_sums : 0.0,
		       waits, storage, why);
	}
	// the coordinators that have every token say so now, the nodes' KV caches looked at (--done-at-once: they
	// said so at once); within three and a half poll periods (the coordinator's next poll, and lost ones) of
	// when its word can have come (two trips, through a node), every node a coordinator gets to has let the
	// request go
	if (t_done) {
		sim.coordinator_simulation.hold_done = false;
		sim.run_until(sim.now + 3 * ms_ns(sim.set.poll_ms) + ms_ns(sim.set.poll_ms) / 2 + 2 * tm.trip);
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
