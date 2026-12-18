// A run: its simulation built, a judge attached, run until it has settled, judged (Judge::verify), its line of
// results.
#include <algorithm>
#include <cstdio>
#include <numeric>

#include "protocol/succession.h"
#include "simulator/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

// The simulation of a run: its nodes, its requesters, its faults on the queue (run attaches the judge). All of it
// here: a counterfactual is this function again with the same seed, and must be the same run up to the moment it
// stops at.
std::unique_ptr<World> build(const SimulateOptions &o, uint64_t seed, double *last_fault, bool *bad)
{
	const Layout lay = ring_layout(o.G, o.P, o.G * o.P * o.R + o.spares, o.store, o.domain_size);
	WorldConfig host = o.host;
	if (o.load_ms > 0)
		host.load_ms = o.load_ms;
	if (o.fetch_ms > 0)
		host.fetch_ms = o.fetch_ms;
	Link link;	// the protocol knows its link: its rate, two access links' delay, its core's costs
	link.mbit = o.net.rate_mbit;
	link.delay_ms = 2 * o.net.delay_ms;
	link.core_in_us = host.core_in_us;
	link.core_out_us = host.core_out_us;
	auto sim = std::make_unique<World>(lay, link, o.set, o.net, host, seed);
	sim->never_recompute = o.no_recompute;
	sim->hold_done = !o.done_at_once;
	if (!o.slow.empty()) {
		sim->slow.assign(lay.N, 1.0);
		for (int n : o.slow)
			if (n >= 0 && n < lay.N)
				sim->slow[n] = 3.0;
	}
	for (int k = 0; k < o.requests; k++) {
		std::vector<int32_t> prompt(o.prompt);
		for (int i = 0; i < o.prompt; i++)
			prompt[i] = (int32_t)(mix64(1000 + k, i) % (uint64_t)o.host.vocab);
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
// client's start, a chain broken recomputed (JudgeTimes::broken), one whole moving again (JudgeTimes::go_on), the requests
// computed once from their start (JudgeTimes::pass), and the settling
static uint64_t longest(const World &sim, double last, uint64_t settle)
{
	const Facts::JudgeTimes tm = Facts(sim).times();
	uint64_t t = s_ns(last);
	for (const auto &q : sim.requesters)
		t = std::max(t, q.t_start);
	return t + tm.broken + tm.go_on + tm.pass + settle;
}

RunResult run(const SimulateOptions &o, uint64_t seed, bool print)
{
	RunResult r;
	double last = 0;
	bool bad = false;
	std::unique_ptr<World> built = build(o, seed, &last, &bad);
	World &sim = *built;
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
			// what a trace's check (spec/integrated/trace.py) takes as the model's constants: the layout, the settings
			// the window and the checkpoints follow from, and each request's steps
			fprintf(trace.get(), "# seed %llu\n", (unsigned long long)seed);
			fprintf(trace.get(), "# layout G=%d P=%d N=%d\n", sim.lay.G, sim.lay.P, sim.lay.N);
			fprintf(trace.get(), "# settings steps_kept=%d chunks_kept=%d checkpoint_every=%d prompt_checkpoints=%d\n",
				sim.set.steps_kept, sim.set.chunks_kept, sim.set.checkpoint_every, (int)sim.set.prompt_checkpoints);
			for (const auto &[id, ref] : sim.refs) {
				fprintf(trace.get(), "# request req=%u prompt_steps=%d gen=%d steps=%d\n", id, ref.steps.M(), ref.n_gen,
					ref.last() + 1);
				std::vector<int> order(sim.lay.N);	// the nodes in the request's order of succession
				std::iota(order.begin(), order.end(), 0);
				std::sort(order.begin(), order.end(),
					  [id = id](int a, int b) { return protocol::succession_before(id, a, b); });
				std::string s;
				for (int n : order)
					s += (s.empty() ? "" : ",") + std::to_string(n);
				fprintf(trace.get(), "# order req=%u nodes=%s\n", id, s.c_str());
			}
		}
	}
	Judge judge(sim, o.judge, [o, seed] { return build(o, seed); });
	sim.watcher = &judge;
	auto request_done = [&](uint32_t k) {
		const Requester *q = sim.requester_of(k);
		return q && q->done();
	};
	const Facts::JudgeTimes tm = judge.times();
	const uint64_t settle = o.settle > 0 ? s_ns(o.settle) : tm.go_on;
	uint64_t t_done = 0;
	sim.run_until(o.seconds > 0 ? s_ns(o.seconds) : longest(sim, last, settle), [&] {
		if (!t_done) {
			for (const auto &[k, ref] : sim.refs)
				if (!request_done(k))
					return false;
			t_done = sim.now;
		}
		// the checks come when nothing has happened for the judge's time for a chain that can go on
		// (--settle: as given): no fault, no step or shard load ended on any node, none being read (a
		// shard assigned after the requests ended: its node is not ready for a shard's read)
		for (int n = 0; n < sim.lay.N; n++)
			if (sim.alive(n) && sim.nodes[n].compute.loading)
				return false;
		return sim.now >= std::max({ t_done, sim.last_fault, s_ns(last), sim.last_work }) + settle;
	});
	r.problems = judge.verify();
	// no node has a record of another of an earlier life of it (its storage wiped since: its records would
	// not be taken): newer than its own, or of its version and not the same (another shard or readiness, or told
	// more times than it has told it); and a node learns its incarnation from others only after a wipe
	for (int y = 0, k = 0; y < sim.lay.N && k < 8; y++)
		for (int x = 0; x < sim.lay.N && k < 8; x++) {
			if (x == y || !sim.running(x) || !sim.running(y) || !sim.nodes[x].protocol || !sim.nodes[y].protocol)
				continue;
			const DirectoryEntry &e = sim.nodes[y].protocol->directory()[x];
			const Node &p = *sim.nodes[x].protocol;
			if (e.version > p.membership().version() ||
			    (e.version == p.membership().version() && (e.shard != p.membership().shard() || e.ready != p.membership().ready() || e.counter > p.own_record().counter()))) {
				char b[200];
				snprintf(b, sizeof(b), "node %d has a record of node %d of an earlier life (%llx, told %u times; its own %llx, %u)",
					 y, x, (unsigned long long)e.version, e.counter, (unsigned long long)p.membership().version(), p.own_record().counter());
				r.problems.push_back(b);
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
	for (int n = 0; n < sim.lay.N; n++)
		if (sim.nodes[n].protocol) {
			r.prompts_held_most = std::max(r.prompts_held_most, sim.nodes[n].protocol->counts().prompts_held_most);
			if (sim.lay.stage(sim.lay.home(n)) == 0)	// by its home shard
				r.prompts_held_most_stage0 = std::max(r.prompts_held_most_stage0, sim.nodes[n].protocol->counts().prompts_held_most);
		}
	r.ended_broken = (int)judge.ended_broken().size();
	r.moves = sim.moves();
	r.rows_remote = sim.rows_remote;
	r.refused = sim.refused();
	for (const auto &v : judge.verdicts)
		r.why[v.why]++;
	// what the user saw of each request: each token when its requester had it, from when it sent the request; what its
	// clients did, all it had (World::client_tally)
	for (const auto &[k, ref] : sim.refs) {
		const World::ClientTally ct = sim.client_tally(k);
		r.recomputations += (int)ct.begun.size();
		r.assigns += ct.assigns;
		r.clients += ct.clients;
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
			for (const std::string &s : judge.waiting())
				printf("  waiting: %s\n", s.c_str());
		for (const std::string &s : r.problems)
			printf("  PROBLEM: %s\n", s.c_str());
		std::string cnt;
		for (const auto &[k, v] : sim.counts)
			cnt += " \"" + k + "\"=" + std::to_string(v);
		printf("counts:%s\n", cnt.c_str());
		static const char *names[] = { "request", "value", "pull", "record", "poll", "assign", "state_req", "state", "relay", "checkpoint" };
		std::string kinds;
		for (const auto &[k, v] : sim.by_kind)
			kinds += std::string(" ") + (k >= 100 && k < 110 ? names[k - 100] : "?") + "=" + std::to_string(v);
		printf("messages:%s\n", kinds.c_str());
		static const char *whys[] = { "periodic", "poll", "no", "refuse", "of", "versions", "versions2", "digest", "ready" };
		std::string recs;
		for (const auto &[k, v] : sim.records)
			recs += std::string(" ") + (k < 9 ? whys[k] : "?") + "=" + std::to_string(v.first) + "/" +
				std::to_string(v.second) + "B";
		printf("records:%s\n", recs.c_str());
		printf("directories: stale %.3f%% on average, %.3f%% at most (looked at %llu times)\n",
		       sim.stale_looks ? 100 * sim.stale_sum / (double)sim.stale_looks : 0.0, 100 * sim.stale_most,
		       (unsigned long long)sim.stale_looks);
		std::string why;
		for (const auto &[k, v] : r.why)
			why += " \"" + k + "\"=" + std::to_string(v);
		// What is left at the end, as the simulation sees it: the nodes that take part (on, and not cut off from
		// every other endpoint: a domain down for good is not left; takes_part, as the end checks), the shards
		// none of them stores, the most shards one of them stores. The requests can be completed if and only if
		// there is a node for every shard, every shard is still stored, and a node that takes part holds the
		// tables of every stage that reads some (Layout::holds_tables: the simulation's stage 0 reads their rows).
		int alive = 0, unstored = 0;
		std::vector<char> held_by(sim.lay.G, 0);
		size_t most = 0;
		std::vector<char> has(sim.lay.S, 0);
		for (int n = 0; n < sim.lay.N; n++)
			if (sim.takes_part(n)) {
				alive++;
				for (int g : sim.lay.table_stages)
					held_by[g] = held_by[g] || sim.lay.holds_tables(n, g);
				most = std::max(most, sim.nodes[n].store.shards.size());
				for (int q : sim.nodes[n].store.shards)
					has[q] = 1;
			}
		for (int q = 0; q < sim.lay.S; q++)
			unstored += !has[q];
		bool tables = true;
		for (int g : sim.lay.table_stages)
			tables = tables && held_by[g];
		// anything wrong, whether or not the run completed: a line logged WRONG, a token a requester or a client
		// has that is not the reference's
		int wrong = (int)sim.wrong.size();
		auto count_wrong = [&](uint32_t k, const std::vector<int32_t> &out) {
			const auto &ref = sim.refs.at(k).tokens;
			for (size_t i = 0; i < out.size(); i++)
				wrong += i >= ref.size() || out[i] != ref[i];
		};
		for (const auto &q : sim.requesters)
			if (q.r)
				count_wrong(q.r->req_id, q.r->tokens().out());
		for (const Client *c : sim.all_clients())
			count_wrong(c->req_id, c->tokens().out());
		// the most bytes of values a node's protocol kept at one time: of all its requests, of one
		uint64_t held = 0, held1 = 0;
		NodeCounts cs;	// what the protocols at the end sent of values and pulled (node.h)
		for (int n = 0; n < sim.lay.N; n++)
			if (const Node *k = sim.nodes[n].protocol.get()) {
				held = std::max(held, k->counts().held_most), held1 = std::max(held1, k->counts().held_most_request);
				cs.pushed += k->counts().pushed, cs.pushed_late += k->counts().pushed_late;
				cs.pushed_away += k->counts().pushed_away;
				cs.answered += k->counts().answered, cs.pulls += k->counts().pulls, cs.said_no += k->counts().said_no;
				cs.asked += k->counts().asked, cs.pulled_pieces += k->counts().pulled_pieces, cs.repaired += k->counts().repaired;
				cs.pieces_again += k->counts().pieces_again;
				cs.shown_late += k->counts().shown_late, cs.answered_bytes += k->counts().answered_bytes;
				cs.partials_whole_bytes += k->counts().partials_whole_bytes;
				cs.allreduce_in_bytes += k->counts().allreduce_in_bytes, cs.allreduce_sums += k->counts().allreduce_sums;
				cs.pieces_taken += k->counts().pieces_taken, cs.pieces_not_taken += k->counts().pieces_not_taken;
				cs.asked_say += k->counts().asked_say, cs.catch_ups += k->counts().catch_ups;
				cs.promises_kept += k->counts().promises_kept, cs.lost_by_order += k->counts().lost_by_order;
				cs.checkpoints_pushed_bytes += k->counts().checkpoints_pushed_bytes;
				cs.checkpoints_answered_bytes += k->counts().checkpoints_answered_bytes;
				cs.states_given_bytes += k->counts().states_given_bytes, cs.repaired_bytes += k->counts().repaired_bytes;
				cs.bulk_asks += k->counts().bulk_asks;
			}
		// said only when there were any: the pieces the nodes took and those that came for a value no longer taken;
		// the names asked only to say; the times a node began catching up; the nodes told of a value made that they
		// asked about before; the values pulled as lost by what came after them from their senders, the link not quiet
		std::string waits;
		if (cs.pieces_not_taken)
			waits += " taken=" + std::to_string(cs.pieces_taken) + " not_taken=" + std::to_string(cs.pieces_not_taken);
		if (cs.asked_say)
			waits += " asked_say=" + std::to_string(cs.asked_say);
		if (cs.catch_ups)
			waits += " catch_ups=" + std::to_string(cs.catch_ups);
		if (cs.promises_kept)
			waits += " promised=" + std::to_string(cs.promises_kept);
		if (cs.lost_by_order)
			waits += " by_order=" + std::to_string(cs.lost_by_order);
		// the bulk: checkpoints sent (to their storers and when asked), whole states given, pieces given again by piece
		// or asked again, and how often a taker asked a checkpoint's or a state's pieces
		if (cs.checkpoints_pushed_bytes || cs.checkpoints_answered_bytes || cs.states_given_bytes || cs.repaired_bytes) {
			char b[192];
			snprintf(b, sizeof(b), " checkpoints_mb=%.1f states_mb=%.1f repaired_mb=%.1f bulk_asks=%llu",
				 (cs.checkpoints_pushed_bytes + cs.checkpoints_answered_bytes) / 1e6, cs.states_given_bytes / 1e6,
				 cs.repaired_bytes / 1e6, (unsigned long long)cs.bulk_asks);
			waits += b;
		}
		std::string storage;	// fetches cut, the storage's checkpoints, what no client was sent: said only when there were any
		if (sim.net.fetches_cut || sim.checkpoints_lost || sim.checkpoints_refused || sim.read_back_ns) {
			char b[160];
			snprintf(b, sizeof(b), " fetches_cut=%llu checkpoints_lost=%llu checkpoints_refused=%llu read_back_s=%.3f",
				 (unsigned long long)sim.net.fetches_cut, (unsigned long long)sim.checkpoints_lost,
				 (unsigned long long)sim.checkpoints_refused, sim.read_back_ns / 1e9);
			storage = b;
		}
		if (sim.rows_remote || sim.rows_none)	// steps of stage 0 whose rows came from another node, or from none
			storage += " rows_remote=" + std::to_string(sim.rows_remote) + " rows_none=" + std::to_string(sim.rows_none);
		if (sim.net.to_unknown)	// what nodes could not send a requester whose address they had not learnt
			storage += " to_unknown=" + std::to_string(sim.net.to_unknown);
		if (sim.storages_wiped) {
			uint64_t told = 0;
			for (int n = 0; n < sim.lay.N; n++)
				if (const Node *k = sim.nodes[n].protocol.get())
					told += k->counts().told_older;
			storage += " wiped=" + std::to_string(sim.storages_wiped) + " learnt=" + std::to_string(sim.incarnations_learnt) +
				   " told_older=" + std::to_string(told);
		}
		printf("simulation-result: ok=%d seed=%llu nodes=%d shards=%d requests=%d done=%d t_end=%.3f first=%.3f total=%.3f pause=%.3f "
		       "clients=%llu recomputations=%d assigns=%llu moves=%llu refused=%llu delivered=%llu dropped=%llu mbytes=%.1f events=%llu hash=%016llx "
		       "alive=%d unstored=%d possible=%d most_stored=%zu wrong=%d held_mb=%.2f held_request_mb=%.2f prompts_held_most=%d prompts_held_most_stage0=%d "
		       "forgotten_answers=%llu mem_mb=%.1f pushed=%llu pushed_late=%llu answered=%llu pulls=%llu said_no=%llu asked=%llu "
		       "by_piece=%llu repaired=%llu again=%llu rule_l=%llu answered_mb=%.1f partials_whole_mb=%.1f allreduce_in_kb=%.2f%s%s%s%s\n",
		       r.ok, (unsigned long long)seed, sim.lay.N, sim.lay.S, o.requests, r.done, r.t_end, r.first, r.total, r.pause,
		       (unsigned long long)r.clients, r.recomputations, (unsigned long long)r.assigns, (unsigned long long)r.moves, (unsigned long long)r.refused,
		       (unsigned long long)sim.delivered, (unsigned long long)sim.net.dropped, sim.bytes / 1e6, (unsigned long long)sim.events(),
		       (unsigned long long)sim.hash, alive, unstored, alive >= sim.lay.S && unstored == 0 && tables, most, wrong, held / 1e6, held1 / 1e6,
		       r.prompts_held_most, r.prompts_held_most_stage0, (unsigned long long)sim.forgotten_answers, sim.mem_most, (unsigned long long)cs.pushed,
		       (unsigned long long)cs.pushed_late, (unsigned long long)cs.answered, (unsigned long long)cs.pulls,
		       (unsigned long long)cs.said_no, (unsigned long long)cs.asked, (unsigned long long)cs.pulled_pieces,
		       (unsigned long long)cs.repaired, (unsigned long long)cs.pieces_again, (unsigned long long)cs.shown_late, cs.answered_bytes / 1e6,
		       cs.partials_whole_bytes / 1e6, cs.allreduce_sums ? cs.allreduce_in_bytes / 1e3 / cs.allreduce_sums : 0.0,
		       cs.pushed_away ? (" pushed_away=" + std::to_string(cs.pushed_away)).c_str() : "", waits.c_str(), storage.c_str(), why.c_str());
	}
	// the clients that have every token say so now, the nodes' states looked at (--done-at-once: they
	// said so at once); within three and a half poll periods (the client's next poll, and lost ones) of
	// when its word can have come (two trips, through a node), every node a client gets to has let the
	// request go
	if (t_done) {
		sim.hold_done = false;
		sim.run_until(sim.now + 3 * ms_ns(sim.set.poll_ms) + ms_ns(sim.set.poll_ms) / 2 + 2 * tm.trip);
		for (const std::string &s : judge.let_go()) {
			r.problems.push_back(s);
			r.ok = false;
			if (print)
				printf("  PROBLEM: %s\n", s.c_str());
		}
	}
	return r;
}

}	// namespace simulator
