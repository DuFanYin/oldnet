// A run: its world built, run until it has settled, judged (World::verify), its line of results.
#include <algorithm>
#include <cstdio>

#include "swarm/drill/drill.h"

// The world of a run: its nodes, its clients, its faults on the queue, and everything that judges it.
// All of it here (D6): a counterfactual is this function again with the same seed, and must be the
// same run up to the moment it stops at.
std::unique_ptr<World> build(const Options &o, uint64_t seed, double *last_fault, bool *bad)
{
	Layout lay = ring_layout(o.G, o.P, o.G * o.P * o.R + o.spares, o.store, o.leaf);
	lay.set = o.set;
	lay.set.link_mbit = o.net.rate_mbit;	// M47: the core knows its link and the model's sizes
	lay.set.part_bytes = (int)o.fc.part_bytes;
	lay.set.hidden_bytes = (int)o.fc.hidden_bytes;
	auto w = std::make_unique<World>(lay, o.net, o.fc, seed);
	w->judge = o.judge;
	w->never_startover = o.no_startover;
	w->rebuild = [o, seed] { return build(o, seed); };
	if (!o.slow.empty()) {
		w->slow.assign(lay.N, 1.0);
		for (int n : o.slow)
			if (n >= 0 && n < lay.N)
				w->slow[n] = 3.0;
	}
	for (int k = 0; k < o.convs; k++) {
		std::vector<int32_t> prompt(o.prompt);
		for (int i = 0; i < o.prompt; i++)
			prompt[i] = (int32_t)(mix64(1000 + k, i) % (uint64_t)o.fc.vocab);
		w->add_client(k + 1, prompt, o.n_gen, 1.0 + k * o.stagger);
		if (k == 0 && o.delegate >= 0)
			w->add_client(1, prompt, o.n_gen, o.delegate, true);
		if (k == 0 && o.second >= 0)
			w->add_client(1, prompt, o.n_gen, o.second, false);
	}
	double last = 0;
	for (const std::string &f : o.faults)
		if (!schedule(*w, f, last) && bad)
			*bad = true;
	if (last_fault)
		*last_fault = last;
	return w;
}

Result run(const Options &o, uint64_t seed, bool print)
{
	Result r;
	double last = 0;
	bool bad = false;
	std::unique_ptr<World> wp = build(o, seed, &last, &bad);
	World &w = *wp;
	if (bad) {
		r.problems.push_back("bad fault spec");
		return r;
	}
	w.verbose = o.verbose && print;
	auto conv_done = [&](uint32_t k) {
		for (const auto &cl : w.clients)
			if (cl.c && cl.c->conv == k && cl.c->done())
				return true;
		return false;
	};
	uint64_t t_done = 0;
	w.run_until(ns(o.seconds), [&] {
		if (!t_done) {
			for (const auto &[k, ref] : w.refs)
				if (!conv_done(k))
					return false;
			t_done = w.now;
		}
		// the checks come when nothing has happened for a while: no fault, no step or share read ended on
		// any node, none being read (a seat filled after the conversations ended: its node is not ready
		// for gone_ms + a share's read, longer than the settling)
		for (int n = 0; n < w.lay.N; n++)
			if (w.alive(n) && w.nodes[n].fake.loading)
				return false;
		return w.now >= std::max({ t_done, w.last_fault, ns(last), w.last_work }) + ns(o.settle);
	});
	r.problems = w.verify();
	r.ok = r.problems.empty();
	r.done = t_done != 0;
	r.hash = w.hash;
	r.t_end = w.now / 1e9;
	r.delivered = w.delivered;
	for (int n = 0; n < w.lay.N; n++)
		if (w.nodes[n].core) {
			r.pre = std::max(r.pre, w.nodes[n].core->pre_most);
			if (w.lay.group(w.lay.home(n)) == 0)	// by its home seat
				r.pre0 = std::max(r.pre0, w.nodes[n].core->pre_most);
		}
	r.ended_broken = (int)w.ended_broken().size();
	r.moves = w.moves();
	r.refused = w.refused();
	for (const auto &v : w.verdicts)
		r.why[v.why]++;
	// what the user saw of each conversation: the client that had all its tokens first
	for (const auto &[k, ref] : w.refs) {
		const Client *best = nullptr;
		uint64_t t0 = UINT64_MAX;
		for (const auto &cl : w.clients)
			if (cl.c && cl.c->conv == k) {
				t0 = std::min(t0, cl.t_start);
				r.startovers += (int)cl.c->startovers.size();
				r.assigns += cl.c->assigns;
				r.rounds[k] = std::max(r.rounds[k], cl.c->round);
				if (!best || (cl.c->done() && (!best->done() || cl.c->tok_t.back() < best->tok_t.back())) ||
				    (!best->done() && !cl.c->done() && cl.c->out.size() > best->out.size()))
					best = cl.c.get();
			}
		if (!best)
			continue;
		r.tokens[k] = best->out;
		if (!best->tok_t.empty()) {
			r.first = std::max(r.first, (best->tok_t[0] - t0) / 1e9);
			r.total = std::max(r.total, (best->tok_t.back() - t0) / 1e9);
		}
		for (size_t t = 1; t < best->tok_t.size(); t++)
			r.pause = std::max(r.pause, (best->tok_t[t] - best->tok_t[t - 1]) / 1e9);
	}
	if (print) {
		if (!r.done)
			for (const std::string &s : w.waiting())
				printf("  waiting: %s\n", s.c_str());
		for (const std::string &s : r.problems)
			printf("  PROBLEM: %s\n", s.c_str());
		std::string cnt;
		for (const auto &[k, v] : w.counts)
			cnt += " \"" + k + "\"=" + std::to_string(v);
		printf("counts:%s\n", cnt.c_str());
		static const char *names[] = { "request", "value", "ask", "record", "poll", "assign", "snapreq", "snapshot", "relay", "save" };
		std::string kinds;
		for (const auto &[k, v] : w.by_kind)
			kinds += std::string(" ") + (k >= 100 && k < 110 ? names[k - 100] : "?") + "=" + std::to_string(v);
		printf("messages:%s\n", kinds.c_str());
		std::string why;
		for (const auto &[k, v] : r.why)
			why += " \"" + k + "\"=" + std::to_string(v);
		// What is left at the end, as the drill sees it: the nodes that are on, the seats whose share
		// no node that is on stores, the most shares one of them stores. The conversations can be
		// completed if and only if there is a node for every seat and every share is still stored.
		int alive = 0, unstored = 0;
		size_t most = 0;
		std::vector<char> has(w.lay.S, 0);
		for (int n = 0; n < w.lay.N; n++)
			if (w.nodes[n].power != Power::off) {
				alive++;
				most = std::max(most, w.stored[n].size());
				for (int q : w.stored[n])
					has[q] = 1;
			}
		for (int q = 0; q < w.lay.S; q++)
			unstored += !has[q];
		// anything wrong, whether or not the run completed: a line logged WRONG, a token a client
		// has that is not the reference's
		int wrong = (int)w.wrong.size();
		for (const auto &cl : w.clients)
			if (cl.c) {
				const auto &ref = w.refs.at(cl.c->conv).tokens;
				for (size_t i = 0; i < cl.c->out.size(); i++)
					wrong += i >= ref.size() || cl.c->out[i] != ref[i];
			}
		// the most bytes of values a node's core kept at one time: of all its conversations, of one
		uint64_t held = 0, held1 = 0;
		Core::Counts cs;	// what the cores at the end sent of values and asked (core.h)
		for (int n = 0; n < w.lay.N; n++)
			if (const Core *k = w.nodes[n].core.get()) {
				held = std::max(held, k->held_most), held1 = std::max(held1, k->held_most_conv);
				cs.pushed += k->counts.pushed, cs.pushed_extra += k->counts.pushed_extra;
				cs.answered += k->counts.answered, cs.asks += k->counts.asks, cs.said_no += k->counts.said_no;
			}
		printf("drill-result: ok=%d seed=%llu nodes=%d seats=%d convs=%d done=%d t_end=%.3f first=%.3f total=%.3f pause=%.3f "
		       "startovers=%d assigns=%llu moves=%llu refused=%llu delivered=%llu dropped=%llu mbytes=%.1f events=%llu hash=%016llx "
		       "alive=%d unstored=%d possible=%d most_stored=%zu wrong=%d held_mb=%.2f held_conv_mb=%.2f pre=%d pre0=%d "
		       "late_cbs=%llu mem_mb=%.1f pushed=%llu pushed_extra=%llu answered=%llu asks=%llu said_no=%llu%s\n",
		       r.ok, (unsigned long long)seed, w.lay.N, w.lay.S, o.convs, r.done, r.t_end, r.first, r.total, r.pause,
		       r.startovers, (unsigned long long)r.assigns, (unsigned long long)r.moves, (unsigned long long)r.refused,
		       (unsigned long long)w.delivered, (unsigned long long)w.dropped, w.bytes / 1e6, (unsigned long long)w.no,
		       (unsigned long long)w.hash, alive, unstored, alive >= w.lay.S && unstored == 0, most, wrong, held / 1e6, held1 / 1e6,
		       r.pre, r.pre0, (unsigned long long)w.late_cbs, w.mem_most, (unsigned long long)cs.pushed,
		       (unsigned long long)cs.pushed_extra, (unsigned long long)cs.answered, (unsigned long long)cs.asks,
		       (unsigned long long)cs.said_no, why.c_str());
	}
	return r;
}
