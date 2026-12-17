// Runs with faults drawn from the seed (--random N; docs/simulation.md). Predicted before any run: every
// request done; no recomputation that was not needed; no node left behind; no assignment that took a
// shard's last usable state away.
//
// Each seed also draws the run's switches (datagrams doubled and late, the compute side's answers
// late and stale ones coming back, a memory bound, access switches) and the three more kinds of fault
// (nodes stopped, a switch down, nodes killed at random), unless the option is given: then it holds for
// every seed.
#include <algorithm>
#include <cstdio>

#include "protocol/succession.h"
#include "simulator/runs/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

SimulateOptions drawn(const SimulateOptions &base, int seed)
{
	SimulateOptions o = base;
	auto given = [&](const char *k) { return base.given.count(k) > 0; };
	if (!given("stages"))	// the small shape unless one is given
		o.G = 3;
	if (!given("P"))
		o.P = 3;
	if (!given("replicas"))
		o.R = 2;
	if (!given("spares"))
		o.spares = 4;
	o.seed = (uint64_t)seed;
	if (!given("n-gen"))
		o.n_gen = base.longer ? 160 : 40;
	if ((base.prefill || base.chunks) && !given("prompt"))
		o.prompt = 256;
	if (base.chunks && !given("set chunk_len"))	// a value of a chunk: tens of pieces (hidden of 64 tokens)
		o.set.chunk_len = 64;
	const int S = o.G * o.P, N = S * o.R + o.spares;
	Rng rng((uint64_t)seed + 7777);		// the faults: kills, restarts, cuts
	Rng sw(mix64((uint64_t)seed, 0x7377));	// the switches and the three more kinds of fault
	auto uni = [](Rng &r, double a, double b) { return a + (b - a) * r.uniform(); };
	auto pick = [&](int n) { return (int)(rng.next() % (uint64_t)n); };
	auto sample = [&](std::vector<int> from, int k) {
		std::vector<int> out;
		while (k-- > 0 && !from.empty()) {
			const int i = pick((int)from.size());
			out.push_back(from[i]);
			from.erase(from.begin() + i);
		}
		return out;
	};
	auto list = [](const std::vector<int> &v) {
		std::string s;
		for (int x : v)
			s += (s.empty() ? "" : ",") + std::to_string(x);
		return s;
	};
	auto span = [](double a, double b) {
		char buf[64];
		snprintf(buf, sizeof(buf), "@%.3f-%.3f", a, b);
		return std::string(buf);
	};
	std::vector<int> every(N);
	for (int i = 0; i < N; i++)
		every[i] = i;
	if (base.hard) {
		if (!given("loss"))
			o.net.loss = 0.05;
		if (!given("jitter"))
			o.net.jitter = 0.5;
		if (!given("slow"))
			o.slow = sample(every, 2);
	}
	// the switches
	const double p_dup = sw.uniform(), dup = uni(sw, 0.01, 0.1);
	if (!given("dup"))
		o.net.dup = p_dup < 0.3 ? dup : 0;
	const double p_late = sw.uniform(), late = uni(sw, 0.005, 0.03);
	if (!given("late"))
		o.net.late = p_late < 0.3 ? late : 0;
	const double p_lcb = sw.uniform(), lcb = uni(sw, 0.2, 1);
	if (!given("late-cb"))
		o.host.forgotten_answer = p_lcb < 0.5 ? lcb : 0;
	const double cb = uni(sw, 0, 5);
	if (!given("cb-ms"))
		o.host.cb_ms = cb;
	const double p_mem = sw.uniform();	// the node's 200 MiB: not with prompts of whole
						// chunks at once on a node unless only one is let in (prompts_at_once),
						// nor with chunks of 64 (a step of 64 tokens takes more)
	if (!given("mem-mb"))
		o.host.mem_mb = p_mem < 0.5 && !(base.prefill && o.set.prompts_at_once == 0) && !base.chunks ? 200 : 0;
	// domains (access switches with a core switch between them): of S nodes each (a replica of every shard), or of
	// P (a stage of a replica: its partial sums reach the stage's nodes of the other replicas one by one when the
	// shard has no pusher there)
	const double p_domain = sw.uniform();
	if (!given("domain-size"))
		o.domain_size = p_domain < 0.15 ? S : p_domain < 0.3 ? o.P : 0;
	const int domains = o.domain_size > 0 ? (N + o.domain_size - 1) / o.domain_size : 1;
	// now and then a slow storage (its checkpoints written seconds late, lost with their process, or
	// refused), else the given one (the device's); drawn apart, so that the draws above do not depend on it
	Rng st(mix64((uint64_t)seed, 0x7374));
	const double p_st = st.uniform(), mbs = uni(st, 0.2, 5);
	if (!given("storage-mbs") && p_st < 0.3)
		o.host.storage.mbs = mbs;
	// --chunks: half the seeds with datagrams lost, 0.5 to 3% of IP packets (drawn apart, as the storage)
	Rng ls(mix64((uint64_t)seed, 0x6c73));
	const double p_ls = ls.uniform(), loss = uni(ls, 0.005, 0.03);
	if (base.chunks && !given("loss"))
		o.net.loss = p_ls < 0.5 ? loss : 0;
	// half the seeds with every all-reduce that can go in slices in slices, whatever they save (the small shape's
	// would not: Node's allreduce_in_slices), so that their pushes, pulls and questions meet the faults too
	// (drawn apart, as the storage)
	Rng sc(mix64((uint64_t)seed, 0x7363));
	if (!given("set slices_save_ms") && sc.uniform() < 0.5)
		o.set.slices_save_ms = -1000;
	// half the seeds with partial sums whose first bytes are the node's own (its share of a value put together, as the
	// model's mixer's and FFN's inputs: 512 bytes of 8192 a token), so that what is sliced after them, and the sum put
	// together of them, meet the faults too (drawn apart, as the storage)
	Rng ow(mix64((uint64_t)seed, 0x6f77));
	if (!given("own-bytes") && ow.uniform() < 0.5)
		o.host.own_bytes = 512;

	// every shard has a node and a node for the client's role, and every shard a node that stores it, whichever
	// `unknown` more nodes go
	const Layout lay = ring_layout(o.G, o.P, N, o.store, o.domain_size);
	std::set<int> dead;
	int unknown = 0;		// nodes killed at random: which, not known here
	auto viable = [&](const std::set<int> &d, int more) {
		if (N - (int)d.size() - more < S + 1)
			return false;
		for (int q = 0; q < S; q++) {
			int stored = 0;
			for (int n = 0; n < N; n++)
				stored += !d.count(n) && lay.stores[n].count(q);
			if (stored <= more)
				return false;
		}
		return true;
	};
	// --deleg: the node that holds request 1's first client (the first in its order of those the layout spares: the
	// nodes from S on) cut off from everything for a while or for good; another takes its role over
	if (base.deleg && N > S + 1) {
		const int first = layout_first_client(lay, 1);
		const double t1 = uni(rng, 2, 25);
		char buf[96];
		std::set<int> d = dead;
		d.insert(first);
		if (rng.uniform() < 0.5 || !viable(d, 0))
			snprintf(buf, sizeof(buf), "cut:%d@%.3f-%.3f", first, t1, t1 + uni(rng, 1, 30));
		else {
			snprintf(buf, sizeof(buf), "cut:%d@%.3f", first, t1);
			dead = d;
		}
		o.faults.push_back(buf);
	}
	double t = base.prefill || base.chunks ? 0.5 : 3.0;
	const double t0 = t;
	// nodes killed at random, as many as cannot leave a shard without a node, or without a node that stores it, whichever they
	// are (drawn first: the kills drawn after are restarts)
	const bool p_rand = sw.uniform() < 0.2;
	int k_rand = 1 + (int)(sw.next() % 2);
	while (k_rand > 0 && !viable(dead, k_rand))
		k_rand--;
	if (p_rand && k_rand > 0)
		unknown = k_rand;
	const int n_faults = base.longer ? 3 + pick(7) : 1 + pick(3);
	for (int f = 0; f < n_faults; f++) {
		t += uni(rng, 0, base.longer ? 15 : 8);
		const int kind = pick(base.csever ? 6 : 4);	// 0, 1: kill; 2: partition; 3: severing; 4, 5: a requester's
		if (kind <= 1) {
			const std::vector<int> ks = sample(every, 1 + pick(N / 3));
			std::set<int> d = dead;
			d.insert(ks.begin(), ks.end());
			if (!viable(d, unknown))
				continue;
			const bool back = (base.hard && rng.uniform() < 0.5) || unknown > 0;
			const double t2 = t + uni(rng, 3, 20);
			for (int n : ks) {
				if (dead.count(n))
					continue;
				char buf[64];
				if (back)
					snprintf(buf, sizeof(buf), "%s:%d@%.3f-%.3f", base.wipes ? "wipe" : "restart", n, t, t2);
				else
					snprintf(buf, sizeof(buf), "kill:%d@%.3f", n, t);
				o.faults.push_back(buf);
			}
			if (!back)
				dead = d;
		} else if (kind == 2) {
			std::string a = list(sample(every, 2 + pick(N / 2 - 1)));
			if (o.requests > 1)	// several requesters can fall on either side
				for (int c = 0; c < o.requests; c++)
					if (rng.uniform() < 0.5)
						a += ",r" + std::to_string(c);
			o.faults.push_back("cut:" + a + span(t, t + uni(rng, 0.5, 25)));
		} else if (kind == 3) {
			const std::vector<int> a = sample(every, 1 + pick(4));
			std::vector<int> rest;
			for (int n : every)
				if (std::find(a.begin(), a.end(), n) == a.end())
					rest.push_back(n);
			const char *k = base.oneway && rng.uniform() < 0.5 ? "oneway:" : "cut:";
			o.faults.push_back(k + list(a) + "|" + list(sample(rest, 1 + pick(6))) + span(t, t + uni(rng, 0.5, 25)));
		} else {
			const std::string nodes_ = list(sample(every, 1 + pick(6))), cl = "r" + std::to_string(pick(o.requests));
			const int way = base.oneway ? pick(3) : 0;	// both ways; nodes to the requester; the requester to nodes
			o.faults.push_back((way == 0 ? "cut:" + nodes_ + "|" + cl : way == 1 ? "oneway:" + nodes_ + "|" + cl : "oneway:" + cl + "|" + nodes_) +
					   span(t, t + uni(rng, 0.5, 25)));
		}
	}
	// the three more kinds of fault, in the same span of time
	const double t_end = std::max(t, t0 + 5);
	if (sw.uniform() < 0.4) {		// nodes stopped (a process that does not run: its kernel takes its messages)
		const int k = 1 + (int)(sw.next() % 3);
		const double t1 = uni(sw, t0, t_end), t2 = t1 + uni(sw, 0.5, 20);
		for (int i = 0; i < k; i++) {
			char buf[64];
			snprintf(buf, sizeof(buf), "stop:%d@%.3f-%.3f", (int)(sw.next() % (uint64_t)N), t1, t2);
			o.faults.push_back(buf);
		}
	}
	if (sw.uniform() < 0.25) {		// a switch down: a domain's (its nodes), or the core (the requesters apart)
		const double t1 = uni(sw, t0, t_end), t2 = t1 + uni(sw, 0.5, 10);
		const bool core = domains == 1 || sw.uniform() < 0.5;
		const int d = (int)(sw.next() % (uint64_t)domains);
		std::string f = core ? std::string("core") + span(t1, t2) : "domain:" + std::to_string(d) + span(t1, t2);
		if (!core && sw.uniform() < 0.5) {	// for good, when the nodes left have every shard and its storage
			std::set<int> lost = dead;
			for (int n = 0; n < N; n++)
				if (lay.domain_of(n) == d)
					lost.insert(n);
			if (viable(lost, unknown)) {
				char buf[64];
				snprintf(buf, sizeof(buf), "domain:%d@%.3f", d, t1);
				f = buf;
			}
		}
		o.faults.push_back(f);
	}
	if (unknown > 0) {
		char buf[64];
		snprintf(buf, sizeof(buf), "killrand:%.6f@%.3f", (unknown - 0.25) / N, uni(sw, t0, t_end));
		o.faults.push_back(buf);
	}
	return o;
}

int random_runs(const SimulateOptions &base)
{
	if (base.given.count("fault")) {
		fprintf(stderr, "--random draws the faults itself, seed by seed\n");
		return 2;
	}
	int bad = 0, recomputations = 0, ended_broken = 0, total = 0, prompts_held_most = 0, prompts_held_most_stage0 = 0;
	uint64_t refused = 0, delivered = 0, moves = 0, redo = 0;
	int redo_runs = 0;
	double bytes = 0;
	std::map<std::string, int> why, on;
	std::vector<double> pauses, firsts;
	for (int seed = base.first; seed < base.first + base.random; seed++) {
		const SimulateOptions o = drawn(base, seed);
		for (const std::string &f : o.faults)
			on[f.substr(0, f.find_first_of(":@"))]++;
		on["dup"] += o.net.dup > 0;
		on["late"] += o.net.late > 0;
		on["late-cb"] += o.host.forgotten_answer > 0;
		on["mem-mb"] += o.host.mem_mb > 0;
		on["domains"] += o.domain_size > 0;
		on["storage-mbs"] += o.host.storage.mbs != base.host.storage.mbs;
		on["loss"] += o.net.loss > 0;
		on["slices"] += o.set.slices_save_ms < 0;
		on["own-bytes"] += o.host.own_bytes > 0;
		const RunResult r = run(o, o.seed, base.random == 1);	// one seed: shown in full
		total++;
		recomputations += r.recomputations;
		ended_broken += r.ended_broken > 0;
		moves = std::max(moves, r.moves);
		prompts_held_most = std::max(prompts_held_most, r.prompts_held_most);
		prompts_held_most_stage0 = std::max(prompts_held_most_stage0, r.prompts_held_most_stage0);
		refused += r.refused;
		delivered += r.delivered;
		bytes += r.bytes;
		for (const auto &[k, n] : r.why)
			why[k] += n;
		if (r.done) {
			pauses.push_back(r.pause);
			firsts.push_back(r.first);
		}
		redo += r.redo;
		redo_runs += r.redo > 0;
		if (base.each && (r.recomputations || r.pause >= 10 || r.redo)) {	// which seeds have which recomputations, long
			std::string w;							// pauses, steps made again
			for (const auto &[k, n] : r.why)
				w += " " + std::to_string(n) + " x \"" + k + "\"";
			if (r.redo)
				w += "; steps made again " + std::to_string(r.redo);
			printf("  seed %d: pause %.1f s, recomputations %d, their shards:%s\n", seed, r.pause, r.recomputations, w.c_str());
		}
		if (!r.ok) {
			bad++;
			if (bad <= 12) {
				std::string f;
				for (const std::string &s : o.faults)
					f += " --fault " + s;
				for (int n : o.slow)
					f += " --slow " + std::to_string(n);
				printf("  seed %d: done %d, recomputations %d (%s)%s\n", seed, r.done, r.recomputations, describe(o).c_str(), f.c_str());
				for (size_t i = 0; i < r.problems.size() && i < 4; i++)
					printf("      PROBLEM: %s\n", r.problems[i].c_str());
			}
		}
	}
	std::sort(pauses.begin(), pauses.end());
	std::sort(firsts.begin(), firsts.end());
	std::string w, sws;
	for (const auto &[k, n] : why)
		w += " " + std::to_string(n) + " x \"" + k + "\"";
	for (const auto &[k, n] : on)
		sws += " " + k + " " + std::to_string(n);
	printf("random faults, seeds %d - %d: %d of %d with a problem (not done, a recomputation or an assignment that should not have "
	       "been, a node left behind)\n", base.first, base.first + base.random - 1, bad, total);
	printf("  recomputations %d, their shards:%s\n", recomputations, w.empty() ? " none" : w.c_str());
	if (redo)	// the model's NoRedo (Judge::made)
		printf("  steps a node made again with no fault in between %llu, in %d runs\n", (unsigned long long)redo, redo_runs);
	if (!pauses.empty()) {
		printf("  longest pause: median %.1f s, nine in ten under %.1f s, the most %.1f s\n", pauses[pauses.size() / 2],
		       pauses[pauses.size() * 9 / 10], pauses.back());
		printf("  the first token: median %.1f s, nine in ten before %.1f s, the latest %.1f s\n", firsts[firsts.size() / 2],
		       firsts[firsts.size() * 9 / 10], firsts.back());
	}
	printf("  messages a run %.0f thousand (a value's pieces each one), %.0f MB; ended with a shard without a usable state "
	       "(not computed again) %d; most moves in a run %llu; assignments not taken %llu\n", delivered / 1e3 / std::max(1, total),
	       bytes / 1e6 / std::max(1, total), ended_broken, (unsigned long long)moves, (unsigned long long)refused);
	printf("  the most requests a node had in their prompt at once %d, a node of stage 0 (by its home shard) %d\n", prompts_held_most, prompts_held_most_stage0);
	printf("  runs with each fault and switch:%s\n", sws.c_str());
	return bad ? 1 : 0;
}

}	// namespace simulator
