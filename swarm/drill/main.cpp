// swarm-drill: the protocol cores of a run of split layers in one process, a client, made-up compute,
// a made-up network, virtual time, faults (the design notes, section 3.4). The same seed gives
// the same run.
//
// usage: swarm-drill [--groups 14] [--P 16] [--copies 2] [--spares 0] [--store 5] [--leaf 32]
//                    [--requests 2] [--concurrency 1] [--n-gen 16] [--prompt 20] [--stall-ms 3000]
//                    [--seconds 120] [--seed 1] [--loss 0] [--step-ms 180] [--syncs 2]
//                    [--fault SPEC]... [--verbose] [--twice] [--other-seed S]
//   SPEC: kill:N@T (blackhole), reset:N@T (connections reset), stop:N@T1-T2, cut:N@T1-T2,
//         leaf:L@T1-T2, core@T1-T2, part:A-B@T1-T2 (nodes A..B on a side of their own),
//         sever:A-B|C-D@T1-T2 (nodes A..B and C..D cannot reach each other, both reach the rest),
//         flap:N@T1-T2/P (node N cut off for P seconds, back for P seconds, and so on),
//         killrand:F@T (a fraction F of the nodes at random, blackhole)
//   --twice: run again with the same seed: every event must be the same
//   --other-seed S: run again with seed S (other timing): the tokens must be the same
//   --settle S: seconds after the client is done before the checks (default 30)
//   --redundancy: also check that every seat has the layout's copies again
//   --suite faults|net: the single faults, the network's (one fault-free run first: every run must give
//                its tokens, end converged)
// Checks: every request gets its tokens; no core or compute logged WRONG; the members of a seat
// that end a sequence end it at the same position with the same state.
// Every run also prints one line of key=value pairs ("drill-result: ...") for lab/drill.py, which runs
// scenarios by seeds and tabulates them.
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "swarm/drill/world.h"

struct Options {
	int G = 14, P = 16, R = 2, spares = 0, store = 5, leaf = 32;
	int requests = 2, conc = 1, n_gen = 16, prompt = 20;
	double seconds = 120, loss = 0, stall_ms = 3000, settle = 30;
	bool redundancy = false;
	FakeConfig fc;
	uint64_t seed = 1, other = 0;
	std::vector<std::string> faults;
	bool verbose = false, twice = false, suite = false;
	std::string which;
};

static uint64_t ns(double s)
{
	return (uint64_t)(s * 1e9);
}

// "N@T" or "N@T1-T2" after the kind's "kind:"
static bool parse_span(const char *s, int &n, double &t1, double &t2)
{
	t2 = -1;
	return sscanf(s, "%d@%lf-%lf", &n, &t1, &t2) >= 2;
}

static void schedule(World &w, const std::string &f)
{
	int n = -1;
	double t1 = 0, t2 = -1;
	const char *s = f.c_str();
	bool ok = false;
	if (!strncmp(s, "kill:", 5) && (ok = parse_span(s + 5, n, t1, t2)))
		w.at(ns(t1), [&w, n] { w.power_off(n, false); });
	else if (!strncmp(s, "reset:", 6) && (ok = parse_span(s + 6, n, t1, t2)))
		w.at(ns(t1), [&w, n] { w.power_off(n, true); });
	else if (!strncmp(s, "stop:", 5) && (ok = parse_span(s + 5, n, t1, t2) && t2 > t1)) {
		w.at(ns(t1), [&w, n] { w.stop(n); });
		w.at(ns(t2), [&w, n] { w.resume(n); });
	} else if (!strncmp(s, "cut:", 4) && (ok = parse_span(s + 4, n, t1, t2) && t2 > t1)) {
		w.at(ns(t1), [&w, n] { w.set_cut(n, true); });
		w.at(ns(t2), [&w, n] { w.set_cut(n, false); });
	} else if (!strncmp(s, "leaf:", 5) && (ok = parse_span(s + 5, n, t1, t2) && t2 > t1)) {
		w.at(ns(t1), [&w, n] { w.set_leaf(n, true); });
		w.at(ns(t2), [&w, n] { w.set_leaf(n, false); });
	} else if (!strncmp(s, "core@", 5) && (ok = sscanf(s + 5, "%lf-%lf", &t1, &t2) == 2 && t2 > t1)) {
		w.at(ns(t1), [&w] { w.set_core(true); });
		w.at(ns(t2), [&w] { w.set_core(false); });
	} else if (!strncmp(s, "killrand:", 9)) {	// a fraction of the nodes at random (the seed's)
		double frac;
		if ((ok = sscanf(s + 9, "%lf@%lf", &frac, &t1) == 2 && frac > 0 && frac < 1)) {
			std::vector<int> all(w.lay.N);
			for (int i = 0; i < w.lay.N; i++)
				all[i] = i;
			const int k = (int)(frac * w.lay.N + 0.5);
			std::vector<int> pick;
			for (int i = 0; i < k; i++) {
				const size_t j = w.rng.next() % all.size();
				pick.push_back(all[j]);
				all.erase(all.begin() + j);
			}
			w.at(ns(t1), [&w, pick] {
				for (int x : pick)
					w.power_off(x, false);
			});
		}
	} else if (!strncmp(s, "flap:", 5)) {
		double period;
		if ((ok = sscanf(s + 5, "%d@%lf-%lf/%lf", &n, &t1, &t2, &period) == 4 && t2 > t1 && period > 0)) {
			bool cut = true;
			for (double t = t1; t < t2; t += period, cut = !cut)
				w.at(ns(t), [&w, n, cut] { w.set_cut(n, cut); });
			w.at(ns(t2), [&w, n] { w.set_cut(n, false); });
		}
	} else if (!strncmp(s, "sever:", 6)) {
		int a, b, x, y;
		if ((ok = sscanf(s + 6, "%d-%d|%d-%d@%lf-%lf", &a, &b, &x, &y, &t1, &t2) == 6 && t2 > t1)) {
			std::vector<int> sets(w.lay.N, 0);
			for (int i = a; i <= b && i < w.lay.N; i++)
				sets[i] = 1;
			for (int i = x; i <= y && i < w.lay.N; i++)
				sets[i] = 2;
			w.at(ns(t1), [&w, sets] { w.set_sever(sets); });
			w.at(ns(t2), [&w] { w.set_sever({}); });
		}
	} else if (!strncmp(s, "part:", 5)) {
		int a, b;
		if ((ok = sscanf(s + 5, "%d-%d@%lf-%lf", &a, &b, &t1, &t2) == 4 && t2 > t1)) {
			std::vector<int> sides(w.lay.N, 0);
			for (int i = a; i <= b && i < w.lay.N; i++)
				sides[i] = 1;
			w.at(ns(t1), [&w, sides] { w.set_part(sides); });
			w.at(ns(t2), [&w] { w.set_part({}); });
		}
	}
	if (!ok) {
		fprintf(stderr, "swarm-drill: fault %s?\n", s);
		exit(2);
	}
}

// the prompts: the same for every seed
static std::vector<std::vector<int32_t>> prompts(const Options &o)
{
	Rng r(4242);
	std::vector<std::vector<int32_t>> p(o.requests);
	for (auto &x : p)
		for (int i = 0; i < o.prompt; i++)
			x.push_back((int32_t)(r.next() % 248320));
	return p;
}

struct Result {
	bool done = false;
	double secs = 0, ms_per_token = 0, ttft_s = 0, longest_s = 0;
	std::vector<std::vector<int32_t>> tokens;
	uint64_t hash = 0, delivered = 0, dropped = 0, seed = 0;
	int wrong = 0, ends = 0, ends_bad = 0;
	std::vector<std::string> unconverged;
	std::vector<std::string> waiting;	// not done: where each sequence waits (World::waiting)
	std::map<std::string, int> counts;
};

static Result run(const Options &o, const Layout &lay, uint64_t seed, bool verbose,
		  const std::vector<std::string> &faults)
{
	NetConfig net;
	net.loss = o.loss;
	World w(lay, net, o.fc, seed);
	w.verbose = verbose;
	w.add_client(prompts(o), o.n_gen, o.conc, o.stall_ms);
	for (const std::string &f : faults)
		schedule(w, f);
	w.run_until(ns(o.seconds), [&w] { return w.client->stopped; });
	w.run_until(w.now + ns(o.settle));	// the ends reach every seat; repairs settle
	Result r;
	r.seed = seed;
	r.unconverged = w.converged(o.redundancy);
	r.counts = w.counts;
	if (!w.emptied.empty())
		r.counts["seats emptied"] = (int)w.emptied.size();
	r.done = w.client->all_done();
	if (!r.done)
		r.waiting = w.waiting();
	r.secs = w.now / 1e9;
	double tpot = 0, ttft = 0;
	int k = 0;
	for (const auto &q : w.client->reqs) {
		r.tokens.push_back(q.toks);
		for (size_t i = 1; i < q.at.size(); i++)
			r.longest_s = std::max(r.longest_s, (q.at[i] - q.at[i - 1]) / 1e9);
		if (!q.done && q.sent)		// not done: it waits since its last token
			r.longest_s = std::max(r.longest_s, (w.now - (q.at.empty() ? q.sent : q.at.back())) / 1e9);
		if (q.at.size() > 1) {
			tpot += (q.at.back() - q.at[0]) / 1e6 / (q.at.size() - 1);
			ttft += (q.at[0] - q.sent) / 1e9;
			k++;
		}
	}
	r.ms_per_token = k ? tpot / k : 0;
	r.ttft_s = k ? ttft / k : 0;
	r.hash = w.hash;
	r.delivered = w.delivered;
	r.dropped = w.dropped;
	r.wrong = (int)w.wrong.size();
	for (int i = 0; i < r.wrong && i < 5; i++)
		printf("  %s\n", w.wrong[i].c_str());
	// the members of a seat that end a sequence at its end: the same state, bit for bit. A member
	// that hears of the end while behind (it was cut off; the steps it missed are kept nowhere) has no
	// end state to agree on: counted apart, and without faults there is none.
	int behind = 0;
	for (const auto &[key, v] : w.endings) {
		std::map<std::pair<int, int32_t>, uint64_t> by_seat;	// (seat, where): the state there
		for (const World::Ending &e : v) {
			r.ends++;
			auto [it, fresh] = by_seat.insert({ { e.seat, e.at }, e.hash });
			const bool short_of = e.at < e.want;
			bool bad = e.at > e.want || (!fresh && it->second != e.hash) || (short_of && faults.empty());
			behind += short_of;
			if (bad && r.ends_bad++ < 5)
				printf("  sequence %u round %llu: node %d (seat %d) ends at %d of %d, state %016llx\n", key.first,
				       (unsigned long long)key.second, e.node, e.seat, e.at, e.want, (unsigned long long)e.hash);
		}
	}
	if (behind)
		r.counts["ends behind"] = behind;
	return r;
}

static std::string counts_of(const Result &r)
{
	std::string c;
	for (const auto &[k, v] : r.counts)
		c += (c.empty() ? "" : ", ") + k + " " + std::to_string(v);
	return c.empty() ? "no recoveries" : c;
}

// "computed again" -> computed_again: a key of the result line
static std::string key_of(const std::string &k)
{
	std::string key;
	for (char ch : k)
		if (isalpha((unsigned char)ch))
			key += ch;
		else if (!key.empty() && key.back() != '_')
			key += '_';
	while (!key.empty() && key.back() == '_')
		key.pop_back();
	return key;
}

static void report(const char *what, const Result &r, const Options &o)
{
	printf("drill: %s: %s in %.1f s; first token %.2f s, then %.1f ms per token, longest pause %.2f s; %llu "
	       "messages, %llu dropped; %d seat ends, %d not agreeing; %d wrong; %zu not converged; %s; events %016llx\n",
	       what, r.done ? "every request done" : "NOT DONE", r.secs, r.ttft_s, r.ms_per_token, r.longest_s,
	       (unsigned long long)r.delivered, (unsigned long long)r.dropped, r.ends, r.ends_bad, r.wrong,
	       r.unconverged.size(), counts_of(r).c_str(), (unsigned long long)r.hash);
	for (size_t i = 0; i < r.unconverged.size() && i < 5; i++)
		printf("  %s\n", r.unconverged[i].c_str());
	for (const std::string &l : r.waiting)
		printf("  %s\n", l.c_str());
	// the same for a program to read (lab/drill.py)
	uint64_t th = 1469598103934665603ULL;	// of the tokens every request got (FNV-1a)
	for (const auto &q : r.tokens) {
		for (int32_t t : q)
			th = (th ^ (uint32_t)t) * 1099511628211ULL;
		th = (th ^ 0xffffffffu) * 1099511628211ULL;
	}
	printf("drill-result: what=%s seed=%llu done=%d tokens=%016llx wrong=%d ends=%d ends_bad=%d unconverged=%zu "
	       "secs=%.1f ttft_s=%.2f ms_per_token=%.1f pause_s=%.2f messages=%llu dropped=%llu",
	       key_of(what).c_str(), (unsigned long long)r.seed, r.done, (unsigned long long)th, r.wrong, r.ends,
	       r.ends_bad, r.unconverged.size(), r.secs, r.ttft_s, r.ms_per_token, r.longest_s,
	       (unsigned long long)r.delivered, (unsigned long long)r.dropped);
	for (const auto &[k, v] : r.counts)
		printf(" %s=%d", key_of(k).c_str(), v);
	printf("\n");
	(void)o;
}

// the single faults (configs/scenarios/faults/ for the node processes), on the layout given: name,
// faults, whether a recovery is expected (stop-short: none)
struct Scenario {
	const char *name;
	std::vector<std::string> faults;
	bool recovers;
};

static std::vector<Scenario> fault_suite(const Layout &lay)
{
	const int S = lay.S, last = S - 1, g0 = 5, mid = lay.P * (lay.G() / 2) + 3;
	auto n = [](int x) { return std::to_string(x); };
	return {
		{ "none", {}, false },
		{ "kill-last", { "kill:" + n(last) + "@20" }, true },
		{ "kill-group0", { "kill:" + n(g0) + "@20" }, true },
		{ "kill-owner", { "kill:0@20" }, true },
		{ "kill-copy", { "kill:" + n(S + mid) + "@20" }, true },
		{ "kill-prefill", { "kill:" + n(mid) + "@2.5" }, true },
		{ "kill-two", { "kill:" + n(mid) + "@20", "kill:" + n(mid + 1) + "@26" }, true },
		{ "reset", { "reset:" + n(mid) + "@20" }, true },
		{ "lose-seat", { "kill:" + n(mid) + "@20", "kill:" + n(S + mid) + "@20" }, true },
		{ "lose-owner", { "kill:0@20", "kill:" + n(S) + "@20" }, true },
		{ "cut-heal", { "cut:" + n(mid) + "@20-25" }, true },
		{ "cut-primary", { "cut:" + n(mid) + "@20-200" }, true },
		{ "stop-long", { "stop:" + n(mid) + "@20-22" }, true },
		{ "stop-short", { "stop:" + n(mid) + "@20-20.2" }, false },
	};
}

// the network's faults (configs/scenarios/net/ for 32 emulated nodes), on access switches of
// --leaf nodes; recovers: -1 either way
struct NetScenario {
	const char *name;
	std::vector<std::string> faults;
	int recovers;
};

static std::vector<NetScenario> net_suite(const Layout &lay)
{
	const int half = lay.N / 2, mid = lay.P * (lay.G() / 2) + 3;
	auto n = [](int x) { return std::to_string(x); };
	const std::string halves = "part:" + n(half) + "-" + n(lay.N - 1);
	// two access switches' nodes that cannot reach each other, while both reach every other node
	const std::string two = "sever:32-63|64-95";
	std::vector<NetScenario> v = {
		{ "core-2s", { "core@20-22" }, 0 },
		{ "core-10s", { "core@20-30" }, -1 },
		{ "leaf-5s", { "leaf:3@20-25" }, -1 },
		{ "leaf-killed", {}, 1 },
		{ "half-5s", { halves + "@20-25" }, -1 },
		{ "half-60s", { halves + "@20-80" }, -1 },	// long enough for both sides to claim and read
		{ "sever-5s", { two + "@20-25" }, -1 },
		{ "sever-60s", { two + "@20-80" }, -1 },
		{ "flap", { "flap:" + n(mid) + "@20-40/1" }, -1 },
	};
	for (int i = 3 * 32; i < 4 * 32 && i < lay.N; i++)
		v[3].faults.push_back("kill:" + n(i) + "@20");
	return v;
}

static bool suite(const Options &o, const Layout &lay)
{
	const Result ref = run(o, lay, o.seed, false, {});
	report("reference", ref, o);
	bool all = ref.done && ref.wrong == 0;
	int passed = 0, total = 0;
	std::vector<NetScenario> list;
	if (o.which == "faults")
		for (const Scenario &f : fault_suite(lay))
			list.push_back(NetScenario{ f.name, f.faults, f.recovers ? 1 : 0 });
	else
		list = net_suite(lay);
	for (const NetScenario &sc : list) {
		const Result r = run(o, lay, o.seed, false, sc.faults);
		const bool recovered = r.counts.count("takes over") || r.counts.count("drops a copy") ||
				       r.counts.count("claims:") || r.counts.count("primary -> copy");
		const bool ok = r.done && r.tokens == ref.tokens && r.wrong == 0 && r.ends_bad == 0 &&
				r.unconverged.empty() && (sc.recovers < 0 || recovered == (sc.recovers > 0));
		total++;
		passed += ok;
		all = all && ok;
		printf("%-13s %s  longest pause %6.2f s  %s\n", sc.name, ok ? "PASS" : "FAIL", r.longest_s,
		       counts_of(r).c_str());
		if (!ok) {
			printf("    done %d, tokens %s, wrong %d, ends not agreeing %d, not converged %zu, recovered %d (expected %d)\n",
			       r.done, r.tokens == ref.tokens ? "the same" : "DIFFERENT", r.wrong, r.ends_bad, r.unconverged.size(),
			       recovered, sc.recovers);
			for (size_t i = 0; i < r.unconverged.size() && i < 3; i++)
				printf("    %s\n", r.unconverged[i].c_str());
			for (const std::string &l : r.waiting)
				printf("    %s\n", l.c_str());
		}
	}
	printf("drill: %s: %d of %d passed\n", o.which.c_str(), passed, total);
	return all;
}

int main(int argc, char **argv)
{
	Options o;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		auto val = [&] {
			if (i + 1 >= argc) {
				fprintf(stderr, "swarm-drill: %s needs a value\n", a.c_str());
				exit(2);
			}
			return argv[++i];
		};
		if (a == "--groups") o.G = atoi(val());
		else if (a == "--P") o.P = atoi(val());
		else if (a == "--copies") o.R = atoi(val());
		else if (a == "--spares") o.spares = atoi(val());
		else if (a == "--store") o.store = atoi(val());
		else if (a == "--leaf") o.leaf = atoi(val());
		else if (a == "--requests") o.requests = atoi(val());
		else if (a == "--concurrency") o.conc = atoi(val());
		else if (a == "--n-gen") o.n_gen = atoi(val());
		else if (a == "--prompt") o.prompt = atoi(val());
		else if (a == "--stall-ms") o.stall_ms = atof(val());
		else if (a == "--seconds") o.seconds = atof(val());
		else if (a == "--seed") o.seed = strtoull(val(), nullptr, 10);
		else if (a == "--other-seed") o.other = strtoull(val(), nullptr, 10);
		else if (a == "--loss") o.loss = atof(val());
		else if (a == "--settle") o.settle = atof(val());
		else if (a == "--redundancy") o.redundancy = true;
		else if (a == "--step-ms") o.fc.step_ms = atof(val());
		else if (a == "--syncs") o.fc.syncs = atoi(val());
		else if (a == "--fault") o.faults.push_back(val());
		else if (a == "--verbose") o.verbose = true;
		else if (a == "--twice") o.twice = true;
		else if (a == "--suite") {
			o.suite = true;
			o.which = val();
		}
		else {
			fprintf(stderr, "swarm-drill: %s?\n", a.c_str());
			return 2;
		}
	}
	const Layout lay = split_layout(o.G, o.P, o.R, o.spares, o.store, o.leaf);
	printf("drill: %d seats (%d x %d), %d nodes (%d copies, %d spares, %d shares stored each), %d requests of %d "
	       "tokens, seed %llu\n", lay.S, o.G, o.P, lay.N, o.R, o.spares, o.store, o.requests, o.n_gen,
	       (unsigned long long)o.seed);
	if (o.suite)
		return suite(o, lay) ? 0 : 1;
	const Result r = run(o, lay, o.seed, o.verbose, o.faults);
	report("this seed", r, o);
	bool ok = r.done && r.wrong == 0 && r.ends_bad == 0 && r.unconverged.empty();
	if (o.twice) {
		const Result r2 = run(o, lay, o.seed, false, o.faults);
		const bool same = r2.hash == r.hash && r2.delivered == r.delivered;
		printf("drill: the same seed again: %s\n", same ? "every event the same" : "DIFFERENT");
		ok = ok && same;
	}
	if (o.other) {
		const Result r3 = run(o, lay, o.other, false, o.faults);
		report("other seed", r3, o);
		const bool same = r3.tokens == r.tokens && r3.done;
		printf("drill: seed %llu: %s\n", (unsigned long long)o.other,
		       same ? "the same tokens" : "DIFFERENT TOKENS");
		ok = ok && same && r3.wrong == 0 && r3.ends_bad == 0;
	}
	printf("drill: %s\n", ok ? "PASS" : "FAIL");
	return ok ? 0 : 1;
}
