// swarm-drill2: the protocol cores of a run in one process, the conversations' clients, made-up
// compute, a made-up network, virtual time, faults (the design notes, sections 12 and 13).
// The same seed gives the same run.
//
// usage: swarm-drill2 [--groups 14] [--P 16] [--copies 2] [--spares 0] [--store 3] [--leaf 0]
//                     [--convs 1] [--stagger 2] [--n-gen 16] [--prompt 20] [--seg 64] [--k-seg 1]
//                     [--seconds 600] [--settle 15] [--seed 1] [--loss 0] [--step-ms 260] [--syncs 2]
//                     [--pushers 1] [--no-snapshot] [--no-relay] [--no-guard] [--cold] [--jitter 0]
//                     [--keep-lowest]  (an experiment: the lowest-numbered good node stays on a seat)
//                     [--save-every C]  (M45: saves at the prompt's last step and every C tokens)
//                     [--judge]  (M47: every start-over judged by the drill's own fixed point too, and every
//                     second: a chain broken without a start-over, a chain whole without progress)
//                     [--no-startover] [--no-ask]  (broken clients, a broken core: the judge must say so)
//                     [--queue]  (M47: messages queue on every node's link up and link down)
//                     [--dup P] [--late P] [--late-s 5]  (M47: datagrams delivered twice; up to 5 s late)
//                     [--late-cb P]  (M47: a step forgotten still calls back, its data wrong)
//                     [--mem-mb M]  (M47: a node over M MiB of memory, as section 11.1 counts it, goes off)
//                     [--tiny-states]  (a snapshot or save of 8 bytes, as before M47; else its real size)
//                     [--push-all] [--relay-heard]  (M47 off, to compare: push to every node of the
//                                  directory; ask through others by any message heard)
//                     [--n-pre N]  (M46: conversations a node of group 0 has in their prompt at once)
//                     [--hold] [--blind]  (a broken compute side, broken clients: the checks must say so)
//                     [--ask-ms 1000] [--gone-ms 4000] [--K 16] [--W 16] [--slow N]...
//                     [--delegate T]  (a second client takes conversation 1 over at T seconds, with
//                                      the tokens the user has)
//                     [--second T]    (a second client of conversation 1 from T seconds on)
//                     [--fault SPEC]... [--verbose] [--twice] [--other-seed S]
//        swarm-drill2 --suite                     the model's scenarios, each with its prediction
//        swarm-drill2 --random N [--first SEED] [--hard] [--long] [--csever] [--deleg] [--prefill] [--each]
//                     [--oneway]  (M47: half the cuts drawn between two sets, two thirds of those
//                                  between nodes and a client, are one way)
//                                                 N runs with faults drawn from the seed (--each: a
//                                                 line for every seed that has a start-over)
//   SPEC: kill:N@T, restart:N@T1-T2 (off at T1, its process starts again at T2), stop:N@T1-T2,
//         oneway:SET|SET@T1-T2 (what the first set sends the second is lost; a connection between
//         them does not work, its acknowledgements lost),
//         cut:SET@T1-T2 (SET from everything else), cut:SET|SET@T1-T2 (the two sets from each other,
//         both reach the rest; no T2: for good), leaf:L@T1-T2, core@T1-T2,
//         killrand:F@T (a fraction F of the nodes), corrupt:N@T (node N's states changed: the checks
//         must say so)
//   SET: nodes and ranges of nodes, "c" for every client, "cI" for client I: 0-15,40,c
//   --twice: run again with the same seed: every event must be the same
//   --other-seed S: run again with seed S (other timing): the tokens must be the same
// Checks (World::verify): every conversation gets its tokens, the reference's; nothing logged WRONG;
// every seat ends with a ready node; every ready node ends with every conversation's state at its
// end, bit for bit the reference's; no start-over that was not needed (World::on_startover); no
// assignment that took a seat's last usable state away. One line of key=value pairs
// ("drill-result: ...") a run.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "swarm/drill2/world.h"

struct Options {
	int G = 14, P = 16, R = 2, spares = 0, store = 3, leaf = 0;
	int convs = 1, n_gen = 16, prompt = 20;
	double stagger = 2, seconds = 600, settle = 15, delegate = -1, second = -1;
	Settings set;
	NetConfig net;
	FakeConfig fc;
	uint64_t seed = 1, other = 0;
	std::vector<std::string> faults;
	std::vector<int> slow;
	bool verbose = false, twice = false, suite = false, shape = false, each = false, judge = false, no_startover = false;
	int random = 0, first = 0;
	bool hard = false, longer = false, csever = false, deleg = false, prefill = false;
	bool oneway = false;		// M47: half the cuts between two sets drawn are one way
};

struct Result {
	bool ok = false, done = false;
	std::vector<std::string> problems;
	std::map<uint32_t, std::vector<int32_t>> tokens;
	std::map<uint32_t, uint64_t> rounds;
	std::map<std::string, int> why;		// the start-overs' seats, by verdict
	double first = 0, total = 0, pause = 0, t_end = 0;
	int startovers = 0, moves = 0, moved_last = 0, ended_broken = 0;
	int pre = 0, pre0 = 0;		// M46: the most conversations a node had in their prompt at once; of group 0
	uint64_t assigns = 0, refused = 0, delivered = 0, hash = 0;
};

static uint64_t ns(double s)
{
	return (uint64_t)(s * 1e9);
}

static bool parse(Options &o, const std::vector<std::string> &args)
{
	for (size_t i = 0; i < args.size(); i++) {
		const std::string &a = args[i];
		auto num = [&]() { return i + 1 < args.size() ? atof(args[++i].c_str()) : 0.0; };
		if (a == "--groups") o.G = (int)num(), o.shape = true;
		else if (a == "--P") o.P = (int)num(), o.shape = true;
		else if (a == "--copies") o.R = (int)num();
		else if (a == "--spares") o.spares = (int)num();
		else if (a == "--store") o.store = (int)num();
		else if (a == "--leaf") o.leaf = (int)num();
		else if (a == "--convs") o.convs = (int)num();
		else if (a == "--stagger") o.stagger = num();
		else if (a == "--n-gen") o.n_gen = (int)num();
		else if (a == "--prompt") o.prompt = (int)num();
		else if (a == "--seg") o.set.seg_len = (int)num();
		else if (a == "--k-seg") o.set.K_seg = (int)num();
		else if (a == "--seconds") o.seconds = num();
		else if (a == "--settle") o.settle = num();
		else if (a == "--seed") o.seed = (uint64_t)num();
		else if (a == "--other-seed") o.other = (uint64_t)num();
		else if (a == "--loss") o.net.loss = num();
		else if (a == "--queue") o.net.queue = true;
		else if (a == "--dup") o.net.dup = num();
		else if (a == "--late") o.net.late = num();
		else if (a == "--late-s") o.net.late_s = num();
		else if (a == "--late-cb") o.fc.late_cb = num();
		else if (a == "--mem-mb") o.fc.mem_mb = num();
		else if (a == "--tiny-states") o.fc.tiny = true;
		else if (a == "--push-all") o.set.push_there = false;
		else if (a == "--relay-heard") o.set.relay_direct = false;
		else if (a == "--step-ms") o.fc.step_ms = num();
		else if (a == "--syncs") o.fc.syncs = (int)num();
		else if (a == "--pushers") o.set.pushers = (int)num();
		else if (a == "--ask-ms") o.set.ask_ms = num();
		else if (a == "--gone-ms") o.set.gone_ms = num();
		else if (a == "--K") o.set.K = (int)num();
		else if (a == "--W") o.set.W = (int)num();
		else if (a == "--no-snapshot") o.set.snapshot = false;
		else if (a == "--no-relay") o.set.relay = false;
		else if (a == "--no-guard") o.set.guard = false;
		else if (a == "--keep-lowest") o.set.keep_far = false;
		else if (a == "--save-every") o.set.save_every = (int)num();
		else if (a == "--n-pre") o.set.n_pre = (int)num();
		else if (a == "--cold") o.fc.warm = false;
		else if (a == "--hold") o.fc.hold = true;
		else if (a == "--blind") o.fc.blind = true;
		else if (a == "--jitter") o.net.jitter = num();
		else if (a == "--slow") o.slow.push_back((int)num());
		else if (a == "--delegate") o.delegate = num();
		else if (a == "--second") o.second = num();
		else if (a == "--fault" && i + 1 < args.size()) o.faults.push_back(args[++i]);
		else if (a == "--verbose") o.verbose = true;
		else if (a == "--each") o.each = true;
		else if (a == "--oneway") o.oneway = true;
		else if (a == "--judge") o.judge = true;
		else if (a == "--no-startover") o.no_startover = true;
		else if (a == "--no-ask") o.set.wait_part_ms = o.set.wait_in_ms = 1e9;
		else if (a == "--twice") o.twice = true;
		else if (a == "--suite") o.suite = true;
		else if (a == "--random") o.random = (int)num();
		else if (a == "--first") o.first = (int)num();
		else if (a == "--hard") o.hard = true;
		else if (a == "--long") o.longer = true;
		else if (a == "--csever") o.csever = true;
		else if (a == "--deleg") o.deleg = true;
		else if (a == "--prefill") o.prefill = true;
		else {
			fprintf(stderr, "unknown option %s\n", a.c_str());
			return false;
		}
	}
	return true;
}

static bool parse_set(const World &w, const std::string &s, std::set<int> &out)
{
	size_t i = 0;
	while (i < s.size()) {
		size_t j = s.find(',', i);
		if (j == std::string::npos)
			j = s.size();
		const std::string item = s.substr(i, j - i);
		int a, b;
		if (item == "c")
			for (size_t c = 0; c < w.clients.size(); c++)
				out.insert(w.lay.N + (int)c);
		else if (item[0] == 'c' && sscanf(item.c_str() + 1, "%d", &a) == 1)
			out.insert(w.lay.N + a);
		else if (sscanf(item.c_str(), "%d-%d", &a, &b) == 2)
			for (int x = a; x <= b; x++)
				out.insert(x);
		else if (sscanf(item.c_str(), "%d", &a) == 1)
			out.insert(a);
		else
			return false;
		i = j + 1;
	}
	return !out.empty();
}

// a fault put on the world's queue; `last`: the latest time anything of it happens. In a
// counterfactual (World::frozen) nothing more happens.
static bool schedule(World &w, const std::string &f, double &last)
{
	const size_t at = f.rfind('@');
	const size_t colon = f.find(':');
	if (at == std::string::npos)
		return false;
	const std::string kind = f.substr(0, std::min(colon, at));
	const std::string arg = colon < at ? f.substr(colon + 1, at - colon - 1) : "";
	double t1 = 0, t2 = -1;
	const int nt = sscanf(f.c_str() + at + 1, "%lf-%lf", &t1, &t2);
	if (nt < 1)
		return false;
	const int n = atoi(arg.c_str());
	const bool span = nt == 2 && t2 > t1;
	World *W = &w;
	auto on = [W](double t, std::function<void()> fn) {
		W->at(ns(t), [W, fn = std::move(fn)] {
			if (!W->frozen)
				fn();
		});
	};
	last = std::max(last, span ? t2 : t1);
	if (kind == "kill")
		on(t1, [W, n] { W->power_off(n); });
	else if (kind == "restart" && span) {
		on(t1, [W, n] { W->power_off(n); });
		on(t2, [W, n] { W->restart(n); });
	} else if (kind == "stop" && span) {
		on(t1, [W, n] { W->stop(n); });
		on(t2, [W, n] { W->resume(n); });
	} else if (kind == "leaf" && span) {
		on(t1, [W, n] { W->set_leaf(n, true); });
		on(t2, [W, n] { W->set_leaf(n, false); });
	} else if (kind == "core" && span) {
		on(t1, [W] { W->set_core(true); });
		on(t2, [W] { W->set_core(false); });
	} else if (kind == "cut" || kind == "oneway") {
		std::set<int> a, b;
		const size_t bar = arg.find('|');
		if (!parse_set(w, arg.substr(0, bar), a) || (bar != std::string::npos && !parse_set(w, arg.substr(bar + 1), b)))
			return false;
		const bool one = kind == "oneway";
		if (one && b.empty())
			return false;
		auto id = std::make_shared<int>(-1);
		on(t1, [W, a, b, id, one] { *id = W->add_cut(a, b, one); });
		if (span)
			on(t2, [W, id] {
				if (*id >= 0)
					W->remove_cut(*id);
			});
	} else if (kind == "corrupt")	// a broken node, to check the checks: its states are no longer what they were
		on(t1, [W, n] {
			for (auto &[k, st] : W->nodes[n].fake.states)
				st.hash ^= 1;
			W->log("drill: node " + std::to_string(n) + "'s states corrupted");
		});
	else if (kind == "killrand") {
		const double frac = atof(arg.c_str());
		on(t1, [W, frac] {
			std::vector<int> up;
			for (int i = 0; i < W->lay.N; i++)
				if (W->nodes[i].power != Power::off)
					up.push_back(i);
			const int k = (int)(frac * W->lay.N + 0.5);
			for (int i = 0; i < k && !up.empty(); i++) {
				const size_t j = W->rng.next() % up.size();
				W->power_off(up[j]);
				up.erase(up.begin() + j);
			}
		});
	} else
		return false;
	return true;
}

// the world of a run: its nodes, its clients, its faults on the queue
static std::unique_ptr<World> build(const Options &o, uint64_t seed, double *last_fault = nullptr, bool *bad = nullptr)
{
	Layout lay = ring_layout(o.G, o.P, o.G * o.P * o.R + o.spares, o.store, o.leaf);
	lay.set = o.set;
	lay.set.link_mbit = o.net.rate_mbit;	// M47: the core knows its link and the model's sizes
	lay.set.part_bytes = (int)o.fc.part_bytes;
	lay.set.hidden_bytes = (int)o.fc.hidden_bytes;
	auto w = std::make_unique<World>(lay, o.net, o.fc, seed);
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

static Result run(const Options &o, uint64_t seed, bool print)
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
	w.rebuild = [o, seed] { return build(o, seed); };
	w.judge = o.judge;
	w.never_startover = o.no_startover;
	if (o.judge)
		w.at(1000000000ULL, [&w] { w.judge_tick(); });
	if (o.fc.mem_mb > 0)
		w.at(100000000ULL, [&w] { w.mem_tick(); });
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
		// the checks come when nothing has happened for a while: no fault, no step ended on any node
		return w.now >= std::max({ t_done, w.last_fault, ns(last), w.last_step }) + ns(o.settle);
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
	r.moves = w.counts["assigned to seat"];
	for (const auto &v : w.verdicts)
		r.why[v.why]++;
	for (const auto &m : w.moved)
		r.moved_last += !m.just;
	for (int n = 0; n < w.lay.N; n++)
		if (w.nodes[n].core)
			r.refused += w.nodes[n].core->refused;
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
		for (int n = 0; n < w.lay.N; n++)
			if (w.nodes[n].core)
				held = std::max(held, w.nodes[n].core->held_most), held1 = std::max(held1, w.nodes[n].core->held_most_conv);
		printf("drill-result: ok=%d seed=%llu nodes=%d seats=%d convs=%d done=%d t_end=%.3f first=%.3f total=%.3f pause=%.3f "
		       "startovers=%d assigns=%llu moves=%d refused=%llu delivered=%llu dropped=%llu mbytes=%.1f events=%llu hash=%016llx "
		       "alive=%d unstored=%d possible=%d most_stored=%zu wrong=%d held_mb=%.2f held_conv_mb=%.2f pre=%d pre0=%d "
		       "late_cbs=%llu mem_mb=%.1f%s\n",
		       r.ok, (unsigned long long)seed, w.lay.N, w.lay.S, o.convs, r.done, r.t_end, r.first, r.total, r.pause,
		       r.startovers, (unsigned long long)r.assigns, r.moves, (unsigned long long)r.refused,
		       (unsigned long long)w.delivered, (unsigned long long)w.dropped, w.bytes / 1e6, (unsigned long long)w.no,
		       (unsigned long long)w.hash, alive, unstored, alive >= w.lay.S && unstored == 0, most, wrong, held / 1e6, held1 / 1e6,
		       r.pre, r.pre0, (unsigned long long)w.late_cbs, w.mem_most, why.c_str());
	}
	return r;
}

// ---- the model's scenarios (the design notes, section 12.4), each with what the model says
// must happen, written down before the run. 22 nodes, all on their home seats: seats 0 - 3 have three
// nodes each (n, n + 9, n + 18), seats 4 - 8 two (n, n + 9). 40 tokens generated; the faults fall
// at 10 s, in the middle of them. g0: the time between two tokens with no fault, 3 x 0.26 s.
struct Scenario {
	const char *name;
	std::vector<std::string> args;
	uint64_t round;			// of every conversation at the end
	double pause_lo, pause_hi;	// the longest time between two tokens (-1: not predicted)
	int moves;			// nodes that changed seat (-1: not predicted)
	const char *why;		// the verdict every start-over's seats must have ("": none)
	const char *says;
};

static int suite(const Options &base)
{
	const double g0 = 0.802;
	// A seat lost: gone_ms (4) + the client's next period (<= 1) + the share read (15) + two periods to
	// see the node ready and decide (<= 2) + the conversation computed again to where it was (the
	// prompt 1.6, ten tokens in the pipeline 2.9): 26.5 from the fault, less up to one token's time
	// since the last token before it.
	const double lost_lo = 20, lost_hi = 28;
	const std::string B = "4,9-17,19,21";
	std::vector<Scenario> all = {
		{ "a  no fault", {}, 1, g0 - 0.03, g0 + 0.05, 0, "", "done, no start-over" },
		{ "b1 the node of a seat that does not push killed", { "--fault", "kill:13@10" }, 1, g0 - 0.03, g0 + 0.05, 0, "",
		  "nothing changes" },
		{ "b2 the node of a seat that pushes killed", { "--fault", "kill:4@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no start-over; a token late by one wait-then-ask (<= 0.6 s)" },
		{ "b3 a node of seat 0 killed", { "--fault", "kill:0@10" }, 1, g0 - 0.03, g0 + 0.65, 0, "", "the same: seat 0 is not special" },
		{ "c  both nodes of a seat killed", { "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, lost_lo, lost_hi, 1, "no holder",
		  "one fill, one start-over" },
		{ "d  the three nodes of seat 0 killed", { "--fault", "kill:0@10", "--fault", "kill:9@10", "--fault", "kill:18@10" }, 2,
		  lost_lo, lost_hi, 1, "no holder", "as c" },
		{ "e1 cut in halves for 3 s",
		  { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-13" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "no start-over: both halves have every seat and go on; where the pushing node is on the other side, a wait-then-ask" },
		{ "e2 cut in halves for 13 s", { "--fault", "cut:1,3,5,7,9,11,13,15,17,19,21@10-23" }, 1, g0 - 0.03, g0 + 2.0, 0, "",
		  "the same" },
		{ "e4 the client's side lacks seat 4 for 23 s", { "--fault", "cut:" + B + "@10-33" }, 2, lost_lo, lost_hi, 1,
		  "holders on the other side", "one fill, one start-over; the other side catches up after the heal" },
		// (first written as 8.0 - 10.5 s: wrong, a token in flight when the cut begins still arrives)
		{ "e5 the same, healed after 8 s", { "--fault", "cut:" + B + "@10-18" }, 1, 8.0 - g0, 10.5, 1, "",
		  "no start-over: the tokens come when the cut heals (8 s less a token in flight, + a period + g0); the node assigned meanwhile takes the state whole" },
		{ "f  seat 3's nodes severed from group 0's for 18 s",
		  { "--fault", "cut:3,12,21|0-2,9-11,18-20@10-28" }, 1, 1.5, 3.8, 0, "",
		  "no start-over, no fill: asked through a third node after two periods" },
		{ "g  a node of seat 0 killed, then a seat lost", { "--fault", "kill:0@10", "--fault", "kill:5@10.2", "--fault", "kill:14@10.2" },
		  2, lost_lo, lost_hi + 0.5, 1, "no holder", "as c" },
		{ "h  9 nodes left, two of them on seat 0",
		  { "--fault", "kill:7@10", "--fault", "kill:10@10", "--fault", "kill:11@10", "--fault", "kill:12@10", "--fault", "kill:13@10",
		    "--fault", "kill:14@10", "--fault", "kill:15@10", "--fault", "kill:16@10", "--fault", "kill:17@10", "--fault", "kill:18@10",
		    "--fault", "kill:19@10", "--fault", "kill:20@10", "--fault", "kill:21@10" },
		  2, lost_lo + 12, lost_hi + 13, 1, "no holder", "seat 0's other node goes to seat 7, its share copied first (+ 12 s)" },
		{ "i  the client cannot reach seat 4's two nodes for 18 s", { "--fault", "cut:4,13|c@10-28" }, 1, g0 - 0.03, g0 + 0.1, 0, "",
		  "nothing changes: it asks them through other nodes" },
		{ "k  two conversations, no fault", { "--convs", "2", "--stagger", "0.4" }, 1, g0 - 0.03, 2 * g0 + 0.1, 0, "",
		  "both done; they share the nodes' compute: between g0 and 2 g0 a token" },
		{ "l  two conversations, both nodes of a seat killed",
		  { "--convs", "2", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10" }, 2, -1, -1, 1, "no holder",
		  "both start over once; one node moves" },
		{ "l2 three conversations, two seats lost one after the other",
		  { "--convs", "3", "--stagger", "0.4", "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "kill:2@70", "--fault",
		    "kill:11@70", "--fault", "kill:20@70" },
		  3, -1, -1, -1, "no holder", "each starts over twice" },
		{ "m  a delegate takes over, nothing wrong with the system", { "--fault", "cut:0-21|c0@10-33", "--delegate", "10.2" }, 1,
		  g0 - 0.03, g0 + 1.8, 0, "", "no start-over, round 1: the delegate asks for records and for the tokens it lacks" },
		{ "n  a seat lost and a delegate takes over",
		  { "--fault", "kill:4@10", "--fault", "kill:13@10", "--fault", "cut:0-21|c0@10.5", "--delegate", "11" }, 2, lost_lo + 1,
		  lost_hi + 2, 1, "no holder", "one start-over, the delegate's (its own waiting starts 1 s later)" },
		{ "o  two clients of one conversation, a seat lost", { "--second", "1.02", "--fault", "kill:4@10", "--fault", "kill:13@10" },
		  2, lost_lo, lost_hi, 1, "no holder", "both decide; the round ends 2, not 3; one node moves" },
		{ "p  a prompt of five segments, no fault", { "--prompt", "320" }, 1, g0 - 0.03, g0 + 0.05, 0, "",
		  "done; the first token after five segments, one in flight (5 x 4.45 s: 3 x 1.09 s of compute, 1.17 s for the segment's 2 MB and its partial sums on the links)" },
		{ "p2 a node killed in the prompt", { "--prompt", "320", "--fault", "kill:4@5" }, 1, g0 - 0.03, g0 + 0.65, 0, "",
		  "no start-over: the other node of the seat computes the same segment" },
		{ "p3 a seat lost in the prompt", { "--prompt", "320", "--fault", "kill:4@5", "--fault", "kill:13@5" }, 2, -1, -1, 1,
		  "no holder", "one start-over; the whole prompt again" },
		// M47: what node 7 sends the nodes it needs values from is lost, what they send it arrives.
		// They pass on to it what they want of it, through others; a node that took that for hearing
		// them did not ask them through others (--relay-heard: 6.2 s, and with 160 tokens no progress
		// at all). Written after a run of the same faults: 2.55 s
		{ "r  one way: a node's own messages to the nodes it needs lost",
		  { "--fault", "kill:16@5", "--fault", "oneway:7|3,4,5,8,12,13,14,17,21@8-60" }, 1, g0 - 0.03, 3.5, 0, "",
		  "no start-over; the node asks through others two periods after it last heard them directly" },
	};
	// The real number of seats, answers lost, most seats down to one node (M40). A hundred seats lose
	// one node and seat 5 both, with one message in twenty lost. The client sees a node in a period
	// with probability 0.95 x 0.95; that all 224 seats answer within one period happens once in a
	// hundred thousand periods, so a client that needed that would never start over. Without loss
	// the same faults give: seat 5 filled at 14 s, read by 29 s, the start-over at 31 s, the second
	// token two steps of 3.76 s later, 30.3 s after the first. With loss, a second more for each
	// answer of seat 5's new node that is lost (one in ten), three more if the assignment is; and
	// then the node assigned in its place may not store the share: 15 s more to copy it.
	{
		Scenario q{ "q  224 seats, 5% loss, 100 seats down to one node, a seat lost",
			    { "--groups", "14", "--P", "16", "--copies", "2", "--spares", "0", "--loss", "0.05", "--n-gen", "6", "--seconds",
			      "300", "--fault", "kill:5@10", "--fault", "kill:229@10" },
			    2, 29.5, 51.0, 1, "no holder", "one fill, one start-over, as with no loss and two nodes on every seat" };
		for (int n = 324; n < 424; n++) {
			q.args.push_back("--fault");
			q.args.push_back("kill:" + std::to_string(n) + "@10");
		}
		all.push_back(q);
	}
	int missed = 0;
	for (const Scenario &s : all) {
		Options o = base;
		o.G = 3, o.P = 3, o.R = 2, o.spares = 4, o.store = 3, o.n_gen = 40, o.seconds = 600;
		if (!parse(o, s.args))
			return 2;
		const Result r = run(o, o.seed, false);
		std::string miss;
		for (const auto &[k, rho] : r.rounds)
			if (round_count(rho) != s.round)
				miss += " round " + std::to_string(round_count(rho)) + " (predicted " + std::to_string(s.round) + ")";
		if (s.pause_lo >= 0 && (r.pause < s.pause_lo || r.pause > s.pause_hi))
			miss += " pause outside the prediction";
		if (s.moves >= 0 && r.moves != s.moves)
			miss += " moves " + std::to_string(r.moves) + " (predicted " + std::to_string(s.moves) + ")";
		for (const auto &[why, n] : r.why)
			if (why != s.why)
				miss += " a start-over for \"" + why + "\"";
		if (!r.ok)
			miss += " problems";
		std::string why;
		for (const auto &[k, n] : r.why)
			why += " " + std::to_string(n) + " x \"" + k + "\"";
		printf("%-55s %s\n", s.name, miss.empty() ? "as predicted" : ("MISSED:" + miss).c_str());
		printf("      measured: done %d, pause %.2f s, first %.2f s, total %.2f s, start-overs %d%s, moves %d\n", r.done, r.pause,
		       r.first, r.total, r.startovers, why.c_str(), r.moves);
		if (s.pause_lo >= 0)
			printf("      predicted: %s; pause %.2f - %.2f s\n", s.says, s.pause_lo, s.pause_hi);
		else
			printf("      predicted: %s\n", s.says);
		for (const std::string &p : r.problems)
			printf("      PROBLEM: %s\n", p.c_str());
		missed += !miss.empty();
	}
	printf("%zu scenarios, %d not as predicted\n", all.size(), missed);
	return missed ? 1 : 0;
}

// ---- runs with faults drawn from the seed (section 12.5). Predicted before any run: every
// conversation done; no start-over that was not needed; no node left behind; no assignment that took a
// seat's last usable state away.
static Options drawn(const Options &base, int seed)
{
	Options o = base;
	if (!o.shape)		// the small shape unless one is given
		o.G = 3, o.P = 3, o.R = 2, o.spares = 4;
	o.seed = (uint64_t)seed;
	o.n_gen = base.longer ? 160 : 40;
	o.seconds = 3000;
	if (base.prefill)
		o.prompt = 256;
	const int S = o.G * o.P, N = S * o.R + o.spares;
	Rng rng((uint64_t)seed + 7777);
	auto uni = [&](double a, double b) { return a + (b - a) * rng.uniform(); };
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
		o.net.loss = 0.05;
		o.net.jitter = 0.5;
		o.slow = sample(every, 2);
	}
	int n_clients = o.convs;
	if (base.deleg) {		// the first client cut off for a while or for good, a delegate takes over
		const double t1 = uni(2, 25);
		char buf[96];
		if (rng.uniform() < 0.5)
			snprintf(buf, sizeof(buf), "cut:0-%d|c0@%.3f-%.3f", N - 1, t1, t1 + uni(1, 30));
		else
			snprintf(buf, sizeof(buf), "cut:0-%d|c0@%.3f", N - 1, t1);
		o.faults.push_back(buf);
		o.delegate = t1 + uni(0.1, 3);
		n_clients++;
	}
	std::set<int> dead;
	auto viable = [&](const std::set<int> &d) {
		if (N - (int)d.size() < S)
			return false;
		for (int q = 0; q < S; q++) {
			bool stored = false;
			for (int n = 0; n < N && !stored; n++)
				for (int j = 0; j < o.store && !stored; j++)
					stored = !d.count(n) && (n % S + j) % S == q;
			if (!stored)
				return false;
		}
		return true;
	};
	double t = base.prefill ? 0.5 : 3.0;
	const int n_faults = base.longer ? 3 + pick(7) : 1 + pick(3);
	for (int f = 0; f < n_faults; f++) {
		t += uni(0, base.longer ? 15 : 8);
		const int kind = pick(base.csever ? 6 : 4);	// 0, 1: kill; 2: partition; 3: severing; 4, 5: a client's
		if (kind <= 1) {
			const std::vector<int> ks = sample(every, 1 + pick(N / 3));
			std::set<int> d = dead;
			d.insert(ks.begin(), ks.end());
			if (!viable(d))
				continue;
			const bool back = base.hard && rng.uniform() < 0.5;
			const double t2 = t + uni(3, 20);
			for (int n : ks) {
				if (dead.count(n))
					continue;
				char buf[64];
				if (back)
					snprintf(buf, sizeof(buf), "restart:%d@%.3f-%.3f", n, t, t2);
				else
					snprintf(buf, sizeof(buf), "kill:%d@%.3f", n, t);
				o.faults.push_back(buf);
			}
			if (!back)
				dead = d;
		} else if (kind == 2) {
			std::string a = list(sample(every, 2 + pick(N / 2 - 1)));
			if (n_clients > 1)	// several clients can fall on either side
				for (int c = 0; c < n_clients; c++)
					if (rng.uniform() < 0.5)
						a += ",c" + std::to_string(c);
			o.faults.push_back("cut:" + a + span(t, t + uni(0.5, 25)));
		} else if (kind == 3) {
			const std::vector<int> a = sample(every, 1 + pick(4));
			std::vector<int> rest;
			for (int n : every)
				if (std::find(a.begin(), a.end(), n) == a.end())
					rest.push_back(n);
			const char *k = base.oneway && rng.uniform() < 0.5 ? "oneway:" : "cut:";
			o.faults.push_back(k + list(a) + "|" + list(sample(rest, 1 + pick(6))) + span(t, t + uni(0.5, 25)));
		} else {
			const std::string nodes_ = list(sample(every, 1 + pick(6))), cl = "c" + std::to_string(pick(n_clients));
			const int way = base.oneway ? pick(3) : 0;	// both ways; nodes to the client; the client to nodes
			o.faults.push_back((way == 0 ? "cut:" + nodes_ + "|" + cl : way == 1 ? "oneway:" + nodes_ + "|" + cl : "oneway:" + cl + "|" + nodes_) +
					   span(t, t + uni(0.5, 25)));
		}
	}
	return o;
}

static int random_runs(const Options &base)
{
	int bad = 0, startovers = 0, ended_broken = 0, moves = 0, total = 0, pre = 0, pre0 = 0;
	uint64_t refused = 0, delivered = 0;
	std::map<std::string, int> why;
	std::vector<double> pauses;
	for (int seed = base.first; seed < base.first + base.random; seed++) {
		const Options o = drawn(base, seed);
		const Result r = run(o, o.seed, base.random == 1);	// one seed: shown in full
		total++;
		startovers += r.startovers;
		ended_broken += r.ended_broken > 0;
		moves = std::max(moves, r.moves);
		pre = std::max(pre, r.pre);
		pre0 = std::max(pre0, r.pre0);
		refused += r.refused;
		delivered += r.delivered;
		for (const auto &[k, n] : r.why)
			why[k] += n;
		if (r.done)
			pauses.push_back(r.pause);
		if (base.each && (r.startovers || r.pause >= 10)) {	// which seeds have which start-overs, long pauses
			std::string w;
			for (const auto &[k, n] : r.why)
				w += " " + std::to_string(n) + " x \"" + k + "\"";
			printf("  seed %d: pause %.1f s, start-overs %d, their seats:%s\n", seed, r.pause, r.startovers, w.c_str());
		}
		if (!r.ok) {
			bad++;
			if (bad <= 12) {
				std::string f;
				for (const std::string &s : o.faults)
					f += " --fault " + s;
				for (int n : o.slow)
					f += " --slow " + std::to_string(n);
				printf("  seed %d: done %d, start-overs %d%s%s\n", seed, r.done, r.startovers, f.c_str(),
				       o.delegate >= 0 ? (" --delegate " + std::to_string(o.delegate)).c_str() : "");
				for (size_t i = 0; i < r.problems.size() && i < 4; i++)
					printf("      PROBLEM: %s\n", r.problems[i].c_str());
			}
		}
	}
	std::sort(pauses.begin(), pauses.end());
	std::string w;
	for (const auto &[k, n] : why)
		w += " " + std::to_string(n) + " x \"" + k + "\"";
	printf("random faults, seeds %d - %d: %d of %d with a problem (not done, a start-over or an assignment that should not have "
	       "been, a node left behind)\n", base.first, base.first + base.random - 1, bad, total);
	printf("  start-overs %d, their seats:%s\n", startovers, w.empty() ? " none" : w.c_str());
	if (!pauses.empty())
		printf("  longest pause: median %.1f s, nine in ten under %.1f s, the most %.1f s\n", pauses[pauses.size() / 2],
		       pauses[pauses.size() * 9 / 10], pauses.back());
	printf("  messages a run %.0f thousand; ended with a seat without a usable state (not computed again) %d; "
	       "most moves in a run %d; assignments not taken %llu\n", delivered / 1e3 / std::max(1, total), ended_broken, moves,
	       (unsigned long long)refused);
	printf("  the most conversations a node had in their prompt at once %d, a node of group 0 (by its home seat) %d\n", pre, pre0);
	return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
	Options o;
	if (!parse(o, std::vector<std::string>(argv + 1, argv + argc)))
		return 2;
	if (o.suite)
		return suite(o);
	if (o.random)
		return random_runs(o);
	Result r = run(o, o.seed, true);
	bool ok = r.ok;
	if (o.twice) {
		const Result r2 = run(o, o.seed, false);
		const bool same = r2.hash == r.hash;
		printf("again with the same seed: %s\n", same ? "the same events" : "DIFFERENT events");
		ok = ok && same;
	}
	if (o.other) {
		const Result r2 = run(o, o.other, false);
		const bool same = r2.tokens == r.tokens && r2.ok;
		printf("again with seed %llu: %s\n", (unsigned long long)o.other, same ? "the same tokens" : "DIFFERENT tokens or problems");
		ok = ok && same;
	}
	return ok ? 0 : 1;
}
