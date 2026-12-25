// Runs with faults drawn from the seed (--random N). Predicted before any run: every request done with the reference's
// tokens; after the last fault a request recomputed once at most; no node leaving its shard while what it leaves behind
// is behind its KV cache, every node of the shard up; nothing of a request kept once it is over (the oracle's checks,
// oracle.h).
//
// Each seed draws the run's switches (datagrams doubled and late, the compute side's answers late and stale ones coming
// back, a memory bound, packets lost for a time, a slow storage, one request or two), unless the option is given: then it
// holds for every seed. And it draws a few faults, half of them of these two kinds each:
//   - anywhere: as the requester has its k-th token, k even over the run, its start and what comes after its end, so
//     that they are as thick at the end of a request as at its start, however long the repairs between take;
//   - aimed: a decision is drawn, of those that nothing takes back (cluster/moments.h), each as likely; what brings it
//     about, if nothing does of itself (a shard set back, the coordinator gone ...), anywhere; and a fault in the gap
//     before it or after it, from a millisecond to a failure timeout, on who decides, on its shard's others, on who
//     stores what it needs, or on any.
// What a fault takes away is asked for as it falls: a request can still be computed without it (NODES/feasible, faults.h).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <print>

#include "simulator/run/run.h"
#include "simulator/scenarios/random.h"

using namespace protocol;

namespace simulator {

namespace {

// what brings a decision about that nothing brings about of itself
enum class Cause {
	none,
	shard_back,		// every node of a shard started again, or gone: its KV caches lost, few values kept
	shard_gone,		// ... gone
	coordinator_gone,
	coordinator_away,	// for longer than a timeout
	requester_away,		// ... another waiting for its lane
};
struct Aim {
	const char *moment;
	int most;		// which of them: up to so many
	Cause cause = Cause::none;
};
// (some come once for each node: twenty follow an attempt)
constexpr Aim aims[] = {
	{ "before-admit", 2 },
	{ "after-admit", 2 },
	{ "before-admit", 2, Cause::requester_away },	// (a lane to be taken back: one waits for it, and who has it is away)
	{ "after-evict", 1, Cause::requester_away },
	{ "before-recompute", 2, Cause::shard_back },
	{ "after-recompute", 2, Cause::shard_back },
	{ "after-stuck", 3, Cause::shard_back },
	{ "after-follow", 20, Cause::shard_back },
	{ "before-leave", 2, Cause::shard_gone },
	{ "after-leave", 2, Cause::shard_gone },
	{ "before-take-over", 20, Cause::coordinator_gone },
	{ "after-take-over", 3, Cause::coordinator_gone },
	{ "after-step-down", 1, Cause::coordinator_away },
	{ "after-watermark", 40 },
	{ "before-checkpoint", 3 },
	{ "after-checkpoint", 3 },
	{ "after-drop", 40 },
	{ "before-done", 2 },
	{ "after-done", 2 },
};

struct FaultDraw {
	SimulateOptions &o;
	const int S, N;
	const double timeout;
	Rng rng;

	FaultDraw(SimulateOptions &o_, uint64_t seed)
		: o(o_), S(o.G * o.P), N(S * o.replication + o.spares), timeout(o.set.failure_timeout_ms / 1e3), rng(mix64(seed, 0x666c7473))
	{
	}
	int pick(int n) { return (int)(rng.next() % (uint64_t)n); }
	bool one_in(double n) { return rng.uniform() * n < 1; }
	double uni(double a, double b) { return a + (b - a) * rng.uniform(); }
	double octave(double a, double b) { return a * std::pow(b / a, rng.uniform()); }	// each octave as likely
	int tokens() const { return o.requests * o.n_gen; }

	struct At {
		std::string moment;
		double t;
	};
	// up to `share` of the run's tokens; past its last, what is after its end
	At anywhere(double share = 1.1)
	{
		const int k = pick(std::max(2, (int)(share * tokens())) + 1);
		if (k == 0)
			return { "before-admit", uni(0, 1) };
		if (k <= tokens())
			return { std::format("after-token#{}", k), uni(0, 1) };
		return { std::format("after-done#{}", o.requests), uni(0, 8) };
	}
	void fault(const std::string &what, const At &at, double lasts = 0)
	{
		o.faults.push_back(lasts > 0 ? std::format("{}@{}+{:.3f}-{:.3f}", what, at.moment, at.t, at.t + lasts)
					     : std::format("{}@{}+{:.3f}", what, at.moment, at.t));
	}
	std::string some(int most) { return std::format("~{}", 1 + pick(std::max(1, most))); }
	std::string requester() { return std::format("r{}", pick(o.requests)); }

	// one fault on `whom`, of any kind that a node can have
	void strike(const std::string &whom, const At &at)
	{
		const double kind = rng.uniform();
		if (kind < 0.25)
			fault("kill:" + whom + "/feasible", at);
		else if (kind < 0.5)
			fault("restart:" + whom + "/feasible", at, octave(0.1, 20));
		else if (kind < 0.65)
			fault("wipe:" + whom + "/feasible", at, octave(0.1, 20));
		else if (kind < 0.75)
			fault("stop:" + whom, at, octave(0.5, 20));
		else if (kind < 0.8)
			fault("freeze:" + whom, at, octave(0.5, 20));
		else
			cut(whom, at);
	}
	// ... or a cut: from everything, or from some others; both ways or one; a requester falls on either side
	void cut(const std::string &whom, const At &at)
	{
		std::string a = whom[0] == '~' ? std::format("~{}", 1 + pick(N / 2)) : whom, b = some(6);
		if (const bool single = whom == "self" || whom == "mate" || whom == "holder"; single && one_in(8)) {
			fault("cut:" + a + "/feasible", at);	// for good
			return;
		}
		for (int r = 0; r < o.requests; r++)
			if (one_in(2))
				(one_in(2) ? a : b) += std::format(",r{}", r);
		const double lasts = octave(0.5, 25);
		if (one_in(2))
			fault("cut:" + a, at, lasts);
		else if (one_in(2))
			fault("cut:" + a + "|" + b, at, lasts);
		else
			fault("oneway:" + (one_in(2) ? a + "|" + b : b + "|" + a), at, lasts);
	}
	// (it may be away for a while, and comes back: it is none of the nodes that may go for good)
	void strike_requester(const std::string &r, const At &at, double at_least = 0)
	{
		const double lasts = at_least > 0 ? at_least + uni(1, 15) : octave(0.5, 25);
		if (one_in(2))
			fault("stop:" + r, at, lasts);
		else
			fault("cut:" + r, at, lasts);
	}

	void somewhere()
	{
		const At at = anywhere();
		const double what = rng.uniform();
		if (what < 0.15)	// a large part of the nodes at once, down to the fewest that can do
			fault(std::format("killrand:{:.3f}/feasible", uni(0.3, 1)), at);
		else if (what < 0.25)
			strike_requester(requester(), at);
		else if (what < 0.4)
			strike("self", at);	// (at a requester's moment: who holds the coordinator's role)
		else if (what < 0.6)
			strike(std::format("s{}", pick(S)), at);
		else
			strike(some(N / 3), at);
	}
	void bring_about(Cause c)
	{
		const std::string shard = std::format("s{}", pick(S));
		const At at = anywhere(0.8);
		const double away = timeout + uni(1, 10);
		switch (c) {
		case Cause::none: break;
		case Cause::shard_back:
			if (one_in(2)) {
				fault("restart:" + shard + "/feasible", at, octave(0.1, 20));
				break;
			}
			[[fallthrough]];
		case Cause::shard_gone: fault("kill:" + shard + "/feasible", at); break;
		case Cause::coordinator_gone:
			if (one_in(2)) {
				fault("kill:self/feasible", at);
				break;
			}
			[[fallthrough]];
		case Cause::coordinator_away: fault((one_in(3) ? "stop:self" : one_in(2) ? "freeze:self" : "cut:self"), at, away); break;
		case Cause::requester_away: strike_requester("r0", anywhere(0.4), timeout); break;
		}
	}
	void aimed(const Aim &a)
	{
		bring_about(a.cause);
		const At at{ std::format("{}#{}", a.moment, 1 + pick(a.most)), octave(0.001, timeout) };
		const std::string name = a.moment;
		if ((name.ends_with("admit") || name.ends_with("evict") || name.ends_with("done")) && one_in(4)) {
			strike_requester(requester(), at);
			return;
		}
		const double who = rng.uniform();
		strike(who < 0.5 ? "self" : who < 0.6 ? "mates" : who < 0.7 ? "mate" : who < 0.8 ? "holders" : who < 0.9 ? "holder" : some(N / 3), at);
	}

	void all()
	{
		std::vector<const Aim *> which;		// (none: anywhere)
		const int n = o.longer ? 4 + pick(5) : 2 + pick(3);
		for (int i = 0; i < n; i++)
			which.push_back(one_in(2) ? &aims[pick(std::size(aims))] : nullptr);
		auto wants = [&](Cause c) { return std::any_of(which.begin(), which.end(), [&](const Aim *a) { return a && a->cause == c; }); };
		// two requests in two seeds of five, one after the other, or the second while the first goes on: into a lane of
		// its own, or to wait for the one there is
		const bool two = one_in(2.5), at_once = one_in(2), lanes = one_in(3), waits = wants(Cause::requester_away);
		if (!o.given.count("requests") && (two || waits)) {
			o.requests = 2;
			if (!o.given.count("n-gen"))
				o.n_gen = o.n_gen * 3 / 5;
			if (const double every = uni(0, 15); !o.given.count("every") && (at_once || waits))
				o.every = every;
			if (!o.given.count("set requests_at_once") && lanes && !waits)
				o.set.requests_at_once = 2;
		}
		// few values kept, in half the seeds: with many, a node sent to a shard that lost its KV caches computes them again
		// by the values, and no attempt is ever begun
		if (const bool few = one_in(2); !o.given.count("set retention_steps") && (few || wants(Cause::shard_back)))
			o.set.retention_steps = 2;
		for (const Aim *a : which)
			if (a)
				aimed(*a);
			else
				somewhere();
	}
};

}	// namespace

SimulateOptions drawn(const SimulateOptions &base, int seed)
{
	SimulateOptions o = base;
	auto given = [&](const char *k) { return base.given.count(k) > 0; };
	if (!given("stages"))	// the small shape unless one is given
		o.G = 3;
	if (!given("P"))
		o.P = 3;
	if (!given("replication"))
		o.replication = 2;
	if (!given("spares"))
		o.spares = 4;
	if (!given("store"))
		o.store = 3;
	o.seed = (uint64_t)seed;
	if (!given("n-gen"))
		o.n_gen = base.longer ? 160 : 40;
	if ((base.prefill || base.chunks) && !given("prompt"))
		o.prompt = 256;
	if (base.chunks && !given("set chunk_len"))	// a value of a chunk: tens of pieces (hidden of 64 tokens)
		o.set.chunk_len = 64;
	const int N = o.G * o.P * o.replication + o.spares;
	Rng sw(mix64((uint64_t)seed, 0x7377)), sl(mix64((uint64_t)seed, 0x736c));
	auto uni = [](Rng &r, double a, double b) { return a + (b - a) * r.uniform(); };
	if (base.hard) {
		if (!given("loss"))
			o.net.loss = 0.05;
		if (!given("jitter-ms"))
			o.net.jitter_ms = 10;
		if (!given("slow"))
			for (int k = 0; k < 2; k++)
				o.slow.push_back((int)(sl.next() % (uint64_t)N));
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
		o.config.bugs.forgotten_answer = p_lcb < 0.5 ? lcb : 0;
	const double cb = uni(sw, 0, 5);
	if (!given("cb-ms"))
		o.config.model.cb_ms = cb;
	const double p_mem = sw.uniform();	// the node's 200 MiB: not with chunks of 64 (a step of 64 tokens takes more)
	if (!given("mem-mb"))
		o.config.device.memory = p_mem < 0.5 && !base.chunks ? 200u << 20 : 0;
	// the packets lost, when they are, in stretches of time (the sender's link up: NetConfig::burst_ms), of 20 to 300 ms on
	// average, as a queue full on the way or a signal faded lasts (longer is a cut), a third of the seeds
	const double p_burst = sw.uniform(), burst = uni(sw, 20, 300);
	if (!given("burst-ms"))
		o.net.burst_ms = p_burst < 0.3 ? burst : 0;
	// now and then a slow storage (its checkpoints written seconds late, lost with their process, or
	// refused), else the given one (the device's); drawn apart, so that the draws above do not depend on it
	Rng st(mix64((uint64_t)seed, 0x7374));
	const double p_st = st.uniform(), mbs = uni(st, 0.2, 5);
	if (!given("storage-mbs") && p_st < 0.3)
		o.config.device.storage.mbs = mbs;
	// --chunks: half the seeds with datagrams lost, 0.5 to 3% of IP packets (drawn apart, as the storage)
	Rng ls(mix64((uint64_t)seed, 0x6c73));
	const double p_ls = ls.uniform(), loss = uni(ls, 0.005, 0.03);
	if (base.chunks && !given("loss"))
		o.net.loss = p_ls < 0.5 ? loss : 0;
	// half the seeds with partial sums whose first bytes are the node's own (its share of a value put together, as the
	// model's mixer's and FFN's inputs: 512 bytes of 8192 a token), so that what is sliced after them, and the sum put
	// together of them, meet the faults too (drawn apart, as the storage)
	Rng ow(mix64((uint64_t)seed, 0x6f77));
	if (!given("own-bytes") && ow.uniform() < 0.5)
		o.config.model.own_bytes = 512;

	FaultDraw(o, (uint64_t)seed).all();
	return o;
}

int random_runs(const SimulateOptions &base)
{
	if (base.given.count("fault")) {
		std::println(stderr, "--random draws the faults itself, seed by seed");
		return 2;
	}
	int bad = 0, total = 0, fewest = 0, too_few = 0;
	uint64_t recomputations = 0, needless = 0, take_overs = 0, delivered = 0, moves = 0;
	auto unneeded = [](uint64_t n) { return n ? std::format(" ({} not needed)", n) : ""; };
	double bytes = 0;
	std::map<std::string, int> on;
	std::vector<double> pauses, firsts;
	for (int seed = base.first; seed < base.first + base.random; seed++) {
		SimulateOptions o = drawn(base, seed);
		std::set<std::string> kinds;
		for (const std::string &f : o.faults)
			kinds.insert(f.substr(0, f.find_first_of(":@")));
		for (const std::string &k : kinds)
			on[k]++;
		on["two requests"] += o.requests > 1;
		on["dup"] += o.net.dup > 0;
		on["late"] += o.net.late > 0;
		on["late-cb"] += o.config.bugs.forgotten_answer > 0;
		on["mem-mb"] += o.config.device.memory > 0;
		on["burst"] += o.net.loss > 0 && o.net.burst_ms > 0;
		on["storage-mbs"] += o.config.device.storage.mbs != base.config.device.storage.mbs;
		on["loss"] += o.net.loss > 0;
		on["own-bytes"] += o.config.model.own_bytes > 0;
		const RunResult r = run(o, o.seed, base.random == 1);	// one seed: shown in full
		total++;
		recomputations += r.recomputations;
		needless += r.needless;
		take_overs += r.take_overs;
		moves = std::max(moves, r.moves);
		fewest += r.feasible && r.spare == 0;
		too_few += !r.feasible;
		delivered += r.delivered;
		bytes += r.bytes;
		if (r.done) {
			pauses.push_back(r.pause);
			firsts.push_back(r.first);
		}
		if (base.each && (r.recomputations || r.pause >= 10))	// which seeds have recomputations, long pauses
			std::println("  seed {}: pause {:.1f} s, recomputations {}{}, moves {}, take-overs {}", seed, r.pause, r.recomputations,
				     unneeded(r.needless), r.moves, r.take_overs);
		if (!r.ok) {
			bad++;
			if (bad <= 12) {
				std::string f;
				for (const std::string &s : o.faults)
					f += " --fault " + s;
				for (int n : o.slow)
					f += " --slow " + std::to_string(n);
				std::println("  seed {}: done {:d}, recomputations {} ({}){}", seed, r.done, r.recomputations, describe(o), f);
				for (size_t i = 0; i < r.problems.size() && i < 4; i++)
					std::println("      PROBLEM: {}", r.problems[i]);
			}
		}
	}
	std::sort(pauses.begin(), pauses.end());
	std::sort(firsts.begin(), firsts.end());
	std::string sws;
	for (const auto &[k, n] : on)
		sws += " " + k + " " + std::to_string(n);
	std::println("random faults, seeds {} - {}: {} of {} with a problem (not done, a token not the reference's, a recomputation again "
		     "after the last fault, a node that left its shard's farthest KV cache, something kept of a request done)",
		     base.first, base.first + base.random - 1, bad, total);
	std::println("  recomputations {}{}, take-overs {}", recomputations, unneeded(needless), take_overs);
	if (!pauses.empty()) {
		std::println("  longest pause: median {:.1f} s, nine in ten under {:.1f} s, the most {:.1f} s", pauses[pauses.size() / 2],
		       pauses[pauses.size() * 9 / 10], pauses.back());
		std::println("  the first token: median {:.1f} s, nine in ten before {:.1f} s, the latest {:.1f} s", firsts[firsts.size() / 2],
		       firsts[firsts.size() * 9 / 10], firsts.back());
	}
	std::println("  datagrams a run {:.0f} thousand, {:.0f} MB; most moves in a run {}", delivered / 1e3 / std::max(1, total),
		     bytes / 1e6 / std::max(1, total), moves);
	std::println("  nodes left at the end: as few as a request takes in {} runs, too few in {}", fewest, too_few);
	std::println("  runs with each fault and switch:{}", sws);
	return bad ? 1 : 0;
}

}	// namespace simulator
