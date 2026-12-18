// survival-odds: the odds that the requests can still be completed when nodes of a layout, drawn at random, are
// killed at once (exact), or when whole racks are lost (drawn); and a kill set for a run, as JSON. No protocol is run.
//
//   survival-odds [--stages G] [--P P]               the tables: nodes storing 3, 5 or 8 shards, 256 to 4096 nodes
//   survival-odds ... --odds N C K...                the odds with K of N nodes killed, each node storing C shards
//   survival-odds ... --most N C ODDS...             the most of N nodes that can be killed with at least these odds
//   survival-odds ... --racks N C D [--seed S]       racks of D nodes in order lost for good: each count of racks
//   survival-odds ... --draw N C K SEED [--rack-size D] [--want feasible|infeasible]
//                                                    K of N nodes killed, drawn from SEED (or the first seed after it
//                                                    whose set is as wanted): what they leave, as JSON
//   survival-odds ... --check                        the exact odds against every kill set of small layouts and
//                                                    against draws on large ones; exit 1 if any differs
//   survival-odds ... --broken                       --check of odds that forget the homes' ring closes: must fail
//
// The layout is ring_layout's: G x P shards (14 x 16 unless given), node n's home shard n mod S, what each node stores
// Layout::set_racks's. The requests can be completed if and only if at least S + 1 nodes are left (nodes_needed) and
// every shard is stored by a node left: any node left can take any shard, loading it from its storage or fetching it
// from a node that stores it.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <print>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "protocol/layout.h"

namespace experiments {

using protocol::Layout;
using protocol::ring_layout;

namespace {

const int table_stores[] = { 3, 5, 8 };
const int table_nodes[] = { 256, 448, 512, 768, 1024, 2048, 4096 };
const double table_fractions[] = { 0.10, 0.25, 0.50, 0.75 };
const double checkpoint_mb = 0.5;	// the most a checkpoint of a shard was (docs/results/runtime-240-nodes.md)
const double link_mbit = 100;		// the compute node's link
const int rack_draws = 4000;		// --racks: draws a point

using Poly = std::vector<double>;	// coefficients of x^0 .. x^k

std::vector<int> home_counts(int N, int S)	// the nodes of each home shard
{
	std::vector<int> r(S);
	for (int h = 0; h < S; h++)
		r[h] = N / S + (h < N % S ? 1 : 0);
	return r;
}

// The odds that every shard is still stored by a node left when k of N nodes are killed, each node storing the c
// shards from its home on (Layout's storage with one rack, which --check holds it to). Shard q is lost exactly when
// homes q - c + 1 .. q have lost all their nodes, so this is a dynamic program over the ring of homes: the state is
// how many homes in a row at the end have lost all their nodes, each home's factor a polynomial in the number of its
// nodes killed, and the answer the coefficient of x^k over C(N, k). The factors are taken at p = k / N (each node
// killed with probability p), so that the coefficients are probabilities, not counts near 2^N. wrap false forgets
// that the ring closes (--broken).
double odds_stored(int N, int c, int k, int S, bool wrap = true)
{
	c = std::min(c, S);
	if (k <= 0)
		return 1.0;
	if (k >= N)
		return 0.0;
	const std::vector<int> r = home_counts(N, S);
	const double p = (double)k / N;
	const int L = k + 1;	// only the coefficients up to x^k matter
	auto shift = [&](const Poly &f, int n, double w) {	// f x^n w
		Poly g(L);
		for (int i = n; i < L; i++)
			g[i] = f[i - n] * w;
		return g;
	};
	std::map<int, Poly> alive;	// by a home's n nodes: P(j of them killed), j < n (the home keeps a node)
	for (int n : r)
		if (!alive.count(n)) {
			Poly a(n);
			for (int j = 0; j < n; j++) {
				double comb = 1;
				for (int i = 1; i <= j; i++)
					comb = comb * (n - j + i) / i;
				a[j] = std::round(comb) * std::pow(p, j) * std::pow(1 - p, n - j);
			}
			alive[n] = a;
		}
	auto times = [&](const Poly &f, const Poly &a) {	// f a, up to x^k
		Poly g(L);
		for (int i = 0; i < L; i++)
			for (int j = 0; j < (int)a.size() && i + j < L; j++)
				g[i + j] += f[i] * a[j];
		return g;
	};
	double total = 0;
	for (int a = 0; a < c; a++) {	// the run at the start: homes 0 .. a - 1 lost all their nodes, home a did not
		Poly f(L);
		f[0] = 1.0;
		for (int h = 0; h < a; h++)
			f = shift(f, r[h], std::pow(p, r[h]));
		f = times(f, alive[r[a]]);
		std::vector<Poly> state(c, Poly(L));	// by the run of homes at the end that lost all their nodes
		state[0] = f;
		for (int h = a + 1; h < S; h++) {
			Poly sum(L);
			for (const Poly &s : state)
				for (int i = 0; i < L; i++)
					sum[i] += s[i];
			std::vector<Poly> next;
			next.push_back(times(sum, alive[r[h]]));
			for (int t = 0; t < c - 1; t++)
				next.push_back(shift(state[t], r[h], std::pow(p, r[h])));
			state = std::move(next);
		}
		double ends = 0;	// the run at the end joined to the one at the start: fewer than c in all
		for (int t = 0; t < c; t++)
			if (a + t < c || !wrap)
				ends += state[t][k];
		total += ends;
	}
	const double log_pmf = std::lgamma(N + 1.0) - std::lgamma(k + 1.0) - std::lgamma(N - k + 1.0) + k * std::log(p) +
			       (N - k) * std::log1p(-p);
	return std::clamp(total / std::exp(log_pmf), 0.0, 1.0);
}

// the nodes the requests need left: one a shard, and one for the coordinator's role, which a node takes on without a
// shard (it leaves its own)
int nodes_needed(int S)
{
	return S + 1;
}

double odds_completed(int N, int c, int k, int S, bool wrap = true)
{
	return N - k >= nodes_needed(S) ? odds_stored(N, c, k, S, wrap) : 0.0;
}

// the most of N nodes that can be killed with the odds of completing at least `odds` (the odds only fall as k
// grows: a kill set's subsets leave at least as much)
int most_killed(int N, int c, double odds, int S)
{
	int lo = 0, hi = N - nodes_needed(S);
	if (odds_completed(N, c, hi, S) >= odds)
		return hi;
	while (hi - lo > 1) {
		const int mid = (lo + hi) / 2;
		(odds_completed(N, c, mid, S) >= odds ? lo : hi) = mid;
	}
	return lo;
}

// the fewest and most nodes a shard's checkpoint is sent to at the start: those off the shard that store it, the
// nodes of the c - 1 homes before it
std::pair<int, int> checkpoint_receivers(int N, int c, int S)
{
	const std::vector<int> r = home_counts(N, S);
	int lo = N, hi = 0;
	for (int q = 0; q < S; q++) {
		int n = 0;
		for (int j = 1; j < std::min(c, S); j++)
			n += r[((q - j) % S + S) % S];
		lo = std::min(lo, n);
		hi = std::max(hi, n);
	}
	return { lo, hi };
}

// ---------------------------------------------------------------- what a kill set leaves

std::vector<int> unstored(const Layout &layout, const std::vector<bool> &dead)	// the shards no node left stores
{
	std::vector<bool> stored(layout.S);
	for (int n = 0; n < layout.N; n++)
		if (!dead[n])
			for (int q : layout.stores[n])
				stored[q] = true;
	std::vector<int> out;
	for (int q = 0; q < layout.S; q++)
		if (!stored[q])
			out.push_back(q);
	return out;
}

// a largest matching of shards to the nodes left that store them (a node serves one shard; Kuhn's augmenting paths)
int shards_matched(const Layout &layout, const std::vector<bool> &dead)
{
	std::vector<std::vector<int>> by_shard(layout.S);
	for (int n = 0; n < layout.N; n++)
		if (!dead[n])
			for (int q : layout.stores[n])
				by_shard[q].push_back(n);
	std::vector<int> owner(layout.N, -1);
	std::vector<bool> seen;
	std::function<bool(int)> augment = [&](int q) {
		for (int n : by_shard[q]) {
			if (seen[n])
				continue;
			seen[n] = true;
			if (owner[n] < 0 || augment(owner[n])) {
				owner[n] = q;
				return true;
			}
		}
		return false;
	};
	int matched = 0;
	for (int q = 0; q < layout.S; q++) {
		seen.assign(layout.N, false);
		matched += augment(q);
	}
	return matched;
}

std::string node_set(const std::vector<int> &sorted)	// 0-3,7
{
	std::string out;
	for (size_t i = 0; i < sorted.size();) {
		size_t j = i;
		while (j + 1 < sorted.size() && sorted[j + 1] == sorted[j] + 1)
			j++;
		out += (out.empty() ? "" : ",") + (i == j ? std::format("{}", sorted[i]) : std::format("{}-{}", sorted[i], sorted[j]));
		i = j + 1;
	}
	return out;
}

uint64_t below(std::mt19937_64 &rng, uint64_t m)	// uniform in [0, m)
{
	const uint64_t limit = UINT64_MAX - UINT64_MAX % m;
	uint64_t x;
	do
		x = rng();
	while (x >= limit);
	return x % m;
}

std::vector<int> draw_killed(std::mt19937_64 &rng, int N, int k)	// k of 0 .. N - 1, without replacement, sorted
{
	std::vector<int> pool(N);
	for (int n = 0; n < N; n++)
		pool[n] = n;
	for (int i = 0; i < k; i++)
		std::swap(pool[i], pool[i + below(rng, N - i)]);
	std::vector<int> killed(pool.begin(), pool.begin() + k);
	std::sort(killed.begin(), killed.end());
	return killed;
}

// --draw: the nodes killed, whether the requests can be completed, the shards no node left stores, the homes that
// lost all their nodes, the shards whose first node (the one on it at the start) was killed, and the fewest shards
// that must be fetched (S less a largest matching of shards to the nodes left that store them)
void draw(const Layout &layout, int k, uint64_t seed, const std::string &want)
{
	for (uint64_t s = seed; s < seed + 100000; s++) {
		std::mt19937_64 rng(s);
		const std::vector<int> killed = draw_killed(rng, layout.N, k);
		std::vector<bool> dead(layout.N);
		for (int n : killed)
			dead[n] = true;
		const std::vector<int> lost = unstored(layout, dead);
		const int alive = layout.N - k;
		const bool feasible = alive >= nodes_needed(layout.S) && lost.empty();
		if (!want.empty() && feasible != (want == "feasible"))
			continue;
		int homes_lost = 0, first_lost = 0;
		for (int h = 0; h < layout.S; h++) {
			bool all = true;
			for (int n = h; n < layout.N; n += layout.S)
				all = all && dead[n];
			homes_lost += all;
		}
		for (int q = 0; q < std::min(layout.S, layout.N); q++)
			first_lost += dead[q];
		std::string unstored_list;
		for (int q : lost)
			unstored_list += (unstored_list.empty() ? "" : ", ") + std::format("{}", q);
		const std::string fetches = feasible ? std::format("{}", layout.S - shards_matched(layout, dead)) : "null";
		std::println("{{\"N\": {}, \"c\": {}, \"k\": {}, \"S\": {}, \"seed\": {}, \"killed\": \"{}\", \"alive\": {}, "
			     "\"feasible\": {}, \"unstored\": [{}], \"homes_lost\": {}, \"first_nodes_lost\": {}, "
			     "\"fetches_at_least\": {}}}",
			     layout.N, layout.store, k, layout.S, s, node_set(killed), alive, feasible ? "true" : "false",
			     unstored_list, homes_lost, first_lost, fetches);
		return;
	}
	throw std::runtime_error(std::format("survival-odds: no {} kill set of {} in 100000 seeds from {}", want, k, seed));
}

// --racks: racks of D nodes in order (the last one smaller), each count of them lost for good at once (every count
// of up to 64 racks, of more each 5%), rack_draws draws a count
void racks(int G, int P, int N, int c, int D, uint64_t seed)
{
	const Layout layout = ring_layout(G, P, N, c, D);
	std::map<int, std::vector<int>> by_rack;
	for (int n = 0; n < N; n++)
		by_rack[layout.rack_of(n)].push_back(n);
	std::vector<std::vector<int>> units;
	for (const auto &[d, ns] : by_rack)
		units.push_back(ns);
	const int M = (int)units.size();
	if (M < 2)
		throw std::invalid_argument(
			std::format("survival-odds: --racks: racks of {} of {} nodes are one rack (its nodes: --odds)", D, N));
	std::println("{}x{} {} nodes storing {}, racks of {}: {} racks; {} draws a point", G, P, N, c, D, M, rack_draws);
	std::vector<int> ks;
	if (M <= 64)
		for (int k = 1; k <= M; k++)
			ks.push_back(k);
	else
		for (int i = 1; i <= 20; i++)
			ks.push_back((int)(i * M / 20.0 + 0.5));
	std::mt19937_64 rng(seed);
	for (int k : ks) {
		int ok = 0;
		for (int t = 0; t < rack_draws; t++) {
			std::vector<bool> dead(N);
			int left = N;
			for (int u : draw_killed(rng, M, k))
				for (int n : units[u]) {
					dead[n] = true;
					left--;
				}
			ok += left >= nodes_needed(layout.S) && unstored(layout, dead).empty();
		}
		std::println("  {} of {} racks lost ({:.0f}%): survives {:.1f}%", k, M, 100.0 * k / M, 100.0 * ok / rack_draws);
		if (ok == 0)
			break;
	}
}

// ---------------------------------------------------------------- the tables and the check

void tables(int S)
{
	std::println("Odds that the requests can be completed when k = round(f N) of N nodes are killed at once, drawn at "
		     "random; S = {} shards, each node storing c\n", S);
	std::string head;
	for (double f : table_fractions)
		head += std::format("{}{:>5.0f}%", head.empty() ? "" : " ", f * 100);
	std::println(" c     N  {}   at 90%  at 50%  1 - (S+1)/N   a checkpoint sent to (MB, s on one link)", head);
	for (int c : table_stores) {
		for (int N : table_nodes) {
			if (N < nodes_needed(S))
				continue;
			std::string cells;
			for (double f : table_fractions)
				cells += std::format("{}{:>6.3f}", cells.empty() ? "" : " ",
						     odds_completed(N, c, (int)std::nearbyint(f * N), S));
			const double s90 = (double)most_killed(N, c, 0.9, S) / N, s50 = (double)most_killed(N, c, 0.5, S) / N;
			const auto [lo, hi] = checkpoint_receivers(N, c, S);
			const double mb = hi * checkpoint_mb;
			std::println("{:>2} {:>5}  {}   {:>5.1f}%  {:>5.1f}%  {:>9.1f}%   {}-{} nodes ({:.1f} MB, {:.2f} s)", c, N,
				     cells, s90 * 100, s50 * 100, (1 - (double)nodes_needed(S) / N) * 100, lo, hi, mb, mb * 8 / link_mbit);
		}
		std::println("");
	}
}

// The exact odds against every kill set of small layouts (one stage of S shards), the sets judged from the layout's
// storage (Layout::set_racks), not from the homes; then against random draws on G x P layouts. False if any differs.
bool check(int G, int P, bool wrap)
{
	bool ok = true;
	double worst = 0;
	const std::pair<int, std::vector<int>> small[] = { { 4, { 4, 6, 9, 12 } }, { 5, { 5, 7, 11, 15 } }, { 7, { 7, 9, 15 } } };
	for (const auto &[S, Ns] : small)
		for (int N : Ns)
			for (int c = 1; c <= 3; c++) {
				const Layout layout = ring_layout(1, S, N, c, 0);
				std::vector<double> stored(N + 1), sets(N + 1);	// by the nodes killed
				for (uint32_t mask = 0; mask < (1u << N); mask++) {
					std::vector<bool> dead(N);
					for (int n = 0; n < N; n++)
						dead[n] = mask >> n & 1;
					const int k = __builtin_popcount(mask);
					sets[k]++;
					stored[k] += unstored(layout, dead).empty();
				}
				for (int k = 0; k <= N; k++) {
					const double d = std::abs(odds_stored(N, c, k, S, wrap) - stored[k] / sets[k]);
					worst = std::max(worst, d);
					ok = ok && d <= 1e-9;
				}
			}
	std::println("check, every kill set of S = 4, 5 (N up to 3S) and 7 (up to 2S + 1), c 1-3, every k: largest "
		     "difference {:.1e}", worst);
	const int T = 20000;
	const struct { int N, c; double f; } large[] = { { 256, 3, 0.25 }, { 512, 3, 0.25 }, { 512, 5, 0.5 },
							 { 768, 5, 0.6 },  { 1024, 5, 0.7 }, { 1024, 8, 0.75 } };
	std::mt19937_64 rng(1);
	for (const auto &x : large) {
		const Layout layout = ring_layout(G, P, x.N, x.c, 0);
		const int k = (int)std::nearbyint(x.f * x.N);
		int survived = 0;
		for (int t = 0; t < T; t++) {
			std::vector<bool> dead(x.N);
			for (int n : draw_killed(rng, x.N, k))
				dead[n] = true;
			survived += unstored(layout, dead).empty();
		}
		const double drawn = (double)survived / T, got = odds_stored(x.N, x.c, k, layout.S, wrap);
		const double sigma = std::sqrt(std::max(got * (1 - got), 1e-4) / T);
		const bool good = std::abs(drawn - got) <= 4 * sigma;
		ok = ok && good;
		std::println("check, {} random kill sets of {} of {}, c = {}: computed {:.4f}, drawn {:.4f} ({:+.1f} sigma){}", T, k,
			     x.N, x.c, got, drawn, (drawn - got) / sigma, good ? "" : "  DIFFERS");
	}
	return ok;
}

// ---------------------------------------------------------------- the command line

const char *const usage_text = "usage: survival-odds [--stages G] [--P P]\n"
			  "       survival-odds [--stages G] [--P P] --odds N C K...\n"
			  "       survival-odds [--stages G] [--P P] --most N C ODDS...\n"
			  "       survival-odds [--stages G] [--P P] --racks N C D [--seed S]\n"
			  "       survival-odds [--stages G] [--P P] --draw N C K SEED [--rack-size D] "
			  "[--want feasible|infeasible]\n"
			  "       survival-odds [--stages G] [--P P] --check | --broken";

// the error of a bad command line: what is wrong, then the usage
std::invalid_argument usage(std::string_view wrong)
{
	return std::invalid_argument(std::format("survival-odds: {}\n{}", wrong, usage_text));
}

// s as a whole number or a real one, all of it
template <typename T> T number(const char *s)
{
	const char *end = s + std::strlen(s);
	T v;
	const auto [p, ec] = std::from_chars(s, end, v);
	if (ec != std::errc() || p != end)
		throw usage(std::format("not a number: {}", s));
	return v;
}

}	// namespace

}	// namespace experiments

using namespace experiments;

int main(int argc, char **argv)
try {
	int G = 14, P = 16, rack_size = 0, seed = 1;
	std::string mode, want;
	std::vector<const char *> args;	// the mode's
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if ((a == "--stages" || a == "--P" || a == "--rack-size" || a == "--seed" || a == "--want") && i + 1 < argc) {
			const char *v = argv[++i];
			if (a == "--want")
				want = v;
			else
				(a == "--stages" ? G : a == "--P" ? P : a == "--rack-size" ? rack_size : seed) = number<int>(v);
		} else if (a.starts_with("--") && mode.empty())
			mode = a;
		else if (!mode.empty() && !a.starts_with("--"))
			args.push_back(argv[i]);
		else
			throw usage(std::format("unexpected {}", a));
	}
	const int S = G * P;
	if (G < 1 || P < 1 || rack_size < 0 || seed < 0)
		throw usage("--stages and --P at least 1, --rack-size and --seed at least 0");
	if (!want.empty() && want != "feasible" && want != "infeasible")
		throw usage("--want feasible or infeasible");
	if (mode.empty()) {
		tables(S);
		return 0;
	}
	if (mode != "--odds" && mode != "--most" && mode != "--racks" && mode != "--draw" && mode != "--check" &&
	    mode != "--broken")
		throw usage(std::format("no mode {}", mode));
	if (mode == "--check" || mode == "--broken") {
		const bool ok = check(G, P, mode == "--check");
		std::println("check: {}", ok ? "PASS" : "FAIL");
		return ok ? 0 : 1;
	}
	if (args.size() < 2)
		throw usage(std::format("{} N C ...", mode));
	const int N = number<int>(args[0]), c = number<int>(args[1]);
	if (N < nodes_needed(S) || c < 1)
		throw usage(std::format("N at least S + 1 = {}, C at least 1", nodes_needed(S)));
	const std::vector<const char *> rest(args.begin() + 2, args.end());
	if (mode == "--odds" || mode == "--most") {
		if (rest.empty())
			throw usage(std::format("{} N C and one value or more", mode));
		for (const char *x : rest)
			if (mode == "--odds") {
				const int k = number<int>(x);
				if (k < 0 || k > N)
					throw usage(std::format("K from 0 to N: {}", x));
				std::println("{} {:.17g}", k, odds_completed(N, c, k, S));
			} else {
				const double odds = number<double>(x);
				if (!(odds > 0 && odds <= 1))
					throw usage(std::format("ODDS above 0, at most 1: {}", x));
				std::println("{} {}", x, most_killed(N, c, odds, S));
			}
	} else if (mode == "--racks") {
		if (rest.size() != 1)
			throw usage("--racks N C D");
		const int D = number<int>(rest[0]);
		if (D < 1)
			throw usage("D at least 1");
		racks(G, P, N, c, D, seed);
	} else {	// --draw
		if (rest.size() != 2)
			throw usage("--draw N C K SEED");
		const int k = number<int>(rest[0]), s = number<int>(rest[1]);
		if (k < 0 || k > N || s < 0)
			throw usage("K from 0 to N, SEED at least 0");
		draw(ring_layout(G, P, N, c, rack_size), k, s, want);
	}
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
