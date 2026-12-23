// survival-odds: the odds that the requests can still be completed when nodes of a layout, drawn at random, are
// killed at once (exact); and a kill set for a run, as JSON. No protocol is run.
//
//   survival-odds [--stages G] [--P P]               the tables: nodes storing 3, 5 or 8 shards, S k + 1 nodes (k = 2 to 5)
//   survival-odds ... --odds N C K...                the probability that the requests finish with K of N nodes killed,
//                                                    each node storing C shards
//   survival-odds ... --most N C ODDS...             the most of N nodes that may be killed for the requests to finish
//                                                    with at least these probabilities
//   survival-odds ... --draw N C K SEED [--want feasible|infeasible]
//                                                    K of N nodes killed, drawn from SEED (or the first seed after it
//                                                    whose set is as wanted): what they leave, as JSON
//   survival-odds ... --check                        the exact odds against every kill set of small layouts and
//                                                    against draws on large ones; exit 1 if any differs
//   survival-odds ... --broken                       --check of odds that take every block as C homes: must fail
//
// The layout is block_layout's: G x P shards (the target layout's 20 x 16 unless given), node n's home shard n mod S, each node storing the
// shards of its home's block (the S homes in blocks of at most C consecutive homes, as even as can be). The requests
// can be completed if and only if at least S + 1 nodes are left (nodes_needed) and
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

#include "protocol/base/layout.h"

namespace experiments {

using protocol::Layout;
using protocol::block_layout;
using protocol::block_starts;

namespace {

const int table_stores[] = { 3, 5, 8 };
const int table_copies[] = { 2, 3, 4, 5 };	// the tables' nodes: S k + 1, k copies of the model and the client's node
const double table_fractions[] = { 0.25, 0.50, 0.75 };
const double checkpoint_mb = 0.5;	// the most a checkpoint of a shard was (docs/results/runtime-240-nodes.md)
const double link_down_mbit = 100;	// the compute node's link down (what it fetches comes in on it)

using Poly = std::vector<double>;	// coefficients of x^0 .. x^k

std::vector<int> home_counts(int N, int S)	// the nodes of each home shard
{
	std::vector<int> r(S);
	for (int h = 0; h < S; h++)
		r[h] = N / S + (h < N % S ? 1 : 0);
	return r;
}

// The blocks of homes: the layout's (block_starts), or, broken, every block c homes but the last (--broken)
std::vector<int> blocks(int S, int c, bool even)
{
	if (even)
		return block_starts(S, c);
	std::vector<int> starts;
	for (int h = 0; h < S; h += std::max(c, 1))
		starts.push_back(h);
	starts.push_back(S);
	return starts;
}

// The odds that every shard is still stored by a node left when k of N nodes are killed, each node storing its home's
// block (the layout's storage, which --check holds it to). A block's shards are lost exactly when every node whose home
// is in it is killed, and the blocks do not overlap: the product of each block's polynomial in the number of its nodes
// killed (those that leave one), and the answer its coefficient of x^k over C(N, k). The factors are taken at p = k / N
// (each node killed with probability p), so that the coefficients are probabilities, not counts near 2^N.
double odds_stored(int N, int c, int k, int S, bool even = true)
{
	if (k <= 0)
		return 1.0;
	if (k >= N)
		return 0.0;
	const std::vector<int> r = home_counts(N, S), starts = blocks(S, c, even);
	const double p = (double)k / N;
	const int L = k + 1;	// only the coefficients up to x^k matter
	std::map<int, Poly> alive;	// by a block's n nodes: P(j of them killed), j < n (the block keeps a node)
	auto alive_of = [&](int n) -> const Poly & {
		auto [it, fresh] = alive.try_emplace(n);
		if (fresh) {
			Poly &a = it->second;
			a.assign((size_t)std::min(n, L), 0.0);
			for (int j = 0; j < (int)a.size(); j++)
				a[j] = std::exp(std::lgamma(n + 1.0) - std::lgamma(j + 1.0) - std::lgamma(n - j + 1.0) + j * std::log(p) +
						(n - j) * std::log1p(-p));
		}
		return it->second;
	};
	Poly f(L);
	f[0] = 1.0;
	for (size_t b = 0; b + 1 < starts.size(); b++) {
		int n = 0;
		for (int h = starts[b]; h < starts[b + 1]; h++)
			n += r[h];
		const Poly &a = alive_of(n);
		Poly g(L);
		for (int i = 0; i < L; i++)
			if (f[i] != 0)
				for (int j = 0; j < (int)a.size() && i + j < L; j++)
					g[i + j] += f[i] * a[j];
		f = std::move(g);
	}
	const double log_pmf = std::lgamma(N + 1.0) - std::lgamma(k + 1.0) - std::lgamma(N - k + 1.0) + k * std::log(p) +
			       (N - k) * std::log1p(-p);
	return std::clamp(f[k] / std::exp(log_pmf), 0.0, 1.0);
}

// the nodes the requests need left: one a shard, and one for the coordinator's role, which a node takes on without a
// shard (it leaves its own)
int nodes_needed(int S)
{
	return S + 1;
}

double odds_completed(int N, int c, int k, int S, bool even = true)
{
	return N - k >= nodes_needed(S) ? odds_stored(N, c, k, S, even) : 0.0;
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

// the fewest and most nodes a shard's checkpoint is sent to at the start: those off the shard that store it, the nodes of
// the other homes of its block
std::pair<int, int> checkpoint_receivers(int N, int c, int S)
{
	const std::vector<int> r = home_counts(N, S), starts = block_starts(S, c);
	int lo = N, hi = 0;
	for (size_t b = 0; b + 1 < starts.size(); b++) {
		int all = 0;
		for (int h = starts[b]; h < starts[b + 1]; h++)
			all += r[h];
		for (int q = starts[b]; q < starts[b + 1]; q++) {
			lo = std::min(lo, all - r[q]);
			hi = std::max(hi, all - r[q]);
		}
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

// ---------------------------------------------------------------- the tables and the check

void tables(int S)
{
	std::println("The probability that the requests still finish when a fraction of the N nodes, drawn at random, is killed "
		     "at once; and the most that may be killed for them to finish with probability 99% (and 90%), against all "
		     "that the count of nodes allows, 1 - (S + 1)/N. S = {} shards, each node storing c\n", S);
	std::string head;
	for (double f : table_fractions)
		head += std::format("{}{:>8.0f}%", head.empty() ? "" : " ", f * 100);
	std::println(" c     N  {}   for 99%  for 90%  1 - (S+1)/N   a checkpoint sent to (MB, s on one link)", head);
	for (int c : table_stores) {
		for (int k : table_copies) {
			const int N = S * k + 1;
			std::string cells;
			for (double f : table_fractions)
				cells += std::format("{}{:>8.4f}%", cells.empty() ? "" : " ",
						     100 * odds_completed(N, c, (int)std::nearbyint(f * N), S));
			const double s99 = (double)most_killed(N, c, 0.99, S) / N, s90 = (double)most_killed(N, c, 0.9, S) / N;
			const auto [lo, hi] = checkpoint_receivers(N, c, S);
			const double mb = hi * checkpoint_mb;
			std::println("{:>2} {:>5}  {}   {:>6.1f}%  {:>6.1f}%  {:>9.1f}%   {}-{} nodes ({:.1f} MB, {:.2f} s)", c, N,
				     cells, s99 * 100, s90 * 100, (1 - (double)nodes_needed(S) / N) * 100, lo, hi, mb, mb * 8 / link_down_mbit);
		}
		std::println("");
	}
}

// The exact odds against every kill set of small layouts (one stage of S shards), the sets judged from the layout's
// storage (block_layout), not from the blocks; then against random draws on G x P layouts. False if any differs.
bool check(int G, int P, bool even)
{
	bool ok = true;
	double worst = 0;
	const std::pair<int, std::vector<int>> small[] = { { 4, { 4, 6, 9, 12 } }, { 5, { 5, 7, 11, 15 } }, { 7, { 7, 9, 15 } } };
	for (const auto &[S, Ns] : small)
		for (int N : Ns)
			for (int c = 1; c <= 3; c++) {
				const Layout layout = block_layout(1, S, N, c);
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
					const double d = std::abs(odds_stored(N, c, k, S, even) - stored[k] / sets[k]);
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
		const Layout layout = block_layout(G, P, x.N, x.c);
		const int k = (int)std::nearbyint(x.f * x.N);
		int survived = 0;
		for (int t = 0; t < T; t++) {
			std::vector<bool> dead(x.N);
			for (int n : draw_killed(rng, x.N, k))
				dead[n] = true;
			survived += unstored(layout, dead).empty();
		}
		const double drawn = (double)survived / T, got = odds_stored(x.N, x.c, k, layout.S, even);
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
			  "       survival-odds [--stages G] [--P P] --draw N C K SEED [--want feasible|infeasible]\n"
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
	int G = protocol::TargetLayout::G, P = protocol::TargetLayout::P;
	std::string mode, want;
	std::vector<const char *> args;	// the mode's
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if ((a == "--stages" || a == "--P" || a == "--want") && i + 1 < argc) {
			const char *v = argv[++i];
			if (a == "--want")
				want = v;
			else
				(a == "--stages" ? G : P) = number<int>(v);
		} else if (a.starts_with("--") && mode.empty())
			mode = a;
		else if (!mode.empty() && !a.starts_with("--"))
			args.push_back(argv[i]);
		else
			throw usage(std::format("unexpected {}", a));
	}
	const int S = G * P;
	if (G < 1 || P < 1)
		throw usage("--stages and --P at least 1");
	if (!want.empty() && want != "feasible" && want != "infeasible")
		throw usage("--want feasible or infeasible");
	if (mode.empty()) {
		tables(S);
		return 0;
	}
	if (mode != "--odds" && mode != "--most" && mode != "--draw" && mode != "--check" && mode != "--broken")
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
	} else {	// --draw
		if (rest.size() != 2)
			throw usage("--draw N C K SEED");
		const int k = number<int>(rest[0]), s = number<int>(rest[1]);
		if (k < 0 || k > N || s < 0)
			throw usage("K from 0 to N, SEED at least 0");
		draw(block_layout(G, P, N, c), k, s, want);
	}
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
