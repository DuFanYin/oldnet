// survival-odds: the odds that the requests can still be completed when nodes of a layout, drawn at random, are
// killed at once. The odds are exact. It can also draw a kill set for a run. No protocol is run.
//
//   survival-odds                         prints the tables: nodes that store 3, 5 or 8 shards, 2 to 5 nodes a shard
//   survival-odds --odds N C K...         prints for each K the probability that the requests finish when K of N nodes
//                                         are killed, each node storing C shards
//   survival-odds --most N C ODDS...      prints for each of ODDS the most of N nodes that may be killed for the
//                                         requests to finish with at least that probability
//   survival-odds --draw N C K SEED [--want feasible|infeasible]
//                                         kills K of N nodes, drawn from SEED (or from the first seed after it whose
//                                         kill set is as wanted), and prints what they leave, as JSON
//   survival-odds --check                 compares the exact odds with every kill set of small layouts and with draws
//                                         on large ones; exit 1 if any differs
//   survival-odds --broken                the same check of odds that are wrong on purpose (blocks_of_homes): it must
//                                         fail
//
// Each takes [--stages G] [--shards-per-stage P] too. The layout is make_block_layout's of G x P shards (the target
// layout's 20 x 16 unless given): node n's home is shard n mod S, and a node stores its home's block of at most C
// consecutive shards.
//
// The requests can be completed if and only if at least S nodes are left, one a shard, and every shard is stored by a
// node left. Any node left can take any shard: it loads the shard from its storage or fetches it from a node that
// stores it.
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <print>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "protocol/base/layout.h"

using protocol::Layout;
using protocol::make_block_layout;

namespace {

// ---------------------------------------------------------------- the exact odds

using Polynomial = common::IndexedVector<double>;  // the coefficients of x^0, x^1, ..

// How many nodes have each shard as their home.
common::IndexedVector<int> count_nodes_by_home(int N, int S)
{
	protocol::Layout layout;
	layout.S = S;
	layout.N = N;
	common::IndexedVector<int> node_counts(S);
	for (int home = 0; home < S; home++)
		node_counts[home] = layout.home_node_count(home);
	return node_counts;
}

// Where each block of homes begins, then S: the layout's blocks (protocol::block_starts), which are as even as they can
// be. forgets_even_blocks: every block has shards_per_node homes but the last, which has the rest. The odds of these
// blocks are not the layout's.
std::vector<int> blocks_of_homes(int S, int shards_per_node, bool forgets_even_blocks)
{
	if (!forgets_even_blocks)
		return protocol::block_starts(S, shards_per_node);
	std::vector<int> starts;
	for (int home = 0; home < S; home += std::max(shards_per_node, 1))
		starts.push_back(home);
	starts.push_back(S);
	return starts;
}

// The log of the probability that exactly killed_count of node_count nodes are killed, each with probability p.
double log_probability(int node_count, int killed_count, double p)
{
	return std::lgamma(node_count + 1.0) - std::lgamma(killed_count + 1.0) -
		std::lgamma(node_count - killed_count + 1.0) + killed_count * std::log(p) +
		(node_count - killed_count) * std::log1p(-p);
}

// The odds that every shard is still stored by a node left when killed_count of N nodes are killed.
//
// A block's shards are lost exactly when every node whose home is in the block is killed, and the blocks do not
// overlap. So each block gives a polynomial in the number of its nodes killed, over the numbers that leave it a node.
// The coefficient of x^killed_count in their product, over that of all the ways to kill killed_count of N nodes, is the
// answer. Each node is taken as killed with probability killed_count / N: the coefficients are then probabilities, not
// counts near 2^N.
double odds_all_stored(int N, int shards_per_node, int killed_count, int S, bool forgets_even_blocks = false)
{
	if (killed_count <= 0)
		return 1.0;
	if (killed_count >= N)
		return 0.0;
	const common::IndexedVector<int> node_counts = count_nodes_by_home(N, S);
	const std::vector<int> starts = blocks_of_homes(S, shards_per_node, forgets_even_blocks);
	const double p = common::ratio(killed_count, N);
	const int term_count = killed_count + 1;  // no coefficient above x^killed_count matters
	std::map<int, Polynomial> factors;        // by a block's number of nodes
	const auto factor_of = [&](int block_nodes) -> const Polynomial & {
		const auto [it, is_new] = factors.try_emplace(block_nodes);
		if (is_new) {
			Polynomial &factor = it->second;
			factor.assign(std::min(block_nodes, term_count), 0.0);
			for (int killed = 0; killed < factor.size(); killed++)
				factor[killed] = std::exp(log_probability(block_nodes, killed, p));
		}
		return it->second;
	};
	Polynomial product(term_count);
	product[0] = 1.0;
	for (size_t block = 0; block + 1 < starts.size(); block++) {
		int block_nodes = 0;
		for (int home = starts[block]; home < starts[block + 1]; home++)
			block_nodes += node_counts[home];
		const Polynomial &factor = factor_of(block_nodes);
		Polynomial next_product(term_count);
		for (int i = 0; i < term_count; i++)
			if (product[i] != 0)
				for (int j = 0; j < factor.size() && i + j < term_count; j++)
					next_product[i + j] += product[i] * factor[j];
		product = std::move(next_product);
	}
	return std::clamp(product[killed_count] / std::exp(log_probability(N, killed_count, p)), 0.0, 1.0);
}

// The odds that the requests can still be completed: a node is left for each shard too.
double odds_completed(int N, int shards_per_node, int killed_count, int S)
{
	return N - killed_count >= S ? odds_all_stored(N, shards_per_node, killed_count, S) : 0.0;
}

// The most of N nodes that can be killed with the odds of completing at least `odds`. The odds only fall as more are
// killed: a part of a kill set leaves at least as much as the whole.
int max_killed(int N, int shards_per_node, double odds, int S)
{
	int enough = 0, too_many = N - S;
	if (odds_completed(N, shards_per_node, too_many, S) >= odds)
		return too_many;
	while (too_many - enough > 1) {
		const int middle = (enough + too_many) / 2;
		(odds_completed(N, shards_per_node, middle, S) >= odds ? enough : too_many) = middle;
	}
	return enough;
}

// ---------------------------------------------------------------- what a kill set leaves

// The shards that no node left stores.
std::vector<int> find_unstored_shards(const Layout &layout, const common::IndexedVector<bool> &is_killed)
{
	common::IndexedVector<bool> is_stored(layout.S);
	for (int node = 0; node < layout.N; node++)
		if (!is_killed[node])
			for (int shard : layout.assigned_shards(node))
				is_stored[shard] = true;
	std::vector<int> unstored;
	for (int shard = 0; shard < layout.S; shard++)
		if (!is_stored[shard])
			unstored.push_back(shard);
	return unstored;
}

// How many shards can be served at once by nodes left that store them, a node one shard: a largest matching, by Kuhn's
// augmenting paths.
int count_matched_shards(const Layout &layout, const common::IndexedVector<bool> &is_killed)
{
	common::IndexedVector<std::vector<int>> nodes_by_shard(layout.S);
	for (int node = 0; node < layout.N; node++)
		if (!is_killed[node])
			for (int shard : layout.assigned_shards(node))
				nodes_by_shard[shard].push_back(node);
	common::IndexedVector<int> shard_of_node(layout.N, -1);
	common::IndexedVector<bool> is_tried;
	std::function<bool(int)> match = [&](int shard) {
		for (int node : nodes_by_shard[shard]) {
			if (is_tried[node])
				continue;
			is_tried[node] = true;
			if (shard_of_node[node] < 0 || match(shard_of_node[node])) {
				shard_of_node[node] = shard;
				return true;
			}
		}
		return false;
	};
	int matched_count = 0;
	for (int shard = 0; shard < layout.S; shard++) {
		is_tried.assign(layout.N, false);
		matched_count += match(shard);
	}
	return matched_count;
}

// Sorted nodes as text: 0-3,7
std::string node_ranges_text(const std::vector<int> &nodes)
{
	std::string text;
	for (size_t first = 0; first < nodes.size();) {
		size_t last = first;
		while (last + 1 < nodes.size() && nodes[last + 1] == nodes[last] + 1)
			last++;
		text += (text.empty() ? "" : ",") +
			(first == last ? std::format("{}", nodes[first])
				       : std::format("{}-{}", nodes[first], nodes[last]));
		first = last + 1;
	}
	return text;
}

// A number drawn uniformly from 0 to count - 1.
uint64_t draw_below(std::mt19937_64 &rng, uint64_t count)
{
	const uint64_t limit = UINT64_MAX - UINT64_MAX % count;
	uint64_t drawn;
	do
		drawn = rng();
	while (drawn >= limit);
	return drawn % count;
}

// killed_count of the nodes 0 to N - 1, drawn without replacement, sorted.
std::vector<int> draw_killed(std::mt19937_64 &rng, int N, int killed_count)
{
	common::IndexedVector<int> pool(N);
	for (int node = 0; node < N; node++)
		pool[node] = node;
	for (int i = 0; i < killed_count; i++)
		std::swap(pool[i], pool[i + common::narrow<int>(draw_below(rng, static_cast<uint64_t>(N - i)))]);
	std::vector<int> killed(pool.begin(), pool.begin() + killed_count);
	std::sort(killed.begin(), killed.end());
	return killed;
}

common::IndexedVector<bool> mark_killed(int N, const std::vector<int> &killed)
{
	common::IndexedVector<bool> is_killed(N);
	for (int node : killed)
		is_killed[node] = true;
	return is_killed;
}

// Prints a kill set and what it leaves, as one JSON object. homes_lost: the shards that lost every node whose home they
// are. first_nodes_lost: the shards whose first node, the one that serves them at the start, is killed.
// fetches_at_least: how many shards, at the least, a node must serve that does not store them, and so has to fetch
// (null if the requests cannot be completed).
void print_kill_set(const Layout &layout, uint64_t seed, const std::vector<int> &killed, bool is_feasible)
{
	const common::IndexedVector<bool> is_killed = mark_killed(layout.N, killed);
	int homes_lost = 0, first_nodes_lost = 0;
	for (int home = 0; home < layout.S; home++) {
		bool all_killed = true;
		for (int node = home; node < layout.N; node += layout.S)
			all_killed = all_killed && is_killed[node];
		homes_lost += all_killed;
	}
	for (int shard = 0; shard < std::min(layout.S, layout.N); shard++)
		first_nodes_lost += is_killed[shard];
	std::string unstored;
	for (int shard : find_unstored_shards(layout, is_killed))
		unstored += std::format("{}{}", unstored.empty() ? "" : ", ", shard);
	const std::string fetches =
		is_feasible ? std::format("{}", layout.S - count_matched_shards(layout, is_killed)) : "null";
	std::println("{{\"N\": {}, \"c\": {}, \"k\": {}, \"S\": {}, \"seed\": {}, \"killed\": \"{}\", \"alive\": {}, "
		     "\"feasible\": {}, \"unstored\": [{}], \"homes_lost\": {}, \"first_nodes_lost\": {}, "
		     "\"fetches_at_least\": {}}}",
		layout.N, layout.shards_per_node, killed.size(), layout.S, seed, node_ranges_text(killed),
		layout.N - common::narrow<int>(killed.size()), is_feasible ? "true" : "false", unstored, homes_lost,
		first_nodes_lost, fetches);
}

// --draw: prints the first kill set that is as wanted, of those of first_seed and the seeds after it. wanted:
// "feasible", "infeasible", or "" for any.
void draw_kill_set(const Layout &layout, int killed_count, uint64_t first_seed, const std::string &wanted)
{
	const uint64_t seed_count = 100000;
	for (uint64_t seed = first_seed; seed < first_seed + seed_count; seed++) {
		std::mt19937_64 rng(seed);
		const std::vector<int> killed = draw_killed(rng, layout.N, killed_count);
		const bool is_feasible = layout.N - killed_count >= layout.S &&
			find_unstored_shards(layout, mark_killed(layout.N, killed)).empty();
		if (wanted.empty() || is_feasible == (wanted == "feasible")) {
			print_kill_set(layout, seed, killed, is_feasible);
			return;
		}
	}
	throw std::runtime_error(std::format("survival-odds: no {} kill set of {} in {} seeds from {}", wanted,
		killed_count, seed_count, first_seed));
}

// ---------------------------------------------------------------- the tables and the check

void print_tables(int S)
{
	const double killed_fractions[] = { 0.25, 0.50, 0.75 };
	std::println(
		"The probability that the requests still finish when a fraction of the N nodes, drawn at random, is killed "
		"at once; and the most that may be killed for them to finish with probability 99% (and 90%), against all "
		"that the count of nodes allows, 1 - S/N. S = {} shards, each node storing c\n",
		S);
	std::string head;
	for (double fraction : killed_fractions)
		head += std::format("{}{:>8.0f}%", head.empty() ? "" : " ", fraction * 100);
	std::println(" c     N  {}   for 99%  for 90%    1 - S/N", head);
	for (int shards_per_node : { 3, 5, 8 }) {
		for (int nodes_per_shard : { 2, 3, 4, 5 }) {
			const int N = S * nodes_per_shard;
			std::string cells;
			for (double fraction : killed_fractions) {
				const int killed_count = static_cast<int>(std::nearbyint(fraction * N));
				cells += std::format("{}{:>8.4f}%", cells.empty() ? "" : " ",
					100 * odds_completed(N, shards_per_node, killed_count, S));
			}
			const double for_99 = common::ratio(max_killed(N, shards_per_node, 0.99, S), N),
				     for_90 = common::ratio(max_killed(N, shards_per_node, 0.9, S), N);
			std::println("{:>2} {:>5}  {}   {:>6.1f}%  {:>6.1f}%  {:>9.1f}%", shards_per_node, N, cells,
				for_99 * 100, for_90 * 100, (1 - common::ratio(S, N)) * 100);
		}
		std::println("");
	}
}

// Compares the odds with every kill set of small layouts, of one stage of S shards. What a kill set leaves is judged
// from the layout's storage, not from its blocks. False if any differs.
bool check_every_kill_set(bool forgets_even_blocks)
{
	const struct {
		int S;
		std::vector<int> node_counts;
	} small_layouts[] = { { 4, { 4, 6, 9, 12 } }, { 5, { 5, 7, 11, 15 } }, { 7, { 7, 9, 15 } } };
	double max_difference = 0;
	for (const auto &[S, node_counts] : small_layouts)
		for (int N : node_counts)
			for (int shards_per_node = 1; shards_per_node <= 3; shards_per_node++) {
				const Layout layout = make_block_layout(1, S, N, shards_per_node);
				// by how many nodes are killed: the kill sets, and those that leave every shard stored
				common::IndexedVector<int> set_counts(N + 1), stored_counts(N + 1);
				for (uint32_t kill_set = 0; kill_set < (1u << N); kill_set++) {
					common::IndexedVector<bool> is_killed(N);
					for (int node = 0; node < N; node++)
						is_killed[node] = kill_set >> node & 1;
					const int killed_count = std::popcount(kill_set);
					set_counts[killed_count]++;
					stored_counts[killed_count] += find_unstored_shards(layout, is_killed).empty();
				}
				for (int killed_count = 0; killed_count <= N; killed_count++) {
					const double computed = odds_all_stored(
						N, shards_per_node, killed_count, S, forgets_even_blocks);
					max_difference = std::max(max_difference,
						std::abs(computed -
							common::ratio(stored_counts[killed_count],
								set_counts[killed_count])));
				}
			}
	std::println("check, every kill set of S = 4, 5 (N up to 3S) and 7 (up to 2S), c 1-3, every k: largest "
		     "difference {:.1e}",
		max_difference);
	return max_difference <= 1e-9;
}

// Compares the odds with random kill sets of large layouts of G stages of P shards. False if any differs by more than
// four standard deviations.
bool check_random_kill_sets(int G, int P, bool forgets_even_blocks)
{
	const int draw_count = 20000;
	const struct {
		int N, shards_per_node;
		double killed_fraction;
	} large_layouts[] = { { 256, 3, 0.25 }, { 512, 3, 0.25 }, { 512, 5, 0.5 }, { 768, 5, 0.6 }, { 1024, 5, 0.7 },
		{ 1024, 8, 0.75 } };
	bool all_agree = true;
	std::mt19937_64 rng(1);
	for (const auto &[N, shards_per_node, killed_fraction] : large_layouts) {
		const Layout layout = make_block_layout(G, P, N, shards_per_node);
		const int killed_count = static_cast<int>(std::nearbyint(killed_fraction * N));
		int stored_count = 0;
		for (int i = 0; i < draw_count; i++) {
			const std::vector<int> killed = draw_killed(rng, N, killed_count);
			stored_count += find_unstored_shards(layout, mark_killed(N, killed)).empty();
		}
		const double drawn = common::ratio(stored_count, draw_count);
		const double computed =
			odds_all_stored(N, shards_per_node, killed_count, layout.S, forgets_even_blocks);
		const double sigma = std::sqrt(std::max(computed * (1 - computed), 1e-4) / draw_count);
		const bool agrees = std::abs(drawn - computed) <= 4 * sigma;
		all_agree = all_agree && agrees;
		std::println("check, {} random kill sets of {} of {}, c = {}: computed {:.4f}, drawn {:.4f} "
			     "({:+.1f} sigma){}",
			draw_count, killed_count, N, shards_per_node, computed, drawn, (drawn - computed) / sigma,
			agrees ? "" : "  DIFFERS");
	}
	return all_agree;
}

// ---------------------------------------------------------------- the command line

const char *const usage_text =
	"usage: survival-odds [--stages G] [--shards-per-stage P]\n"
	"       survival-odds [--stages G] [--shards-per-stage P] --odds N C K...\n"
	"       survival-odds [--stages G] [--shards-per-stage P] --most N C ODDS...\n"
	"       survival-odds [--stages G] [--shards-per-stage P] --draw N C K SEED [--want feasible|infeasible]\n"
	"       survival-odds [--stages G] [--shards-per-stage P] --check | --broken";

// The error of a bad command line: what is wrong, then the usage.
std::invalid_argument usage(std::string_view wrong)
{
	return std::invalid_argument(std::format("survival-odds: {}\n{}", wrong, usage_text));
}

// The whole of `text` as a number.
template <typename Number> Number number_of(const char *text)
{
	const char *end = text + std::strlen(text);
	Number number;
	const auto [parsed_to, error] = std::from_chars(text, end, number);
	if (error != std::errc() || parsed_to != end)
		throw usage(std::format("not a number: {}", text));
	return number;
}

}  // namespace

int main(int argc, char **argv)
try {
	int G = protocol::TargetLayout::G, P = protocol::TargetLayout::P;
	std::string mode, wanted;
	std::vector<const char *> mode_args;
	for (int index = 1; index < argc; index++) {
		const std::string option = argv[index];
		if (option == "--stages" && index + 1 < argc)
			G = number_of<int>(argv[++index]);
		else if (option == "--shards-per-stage" && index + 1 < argc)
			P = number_of<int>(argv[++index]);
		else if (option == "--want" && index + 1 < argc)
			wanted = argv[++index];
		else if (option.starts_with("--") && mode.empty())
			mode = option;
		else if (!option.starts_with("--") && !mode.empty())
			mode_args.push_back(argv[index]);
		else
			throw usage(std::format("unexpected {}", option));
	}
	const int S = G * P;
	if (G < 1 || P < 1)
		throw usage("--stages and --shards-per-stage at least 1");
	if (!wanted.empty() && wanted != "feasible" && wanted != "infeasible")
		throw usage("--want feasible or infeasible");
	if (mode.empty()) {
		print_tables(S);
		return 0;
	}
	if (mode != "--odds" && mode != "--most" && mode != "--draw" && mode != "--check" && mode != "--broken")
		throw usage(std::format("no mode {}", mode));
	if (mode == "--check" || mode == "--broken") {
		const bool forgets_even_blocks = mode == "--broken";
		const bool every_agrees = check_every_kill_set(forgets_even_blocks);
		const bool random_agree = check_random_kill_sets(G, P, forgets_even_blocks);
		const bool passes = every_agrees && random_agree;
		std::println("check: {}", passes ? "PASS" : "FAIL");
		return passes ? 0 : 1;
	}
	if (mode_args.size() < 2)
		throw usage(std::format("{} N C ...", mode));
	const int N = number_of<int>(mode_args[0]), shards_per_node = number_of<int>(mode_args[1]);
	if (N < S || shards_per_node < 1)
		throw usage(std::format("N at least S = {}, C at least 1", S));
	const std::vector<const char *> values(mode_args.begin() + 2, mode_args.end());
	if (mode == "--draw") {
		if (values.size() != 2)
			throw usage("--draw N C K SEED");
		const int killed_count = number_of<int>(values[0]);
		if (killed_count < 0 || killed_count > N)
			throw usage("K from 0 to N");
		draw_kill_set(make_block_layout(G, P, N, shards_per_node), killed_count, number_of<uint64_t>(values[1]),
			wanted);
		return 0;
	}
	if (values.empty())
		throw usage(std::format("{} N C and one value or more", mode));
	for (const char *value : values)
		if (mode == "--odds") {
			const int killed_count = number_of<int>(value);
			if (killed_count < 0 || killed_count > N)
				throw usage(std::format("K from 0 to N: {}", value));
			std::println("{} {:.17g}", killed_count, odds_completed(N, shards_per_node, killed_count, S));
		} else {
			const double odds = number_of<double>(value);
			if (!(odds > 0 && odds <= 1))
				throw usage(std::format("ODDS above 0, at most 1: {}", value));
			std::println("{} {}", value, max_killed(N, shards_per_node, odds, S));
		}
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
