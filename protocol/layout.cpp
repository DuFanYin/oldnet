#include "protocol/layout.h"

#include <algorithm>
#include <cstdlib>

namespace protocol {

std::vector<int> Layout::neighbour_shards(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= S)
		return out;
	const int g = stage(q), k = rank(q);
	for (int kk = 0; kk < P; kk++) {
		out.push_back(shard(g, kk));
		if (g < G - 1)	// the stage after: what this stage hands on, and its handoff to every shard of it
			out.push_back(shard(g + 1, kk));
		if (g > 0)	// the stage before: what it hands on, and its handoff from every shard of it
			out.push_back(shard(g - 1, kk));
	}
	out.push_back(shard(g + 1, k));	// the last stage and stage 0, of the same rank: the tokens
	out.push_back(shard(g - 1, k));
	if (!last_stage(q))	// the head's: its stage's partner, or the shards of the stages it is the partner of
		out.push_back(head_from(g));
	for (int s : head_served(q))
		out.push_back(s);
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

bool Layout::neighbours(int a, int b) const
{
	if (a < 0 || a >= S || b < 0 || b >= S)
		return false;
	const int d = ((stage(b) - stage(a)) % G + G) % G;
	return d == 0 || std::abs(stage(b) - stage(a)) == 1 || ((d == 1 || d == G - 1) && rank(a) == rank(b)) || head_serves(a, b) ||
	       head_serves(b, a);
}

std::vector<int> Layout::head_served(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= S || !last_stage(q))
		return out;
	for (int g = rank(q); g < G - 1; g += P)
		for (int kk = 0; kk < P; kk++)
			out.push_back(shard(g, kk));
	return out;
}

Layout ring_layout(int G, int P, int N, int c)
{
	Layout layout;
	layout.G = G;
	layout.P = P;
	layout.S = G * P;
	layout.N = N;
	layout.store = c;
	layout.store_cap = c + 2;
	layout.stores.assign(N, {});
	for (int n = 0; n < N; n++)
		for (int j = 0; j < std::min(c, layout.S); j++)
			layout.stores[n].insert((layout.home(n) + j) % layout.S);
	return layout;
}

std::vector<int> rows_order(const Layout &layout, int n, int g)
{
	std::vector<int> out;
	for (int k = 1; k <= layout.N; k++) {
		const int h = (n + k) % layout.N;
		if (h != n && layout.holds_tables(h, g))
			out.push_back(h);
	}
	return out;
}

}	// namespace protocol
