#include "protocol/layout.h"

#include <algorithm>

std::vector<int> Layout::near_shards(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= S)
		return out;
	const int g = stage(q), k = rank(q);
	for (int kk = 0; kk < P; kk++)
		out.push_back(shard(g, kk));
	out.push_back(shard(g + 1, k));
	out.push_back(shard(g - 1, k));
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

bool Layout::near(int a, int b) const
{
	if (a < 0 || a >= S || b < 0 || b >= S)
		return false;
	const int d = ((stage(b) - stage(a)) % G + G) % G;
	return d == 0 || ((d == 1 || d == G - 1) && rank(a) == rank(b));
}

Layout ring_layout(int G, int P, int N, int c, int leaf_size)
{
	Layout lay;
	lay.G = G;
	lay.P = P;
	lay.S = G * P;
	lay.N = N;
	lay.store = c;
	lay.store_cap = c + 2;
	lay.stores.resize(N);
	lay.leaf.resize(N);
	for (int n = 0; n < N; n++) {
		for (int j = 0; j < c; j++)
			lay.stores[n].insert((n % lay.S + j) % lay.S);
		lay.leaf[n] = leaf_size > 0 ? n / leaf_size : 0;
	}
	return lay;
}

void stage_switches(Layout &lay, int k)
{
	for (int n = 0; n < lay.N; n++)
		lay.leaf[n] = lay.stage(lay.home(n)) / std::max(k, 1);
}

std::vector<int> rows_order(const Layout &lay, int n)
{
	std::vector<int> near, far;
	for (int k = 1; k <= lay.N; k++) {
		const int h = (n + k) % lay.N;
		if (h == n || !lay.holds_tables(h))
			continue;
		const bool same = n < (int)lay.leaf.size() && h < (int)lay.leaf.size() && lay.leaf[h] == lay.leaf[n];
		(same ? near : far).push_back(h);
	}
	near.insert(near.end(), far.begin(), far.end());
	return near;
}
