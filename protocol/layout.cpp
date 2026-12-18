#include "protocol/layout.h"

#include <algorithm>

namespace protocol {

std::vector<int> Layout::neighbour_shards(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= S)
		return out;
	const int g = stage(q), k = rank(q);
	for (int kk = 0; kk < P; kk++)
		out.push_back(shard(g, kk));
	out.push_back(shard(g + 1, k));
	out.push_back(shard(g - 1, k));
	if (!last_stage(q))	// the head's: its stage's partner, or the shards of the stages it is the partner of
		out.push_back(head_from(g));
	for (int s : head_served(q))
		out.push_back(s);
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

void Layout::set_racks(std::vector<int> by_node)
{
	racks = std::move(by_node);
	several = false;
	homes.clear();
	std::vector<std::set<int>> home_racks(S);	// by shard: the racks of its home nodes
	for (int n = 0; n < N; n++) {
		several = several || rack_of(n) != rack_of(0);
		homes[{ rack_of(n), stage(home(n)) }]++;
		home_racks[home(n)].insert(rack_of(n));
	}
	stores.assign(N, {});
	for (int n = 0; n < N; n++) {
		const int h = home(n), c = std::min(store, S);
		stores[n].insert(h);
		for (int j = 1; j < G && (int)stores[n].size() < c; j++) {
			const int q = shard(stage(h) + j, rank(h));
			if (!home_racks[q].count(rack_of(n)))
				stores[n].insert(q);
		}
		for (int j = 1; (int)stores[n].size() < c; j++)
			stores[n].insert((h + j) % S);
	}
}

int Layout::homes_in(int d, int g) const
{
	auto h = homes.find({ d, g });
	return h != homes.end() ? h->second : 0;
}

bool Layout::neighbours(int a, int b) const
{
	if (a < 0 || a >= S || b < 0 || b >= S)
		return false;
	const int d = ((stage(b) - stage(a)) % G + G) % G;
	return d == 0 || ((d == 1 || d == G - 1) && rank(a) == rank(b)) || head_serves(a, b) || head_serves(b, a);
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

Layout ring_layout(int G, int P, int N, int c, int rack_size)
{
	Layout layout;
	layout.G = G;
	layout.P = P;
	layout.S = G * P;
	layout.N = N;
	layout.store = c;
	layout.store_cap = c + 2;
	std::vector<int> racks(N);
	for (int n = 0; n < N; n++)
		racks[n] = rack_size > 0 ? n / rack_size : 0;
	layout.set_racks(std::move(racks));
	return layout;
}

std::vector<int> rows_order(const Layout &layout, int n, int g)
{
	std::vector<int> near, far;
	for (int k = 1; k <= layout.N; k++) {
		const int h = (n + k) % layout.N;
		if (h == n || !layout.holds_tables(h, g))
			continue;
		(layout.same_rack(n, h) ? near : far).push_back(h);
	}
	near.insert(near.end(), far.begin(), far.end());
	return near;
}

}	// namespace protocol
