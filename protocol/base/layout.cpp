#include "protocol/base/layout.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <stdexcept>

namespace protocol {

std::vector<int> Layout::neighbour_shards(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= S)
		return out;
	const int g = stage(q), k = rank(q);
	for (int kk = 0; kk < P; kk++) {
		out.push_back(shard(g, kk));
		if (g < G - 1)	// stage output and handoff go to every shard of the next stage
			out.push_back(shard(g + 1, kk));
		if (g > 0)	// and come from every shard of the stage before
			out.push_back(shard(g - 1, kk));
	}
	out.push_back(shard(g + 1, k));	// same rank, wrapping: the last stage and stage 0 exchange tokens
	out.push_back(shard(g - 1, k));
	if (!last_stage(q))	// its head gatherer; below, the shards it gathers for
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

std::vector<int> block_starts(int S, int c)
{
	const int B = (S + std::max(c, 1) - 1) / std::max(c, 1);
	std::vector<int> starts;
	for (int b = 0; b <= B; b++)
		starts.push_back(b * S / B);
	return starts;
}

Layout block_layout(int G, int P, int N, int c)
{
	if (c > 32)	// OffLayout::lacks has 32 bits
		throw std::invalid_argument(std::format("a storage of {} shards: 32 at most", c));
	if (G * P > shards_most)
		throw std::invalid_argument(std::format("{} shards: {} at most", G * P, shards_most));
	Layout layout;
	layout.G = G;
	layout.P = P;
	layout.S = G * P;
	layout.N = N;
	layout.store = c;
	const std::vector<int> starts = block_starts(layout.S, c);
	std::vector<int> block_of(layout.S);
	for (size_t b = 0; b + 1 < starts.size(); b++)
		for (int h = starts[b]; h < starts[b + 1]; h++)
			block_of[h] = (int)b;
	layout.stores.assign(N, {});
	layout.storers.assign(layout.S, {});
	for (int n = 0; n < N; n++) {
		const int b = block_of[layout.home(n)];
		for (int q = starts[b]; q < starts[b + 1]; q++) {
			layout.stores[n].insert(q);
			layout.storers[q].push_back(n);
		}
	}
	return layout;
}

}	// namespace protocol
