// simulate --odds: the odds that a run's layout (the options' stages, shards, replicas, spares, store and
// domains) survives losing some of its domains for good at once, drawn at random (with one domain, some of its
// nodes): every shard is stored by a node left, and as many nodes are left as shards (a node left loads a shard
// it stores, or fetches it from one that does: any node left can be given any shard). The layout's storage only
// (Layout::set_domains); the protocol is not run: what it takes to survive, not whether it does (the runs).
#include <algorithm>
#include <cstdio>
#include <map>

#include "simulator/world/rng.h"
#include "simulator/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

int odds(const SimulateOptions &o)
{
	const int N = o.G * o.P * o.R + o.spares;
	const Layout lay = ring_layout(o.G, o.P, N, o.store, o.domain_size);
	std::map<int, std::vector<int>> by_domain;
	for (int n = 0; n < N; n++)
		by_domain[lay.domain_of(n)].push_back(n);
	std::vector<std::vector<int>> units;	// what is lost together: a domain's nodes, or with one domain a node
	for (const auto &[d, ns] : by_domain)
		if (lay.several_domains())
			units.push_back(ns);
		else
			for (int n : ns)
				units.push_back({ n });
	const int M = (int)units.size(), tries = 4000;
	const char *what = lay.several_domains() ? "domains" : "nodes";
	printf("odds: %dx%d replicas %d spares %d store %d domain-size %d: %d nodes, %d %s; %d draws a point\n", o.G, o.P,
	       o.R, o.spares, o.store, o.domain_size, N, M, what, tries);
	auto survives = [&](const std::vector<bool> &lost) {
		std::vector<bool> stored(lay.S);
		int left = 0;
		for (int u = 0; u < M; u++)
			if (!lost[u])
				for (int n : units[u]) {
					left++;
					for (int q : lay.stores[n])
						stored[q] = true;
				}
		return left >= lay.S && std::all_of(stored.begin(), stored.end(), [](bool b) { return b; });
	};
	Rng rng(o.seed);
	std::vector<int> ks;	// every count of up to 64 units; of more, each 5%
	if (M <= 64)
		for (int k = 1; k <= M; k++)
			ks.push_back(k);
	else
		for (int i = 1; i <= 20; i++)
			ks.push_back((int)(i * M / 20.0 + 0.5));
	for (int k : ks) {
		int ok = 0;
		for (int t = 0; t < tries; t++) {
			std::vector<int> u(M);
			for (int i = 0; i < M; i++)
				u[i] = i;
			std::vector<bool> lost(M);
			for (int i = 0; i < k; i++) {	// k of them, without replacement
				std::swap(u[i], u[i + (int)(rng.next() % (uint64_t)(M - i))]);
				lost[u[i]] = true;
			}
			ok += survives(lost);
		}
		printf("  %d of %d %s lost (%.0f%%): survives %.1f%%\n", k, M, what, 100.0 * k / M, 100.0 * ok / tries);
		if (ok == 0)
			break;
	}
	return 0;
}

}	// namespace simulator
