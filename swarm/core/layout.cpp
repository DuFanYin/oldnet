#include "swarm/core/layout.h"

std::vector<int> Layout::sources(int q) const
{
	std::vector<int> out;
	for (int p = 0; p < S; p++) {
		if (p == q)
			continue;
		const Links &k = links[p];
		bool src = k.next == q || (q == 0 && k.head) || (p == 0 && links[q].follower);
		for (int h : k.heads)
			src = src || h == q;
		if (src)
			out.push_back(p);
	}
	return out;
}

Layout split_layout(int G, int P, int R, int spares, int c, int leaf_size)
{
	Layout lay;
	lay.S = G * P;
	lay.P = P;
	lay.N = lay.S * R + spares;
	lay.store = c;
	lay.store_cap = c + 2;
	lay.target = R;
	lay.links.resize(lay.S);
	for (int q = 0; q < lay.S; q++) {
		Links &k = lay.links[q];
		k.P = P;
		k.rank = q % P;
		k.next = q / P + 1 < G ? q + P : -1;
		k.n_heads = P;
		k.follower = q / P == 0 && q != 0;
		k.head = q / P + 1 == G;
		if (q == 0)
			for (int p = 1; p < P; p++)
				k.followers.push_back(p);
	}
	lay.start.resize(lay.N);
	lay.stores.resize(lay.N);
	lay.leaf.resize(lay.N);
	for (int n = 0; n < lay.N; n++) {
		lay.start[n] = n < lay.S * R ? n % lay.S : -1;
		for (int j = 0; j < c; j++)
			lay.stores[n].insert((n % lay.S + j) % lay.S);
		lay.leaf[n] = leaf_size > 0 ? n / leaf_size : 0;
	}
	return lay;
}
