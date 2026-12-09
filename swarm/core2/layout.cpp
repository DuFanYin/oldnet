#include "swarm/core2/layout.h"

#include <algorithm>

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

Division::Division(int m_, int L_) : m(m_), L(std::max(2, L_))
{
	const int piece = 512;
	for (int p = 0; p < m; p += piece) {
		const int n = std::min(piece, m - p);
		for (int s = 0; s < n;) {
			int t = std::min(L, n - s);
			if (n - s - t == 1)	// would leave one token alone: it goes with this segment's last
				t = t > 2 ? t - 1 : t + 1;
			start.push_back(p + s);
			s += t;
		}
	}
	start.push_back(m);
}
