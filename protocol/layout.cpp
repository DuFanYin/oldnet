#include "protocol/layout.h"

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

void stage_switches(Layout &lay, int k)
{
	for (int n = 0; n < lay.N; n++)
		lay.leaf[n] = lay.stage(lay.home(n)) / std::max(k, 1);
}
