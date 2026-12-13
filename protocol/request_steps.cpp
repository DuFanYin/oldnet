#include "protocol/request_steps.h"

#include <algorithm>

RequestSteps::RequestSteps(int m_, int chunk_len_) : m(m_), chunk_len(std::max(2, chunk_len_))
{
	const int piece = 512;
	for (int p = 0; p < m; p += piece) {
		const int n = std::min(piece, m - p);
		for (int s = 0; s < n;) {
			int t = std::min(chunk_len, n - s);
			if (n - s - t == 1)	// would leave one token alone: it goes with this chunk's last
				t = t > 2 ? t - 1 : t + 1;
			start.push_back(p + s);
			s += t;
		}
	}
	start.push_back(m);
}
