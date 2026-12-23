#include "protocol/base/request_steps.h"

#include <algorithm>

namespace protocol {

RequestSteps::RequestSteps(int m_, int chunk_len_, int n_gen_) : m(m_), chunk_len(std::max(2, chunk_len_)), n_gen(n_gen_)
{
	const int ubatch = 512;
	for (int p = 0; p < m; p += ubatch) {
		const int n = std::min(ubatch, m - p);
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

}	// namespace protocol
