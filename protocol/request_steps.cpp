#include "protocol/request_steps.h"

#include <algorithm>

namespace protocol {

RequestSteps::RequestSteps(int m_, int chunk_len_) : m(m_), chunk_len(std::max(2, chunk_len_))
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

// ---- RequestShape: what a node knows of a request's steps

RequestShape::Fit RequestShape::shape_in(int32_t M, int32_t last)
{
	if (M < 1)
		return Fit::same;
	if (M_ < 1) {
		M_ = M;
		last_ = last;
		return Fit::learned;
	}
	return M_ != M || last_ != last ? Fit::wrong : Fit::same;
}

RequestShape::Taken RequestShape::take(Request &&r, int n_ctx)
{
	Taken t;
	if (n_ctx > 0 && (int64_t)r.prompt.size() + r.n_gen - 1 > n_ctx) {	// it would not fit in the KV cache
		t.fits = false;
		t.first_too_long = !too_long_;
		too_long_ = true;
		return t;
	}
	if (!has_request_) {
		steps = RequestSteps((int)r.prompt.size(), r.chunk_len);
		t.M = steps.M();
		t.last = steps.M() + r.n_gen - 2;
		t.fit = shape_in(t.M, t.last);
		request_ = std::move(r);
		has_request_ = true;
	} else
		request_.tokens = std::move(r.tokens);
	t.tokens = std::move(request_.tokens);
	request_.tokens.clear();
	return t;
}

}	// namespace protocol
