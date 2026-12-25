#include "simulator/model/reference.h"

#include <algorithm>

#include "protocol/base/names.h"
#include "simulator/model/fake_model.h"

using namespace protocol;

namespace simulator {

Reference reference(const ModelOnLayout &model, uint32_t request, const std::vector<int32_t> &prompt, int n_gen)
{
	const Layout &layout = model.layout;
	const FakeModel &md = model.fake;
	Reference r;
	r.n_gen = n_gen;
	r.steps = RequestSteps((int)prompt.size(), model.set.chunk_len, n_gen);
	const int M = r.steps.M(), last = r.last();
	std::vector<uint64_t> kv(layout.S);
	for (int q = 0; q < layout.S; q++)
		kv[q] = kv_cache0(q, request);
	for (int i = 0; i <= last; i++) {
		const int pos = r.steps.pos(i), T = r.steps.T(i);
		std::vector<int32_t> toks;
		if (i < M)
			toks.assign(prompt.begin() + pos, prompt.begin() + pos + T);
		else
			toks = { r.tokens.back() };
		uint64_t hd = 0, handoff = 0;	// what the stage before hands on, the sum of its handoff
		for (int g = 0; g < layout.G; g++) {
			uint64_t acc = input(pos, toks, hd);
			if (layout.P < 2)
				acc = mix64(acc, kv[layout.shard(g, 0)]);
			// all-reduce j's sum of stage g's partial sums, as the step goes on with it (sum_said)
			auto said = [&](int j, size_t own, size_t n) {
				uint64_t x = 0;
				for (int k = 0; k < layout.P && own; k++)
					x = mix64(x, head_of(mix64(partial(kv[layout.shard(g, k)], acc, j), own_salt), own));
				for (int sl = 0; sl < layout.P; sl++) {
					uint64_t s = 0;
					for (int k = 0; k < layout.P; k++)
						s = mix64(s, digest_of_slice(partial(kv[layout.shard(g, k)], acc, j), n, sl, layout.P));
					x = mix64(x, head_of(s, slice_of(n, sl, layout.P).size));
				}
				return x;
			};
			if (model.hands_in(g))
				acc = mix64(acc, handoff);
			for (int j = 0; j < model.own_allreduces(g); j++) {
				const AllreduceBytes &b = model.shape.stages[(size_t)g].allreduces[(size_t)j];
				acc = mix64(acc, said(j, b.own * T, b.added * T));
			}
			if (model.hands_off(g)) {
				const AllreduceBytes b = model.shape.stages[(size_t)g].handoff;
				handoff = said(handoff_round, b.own * T, b.added * T);
			}
			if (g == layout.G - 1 && r.steps.final(i)) {	// the head: every shard's rows, in shard order
				const uint64_t in = digest_of_bytes(head_input(acc), md.head_in_bytes);
				LocalArgmax best{ no_token, -1 };
				for (int q = 0; q < layout.S; q++) {
					const LocalArgmax b = head(in, q, layout.S, md.vocab);
					if (better(b, best))
						best = b;
				}
				r.tokens.push_back(best.token);
			}
			for (int k = 0; k < layout.P; k++)
				kv[layout.shard(g, k)] = next_kv_cache(kv[layout.shard(g, k)], acc);
			hd = digest_of_bytes(hidden(acc), model.handed_bytes() * T);
		}
		r.kv_cache_hash.push_back(kv);
	}
	return r;
}

}	// namespace simulator
