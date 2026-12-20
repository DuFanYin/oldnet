#include "simulator/cluster/simulation_environment.h"

#include <algorithm>
#include <cstdio>
#include <print>

using namespace device;
using namespace protocol;

namespace simulator {

SimulationEnvironment::SimulationEnvironment(const Layout &l, const Link &k, const Settings &s, const SimulationConfig &h, uint64_t seed_)
	: layout(l), link(k), set(s), host(h), seed(seed_)
{
	const size_t own = std::min(host.model.own_bytes, host.model.partial_bytes);
	for (int g = 0; g < layout.G; g++)
		allreduce_bytes.emplace_back((size_t)own_allreduces(g), AllreduceBytes{ own, host.model.partial_bytes - own });
}

AllreduceBytes SimulationEnvironment::handoff_bytes(int g) const
{
	return hands_off(g) ? AllreduceBytes{ 0, host.model.partial_bytes } : AllreduceBytes{};
}

void SimulationEnvironment::log(const std::string &line)
{
	mix(std::hash<std::string>{}(line));
	if (line.find("WRONG") != std::string::npos)
		wrong.push_back(line);
	static const char *kinds[] = { "is recomputed", "assigns node", "assigned to shard", "a lost value", "takes node",
				       "drops its KV cache", "ready on shard", "could not load", "follows attempt" };
	for (const char *k : kinds)
		if (line.find(k) != std::string::npos)
			counts[k]++;
	if (verbose)
		std::println("{:10.3f} {}", now / 1e9, line);
}

void SimulationEnvironment::note(const std::string &line) const
{
	if (verbose)
		std::println("{:10.3f} simulation: {}", now / 1e9, line);
}

void SimulationEnvironment::mix(uint64_t x)
{
	for (int i = 0; i < 8; i++) {
		hash ^= (x >> (8 * i)) & 0xff;
		hash *= 1099511628211ULL;
	}
}

int SimulationEnvironment::n_allreduces(int shard, bool final) const
{
	return own_allreduces(layout.stage(shard)) + (layout.last_stage(shard) && final && layout.S > 1 ? 1 : 0);
}

// a step is its all-reduces and one more stretches of compute, step_ms in all for a token, longer by 5% a token for more
// (a stage that hands its last all-reduce off computes the two stretches about it as one)
double SimulationEnvironment::stretch_ns(int T) const
{
	return host.model.step_ms * 1e6 / (host.model.allreduces + 1) * (T == 1 ? 1 : 1 + 0.05 * T);
}

size_t SimulationEnvironment::kv_cache_bytes(int32_t n_past) const
{
	return 16 + (host.model.tiny ? 0 : (size_t)((host.model.kv_cache_mb + host.model.kv_cache_attn_mb * std::min(1.0, n_past / host.model.kv_cache_pos)) * 1e6));
}

size_t SimulationEnvironment::checkpoint_most() const
{
	return kv_cache_bytes((int32_t)host.model.kv_cache_pos);
}

// the request as one machine holding every shard would compute it (model.h)
Reference SimulationEnvironment::reference(uint32_t request_id, const std::vector<int32_t> &prompt, int n_gen) const
{
	Reference r;
	r.prompt = prompt;
	r.n_gen = n_gen;
	r.steps = RequestSteps((int)prompt.size(), set.chunk_len);
	const int M = r.steps.M(), last = r.last();
	std::vector<uint64_t> kv(layout.S);
	for (int q = 0; q < layout.S; q++)
		kv[q] = simulator::kv_cache0(q, request_id);
	for (int i = 0; i <= last; i++) {
		const int pos = r.steps.pos(i), T = r.steps.T(i);
		std::vector<int32_t> toks;
		if (i < M)
			toks.assign(prompt.begin() + pos, prompt.begin() + pos + T);
		else
			toks = { r.tokens.back() };
		uint64_t hd = 0, handoff = 0;	// what the stage before hands on, and the sum of its handoff
		for (int g = 0; g < layout.G; g++) {
			uint64_t acc = simulator::input(pos, toks, hd);
			if (layout.P < 2)
				acc = mix64(acc, kv[layout.shard(g, 0)]);
			// the sum of all-reduce j of stage g's partial sums (own: their own bytes, n the rest) as the step goes on
			// with it (sum_said)
			auto said = [&](int j, size_t own, size_t n) {
				uint64_t x = 0;
				for (int k = 0; k < layout.P && own; k++)
					x = mix64(x, simulator::head_of(mix64(simulator::partial(kv[layout.shard(g, k)], acc, j), simulator::own_salt), own));
				for (int sl = 0; sl < layout.P; sl++) {
					uint64_t s = 0;
					for (int k = 0; k < layout.P; k++)
						s = mix64(s, simulator::digest_of_slice(simulator::partial(kv[layout.shard(g, k)], acc, j), n, sl, layout.P));
					x = mix64(x, simulator::head_of(s, slice_of(n, sl, layout.P).size));
				}
				return x;
			};
			if (hands_in(g))
				acc = mix64(acc, handoff);
			for (int j = 0; j < own_allreduces(g); j++) {
				const size_t own = std::min(host.model.own_bytes, host.model.partial_bytes) * T;
				acc = mix64(acc, said(j, own, host.model.partial_bytes * T - own));
			}
			if (hands_off(g))
				handoff = said(handoff_allreduce, 0, host.model.partial_bytes * T);
			if (g == layout.G - 1 && r.steps.final(i)) {	// the head: every shard's rows of its input, in shard order
				const uint64_t in = simulator::digest_of_bytes(simulator::head_input(acc), host.model.head_in_bytes);
				LocalArgmax best{ no_token, -1 };
				for (int q = 0; q < layout.S; q++) {
					const LocalArgmax b = simulator::head(in, q, layout.S, host.model.vocab);
					if (better(b, best))
						best = b;
				}
				r.tokens.push_back(best.token);
			}
			for (int k = 0; k < layout.P; k++)
				kv[layout.shard(g, k)] = simulator::next_kv_cache(kv[layout.shard(g, k)], acc);
			hd = simulator::digest_of_bytes(simulator::hidden(acc), handed_bytes() * T);
		}
		r.kv_cache_hash.push_back(kv);
	}
	return r;
}

}	// namespace simulator
