#include "simulator/world/world_environment.h"

#include <algorithm>
#include <cstdio>

using namespace base;
using namespace protocol;

namespace simulator {

WorldEnvironment::WorldEnvironment(const Layout &l, const Link &k, const Settings &s, const WorldConfig &h, uint64_t seed_)
	: lay(l), link(k), set(s), host(h), seed(seed_),
	  core_cost{ (uint64_t)(h.core_in_us * 1e3), (uint64_t)(h.core_out_us * 1e3), (uint64_t)(h.core_per_s_us * 1e3) }
{
}

void WorldEnvironment::log(const std::string &line)
{
	mix(std::hash<std::string>{}(line));
	if (line.find("WRONG") != std::string::npos)
		wrong.push_back(line);
	static const char *kinds[] = { "is recomputed", "assigns node", "assigned to shard", "a dead end", "takes node",
				       "drops its state", "ready on shard", "could not load", "follows attempt" };
	for (const char *k : kinds)
		if (line.find(k) != std::string::npos)
			counts[k]++;
	if (verbose)
		printf("%10.3f %s\n", now / 1e9, line.c_str());
}

void WorldEnvironment::note(const std::string &line) const
{
	if (verbose)
		printf("%10.3f simulation: %s\n", now / 1e9, line.c_str());
}

void WorldEnvironment::mix(uint64_t x)
{
	for (int i = 0; i < 8; i++) {
		hash ^= (x >> (8 * i)) & 0xff;
		hash *= 1099511628211ULL;
	}
}

int WorldEnvironment::n_allreduces(int shard, bool final) const
{
	return regular() + (lay.last_stage(shard) && final && lay.S > 1 ? 1 : 0);
}

// a step is its all-reduces and one more stretches of compute, step_ms in all for a token, longer by 5% a token for more
double WorldEnvironment::stretch_ns(int T) const
{
	return host.step_ms * 1e6 / (host.allreduces + 1) * (T == 1 ? 1 : 1 + 0.05 * T);
}

size_t WorldEnvironment::state_bytes(int32_t n_past) const
{
	return 16 + (host.tiny ? 0 : (size_t)((host.state_mb + host.state_attn_mb * std::min(1.0, n_past / host.state_pos)) * 1e6));
}

size_t WorldEnvironment::checkpoint_most() const
{
	return state_bytes((int32_t)host.state_pos);
}

// the request as one machine holding every shard would compute it (model.h)
Reference WorldEnvironment::reference(uint32_t req_id, const std::vector<int32_t> &prompt, int n_gen) const
{
	Reference r;
	r.prompt = prompt;
	r.n_gen = n_gen;
	r.steps = RequestSteps((int)prompt.size(), set.chunk_len);
	const int M = r.steps.M(), last = r.last();
	std::vector<uint64_t> st(lay.S);
	for (int q = 0; q < lay.S; q++)
		st[q] = fake_model::state0(q, req_id);
	for (int i = 0; i <= last; i++) {
		const int pos = r.steps.pos(i), T = r.steps.T(i);
		std::vector<int32_t> toks;
		if (i < M)
			toks.assign(prompt.begin() + pos, prompt.begin() + pos + T);
		else
			toks = { r.tokens.back() };
		uint64_t hd = 0;
		for (int g = 0; g < lay.G; g++) {
			uint64_t acc = fake_model::input(pos, toks, hd);
			if (lay.P < 2)
				acc = mix64(acc, st[lay.shard(g, 0)]);
			for (int j = 0; j < regular(); j++) {
				const size_t own = std::min(host.own_bytes, host.partial_bytes) * T, n = host.partial_bytes * T - own;
				uint64_t said = 0;
				for (int k = 0; k < lay.P && own; k++)
					said = mix64(said, fake_model::head_of(mix64(fake_model::partial(st[lay.shard(g, k)], acc, j), fake_model::OWN), own));
				for (int sl = 0; sl < lay.P; sl++) {
					uint64_t s = 0;
					for (int k = 0; k < lay.P; k++)
						s = mix64(s, fake_model::digest_of_slice(fake_model::partial(st[lay.shard(g, k)], acc, j), n, sl, lay.P));
					said = mix64(said, fake_model::head_of(s, slice_of(n, sl, lay.P).size));
				}
				acc = mix64(acc, said);
			}
			if (g == lay.G - 1 && r.steps.final(i)) {	// the head: every shard's rows of its input, in shard order
				const uint64_t in = fake_model::digest_of_bytes(fake_model::head_input(acc), host.head_in_bytes);
				BestToken best{ NO_TOKEN, -1 };
				for (int q = 0; q < lay.S; q++) {
					const BestToken b = fake_model::head(in, q, lay.S, host.vocab);
					if (better(b, best))
						best = b;
				}
				r.tokens.push_back(best.token);
			}
			for (int k = 0; k < lay.P; k++)
				st[lay.shard(g, k)] = fake_model::next_state(st[lay.shard(g, k)], acc);
			hd = fake_model::digest_of_bytes(fake_model::hidden(acc), host.hidden_bytes * T);
		}
		r.state.push_back(st);
	}
	return r;
}

Machine::Machine(WorldEnvironment &w_, int id_) : w(w_), id(id_), cb(mix64(w_.seed, 0x636200000000ULL + (uint64_t)id_))
{
}

void Machine::later_for(uint64_t dt, std::function<void()> fn)
{
	const uint64_t at_life = life;
	w.at(w.now + dt, [this, at_life, fn = std::move(fn)]() mutable {
		if (life != at_life || power == Power::off)
			return;
		if (power == Power::stopped)
			on_resume.push_back(std::move(fn));
		else
			fn();
	});
}

void Machine::answer(std::function<void(Node &)> fn)
{
	const uint64_t dt = w.host.cb_ms > 0 ? (uint64_t)(w.host.cb_ms * 1e6 * cb.uniform()) : 0;
	later_for(dt, [this, fn = std::move(fn)] { to_protocol([this, fn] { fn(*protocol); }); });
}

void Machine::to_protocol(std::function<void()> fn)
{
	if (core_free()) {
		fn();
		w.after_event(*this);
		return;
	}
	for_core.push_back(std::move(fn));
	drain_core();
}

// One event a turn of the core, as long as the core is free when it comes (each charges its own high work); then a turn
// at the time the core is free again
void Machine::drain_core()
{
	if (core_drain || for_core.empty() || power != Power::up)
		return;
	core_drain = true;
	const uint64_t at_life = life;
	w.at(std::max(w.now, core.free_at()), [this, at_life] {
		if (life != at_life)
			return;
		core_drain = false;
		while (!for_core.empty() && power == Power::up && core.free_at() <= w.now) {
			std::function<void()> fn = std::move(for_core.front());
			for_core.pop_front();
			fn();
			w.after_event(*this);
		}
		drain_core();
	});
}

uint64_t Machine::sends(size_t n)
{
	uint64_t first = w.now;
	for (size_t k = 0; k < n; k++) {
		const uint64_t e = charge(w.core_cost.out);
		if (k == 0)
			first = e;
	}
	return first;
}

void Machine::core_anew()
{
	core = base::CoreTimeline{};
	for_core.clear();
	core_drain = false;
	ticked = w.now;
}

}	// namespace simulator
