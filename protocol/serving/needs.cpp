#include "protocol/serving/needs.h"

#include <algorithm>

namespace protocol {

// Invariant: everything read here is in NeedsBy, except what a step's recipe depends on besides (Run::RecipesBy).
std::vector<Need> needs(const Lane &l)
{
	using Of = Need::Of;
	std::vector<Need> out;
	const KvCache &kv = l.run()->kv;
	auto group = [&](Of of) -> Need & {
		out.emplace_back().of = of;
		return out.back();
	};
	auto round = [&](int32_t i, const Round &a, HoldsUp holds_up) {
		Need &g = group(Of::round);
		g.step = i;
		g.round = a;
		g.holds_up = holds_up;
	};
	const Headers::Held *h = l.head();
	if (!h) {
		group(Of::request);
		return out;
	}
	group(Of::jobs);	// the jobs it was asked to make: what they are made of
	if (!l.on_shard() || l.res().loaded() != l.res().shard() || kv.cache == NONE)
		return out;
	const int g = l.stage();
	// The all-reduces of the step it computes: the one it waits at and those ahead of it (each part is given once
	// it is made, and the handoff of the stage before was on its way before the step began). The step is stopped
	// for the one it waits at; the others hold nothing up yet. This holds however far the other nodes are past the
	// step: what a step takes is in the logs of the nodes that made or took it, and is asked of them.
	if (kv.step)
		for (const Round &a : kv.step->recipe.rounds)
			round(kv.step->i, a, kv.step->waiting == (int)a.round ? HoldsUp::stopped : HoldsUp::not_yet);
	// The all-reduces of its own stage are asked for from the first step that lacks one of their sums, one step at
	// a time: once the step it computes has them all, or while it computes none, the next step's are asked for.
	// Asked only as a step begins, the sum of its first all-reduce would be waited for some tens of milliseconds,
	// and one lost ask would hold the step up; asked a step earlier, several asks may be lost and it still comes in
	// time. Not the head's: its parts are made from the step's end, by nodes that make them on demand.
	const int32_t early = !kv.step ? kv.cache + 1 : summed(l) ? kv.step->i + 1 : NONE;
	// What its next steps take from the stage before: each step's input, the handoff that stage ends the step with,
	// and its rows. While it computes no step, it is stopped for the next step's input.
	for (int32_t i = kv.cache + 1; i <= kv.cache + steps_asked_ahead && i < h->steps.L(); i++) {
		if (kv.step && kv.step->i >= i)
			continue;
		const Recipe &r = l.recipe(i);
		const HoldsUp begins = !kv.step && i == kv.cache + 1 ? HoldsUp::stopped : HoldsUp::not_yet;
		if (r.input) {
			Need &v = group(Of::value);
			v.name = *r.input;
			v.holds_up = begins;
		}
		for (const Round &a : r.rounds)
			if (a.stage != g || (i == early && a.round != head_round))
				round(i, a, HoldsUp::not_yet);
		if (r.rows) {
			Need &v = group(Of::value);
			v.name = *r.rows;
			v.holds_up = begins;
		}
	}
	return out;
}

NeedsBy needs_by(const Lane &l)
{
	const KvCache &kv = l.run()->kv;
	return NeedsBy{ l.head() != nullptr, l.res().shard(), l.res().loaded(), l.request(), kv.cache, kv.step ? kv.step->i : NONE, kv.step ? kv.step->waiting : -1, summed(l) };
}

bool summed(const Lane &l)
{
	const KvCache &kv = l.run()->kv;
	if (!kv.step)
		return false;
	const int g = l.stage();
	for (const Round &a : kv.step->recipe.rounds)
		if (a.stage == g && a.round != head_round && !l.held(a.sum))
			return false;
	return true;
}

// All-reduces in slices (Round::sliced): what a node lacks of such an all-reduce. Whole, a node gives its part to each
// other shard of the stage (the handoff's: to the next stage's) and adds theirs. In slices it gives each a slice of its
// part, and gives each other its slice of the sum, own bytes first: a P-th of the bytes on each link, and the same sum
// either way.

// An all-reduce it takes part in: it takes the sum, or every other shard's part (in slices: the slice of its shard's
// rank). At the head's, its own part is its argmax and those of the shards it gathers for, which are parts it takes
// too.
Reduce reduce(const Lane &l, const Round &a)
{
	const Env &env = l.env();
	const int32_t shard = l.res().shard();
	Reduce r;
	r.over = l.holds(a.sum);
	if (r.over)
		return r;
	const int rank = a.sliced ? env.layout.rank(shard) : -1;
	const auto value = [&](const Name &n) {
		Reduce::Value v;
		v.name = rank >= 0 ? slice_name(n, rank) : n;
		v.held = l.holds(v.name);
		return v;
	};
	r.sum = value(a.sum);
	for (const Name &p : a.gathered)
		r.parts.push_back(value(p));
	r.gathers = (uint32_t)r.parts.size();
	r.gathered = r.gathers > 0 && l.holds(part_name(a.sum.request, shard, a.round, a.sum.step));
	for (const Name &p : a.parts)
		if (p.at != shard)
			r.parts.push_back(value(p));
	for (uint32_t i = 0; i < r.parts.size(); i++)
		r.of_shard.emplace_back(r.parts[i].name.at, i);
	std::sort(r.of_shard.begin(), r.of_shard.end());
	for (const Name &p : rank >= 0 ? a.parts : std::vector<Name>{})
		if (const int k = env.layout.rank(p.at); k != rank) {
			Reduce::Value v;
			v.name = slice_name(a.sum, k);
			v.held = l.holds(v.name);
			r.slices.push_back(v);
		}
	return r;
}

// Whether n is held changed, n being a value of this all-reduce: the whole sum, a slice of it (or every slice, cut from
// the whole), or a part.
bool held_other(const Lane &l, const Round &a, Reduce &r, const Name &n, std::vector<size_t> &places)
{
	const int32_t shard = l.res().shard();
	const auto held = [&](Reduce::Value &v, size_t place) {
		if (std::exchange(v.held, l.holds(v.name)) != v.held)
			places.push_back(place);
	};
	if (n.kind == Kind::sum) {
		const bool over = l.holds(a.sum);
		if (over != r.over) {
			if (over)
				r.over = true;
			else
				r = reduce(l, a);
			return true;
		}
		if (over)
			return false;
		held(r.sum, r.parts.size());
		for (size_t i = 0; i < r.slices.size(); i++)
			if (n.slice < 0 || r.slices[i].name.slice == n.slice)
				held(r.slices[i], r.parts.size() + 1 + i);
		return false;
	}
	if (r.over)
		return false;
	if (r.gathers > 0 && n.at == shard)
		if (std::exchange(r.gathered, l.holds(part_name(a.sum.request, shard, a.round, a.sum.step))) != r.gathered)
			for (size_t i = 0; i < r.gathers; i++)
				places.push_back(i);
	for (auto it = std::lower_bound(r.of_shard.begin(), r.of_shard.end(), std::pair{ n.at, 0u }); it != r.of_shard.end() && it->first == n.at; ++it)
		held(r.parts[it->second], it->second);
	return false;
}

}	// namespace protocol
