#include "protocol/base/graph.h"

#include "protocol/base/reduce.h"

#include <algorithm>
#include <bit>
#include <format>
#include <stdexcept>

namespace protocol {

bool logged(const Layout &layout, int32_t q, const Name &n)
{
	const int32_t g = layout.stage(q);
	switch (n.kind) {
	case Kind::handed: return n.at == g || n.at == g - 1;
	case Kind::rows: return n.at == g;
	case Kind::sum: return n.slice < 0 && (n.round == handoff_round ? n.at == g - 1 : n.at == g);
	case Kind::part: return n.slice < 0 && n.round == handoff_round && n.at == q;
	default: return false;
	}
}

std::vector<Name> logged_of(const Layout &layout, int32_t q, const Recipe &r)
{
	std::vector<Name> all, out;
	for (const std::optional<Name> &n : { r.input, r.rows })
		if (n)
			all.push_back(*n);
	for (const Round &a : r.rounds)
		all.push_back(a.sum);
	all.insert(all.end(), r.gives.begin(), r.gives.end());
	for (const Name &n : all)
		if (logged(layout, q, n))
			out.push_back(n);
	return out;
}

Graph::Graph(const Layout &l, const Terms &t) : layout(l), terms(t)
{
	if ((int)terms.model.stages.size() != layout.G)
		throw std::invalid_argument(std::format("the model's shape is of {} stages, the layout has {}", terms.model.stages.size(), layout.G));
}

std::optional<std::vector<char>> Graph::cut(const Name &n, const std::vector<char> &whole) const
{
	if (n.slice < 0 || (n.kind != Kind::part && n.kind != Kind::sum))
		return std::nullopt;
	const int sg = n.kind == Kind::part ? layout.stage(n.at) : n.at, P = layout.P, r = n.slice;
	AllreduceBytes a;
	if (n.round == handoff_round)
		a = shape(sg).handoff;
	else if (n.round < shape(sg).allreduces.size())
		a = shape(sg).allreduces[n.round];
	// bytes per token: first the bytes that are not summed (a part: its own; a sum: every shard's own), then the
	// summed ones
	const size_t own_token = n.kind == Kind::part ? a.own : (size_t)P * a.own, token = own_token + a.added;
	if (token == 0 ? !whole.empty() : whole.size() % token != 0)
		return std::nullopt;
	const size_t T = token ? whole.size() / token : 0, own = a.own * T, own_all = own_token * T;
	const ByteRange s = slice_of(a.added * T, r, P);
	std::vector<char> out;
	if (n.kind == Kind::sum)
		out.assign(whole.begin() + (long)(r * own), whole.begin() + (long)((r + 1) * own));
	else if (layout.rank(n.at) == r)
		out.assign(whole.begin(), whole.begin() + (long)own);
	out.insert(out.end(), whole.begin() + (long)(own_all + s.at), whole.begin() + (long)(own_all + s.at + s.size));
	return out;
}

Recipe Graph::recipe(const RequestId &request, const RequestSteps &steps, int32_t q, int32_t node, const OffLayout &storage, int32_t i) const
{
	Recipe r;
	const int g = layout.stage(q), own_rounds = (int)shape(g).allreduces.size();
	auto round = [&](int sg, uint8_t j) {
		Round a{ sg, j, sum_name(request, sg, j, i), {}, {} };
		for (int32_t p : shards_of(sg))
			a.parts.push_back(part_name(request, p, j, i));
		if (j != head_round && terms.allreduce_slices) {
			const std::vector<AllreduceBytes> &own = shape(sg).allreduces;
			const AllreduceBytes b = j == handoff_round ? shape(sg).handoff : j < own.size() ? own[j] : AllreduceBytes{};
			const size_t T = i < steps.L() ? (size_t)steps.T(i) : 0;	// b is bytes per token
			a.sliced = in_slices(terms.link, j, (b.own + b.added) * T, b.own * T);
		}
		return a;
	};
	if (g > 0)
		r.input = handed_name(request, g - 1, i);
	else if (i >= steps.M())
		r.input = token_name(request, i - 1);
	if (takes_rows(node, storage, g))
		r.rows = rows_name(request, g, i);
	if (g > 0 && hands_off(g - 1))
		r.rounds.push_back(round(g - 1, handoff_round));
	for (int j = 0; j < own_rounds; j++)
		r.rounds.push_back(round(g, (uint8_t)j));
	if (g == LAST() && steps.final(i) && layout.S > 1) {
		Round a = round(g, head_round);
		for (int32_t p : layout.head_served(q))
			a.gathered.push_back(part_name(request, p, head_round, i));
		r.rounds.push_back(std::move(a));
	}
	if (g < LAST() || steps.final(i))	// the last stage's: the head's input, only at a step that gives a token
		r.gives.push_back(handed_name(request, g, i));
	if (hands_off(g))
		r.gives.push_back(part_name(request, q, handoff_round, i));
	if (g == LAST() && steps.final(i))
		r.gives.push_back(token_name(request, i));
	return r;
}

bool Graph::made_together(const Name &a, const Name &b) const
{
	if (a.request != b.request || a.step != b.step)
		return false;
	if (a.kind == Kind::sum || b.kind == Kind::sum)
		return a.kind == b.kind && a.slice >= 0 && b.slice >= 0 && a.at == b.at && a.round == b.round;
	// the head's parts, whatever their stages: each is made on demand, from the same input
	if (a.kind == Kind::part && b.kind == Kind::part && a.round == head_round && b.round == head_round)
		return true;
	// (stage, all-reduce) of a part; a stage's output goes with its parts of the handoff; {-1, 0}: neither
	auto of = [&](const Name &n) {
		if (n.kind == Kind::part)
			return std::pair<int, int>{ layout.stage(n.at), n.round };
		return n.kind == Kind::handed && hands_off(n.at) ? std::pair<int, int>{ n.at, handoff_round } : std::pair<int, int>{ -1, 0 };
	};
	const std::pair<int, int> x = of(a);
	return x.first >= 0 && x == of(b);
}

bool Graph::made_before(const Name &a, const Name &b) const
{
	// the point of its makers' step at which a value is made (-1: at none)
	const auto at = [&](const Name &n) {
		const int rounds = 2 * 256;	// above the two points, part and sum, of every numbered all-reduce
		if (made_when_asked(n))
			return -1;
		switch (n.kind) {
		case Kind::sum: return n.round == handoff_round ? 0 : n.round == head_round ? rounds + 3 : 2 + 2 * (int)n.round;
		case Kind::part: return n.round == handoff_round ? rounds + 1 : n.round == head_round ? rounds + 2 : 1 + 2 * (int)n.round;
		case Kind::handed: return rounds + 1;
		case Kind::token: return rounds + 4;
		default: return -1;
		}
	};
	const int x = at(a), y = at(b);
	if (x < 0 || y < 0 || a.request != b.request || made_on(a).stage != made_on(b).stage)
		return false;
	return a.step < b.step || (a.step == b.step && x < y);
}

MadeOn Graph::made_on(const Name &n) const
{
	switch (n.kind) {
	case Kind::token: return { LAST(), -1, -1 };
	case Kind::handed: return { n.at, -1, -1 };
	case Kind::part: return { layout.stage(n.at), n.at, -1 };
	case Kind::sum: return { adding_stage(n.at, n.round), -1, n.slice };
	default: return {};
	}
}

int32_t Graph::made_for(const Name &n, int32_t shard) const
{
	const MadeOn m = made_on(n);
	if (in_storage(n) || m.stage < 0 || (n.kind == Kind::sum && n.slice < 0))
		return -1;
	return m.shard >= 0 ? m.shard : m.stage * layout.P + (m.rank >= 0 ? m.rank : layout.rank(shard));
}

bool Graph::of_layout(const Name &n) const
{
	const bool whole = n.slice == -1, plain = whole && n.round == 0;
	const bool stage = n.at >= 0 && n.at < layout.G, shard = n.at >= 0 && n.at < layout.S, slice = n.slice >= -1 && n.slice < layout.P;
	// Whether stage g has the name's all-reduce: one of its own in the model's shape; its handoff; or the head's,
	// whose sum is the last stage's and whose parts the nodes of every shard make.
	const auto round = [&](int g, bool part) {
		return n.round == handoff_round ? hands_off(g) : n.round == head_round ? layout.S > 1 && (part || g == LAST()) : n.round < shape(g).allreduces.size();
	};
	switch (n.kind) {
	case Kind::request: return plain && n.at == 0 && n.step == 0;
	case Kind::token: return plain && n.at == 0 && n.step >= 0;
	case Kind::handed:
	case Kind::rows: return plain && stage && n.step >= 0;
	case Kind::part: return shard && slice && n.step >= 0 && round(layout.stage(n.at), true);
	case Kind::sum: return stage && slice && n.step >= 0 && round(n.at, false);
	case Kind::weights: return plain && shard && n.step >= 0 && n.step < ranges(n) && !n.request;
	case Kind::tables: return plain && stage && layout.reads_tables(n.at) && n.step >= 0 && n.step < ranges(n) && !n.request;
	}
	return false;
}

Candidates Graph::candidates(const Name &n) const
{
	const int P = layout.P;
	const bool stage = n.at >= 0 && n.at < layout.G, shard = n.at >= 0 && n.at < layout.S;
	Candidates c;
	switch (n.kind) {
	case Kind::request:
		c.made = { 0, layout.S, false };
		c.also = n.request.requester;
		break;
	case Kind::token:	// made by the last stage, taken by stage 0
		c.made = { LAST() * P, layout.S, true };
		c.taken = { 0, P, false };
		c.also = n.request.requester;
		break;
	case Kind::handed:	// made by its stage, taken by the next
		if (stage) {
			c.made = { n.at * P, (n.at + 1) * P, true };
			c.taken = { (n.at + 1) * P, std::min(n.at + 2, layout.G) * P, false };
		}
		break;
	case Kind::part:
	case Kind::sum: {	// where it is made; a slice of a sum: every node of the stage cuts it from the sum
		const MadeOn m = made_on(n);
		if (m.shard >= 0)
			return of_shards(m.shard, m.shard + 1);
		return m.stage >= 0 ? of_shards(m.stage * P, (m.stage + 1) * P) : c;
	}
	case Kind::weights: c.weights = shard ? n.at : -1; break;
	case Kind::rows:
	case Kind::tables: c.tables = stage ? n.at : -1; break;
	}
	return c;
}

bool Graph::of_step(const Name &n, int32_t q) const
{
	if (q < 0 || q >= layout.S)
		return false;
	const int g = layout.stage(q);
	switch (n.kind) {
	case Kind::handed: return n.at == g || n.at == g - 1;
	case Kind::rows: return n.at == g;
	case Kind::sum: return adding_stage(n.at, n.round) == g;
	case Kind::part: {
		const int of = n.at >= 0 && n.at < layout.S ? layout.stage(n.at) : -1;
		if (n.round == head_round)	// a head part, of any shard, is a value of the last stage's steps
			return g == LAST();
		return n.round == handoff_round ? of == g - 1 || n.at == q : of == g;
	}
	default: return false;
	}
}

bool Graph::given_by_step(const Name &n, int32_t q) const
{
	if (q < 0 || q >= layout.S)
		return false;
	const int g = layout.stage(q);
	switch (n.kind) {
	case Kind::handed: return n.at == g;
	case Kind::sum: return adding_stage(n.at, n.round) == g;
	case Kind::part: return n.round == handoff_round && n.at == q;
	default: return false;
	}
}

bool Graph::makes(int32_t from, const Self &s, const LaneRecord &r, const Name &n) const
{
	switch (n.kind) {
	case Kind::rows:
	case Kind::tables: return layout.holds_tables(from, s.storage, n.at);
	case Kind::weights:	// by its storage report; the layout alone says only what a storage held at the start
		return layout.stores_weights(from, s.storage, n.at);
	case Kind::part:	// the head's part before the last stage: made from the head's input, with no KV cache
		if (n.round == head_round && layout.stage(n.at) != LAST())
			return s.shard == n.at && s.loaded;
		break;
	default: break;
	}
	return can_progress(s) && makes_on(made_on(n), s.shard) && n.step > works_from(r);
}

bool Graph::makes_soon(int32_t from, const Self &s, const LaneRecord &r, const Name &n) const
{
	return makes(from, s, r, n) && (made_when_asked(n) || n.step <= works_from(r) + steps_asked_ahead);
}

bool Graph::holds(const Self &s, const LaneRecord &r, const Name &n) const
{
	if (logs_stage(s) >= 0 && n.kind != Kind::rows && n.step <= (n.kind == Kind::part ? r.log_to.parts : r.log_to.shared) &&
	    logged(layout, s.shard, unsliced(n)))
		return true;
	switch (n.kind) {
	case Kind::request: return r.prompt;
	case Kind::token: return n.step < r.tokens;
	case Kind::handed:	// (by its log alone)
	case Kind::part:
	case Kind::sum:
	case Kind::weights:	// read from storage on demand: no node keeps a range in memory for others to count on
	case Kind::tables:
	case Kind::rows: return false;
	}
	return false;
}

}	// namespace protocol
