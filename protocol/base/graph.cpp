#include "protocol/base/graph.h"

#include "protocol/base/reduce.h"

#include <algorithm>
#include <bit>
#include <format>
#include <set>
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

Graph::Graph(const Layout &l, const Terms &t)
	: layout(l), terms(t), guest_on_((size_t)l.N, -1), gone_((size_t)l.N), left_of_((size_t)l.N), stored_of_((size_t)l.N), on_((size_t)l.S), there_((size_t)l.S),
	  guests_of_stage_((size_t)l.G), with_tables_((size_t)l.G)
{
	if ((int)terms.model.stages.size() != layout.G)
		throw std::invalid_argument(std::format("the model's shape is of {} stages, the layout has {}", terms.model.stages.size(), layout.G));
	for (int32_t n = 0; n < layout.N; n++)
		on_[(size_t)layout.home(n)].push_back(n);
	there_ = on_;
	// the nodes that hold a stage's tables: those storing a shard of it (Layout::holds_tables)
	for (int g = 0; g < layout.G; g++) {
		std::vector<int32_t> &out = with_tables_[(size_t)g];
		if (layout.reads_tables(g))
			for (int32_t q : shards_of(g))
				if (q < (int32_t)layout.storers.size())
					out.insert(out.end(), layout.storers[(size_t)q].begin(), layout.storers[(size_t)q].end());
		std::sort(out.begin(), out.end());
		out.erase(std::unique(out.begin(), out.end()), out.end());
	}
}

// ---- a name's candidates. A place: which of the two runs of shards, the shard, how the node is on its list, the node

namespace {

enum On : uint32_t { by_home, as_guest, that_left };
uint64_t placed(uint32_t run, int32_t q, On on, int32_t x) { return (uint64_t)(run << 28 | (uint32_t)q << 4 | on) << 32 | (uint32_t)x; }

}	// namespace

std::optional<uint64_t> Candidates::place(int32_t x) const
{
	if (also >= 0 && x == also)
		return past(x);
	const Graph &g = *graph;
	const Layout &l = g.layout;
	if (!l.is_node(x))
		return std::nullopt;
	const int32_t home = l.home(x), guest = g.guest_on(x);
	if (tables >= 0)
		return l.holds_tables(x, tables) ? std::optional(placed(0, 0, by_home, x)) : std::nullopt;
	if (weights >= 0) {
		const bool stored = (size_t)x < l.stores.size() && l.stores[(size_t)x].count(weights);
		const std::vector<int32_t> &besides = g.stored_of_[(size_t)x];
		if (stored || home == weights || guest == weights)
			return placed(stored ? 0 : 1, 0, !stored && home != weights ? as_guest : by_home, x);
		return std::binary_search(besides.begin(), besides.end(), weights) ? std::optional(placed(2, 0, by_home, x)) : std::nullopt;
	}
	// of the lists it is on, where it first comes
	for (uint32_t run = 0; run < 2; run++) {
		const Shards &of = run ? taken : made;
		uint64_t first = ~0ull;
		if (of.has(home))
			first = placed(run, home, by_home, x);
		if (of.has(guest))
			first = std::min(first, placed(run, guest, as_guest, x));
		if (of.left)
			for (int32_t q : g.left_of_[(size_t)x])
				if (of.has(q))
					first = std::min(first, placed(run, q, that_left, x));
		if (first != ~0ull)
			return first;
	}
	return std::nullopt;
}

std::vector<uint64_t> Candidates::places() const
{
	const Graph &g = *graph;
	std::vector<uint64_t> out;
	const auto add = [&](int32_t x) {
		if (const std::optional<uint64_t> p = place(x))
			out.push_back(*p);
	};
	const auto among = [&](const std::map<int32_t, std::set<int32_t>> &by, int32_t q) {
		if (const auto it = by.find(q); it != by.end())
			std::for_each(it->second.begin(), it->second.end(), add);
	};
	const auto on = [&](int32_t q) {
		for (int32_t n = q; n < g.layout.N; n += g.layout.S)
			add(n);
		among(g.guests_, q);
	};
	for (const Shards &of : { made, taken })
		for (int32_t q = of.from; q < of.to; q++) {
			on(q);
			if (of.left)
				among(g.left_, q);
		}
	if (weights >= 0) {
		if ((size_t)weights < g.layout.storers.size())
			std::for_each(g.layout.storers[(size_t)weights].begin(), g.layout.storers[(size_t)weights].end(), add);
		on(weights);
		among(g.stored_, weights);
	}
	if (tables >= 0)
		std::for_each(g.with_tables_[(size_t)tables].begin(), g.with_tables_[(size_t)tables].end(), add);
	if (also >= 0)
		out.push_back(past(also));
	std::sort(out.begin(), out.end());	// (one on two of the lists came twice, at one place)
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

// The lists are gone through in the order of their places: a list is the first half of its places (which run, the shard,
// how its nodes are on it), and its nodes come by their ids. The one found is the first from `start` on whose own place
// (place) is there: a node on two of the lists has its place on the first
std::optional<uint64_t> Candidates::from(uint64_t start) const
{
	const Graph &g = *graph;
	const Layout &l = g.layout;
	constexpr uint32_t none = ~0u;
	const auto list_of = [](uint32_t run, int32_t q, uint32_t on) { return run << 28 | (uint32_t)q << 4 | on; };
	// the node of a list after x (-1: none)
	const auto of_set = [](const std::map<int32_t, std::set<int32_t>> &by, int32_t q, int32_t x) {
		const auto it = by.find(q);
		if (it == by.end())
			return -1;
		const auto n = it->second.upper_bound(x);
		return n == it->second.end() ? -1 : *n;
	};
	const auto of_ids = [](const auto &ids, int32_t x) {
		const auto n = std::upper_bound(ids.begin(), ids.end(), x);
		return n == ids.end() ? -1 : (int32_t)*n;
	};
	const auto of_home = [&](int32_t q, int32_t x) {	// q, q + S, ...
		const int32_t n = x < q ? q : x + l.S - (x - q) % l.S;
		return n < l.N ? n : -1;
	};
	const auto node_after = [&](uint32_t list, int32_t x) {
		const uint32_t run = list >> 28, on = list & 15;
		const int32_t q = (int32_t)(list >> 4 & 0xffffff);
		if (tables >= 0)
			return of_ids(g.with_tables_[(size_t)tables], x);
		if (weights >= 0) {
			if (run == 0)
				return (size_t)weights < l.storers.size() ? of_ids(l.storers[(size_t)weights], x) : -1;
			return run == 2 ? of_set(g.stored_, weights, x) : on == by_home ? of_home(weights, x) : of_set(g.guests_, weights, x);
		}
		return on == by_home ? of_home(q, x) : on == as_guest ? of_set(g.guests_, q, x) : of_set(g.left_, q, x);
	};
	const uint32_t stored[] = { list_of(0, 0, by_home), list_of(1, 0, by_home), list_of(1, 0, as_guest), list_of(2, 0, by_home) };
	// the first list of theirs not before this one (`same`: whether it is this one), and the one after a list of theirs
	const auto first_list = [&](uint32_t list, bool &same) -> uint32_t {
		same = false;
		if (tables >= 0 || weights >= 0) {
			for (uint32_t s : stored)
				if (s >= list && (weights >= 0 || s == stored[0])) {
					same = s == list;
					return s;
				}
			return none;
		}
		uint32_t run = list >> 28, on = list & 15;
		int32_t q = (int32_t)(list >> 4 & 0xffffff);
		for (; run < 2; run++, q = 0, on = by_home) {
			const Shards &of = run ? taken : made;
			if (q < of.from)
				q = of.from, on = by_home;
			if (on > (of.left ? that_left : as_guest))
				q++, on = by_home;
			if (q < of.to) {
				same = list_of(run, q, on) == list;
				return list_of(run, q, on);
			}
		}
		return none;
	};
	const auto list_after = [&](uint32_t list) {
		bool same;
		return first_list(list + 1, same);
	};
	if (start >> 62 == 0) {	// (not past them all: Candidates::past)
		bool same = false;
		uint32_t list = first_list((uint32_t)(start >> 32), same);
		int32_t x = same ? (int32_t)(uint32_t)start - 1 : -1;
		while (list != none) {
			const int32_t n = node_after(list, x);
			if (n < 0) {
				list = list_after(list);
				x = -1;
				continue;
			}
			const uint64_t p = (uint64_t)list << 32 | (uint32_t)n;
			if (place(n) == p)
				return p;
			x = n;
		}
	}
	return also >= 0 && start <= past(also) ? std::optional(past(also)) : std::nullopt;
}

std::optional<int32_t> Candidates::next(Turn &t, uint64_t begin) const
{
	if (!t.begun)
		t = Turn{ true, false, begin, begin };
	std::optional<uint64_t> p = from(t.next);
	if (!p && !t.round) {
		t.round = true;
		p = from(0);
	}
	if (!p || (t.round && *p >= t.from))
		return std::nullopt;
	t.next = *p + 1;
	return at(*p);
}

uint64_t Candidates::spread(uint32_t turn) const
{
	const Graph &g = *graph;
	const Layout &l = g.layout;
	const auto one_of = [&](const auto &ids) { return ids.empty() ? 0 : placed(0, 0, by_home, (int32_t)ids[turn % ids.size()]); };
	if (tables >= 0)
		return one_of(g.with_tables_[(size_t)tables]);
	if (weights >= 0)
		return (size_t)weights < l.storers.size() ? one_of(l.storers[(size_t)weights]) : 0;
	const Shards &of = made.from < made.to ? made : taken;
	if (of.from >= of.to)
		return 0;
	const uint32_t homes = (uint32_t)std::max(l.N / l.S, 1);
	const int32_t q = of.from + (int32_t)(turn / homes % (uint32_t)(of.to - of.from));
	return placed(&of == &taken, q, by_home, q + (int32_t)(turn % homes) * l.S);
}

std::vector<int32_t> Graph::nodes_on(int32_t q) const
{
	std::vector<int32_t> out;
	if (q < 0 || q >= layout.S)
		return out;
	for (int32_t n = q; n < layout.N; n += layout.S)
		out.push_back(n);
	if (const auto it = guests_.find(q); it != guests_.end())
		out.insert(out.end(), it->second.begin(), it->second.end());
	return out;
}

std::vector<int32_t> Graph::nodes_of_stage(int g) const
{
	std::vector<int32_t> out;
	if (g >= 0 && g < layout.G)
		for (int32_t q : shards_of(g)) {
			const std::vector<int32_t> on = nodes_on(q);
			out.insert(out.end(), on.begin(), on.end());
		}
	return out;
}

uint32_t Graph::listed_before(int g, int32_t q) const
{
	const int32_t from = g * layout.P, shards = q - from, more = layout.N % layout.S;	// (the first `more` shards are home to one node more)
	const std::vector<int32_t> &guests = guests_of_stage_[(size_t)g];
	return (uint32_t)(shards * (layout.N / layout.S) + std::clamp(more - from, 0, shards) + (std::lower_bound(guests.begin(), guests.end(), q) - guests.begin()));
}

std::vector<int32_t>::const_iterator Graph::place_on(const std::vector<int32_t> &of, int32_t q, int32_t x) const
{
	return std::lower_bound(of.begin(), of.end(), x, [&](int32_t a, int32_t b) { return std::pair(layout.home(a) != q, a) < std::pair(layout.home(b) != q, b); });
}

void Graph::list(std::vector<int32_t> &of, int32_t q, int32_t x, bool in)
{
	const auto it = place_on(of, q, x);
	const bool is = it != of.end() && *it == x;
	if (in && !is)
		of.insert(it, x);
	else if (!in && is)
		of.erase(it);
}

void Graph::gone(int32_t x, bool is)
{
	if (!layout.is_node(x) || (bool)gone_[(size_t)x] == is)
		return;
	gone_[(size_t)x] = is;
	if (const int32_t q = shard_of(x); q >= 0)
		list(there_[(size_t)q], q, x, !is);
}

int32_t Graph::counterpart(const Name &n, int32_t shard, int32_t asker, bool whoever) const
{
	const int32_t q = made_for(n, shard);
	if (q < 0 || q == shard)
		return -1;
	const std::vector<std::vector<int32_t>> &there = whoever ? on_ : there_;
	const std::vector<int32_t> &askers = there[(size_t)shard], &makers = there[(size_t)q];
	const size_t itself = (size_t)(place_on(makers, q, asker) - makers.begin());	// (its own tables may have it there still)
	const bool among = itself < makers.size() && makers[itself] == asker;
	if (makers.size() == (size_t)among)
		return -1;
	const size_t k = (size_t)(place_on(askers, shard, asker) - askers.begin()) % (makers.size() - among);
	return makers[k + (among && k >= itself)];
}

bool Graph::said(int32_t x, int32_t shard, const std::vector<int32_t> &left, const std::vector<int32_t> &stored)
{
	if (!layout.is_node(x))
		return false;
	std::set<int32_t> other;	// the shards whose lists are other for it
	// (-2: on no shard. Its home's list has it all the same, as it has one that is a guest of another)
	const int32_t to = shard < 0 ? -2 : shard < layout.S && shard != layout.home(x) ? shard : -1, was = guest_on_[(size_t)x];
	// x is among the nodes `by` has of shard q, or is no more
	const auto put = [&](std::map<int32_t, std::set<int32_t>> &by, int32_t q, bool in) {
		if (in)
			by[q].insert(x);
		else if (auto it = by.find(q); it != by.end() && it->second.erase(x) && it->second.empty())
			by.erase(it);
		other.insert(q);
	};
	if (to != was) {
		const auto on = [&](bool in) {
			if (const int32_t q = shard_of(x); q >= 0) {
				list(on_[(size_t)q], q, x, in);
				if (!gone_[(size_t)x])
					list(there_[(size_t)q], q, x, in);
			}
		};
		const auto guest = [&](int32_t q, bool in) {
			put(guests_, q, in);
			std::vector<int32_t> &of = guests_of_stage_[(size_t)layout.stage(q)];
			const auto it = std::lower_bound(of.begin(), of.end(), q);
			in ? (void)of.insert(it, q) : (void)of.erase(it);
		};
		on(false);
		if (was >= 0)
			guest(was, false);
		if (to >= 0)
			guest(to, true);
		guest_on_[(size_t)x] = to;
		on(true);
	}
	// the shards it says now in place of those it said (`of`): of the layout's, each once, ascending
	const auto follow = [&](std::map<int32_t, std::set<int32_t>> &by, std::vector<int32_t> &of, const std::vector<int32_t> &says) {
		std::vector<int32_t> now;
		for (int32_t q : says)
			if (q >= 0 && q < layout.S)
				now.push_back(q);
		std::sort(now.begin(), now.end());
		now.erase(std::unique(now.begin(), now.end()), now.end());
		for (int32_t q : of)
			if (!std::binary_search(now.begin(), now.end(), q))
				put(by, q, false);
		for (int32_t q : now)
			if (!std::binary_search(of.begin(), of.end(), q))
				put(by, q, true);
		of = std::move(now);
	};
	follow(left_, left_of_[(size_t)x], left);
	follow(stored_, stored_of_[(size_t)x], stored);
	if (to == was && other.empty())
		return false;
	changes_++;
	return true;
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
	// a token's bytes: what is not added (a part's own; a sum's, every shard's), then what is added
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
	if (g < LAST() || steps.final(i))	// the last stage's is the head's input, of a step that gives a token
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
	// the head's parts, of whichever stages' shards: each is made as it is asked for, of the one input
	if (a.kind == Kind::part && b.kind == Kind::part && a.round == head_round && b.round == head_round)
		return true;
	// the stage and the all-reduce a part is of; what a stage hands on: with its parts of the handoff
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
	// where in its makers' step a value is made (-1: at no point of one)
	const auto at = [&](const Name &n) {
		const int rounds = 2 * 256;	// (past the points of every all-reduce a step waits at)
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
	// the all-reduce is one stage g has: one its steps wait at, as the model on the layout has them; its handoff's;
	// the head's, whose sum is the last stage's and whose parts every shard's nodes make (RunExchange::head_made)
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
	Candidates c{ .graph = this };
	switch (n.kind) {
	case Kind::request: c.also = n.request.requester; break;
	case Kind::token:	// made by the last stage, taken by stage 0
		c.made = { LAST() * P, layout.S, true };
		c.taken = { 0, P, false };
		c.also = n.request.requester;
		break;
	case Kind::handed:	// ... by the stage, and by the next
		if (stage) {
			c.made = { n.at * P, (n.at + 1) * P, true };
			c.taken = { (n.at + 1) * P, std::min(n.at + 2, layout.G) * P, false };
		}
		break;
	case Kind::part:
	case Kind::sum: {	// the nodes where it is made (a sum's slice: every node of the stage, which cuts it of the sum)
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
		if (n.round == head_round)	// the last stage's, and those of the shards its shard gathers the head's parts of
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
	case Kind::weights:	// its storage holds them, as it says (the layout's is what a storage held at the start)
		return layout.stores_weights(from, s.storage, n.at);
	case Kind::part:	// the head's part of a stage before the last: of the head's input, with no KV cache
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
	case Kind::weights:	// read of a storage when asked for (makes): no node holds a range in its memory for others to count on
	case Kind::tables:
	case Kind::rows: return false;
	}
	return false;
}

}	// namespace protocol
