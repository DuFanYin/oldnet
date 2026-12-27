#include "protocol/evidence/placement.h"

#include <utility>

namespace protocol {

Placement::Placement(const Graph &g)
	: graph(g), layout(g.layout), guest_on_((size_t)layout.N, -1), gone_((size_t)layout.N), left_of_((size_t)layout.N), stored_of_((size_t)layout.N),
	  on_((size_t)layout.S), there_((size_t)layout.S), guests_of_stage_((size_t)layout.G), with_tables_((size_t)layout.G)
{
	for (int32_t n = 0; n < layout.N; n++)
		on_[(size_t)layout.home(n)].push_back(n);
	there_ = on_;
	// a stage's tables are stored by the nodes that store one of its shards (Layout::holds_tables)
	for (int g = 0; g < layout.G; g++) {
		std::vector<int32_t> &out = with_tables_[(size_t)g];
		if (layout.reads_tables(g))
			for (int32_t q : graph.shards_of(g))
				if (q < (int32_t)layout.storers.size())
					out.insert(out.end(), layout.storers[(size_t)q].begin(), layout.storers[(size_t)q].end());
		std::sort(out.begin(), out.end());
		out.erase(std::unique(out.begin(), out.end()), out.end());
	}
}

namespace {

enum On : uint32_t { by_home, as_guest, that_left };
uint64_t placed(uint32_t run, int32_t q, On on, int32_t x) { return (uint64_t)(run << 28 | (uint32_t)q << 4 | on) << 32 | (uint32_t)x; }
// a place after every list's, for node x: the requester's
uint64_t past(int32_t x) { return (uint64_t)(1u << 30) << 32 | (uint32_t)x; }

}	// namespace

std::optional<uint64_t> Placement::place(const Candidates &c, int32_t x) const
{
	if (c.also >= 0 && x == c.also)
		return past(x);
	if (!layout.is_node(x))
		return std::nullopt;
	const int32_t home = layout.home(x), guest = guest_on(x);
	if (c.tables >= 0)
		return layout.holds_tables(x, c.tables) ? std::optional(placed(0, 0, by_home, x)) : std::nullopt;
	if (c.weights >= 0) {
		const bool stored = (size_t)x < layout.stores.size() && layout.stores[(size_t)x].count(c.weights);
		const std::vector<int32_t> &besides = stored_of_[(size_t)x];
		if (stored || home == c.weights || guest == c.weights)
			return placed(stored ? 0 : 1, 0, !stored && home != c.weights ? as_guest : by_home, x);
		return std::binary_search(besides.begin(), besides.end(), c.weights) ? std::optional(placed(2, 0, by_home, x)) : std::nullopt;
	}
	for (uint32_t run = 0; run < 2; run++) {
		const Candidates::Shards &of = run ? c.taken : c.made;
		uint64_t first = ~0ull;
		if (of.has(home))
			first = placed(run, home, by_home, x);
		if (of.has(guest))
			first = std::min(first, placed(run, guest, as_guest, x));
		if (of.left)
			for (int32_t q : left_of_[(size_t)x])
				if (of.has(q))
					first = std::min(first, placed(run, q, that_left, x));
		if (first != ~0ull)
			return first;
	}
	return std::nullopt;
}

std::vector<uint64_t> Placement::places(const Candidates &c) const
{
	std::vector<uint64_t> out;
	const auto add = [&](int32_t x) {
		if (const std::optional<uint64_t> p = place(c, x))
			out.push_back(*p);
	};
	const auto among = [&](const std::map<int32_t, std::set<int32_t>> &by, int32_t q) {
		if (const auto it = by.find(q); it != by.end())
			std::for_each(it->second.begin(), it->second.end(), add);
	};
	const auto on = [&](int32_t q) {
		for (int32_t n = q; n < layout.N; n += layout.S)
			add(n);
		among(guests_, q);
	};
	for (const Candidates::Shards &of : { c.made, c.taken })
		for (int32_t q = of.from; q < of.to; q++) {
			on(q);
			if (of.left)
				among(left_, q);
		}
	if (c.weights >= 0) {
		if ((size_t)c.weights < layout.storers.size())
			std::for_each(layout.storers[(size_t)c.weights].begin(), layout.storers[(size_t)c.weights].end(), add);
		on(c.weights);
		among(stored_, c.weights);
	}
	if (c.tables >= 0)
		std::for_each(with_tables_[(size_t)c.tables].begin(), with_tables_[(size_t)c.tables].end(), add);
	if (c.also >= 0)
		out.push_back(past(c.also));
	std::sort(out.begin(), out.end());	// a node on two of the lists was added twice, with the same place
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

std::vector<int32_t> Placement::list(const Candidates &c) const
{
	std::vector<int32_t> out;
	for (uint64_t p : places(c))
		out.push_back(at(p));
	return out;
}

// A list is the high half of its nodes' places (run, shard, how listed); within a list nodes come by id. The lists are
// walked in that order, and a node is returned only from the list its own place is on.
std::optional<uint64_t> Placement::from(const Candidates &c, uint64_t start) const
{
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
		const int32_t n = x < q ? q : x + layout.S - (x - q) % layout.S;
		return n < layout.N ? n : -1;
	};
	const auto node_after = [&](uint32_t list, int32_t x) {
		const uint32_t run = list >> 28, on = list & 15;
		const int32_t q = (int32_t)(list >> 4 & 0xffffff);
		if (c.tables >= 0)
			return of_ids(with_tables_[(size_t)c.tables], x);
		if (c.weights >= 0) {
			if (run == 0)
				return (size_t)c.weights < layout.storers.size() ? of_ids(layout.storers[(size_t)c.weights], x) : -1;
			return run == 2 ? of_set(stored_, c.weights, x) : on == by_home ? of_home(c.weights, x) : of_set(guests_, c.weights, x);
		}
		return on == by_home ? of_home(q, x) : on == as_guest ? of_set(guests_, q, x) : of_set(left_, q, x);
	};
	const uint32_t stored[] = { list_of(0, 0, by_home), list_of(1, 0, by_home), list_of(1, 0, as_guest), list_of(2, 0, by_home) };
	// the first list not before this one (same: whether it is this one)
	const auto first_list = [&](uint32_t list, bool &same) -> uint32_t {
		same = false;
		if (c.tables >= 0 || c.weights >= 0) {
			for (uint32_t s : stored)
				if (s >= list && (c.weights >= 0 || s == stored[0])) {
					same = s == list;
					return s;
				}
			return none;
		}
		uint32_t run = list >> 28, on = list & 15;
		int32_t q = (int32_t)(list >> 4 & 0xffffff);
		for (; run < 2; run++, q = 0, on = by_home) {
			const Candidates::Shards &of = run ? c.taken : c.made;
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
	if (start >> 62 == 0) {	// not past every list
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
			if (place(c, n) == p)
				return p;
			x = n;
		}
	}
	return c.also >= 0 && start <= past(c.also) ? std::optional(past(c.also)) : std::nullopt;
}

std::optional<int32_t> Placement::next(const Candidates &c, Turn &t, uint64_t begin) const
{
	if (!t.begun)
		t = Turn{ true, false, begin, begin };
	std::optional<uint64_t> p = from(c, t.next);
	if (!p && !t.round) {
		t.round = true;
		p = from(c, 0);
	}
	if (!p || (t.round && *p >= t.from))
		return std::nullopt;
	t.next = *p + 1;
	return at(*p);
}

// On the shards: the shard at turn / (nodes per shard), the node at turn % (nodes per shard) by home. Of stored values:
// the storer at index `turn` by the layout.
uint64_t Placement::spread(const Candidates &c, uint32_t turn) const
{
	const auto one_of = [&](const auto &ids) { return ids.empty() ? 0 : placed(0, 0, by_home, (int32_t)ids[turn % ids.size()]); };
	if (c.tables >= 0)
		return one_of(with_tables_[(size_t)c.tables]);
	if (c.weights >= 0)
		return (size_t)c.weights < layout.storers.size() ? one_of(layout.storers[(size_t)c.weights]) : 0;
	const Candidates::Shards &of = c.made.from < c.made.to ? c.made : c.taken;
	if (of.from >= of.to)
		return 0;
	const uint32_t homes = (uint32_t)std::max(layout.N / layout.S, 1);
	const int32_t q = of.from + (int32_t)(turn / homes % (uint32_t)(of.to - of.from));
	return placed(&of == &c.taken, q, by_home, q + (int32_t)(turn % homes) * layout.S);
}

std::vector<int32_t> Placement::nodes_on(int32_t q) const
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

std::vector<int32_t> Placement::nodes_of_stage(int g) const
{
	std::vector<int32_t> out;
	if (g >= 0 && g < layout.G)
		for (int32_t q : graph.shards_of(g)) {
			const std::vector<int32_t> on = nodes_on(q);
			out.insert(out.end(), on.begin(), on.end());
		}
	return out;
}

uint32_t Placement::listed_before(int g, int32_t q) const
{
	// the first `more` shards are home to one node more
	const int32_t from = g * layout.P, shards = q - from, more = layout.N % layout.S;
	const std::vector<int32_t> &guests = guests_of_stage_[(size_t)g];
	return (uint32_t)(shards * (layout.N / layout.S) + std::clamp(more - from, 0, shards) + (std::lower_bound(guests.begin(), guests.end(), q) - guests.begin()));
}

uint32_t Placement::listed_at(int32_t q, int32_t x) const
{
	if (layout.home(x) == q)
		return (uint32_t)(x / layout.S);
	const std::vector<int32_t> &on = on_[(size_t)q];
	const auto guests = std::partition_point(on.begin(), on.end(), [&](int32_t a) { return layout.home(a) == q; });
	const int32_t homes = (layout.N - q + layout.S - 1) / layout.S;
	return (uint32_t)homes + (uint32_t)(place_on(on, q, x) - guests);
}

std::vector<int32_t>::const_iterator Placement::place_on(const std::vector<int32_t> &of, int32_t q, int32_t x) const
{
	return std::lower_bound(of.begin(), of.end(), x, [&](int32_t a, int32_t b) { return std::pair(layout.home(a) != q, a) < std::pair(layout.home(b) != q, b); });
}

void Placement::set_listed(std::vector<int32_t> &of, int32_t q, int32_t x, bool in)
{
	const auto it = place_on(of, q, x);
	const bool is = it != of.end() && *it == x;
	if (in && !is)
		of.insert(it, x);
	else if (!in && is)
		of.erase(it);
}

void Placement::gone(int32_t x, bool is)
{
	if (!layout.is_node(x) || (bool)gone_[(size_t)x] == is)
		return;
	gone_[(size_t)x] = is;
	if (const int32_t q = shard_of(x); q >= 0)
		set_listed(there_[(size_t)q], q, x, !is);
}

int32_t Placement::counterpart(const Name &n, int32_t shard, int32_t asker, bool whoever) const
{
	const int32_t q = graph.made_for(n, shard);
	if (q < 0 || q == shard)
		return -1;
	const std::vector<std::vector<int32_t>> &there = whoever ? on_ : there_;
	const std::vector<int32_t> &askers = there[(size_t)shard], &makers = there[(size_t)q];
	// its own tables may still have it there
	const size_t itself = (size_t)(place_on(makers, q, asker) - makers.begin());
	const bool among = itself < makers.size() && makers[itself] == asker;
	if (makers.size() == (size_t)among)
		return -1;
	const size_t k = (size_t)(place_on(askers, shard, asker) - askers.begin()) % (makers.size() - among);
	return makers[k + (among && k >= itself)];
}

bool Placement::said(int32_t x, int32_t shard, const std::vector<int32_t> &left, const std::vector<int32_t> &stored)
{
	if (!layout.is_node(x))
		return false;
	std::set<int32_t> other;	// the shards whose tables changed
	// -2: on no shard. Its home's list keeps it, as it keeps a node that is a guest elsewhere.
	const int32_t to = shard < 0 ? -2 : shard < layout.S && shard != layout.home(x) ? shard : -1, was = guest_on_[(size_t)x];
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
				set_listed(on_[(size_t)q], q, x, in);
				if (!gone_[(size_t)x])
					set_listed(there_[(size_t)q], q, x, in);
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
	// replaces the shards it said before (`of`) with those of the layout it says now, each once, ascending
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

}	// namespace protocol
