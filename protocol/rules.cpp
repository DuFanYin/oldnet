#include "protocol/rules.h"

#include <algorithm>
#include <map>
#include <set>

namespace protocol {

View::View(const Graph &graph, const RequestSteps &steps, const Told &told, int K, std::vector<Believed> &&b)
	: graph(graph), steps(steps), told(told), K(K), believed(std::move(b)), serving_((size_t)graph.layout.S)
{
	for (const Believed &n : believed) {
		if (!n.self->role && n.self->shard >= 0 && n.self->shard < graph.layout.S)
			serving_[(size_t)n.self->shard].push_back(n);
		if (!n.rec->made.empty())
			made_before_.push_back(n);
	}
}

int32_t View::progress(int32_t q) const
{
	int32_t p = told.attempt.start;
	for (const Believed &n : serving(q))
		p = std::max(p, works_from(*n.rec));
	return p;
}

bool View::will_make(int32_t q, int32_t i) const
{
	if (serving(q).empty())
		return told.attempt.start < i;
	for (const Believed &n : serving(q))
		if (works_from(*n.rec) < i && goes_on(q, *n.rec))
			return true;
	return false;
}

int32_t View::lowest() const
{
	int32_t lo = INT32_MAX;
	for (int32_t q = 0; q < graph.layout.S; q++)
		lo = std::min(lo, progress(q));
	return lo;
}

bool View::stage_made(int g, int32_t i) const
{
	const auto holds = [&](const Believed &n) { return graph.holds(n.node, *n.self, *n.rec, told, K, handed_name(told.request(), g, i)); };
	for (int32_t q : graph.shards_of(g))
		if (std::any_of(serving(q).begin(), serving(q).end(), holds))
			return true;
	return std::any_of(made_before_.begin(), made_before_.end(), holds);
}

bool View::handoff_part_held(int32_t q, int32_t i) const
{
	const auto holds = [&](const Believed &n) { return graph.holds(n.node, *n.self, *n.rec, told, K, part_name(told.request(), q, handoff_round, i)); };
	return std::any_of(serving(q).begin(), serving(q).end(), holds) || std::any_of(made_before_.begin(), made_before_.end(), holds);
}

bool View::token_held(int32_t i) const
{
	if (i < steps.M() - 1 || i < told.collected)
		return true;
	for (const Believed &n : believed)
		if (n.rec->tokens > i)
			return true;
	return stage_made(graph.LAST(), i);
}

bool View::handed_lost(int g, int32_t i) const
{
	if (stage_made(g, i))
		return false;
	for (int32_t q : graph.shards_of(g))
		if (will_make(q, i))
			return false;
	return true;
}

bool View::handoff_lost(int g, int32_t i) const
{
	if (stage_made(g + 1, i))	// a node of the next stage took it: it keeps the sum
		return false;
	for (int32_t q : graph.shards_of(g))
		if (!handoff_part_held(q, i) && !will_make(q, i))
			return true;
	return false;
}

bool View::input_lost(int g, int32_t i) const
{
	if (g == 0) {
		if (i <= 0 || token_held(i - 1))
			return false;
		for (int32_t q : graph.shards_of(graph.LAST()))
			if (!will_make(q, i - 1))
				return true;
		return false;
	}
	return handed_lost(g - 1, i) || (graph.hands_off(g - 1) && handoff_lost(g - 1, i));
}

bool View::can_progress_from(int32_t q, int32_t j) const
{
	const int g = graph.layout.stage(q);
	if (input_lost(g, j + 1))
		return false;
	if (stage_made(g, j + 1))
		return true;
	for (int32_t q2 : graph.shards_of(g))
		if (q2 != q && !will_make(q2, j + 1))
			return false;
	return true;
}

bool View::stored_believed(int32_t q, int32_t k) const
{
	if (k == EMPTY)
		return true;
	for (const Believed &n : believed)
		if (const auto &stored = n.rec->stored; std::find(stored.begin(), stored.end(), std::pair<int32_t, int32_t>{ q, k }) != stored.end())
			return true;
	return false;
}

bool View::can_progress(const Believed &n, int32_t i0) const
{
	const int32_t q = n.self->shard, w = works_from(*n.rec);
	return w < i0 && (n.rec->cache != NONE || stored_believed(q, told.attempt.start)) && can_progress_from(q, w);
}

bool View::output_used(int g, int32_t i) const
{
	if (g == graph.LAST())
		return i >= told.collected;
	for (int32_t q : graph.shards_of(g + 1))
		if (to_come(q, i))
			return true;
	return false;
}

bool View::must_make(int32_t q, int32_t i) const
{
	const int g = graph.layout.stage(q);
	if (!output_used(g, i))
		return false;
	if (g == graph.LAST())
		return !token_held(i);
	return !stage_made(g, i) || (graph.hands_off(g) && !stage_made(g + 1, i) && !handoff_part_held(q, i));
}

bool View::stalled(int32_t q) const
{
	if (told.done || serving(q).empty())
		return false;
	for (const Believed &n : serving(q))
		if (n.rec->attempt != told.attempt)
			return false;
	// the earliest step it must make (MustMake's least): none before the next stage's (the last stage: the requester's)
	// need, and it may be past the shard's progress, where the next stage went on by values of nodes now gone
	const int g = graph.layout.stage(q);
	int32_t from = told.collected;
	if (g < graph.LAST()) {
		from = INT32_MAX;
		for (int32_t q2 : graph.shards_of(g + 1))
			from = std::min(from, progress(q2) + 1);
	}
	from = std::max<int32_t>(from, 0);
	std::optional<int32_t> i0;
	for (int32_t i = from; i < steps.L(); i++)
		if (must_make(q, i)) {
			i0 = i;
			break;
		}
	if (!i0)
		return false;
	for (const Believed &n : serving(q))
		if (can_progress(n, *i0))
			return false;
	return true;
}

View::Checkpoints View::checkpoints(bool copies) const
{
	Checkpoints cp;
	cp.S = graph.layout.S;
	const std::vector<std::set<int>> &stores = graph.layout.stores;
	for (const Believed &n : believed) {
		for (const auto &[q, c] : n.rec->stored)
			if (c > told.completed && c < told.collected) {
				cp.at[c].shards.insert(q);
				if (n.self->role || n.self->shard != q)
					cp.at[c].copied.insert(q);
			}
		if (copies && n.node >= 0 && n.node < (int32_t)stores.size())
			for (int32_t q : stores[(size_t)n.node])
				if (graph.layout.keeps_copies(n.node, n.self->role, n.self->shard, q))
					cp.copies_kept.insert(q);
	}
	return cp;
}

bool View::Checkpoints::of_every_shard(int32_t c) const
{
	const auto it = at.find(c);
	return it != at.end() && (int)it->second.shards.size() == S;
}

bool View::Checkpoints::complete(int32_t c) const
{
	if (!of_every_shard(c))
		return false;
	const std::set<int32_t> &copied = at.at(c).copied;
	return std::includes(copied.begin(), copied.end(), copies_kept.begin(), copies_kept.end());
}

std::optional<int32_t> View::Checkpoints::latest(int32_t after) const
{
	for (auto it = at.rbegin(); it != at.rend() && it->first > after; ++it)
		if ((int)it->second.shards.size() == S)
			return it->first;
	return std::nullopt;
}

int32_t View::new_start() const
{
	if (told.completed == EMPTY)
		return EMPTY;
	for (int32_t q = 0; q < graph.layout.S; q++)
		if (!stored_believed(q, told.completed))
			return EMPTY;
	return told.completed;
}

}	// namespace protocol
