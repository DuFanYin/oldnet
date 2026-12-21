#include "protocol/rules.h"

#include <algorithm>
#include <map>
#include <set>

namespace protocol {

View::View(const Graph &graph, const RequestSteps &steps, const Told &told, int K, std::vector<std::pair<int32_t, Record>> &&b)
	: graph(graph), steps(steps), told(told), K(K), believed(std::move(b)), serving_((size_t)graph.layout.S)
{
	for (const auto &[n, r] : believed)
		if (r.request == told.request && !r.role && r.shard >= 0 && r.shard < graph.layout.S)
			serving_[(size_t)r.shard].emplace_back(n, &r);
}

int32_t View::works_from(const Record &r) const
{
	return r.attempt == told.attempt && r.cache != NONE ? r.cache : told.attempt.start;
}

int32_t View::progress(int32_t q) const
{
	int32_t p = told.attempt.start;
	for (const auto &[n, r] : serving(q))
		p = std::max(p, works_from(*r));
	return p;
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
	for (int32_t q : graph.shards_of(g))
		for (const auto &[n, r] : serving(q))
			if (graph.holds(n, *r, told, K, handed_name(g, i)))
				return true;
	return false;
}

bool View::handoff_part_held(int32_t q, int32_t i) const
{
	for (const auto &[n, r] : serving(q))
		if (graph.holds(n, *r, told, K, part_name(q, handoff_round, i)))
			return true;
	return false;
}

bool View::token_held(int32_t i) const
{
	if (i < steps.M() - 1 || i < told.collected)
		return true;
	for (const auto &[n, r] : believed)
		if (r.request == told.request && r.tokens > i)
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
	for (const auto &[n, r] : believed)
		if (r.request == told.request && std::find(r.stored.begin(), r.stored.end(), std::pair<int32_t, int32_t>{ q, k }) != r.stored.end())
			return true;
	return false;
}

bool View::can_progress(const Record &r, int32_t i0) const
{
	const int32_t w = works_from(r);
	return w < i0 && (r.cache != NONE || stored_believed(r.shard, told.attempt.start)) && can_progress_from(r.shard, w);
}

bool View::output_used(int g, int32_t i) const
{
	if (g == graph.LAST())
		return i >= told.collected;
	for (int32_t q : graph.shards_of(g + 1))
		if (will_make(q, i))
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
	for (const auto &[n, r] : serving(q))
		if (r->attempt != told.attempt)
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
	for (const auto &[n, r] : serving(q))
		if (can_progress(*r, *i0))
			return false;
	return true;
}

std::optional<int32_t> View::advance() const
{
	std::map<int32_t, std::set<int32_t>> shards_at;	// a checkpoint's step: the shards a believed node stores it of
	for (const auto &[n, r] : believed)
		if (r.request == told.request)
			for (const auto &[q, c] : r.stored)
				if (c > told.completed && c < told.collected)
					shards_at[c].insert(q);
	for (auto it = shards_at.rbegin(); it != shards_at.rend(); ++it)
		if ((int)it->second.size() == graph.layout.S)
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
