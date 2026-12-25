#include "protocol/coordinator/rules.h"

#include <algorithm>
#include <map>
#include <set>

namespace protocol {

View::View(const Graph &graph, const RequestSteps &steps, const Told &told, int K, std::vector<Believed> &&b)
	: graph(graph), steps(steps), told(told), K(K), believed(std::move(b)), serving_((size_t)graph.layout.S)
{
	for (const Believed &n : believed)
		if (!n.self->role && n.self->shard >= 0 && n.self->shard < graph.layout.S)
			serving_[(size_t)n.self->shard].push_back(n);
}

int32_t View::progress(int32_t q) const
{
	int32_t p = told.attempt.start;
	for (const Believed &n : serving(q))
		p = std::max(p, works_from(*n.rec));
	return p;
}

int32_t View::lowest() const
{
	int32_t lo = INT32_MAX;
	for (int32_t q = 0; q < graph.layout.S; q++)
		lo = std::min(lo, progress(q));
	return lo;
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

bool View::stalled(int32_t q) const
{
	if (told.done || serving(q).empty())
		return false;
	for (const Believed &n : serving(q))
		if (n.rec->attempt != told.attempt || !n.rec->stuck)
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
