#include "protocol/graph.h"

#include <algorithm>

namespace protocol {

std::vector<int32_t> Graph::nodes_on(int32_t q, const std::map<int32_t, std::set<int32_t>> &guests) const
{
	std::vector<int32_t> out;
	for (int32_t n = q; n < layout.N; n += layout.S)
		out.push_back(n);
	if (auto it = guests.find(q); it != guests.end())
		for (int32_t n : it->second)
			if (std::find(out.begin(), out.end(), n) == out.end())
				out.push_back(n);
	return out;
}

std::vector<int32_t> Graph::nodes_of_stage(int g, const std::map<int32_t, std::set<int32_t>> &guests) const
{
	std::vector<int32_t> out;
	for (int32_t q : shards_of(g))
		for (int32_t n : nodes_on(q, guests))
			out.push_back(n);
	return out;
}

std::vector<int32_t> Graph::candidates(const Name &n, const std::map<int32_t, std::set<int32_t>> &guests, int32_t requester) const
{
	std::vector<int32_t> out;
	switch (n.kind) {
	case Kind::request:
		if (requester >= 0)
			out.push_back(requester);
		break;
	case Kind::token:
		out = nodes_of_stage(LAST(), guests);
		if (requester >= 0)
			out.push_back(requester);
		break;
	case Kind::handed: out = nodes_of_stage(n.at, guests); break;
	case Kind::part: out = nodes_on(n.at, guests); break;
	case Kind::sum: out = nodes_of_stage(adding_stage(n.at, n.round), guests); break;
	case Kind::snapshot: out.push_back(n.by); break;
	case Kind::weights:
		if (n.at >= 0 && n.at < (int32_t)layout.storers.size())
			out.assign(layout.storers[(size_t)n.at].begin(), layout.storers[(size_t)n.at].end());
		for (int32_t m : nodes_on(n.at, guests))
			if (std::find(out.begin(), out.end(), m) == out.end())
				out.push_back(m);
		break;
	case Kind::rows:	// the nodes that hold the stage's tables: those storing a shard of it (Layout::holds_tables)
		if (layout.reads_tables(n.at))
			for (int32_t q : shards_of(n.at))
				if (q < (int32_t)layout.storers.size())
					out.insert(out.end(), layout.storers[(size_t)q].begin(), layout.storers[(size_t)q].end());
		std::sort(out.begin(), out.end());
		out.erase(std::unique(out.begin(), out.end()), out.end());
		break;
	}
	return out;
}

bool Graph::made(const Record &r, const Told &told, int K, int g, int32_t i) const
{
	if (r.request != told.request || r.role || r.shard < 0 || layout.stage(r.shard) != g || r.attempt != told.attempt ||
	    r.cache == NONE)
		return false;
	return i > std::max(r.since, told.watermark - K) && i <= r.cache;
}

bool Graph::makes(int32_t from, const Record &r, const Told &told, const Name &n) const
{
	switch (n.kind) {
	case Kind::rows: return layout.holds_tables(from, n.at);
	case Kind::weights:
		return (from < (int)layout.stores.size() && layout.stores[(size_t)from].count(n.at)) || (r.shard == n.at && r.loaded);
	default: break;
	}
	if (r.request != told.request || r.role || r.shard < 0 || r.attempt != told.attempt)
		return false;
	int g = -1;
	switch (n.kind) {
	case Kind::token: g = LAST(); break;
	case Kind::handed: g = n.at; break;
	case Kind::part:
		if (r.shard != n.at)
			return false;
		if (n.round == head_round && layout.stage(n.at) != LAST())
			return true;
		g = layout.stage(n.at);
		break;
	case Kind::sum:
		if (n.slice >= 0 && layout.rank(r.shard) != n.slice)
			return false;
		g = adding_stage(n.at, n.round);
		break;
	default: return false;
	}
	return layout.stage(r.shard) == g && n.step > r.cache;
}

bool Graph::holds(int32_t from, const Record &r, const Told &told, int K, const Name &n) const
{
	if (r.request != told.request)
		return false;
	switch (n.kind) {
	case Kind::request: return r.prompt;
	case Kind::token: return n.step < r.tokens || made(r, told, K, LAST(), n.step);
	case Kind::handed: return made(r, told, K, n.at, n.step);
	case Kind::part:	// the handoff's once the step is made; an all-reduce's while its step goes on
		if (n.round == handoff_round)
			return r.shard == n.at && made(r, told, K, layout.stage(n.at), n.step);
		return n.round < handoff_round && r.shard == n.at && r.attempt == told.attempt && r.step == n.step && r.round >= n.round;
	case Kind::sum:		// once the step is made; an all-reduce's of its own stage once its step is past it
		return made(r, told, K, adding_stage(n.at, n.round), n.step) ||
		       (n.round < handoff_round && r.shard >= 0 && layout.stage(r.shard) == n.at && r.attempt == told.attempt && r.step == n.step &&
			r.round > n.round);
	case Kind::snapshot:
		return from == n.by && std::find(r.stored.begin(), r.stored.end(), std::pair<int32_t, int32_t>{ n.at, n.step }) != r.stored.end();
	case Kind::weights: return r.shard == n.at && r.loaded;
	case Kind::rows: return false;
	}
	return false;
}

}	// namespace protocol
