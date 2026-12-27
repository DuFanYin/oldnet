#include "protocol/node/state.h"

#include <algorithm>

namespace protocol {

namespace {

NodeEvent pulled(const NodeState::Pull &p) { return { "pulled", { { "shard", p.shard }, { "done", p.done }, { "of", p.of } } }; }
int tenths(const NodeState::Pull &p) { return p.of > 0 ? 10 * p.done / p.of : 0; }
bool stores(const NodeState &s, int32_t shard) { return std::binary_search(s.stored.begin(), s.stored.end(), shard); }

}	// namespace

std::vector<NodeEvent> events(const NodeState &before, const NodeState &after)
{
	std::vector<NodeEvent> out;
	if (after == before)
		return out;
	const NodeState &b = before, &a = after;
	if (a.shard != b.shard)
		out.push_back({ "assigned", { { "shard", a.shard }, { "was", b.shard } } });
	// the pull it was at is over, and its storage holds that shard: the last range was written
	const bool same_pull = a.pull && b.pull && a.pull->shard == b.pull->shard;
	if (b.pull && !same_pull && stores(a, b.pull->shard) && !stores(b, b.pull->shard))
		out.push_back(pulled({ b.pull->shard, b.pull->of, b.pull->of }));
	if (a.stored != b.stored)
		out.push_back({ "stores", { { "shards", a.stored } } });
	if (a.pull && (!same_pull || tenths(*a.pull) != tenths(*b.pull)))
		out.push_back(pulled(*a.pull));
	if (a.loaded && (!b.loaded || a.shard != b.shard))
		out.push_back({ "ready", { { "shard", a.shard } } });
	const bool same_request = a.request == b.request;
	if (!same_request)
		out.push_back({ "computes", { { "requester", a.request.requester }, { "request", a.request.number } } });
	// the record is held against that of the same KV cache; another KV cache begins as one of no request does
	const bool same_cache = same_request && a.kv_cache == b.kv_cache;
	if (same_request && !same_cache && b.rec.cache != NONE)
		out.push_back({ "dropped", { { "cache", b.rec.cache } } });
	const LaneRecord from = same_cache ? b.rec : LaneRecord{};
	if (a.rec.cache >= 0 && a.rec.cache > from.cache)
		out.push_back({ "through", { { "step", a.rec.cache } } });
	if (a.rec.step != NONE && a.rec.step != from.step)
		out.push_back({ "step", { { "step", a.rec.step } } });
	return out;
}

}	// namespace protocol
