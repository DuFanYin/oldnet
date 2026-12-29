#include "model/run/graph_cache.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace model {

GraphCache::~GraphCache()
{
	for (auto &[id, entry] : kv_caches)
		entry.kv_cache->watch = nullptr;
}

bool GraphCache::begin(KvCache &kv_cache, const StepShape &shape, bool may_keep, bool next_has_same_size)
{
	if (kv_cache.watch && kv_cache.watch != this)
		throw std::logic_error("Runner::run_step: a KV cache whose graphs another Runner keeps");
	auto [it, fresh] = kv_caches.try_emplace(kv_cache.id);
	KvCacheEntry &entry = it->second;
	if (fresh) {
		entry.kv_cache = &kv_cache;
		kv_cache.watch = this;
	}
	if (entry.is_stepping)
		throw std::logic_error("Runner::run_step: a KV cache whose step is under way");
	if (!(shape == entry.shape)) {
		drop(entry);
		entry.shape = shape;
	}
	entry.previous_step_number = entry.last_step_number;
	entry.last_step_number = ++started_step_count;
	entry.is_stepping = true;
	entry.has_refused_graph = false;
	const size_t most_alone = max_alone_bytes[shape.token_count > 1];
	const size_t has = std::max(entry.bytes, entry.bytes_with_refused);
	const size_t need = has ? has : most_alone;  // what its graphs take, or would
	// graphs of this shape kept by the step before: run, with any built beside them kept too
	const bool keeps = may_keep && cap > 0 && (next_has_same_size || entry.bytes > 0) && most_alone <= cap;
	if (keeps)
		make_room(entry, need);
	if (most_alone > cap || count_others_bytes(entry) + need > cap) {  // its graphs, if any, go
		evict(entry);
		return false;
	}
	if (keeps)
		entry.reserved_bytes = need;
	return keeps;
}

void GraphCache::end(uint64_t kv_cache)
{
	auto it = kv_caches.find(kv_cache);
	if (it != kv_caches.end()) {
		it->second.is_stepping = false;
		it->second.reserved_bytes = 0;
	}
}

BuiltGraph *GraphCache::find(const GraphKey &key)
{
	auto it = graphs.find(key);
	if (it == graphs.end())
		return nullptr;
	stats.again++;
	return it->second.get();
}

BuiltGraph *GraphCache::keep(const GraphKey &key, std::unique_ptr<BuiltGraph> &graph)
{
	KvCacheEntry &entry = kv_caches.at(key.kv_cache);
	if (entry.has_refused_graph)
		return nullptr;
	const size_t with = entry.bytes + graph->bytes;
	size_t &most_alone = max_alone_bytes[entry.shape.token_count > 1];
	most_alone = std::max(most_alone, with);
	make_room(entry, with);
	if (count_others_bytes(entry) + with > cap) {
		entry.has_refused_graph = true;
		entry.bytes_with_refused = std::max(entry.bytes_with_refused, with);
		return nullptr;
	}
	entry.bytes = with;
	stats.bytes += graph->bytes;
	stats.most = std::max(stats.most, stats.bytes);
	BuiltGraph *kept = (graphs[key] = std::move(graph)).get();
	stats.kept = graphs.size();
	return kept;
}

size_t GraphCache::count_others_bytes(const KvCacheEntry &asker) const
{
	size_t bytes = 0;
	for (const auto &[id, other] : kv_caches)
		if (&other != &asker)
			bytes += std::max(other.bytes, other.reserved_bytes);
	return bytes;
}

void GraphCache::make_room(const KvCacheEntry &asker, size_t need)
{
	while (count_others_bytes(asker) + need > cap) {
		KvCacheEntry *oldest = nullptr;
		for (auto &[id, other] : kv_caches) {
			// never one whose step is under way, nor one that stepped since the asker's step before
			const bool can_go = !other.is_stepping && other.bytes > 0 &&
				other.last_step_number < asker.previous_step_number;
			if (can_go && (!oldest || other.last_step_number < oldest->last_step_number))
				oldest = &other;
		}
		if (!oldest)
			return;
		evict(*oldest);
	}
}

size_t GraphCache::drop(KvCacheEntry &entry)
{
	const uint64_t id = entry.kv_cache->id;
	size_t dropped = 0;
	for (auto it = graphs.lower_bound(GraphKey{ id, GraphShape{ .token_count = INT_MIN } });
		it != graphs.end() && it->first.kv_cache == id; dropped++) {
		stats.bytes -= it->second->bytes;
		it = graphs.erase(it);
	}
	entry.bytes = entry.bytes_with_refused = 0;
	stats.kept = graphs.size();
	return dropped;
}

void GraphCache::evict(KvCacheEntry &entry) { stats.evicted += drop(entry); }

void GraphCache::on_destroyed(KvCache &kv_cache)
{
	auto it = kv_caches.find(kv_cache.id);
	if (it == kv_caches.end())
		return;
	if (it->second.is_stepping)
		throw std::logic_error("a KV cache goes away while its step is under way");
	drop(it->second);
	kv_caches.erase(it);
	kv_cache.watch = nullptr;
}

}  // namespace model
