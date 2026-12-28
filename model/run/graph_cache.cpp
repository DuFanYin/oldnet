#include "model/run/graph_cache.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace model {

GraphCache::~GraphCache()
{
	for (auto &[id, o] : kv_caches)
		o.kv->watch = nullptr;
}

bool GraphCache::begin(KvCache &kv, const StepShape &sh, bool may, bool again)
{
	if (kv.watch && kv.watch != this)
		throw std::logic_error("Runner::run_step: a KV cache whose graphs another Runner keeps");
	auto [it, fresh] = kv_caches.try_emplace(kv.id);
	KvCacheEntry &o = it->second;
	if (fresh) {
		o.kv = &kv;
		kv.watch = this;
	}
	if (o.stepping)
		throw std::logic_error("Runner::run_step: a KV cache whose step is under way");
	if (!(sh == o.shape)) {
		drop(o, false);
		o.shape = sh;
	}
	o.before = o.last_step_number;
	o.last_step_number = ++started_step_count;
	o.stepping = true;
	o.refused = false;
	const size_t max_alone_bytes = alone[sh.token_count > 1];
	const size_t has = std::max(o.bytes, o.would);
	const size_t need = has ? has : max_alone_bytes;  // what its graphs take, or would
	// graphs of this shape kept by the step before: run, with any built beside them kept too
	const bool keeps = may && cap > 0 && (again || o.bytes > 0) && max_alone_bytes <= cap;
	if (keeps)
		make_room(o, need);
	if (max_alone_bytes > cap || count_others_bytes(o) + need > cap) {  // its graphs, if any, go
		drop(o, true);
		return false;
	}
	if (keeps)
		o.want = need;
	return keeps;
}

void GraphCache::end(uint64_t kv_cache)
{
	auto it = kv_caches.find(kv_cache);
	if (it != kv_caches.end()) {
		it->second.stepping = false;
		it->second.want = 0;
	}
}

BuiltGraph *GraphCache::find(const GraphKey &k)
{
	auto it = graphs.find(k);
	if (it == graphs.end())
		return nullptr;
	stats.again++;
	return it->second.get();
}

BuiltGraph *GraphCache::keep(const GraphKey &k, std::unique_ptr<BuiltGraph> &b)
{
	KvCacheEntry &o = kv_caches.at(k.kv_cache);
	if (o.refused)
		return nullptr;
	const size_t with = o.bytes + b->bytes;
	size_t &max_alone_bytes = alone[o.shape.token_count > 1];
	max_alone_bytes = std::max(max_alone_bytes, with);
	make_room(o, with);
	if (count_others_bytes(o) + with > cap) {
		o.refused = true;
		o.would = std::max(o.would, with);
		return nullptr;
	}
	o.bytes = with;
	stats.bytes += b->bytes;
	stats.most = std::max(stats.most, stats.bytes);
	BuiltGraph *kept = (graphs[k] = std::move(b)).get();
	stats.kept = graphs.size();
	return kept;
}

size_t GraphCache::count_others_bytes(const KvCacheEntry &o) const
{
	size_t n = 0;
	for (const auto &[id, s] : kv_caches)
		if (&s != &o)
			n += std::max(s.bytes, s.want);
	return n;
}

void GraphCache::make_room(const KvCacheEntry &o, size_t need)
{
	while (count_others_bytes(o) + need > cap) {
		KvCacheEntry *old = nullptr;
		for (auto &[id, s] : kv_caches)
			if (!s.stepping && s.bytes > 0 && s.last_step_number < o.before &&
				(!old || s.last_step_number < old->last_step_number))
				old = &s;
		if (!old)
			return;
		drop(*old, true);
	}
}

void GraphCache::drop(KvCacheEntry &o, bool is_evicted)
{
	const uint64_t id = o.kv->id;
	size_t n = 0;
	for (auto k = graphs.lower_bound(GraphKey{ id, INT_MIN, 0, 0, 0, 0, 0, 0 });
		k != graphs.end() && k->first.kv_cache == id; n++) {
		stats.bytes -= k->second->bytes;
		k = graphs.erase(k);
	}
	o.bytes = o.would = 0;
	stats.kept = graphs.size();
	if (is_evicted)
		stats.evicted += n;
}

void GraphCache::on_destroyed(KvCache &kv)
{
	auto it = kv_caches.find(kv.id);
	if (it == kv_caches.end())
		return;
	if (it->second.stepping)
		throw std::logic_error("a KV cache goes away while its step is under way");
	drop(it->second, false);
	kv_caches.erase(it);
	kv.watch = nullptr;
}

}  // namespace model
