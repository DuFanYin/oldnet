#include "model/run/graph_cache.h"

#include <algorithm>
#include <climits>

#include "base/util.h"

using namespace base;

namespace model {

GraphCache::~GraphCache()
{
	for (auto &[id, o] : states)
		o.st->watch = nullptr;
}

bool GraphCache::begin(SequenceState &st, const StepShape &sh, bool may, bool again)
{
	if (st.watch && st.watch != this)
		die("Runner::step: a state whose graphs another Runner keeps");
	auto [it, fresh] = states.try_emplace(st.id);
	StateEntry &o = it->second;
	if (fresh) {
		o.st = &st;
		st.watch = this;
	}
	if (o.stepping)
		die("Runner::step: a state whose step is under way");
	if (!(sh == o.shape)) {
		drop(o, false);
		o.shape = sh;
	}
	o.before = o.began;
	o.began = ++clock;
	o.stepping = true;
	o.refused = false;
	const size_t most = alone[sh.T > 1];
	const size_t has = std::max(o.bytes, o.would);
	const size_t need = has ? has : most;	// what its graphs take, or would
	// graphs of this shape kept by the step before: run, with any built beside them kept too
	const bool keeps = may && cap > 0 && (again || o.bytes > 0) && most <= cap;
	if (keeps)
		room(o, need);
	if (most > cap || others(o) + need > cap) {	// its graphs, if any, go
		drop(o, true);
		return false;
	}
	if (keeps)
		o.want = need;
	return keeps;
}

void GraphCache::end(uint64_t state)
{
	auto it = states.find(state);
	if (it != states.end()) {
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
	StateEntry &o = states.at(k.state);
	if (o.refused)
		return nullptr;
	const size_t with = o.bytes + b->bytes;
	size_t &most = alone[o.shape.T > 1];
	most = std::max(most, with);
	room(o, with);
	if (others(o) + with > cap) {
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

size_t GraphCache::others(const StateEntry &o) const
{
	size_t n = 0;
	for (const auto &[id, s] : states)
		if (&s != &o)
			n += std::max(s.bytes, s.want);
	return n;
}

void GraphCache::room(const StateEntry &o, size_t need)
{
	while (others(o) + need > cap) {
		StateEntry *old = nullptr;
		for (auto &[id, s] : states)
			if (!s.stepping && s.bytes > 0 && s.began < o.before && (!old || s.began < old->began))
				old = &s;
		if (!old)
			return;
		drop(*old, true);
	}
}

void GraphCache::drop(StateEntry &o, bool evicted)
{
	const uint64_t id = o.st->id;
	size_t n = 0;
	for (auto k = graphs.lower_bound(GraphKey{ id, INT_MIN, 0, 0, 0, 0, 0, 0 });
	     k != graphs.end() && k->first.state == id; n++) {
		stats.bytes -= k->second->bytes;
		k = graphs.erase(k);
	}
	o.bytes = o.would = 0;
	stats.kept = graphs.size();
	if (evicted)
		stats.evicted += n;
}

void GraphCache::gone(SequenceState &st)
{
	auto it = states.find(st.id);
	if (it == states.end())
		return;
	if (it->second.stepping)
		die("a state goes away while its step is under way");
	drop(it->second, false);
	states.erase(it);
	st.watch = nullptr;
}

}	// namespace model
