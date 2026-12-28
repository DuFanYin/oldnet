// The graphs that a Runner keeps to run again, and which ones those are. The choice goes by each graph's bytes alone,
// so its tests need no model.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>

#include "device/spec.h"
#include "model/kv_cache.h"
#include "model/step/built.h"

namespace model {

// What a step's graphs depend on: the layers and whether the first of them takes the tokens, the tokens, and, with an
// attention layer, the cells that it reads and the index's pooled blocks (0 and 0 without one).
struct StepShape {
	int first = 0, last = -1;
	bool has_embeddings = false;
	int token_count = 0, n_kv = 0, n_pool = 0;
	bool operator==(const StepShape &o) const
	{
		return std::tie(first, last, has_embeddings, token_count, n_kv, n_pool) ==
			std::tie(o.first, o.last, o.has_embeddings, o.token_count, o.n_kv, o.n_pool);
	}
};

// Which graph it is: of which KV cache (KvCache::id), of what shape, and where in the step. n_new: the blocks that the
// step pools. place: the subgraph's (Subgraph::place). expert_count: this node's experts a token. flags: what the graph
// reads first or makes last. A KV cache has graphs of one shape at a time (GraphCache::begin).
struct GraphKey {
	uint64_t kv_cache;
	int token_count, n_kv, n_pool, n_new, place, expert_count, flags;
	bool operator<(const GraphKey &o) const
	{
		return std::tie(kv_cache, token_count, n_kv, n_pool, n_new, place, expert_count, flags) <
			std::tie(
				o.kv_cache, o.token_count, o.n_kv, o.n_pool, o.n_new, o.place, o.expert_count, o.flags);
	}
};

// What a Runner keeps, and what became of the rest since it was made. bytes: metadata and buffers. Each is a count of
// the steps' line (runtime/node/compute.h) under its name.
// clang-format off
#define GRAPH_STATS(X) \
	X(size_t, kept) X(size_t, bytes) \
	X(size_t, most)		/* the most bytes kept at once */ \
	X(uint64_t, built)	/* graphs built, kept or not */ \
	X(uint64_t, again)	/* kept graphs run again */ \
	X(uint64_t, evicted)	/* kept graphs dropped to stay within the cap */ \
	/* besides the kept graphs, the most at once of: the scratch that graphs are built and placed in; a graph \
	   that was built to be kept and is not; ggml's work buffer, of the op that needs the most */ \
	X(size_t, scratch_most) X(size_t, refused_most) X(size_t, work_most)
// clang-format on
struct GraphStats {
#define X(t, n) t n = 0;
	GRAPH_STATS(X)
#undef X
	template <class F> void each(F &&f) const
	{
#define X(t, n) f(#n, n);
		GRAPH_STATS(X)
#undef X
	}
};

// The compute node's (device/spec.h): a prompt's chunk graphs, and a few requests' decode graphs beside them.
constexpr size_t default_graph_cap = (size_t)(device::compute_node.graph_cap_mib * 1048576);

// Which graphs are kept, within the cap:
// - A step keeps its graphs if the request's next step is of as many tokens, and if they fit beside the others'. Room
//   is made from the KV caches that are idle longest, never from one that stepped since this one's last step.
// - A KV cache's graphs go together: when its shape changes, when room is made, and with the KV cache.
struct GraphCache final : KvCacheWatch {
	size_t cap = default_graph_cap;
	GraphStats stats;
	std::map<GraphKey, std::unique_ptr<BuiltGraph>> graphs;

	struct KvCacheEntry {  // a KV cache's
		KvCache *kv = nullptr;
		StepShape shape;   // of its last step, and so of its graphs
		size_t bytes = 0;  // of its graphs
		size_t want = 0;   // while its step is under way: what it began to keep
		size_t would = 0;  // of its graphs with the one that was refused, for its next step to reckon with
		uint64_t last_step_number = 0;  // when its last step began, by the cache's clock
		uint64_t before = 0;            // when the step before that began
		bool stepping = false;
		bool refused = false;  // a graph of this step was not kept: so neither are the rest
	};
	std::map<uint64_t, KvCacheEntry> kv_caches;
	uint64_t started_step_count = 0;
	size_t alone[2] = {};  // the most that one KV cache's graphs took, of decode steps and of chunks

	GraphCache() = default;
	GraphCache(const GraphCache &) = delete;
	GraphCache &operator=(const GraphCache &) = delete;
	~GraphCache();

	// A step begins, and it is under way until end. again: the next one is of as many tokens. may: the caller lets
	// it keep its graphs. Returns whether it does.
	bool begin(KvCache &kv, const StepShape &sh, bool may, bool again);
	void end(uint64_t kv_cache);

	// Null: none is kept.
	BuiltGraph *find(const GraphKey &k);
	// Keeps the graph, whose bytes the caller has set, and makes room for it. Null: it is not kept, and stays the
	// caller's.
	BuiltGraph *keep(const GraphKey &k, std::unique_ptr<BuiltGraph> &b);

	// What the other KV caches keep, or began to keep.
	size_t count_others_bytes(const KvCacheEntry &o) const;
	void make_room(const KvCacheEntry &o, size_t need);
	// is_evicted: to make room.
	void drop(KvCacheEntry &o, bool is_evicted);

	void on_destroyed(KvCache &kv) override;
};

}  // namespace model
