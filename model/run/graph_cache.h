// The graphs a Runner keeps to run again, and which ones it keeps. The
// policy is bookkeeping alone: it reads a kept graph's bytes (BuiltGraph::bytes, which the Runner sets), never
// the graph, so tests/model/run/graph_cache_test.cpp checks it with sizes and no model.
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

// A step's shape, as its graphs are: the layers it computes and whether the first takes the tokens (the
// model's, which model-check narrows to one layer at a time), its tokens, and with an attention layer the
// cells attention reads and QSA's pooled blocks (0, 0 on a node with none: every context's graphs are the
// same).
struct StepShape {
	int first = 0, last = -1;
	bool embd = false;
	int T = 0, n_kv = 0, n_pool = 0;
	bool operator==(const StepShape &o) const
	{
		return std::tie(first, last, embd, T, n_kv, n_pool) ==
			std::tie(o.first, o.last, o.embd, o.T, o.n_kv, o.n_pool);
	}
};

// A graph's sequence, shape and place: a kept graph is run again only for the same key, and only while
// its KV cache's steps are of the shape it was built for (a KV cache's graphs go when its shape changes, the
// layers it computes included: GraphCache::begin). state: the KvCache whose tensors it reads and writes
// (KvCache::id). place: the subgraph's (stage_plan.h: layer_graphs il + its kind, layer_graphs n_layer the last
// one). n_new: the blocks the step's QSA inputs pool (0 on a node with no attention layer); mx: this node's
// experts per token (experts); flags: the first graph's input, the head's logits.
struct GraphKey {
	uint64_t kv_cache;
	int T, n_kv, n_pool, n_new, place, mx, flags;
	bool operator<(const GraphKey &o) const
	{
		return std::tie(kv_cache, T, n_kv, n_pool, n_new, place, mx, flags) <
			std::tie(o.kv_cache, o.T, o.n_kv, o.n_pool, o.n_new, o.place, o.mx, o.flags);
	}
};

// The graphs a Runner keeps (decode steps' and prompt chunks': GraphCache, below), and what became of them
// since it was made. bytes: the kept graphs' metadata and buffers. Each is named once, in GRAPH_STATS (X(type,
// name)); each() gives every one with its name.
// clang-format off
#define GRAPH_STATS(X) \
	X(size_t, kept) X(size_t, bytes) \
	X(size_t, most)		/* the most bytes kept at once */ \
	X(uint64_t, built)	/* graphs built, kept or not */ \
	X(uint64_t, again)	/* kept graphs run again */ \
	X(uint64_t, evicted)	/* kept graphs dropped to stay within the cap */ \
	/* besides the kept graphs, the most at once of: the Runner's scratch (the metadata of graphs as they are \
	   built, and its allocator's buffer, which places every graph and grows to the largest); a graph built \
	   to be kept and not kept (run once beside the kept ones); ggml's work buffer (the CPU's, as large as the \
	   largest op's work: its inputs converted for a matrix product) */ \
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

// What a Runner keeps of graphs at most, in bytes, as a step begins (GraphCache, below), unless told: the compute
// node's (device/spec.h). On it this holds one prompt's chunk graphs beside a few requests' decode graphs.
constexpr size_t default_graph_cap = (size_t)(device::compute_node.graph_cap_mib * 1048576);

// The graphs kept for steps run again, by KV cache, shape and place, within the cap (bytes of metadata and buffers):
//   - A step followed by one of as many tokens (StepInput::again) keeps its graphs if they fit beside what the
//     others keep, room made from the KV caches idle longest, never from one stepped since or under way; a KV cache
//     that does not fit builds its graphs in the scratch each step until there is room.
//   - A KV cache's graphs go together: when its shape changes, and with the KV cache (KvCache::watch).
struct GraphCache final : KvCacheWatch {
	size_t cap = default_graph_cap;
	GraphStats stats;
	std::map<GraphKey, std::unique_ptr<BuiltGraph>> graphs;

	struct KvCacheEntry {  // a KV cache's
		KvCache *kv = nullptr;
		StepShape shape;        // its last step's, which its graphs are of
		size_t bytes = 0;       // its graphs'
		size_t want = 0;        // while its step is under way and keeps: what it began to keep
		size_t would = 0;       // its graphs' with one not kept (keep), since they last went: counted so as
					// its next step begins
		uint64_t began = 0;     // when its last step began, on the cache's clock
		uint64_t before = 0;    // when the step before it began: only states idle since make room for it
		bool stepping = false;  // its step is under way
		bool refused = false;   // a graph of its step under way was not kept: nor is the rest of the step's
	};
	std::map<uint64_t, KvCacheEntry> kv_caches;
	uint64_t clock = 0;
	size_t alone[2] = {};  // the most one KV cache's graphs have taken, of decode steps and of chunks

	GraphCache() = default;
	GraphCache(const GraphCache &) = delete;
	GraphCache &operator=(const GraphCache &) = delete;
	~GraphCache();

	// A step of kv of shape sh begins (kv's step is under way until end); again: kv's next step is of as
	// many tokens. True: it keeps its graphs, if the caller lets it (may).
	bool begin(KvCache &kv, const StepShape &sh, bool may, bool again);
	void end(uint64_t kv_cache);

	// the graph kept for k, if one is (counted as run again)
	BuiltGraph *find(const GraphKey &k);
	// b kept for k, its bytes (BuiltGraph::bytes) set by the caller, room made for it first; or, if it does not
	// fit beside what is kept or a graph of the step was not kept before it, nullptr: b stays the caller's,
	// to run once and free
	BuiltGraph *keep(const GraphKey &k, std::unique_ptr<BuiltGraph> &b);

	// What the KV caches but o keep, a KV cache whose step is under way at what it began to keep if more
	size_t others(const KvCacheEntry &o) const;
	// Room for o to keep need bytes: the graphs of states idle since o's step before go, the least
	// recently stepped first
	void room(const KvCacheEntry &o, size_t need);
	// o's graphs go; evicted: to stay within the cap
	void drop(KvCacheEntry &o, bool evicted);

	void gone(KvCache &kv) override;
};

}  // namespace model
