// The graphs that a Runner keeps to run again, and which ones those are, by their bytes alone.
#pragma once
#include <compare>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>

#include "device/spec.h"
#include "model/kv_cache.h"
#include "model/step/built.h"

namespace model {

// What a step's graphs depend on: its tokens, and, with an attention layer, the cells that it reads and the index's
// pooled blocks (0 and 0 without one). The layers are the Runner's for its life.
struct StepShape {
	int token_count = 0, n_kv = 0, n_pool = 0;
	bool operator==(const StepShape &) const = default;
};

// Which graph of a Runner's it is, whatever the KV cache: the step's shape, and where in the step. n_new: the blocks
// that the step pools. place: the subgraph's (Subgraph::place), or the head's rows' (head_rows_place). expert_count:
// this node's experts a token. flags: what the graph reads first or makes last.
struct GraphShape {
	int token_count = 0, n_kv = 0, n_pool = 0, n_new = 0, place = 0, expert_count = 0, flags = 0;
	auto operator<=>(const GraphShape &) const = default;
};
// The place of the graph of a node's rows of the head, which is no subgraph of a stage's plan.
constexpr int head_rows_place = -2;

// A kept graph: of which KV cache (KvCache::id), and which graph. A KV cache has graphs of one step's shape at a time
// (GraphCache::begin).
struct GraphKey {
	uint64_t kv_cache = 0;
	GraphShape shape;
	auto operator<=>(const GraphKey &) const = default;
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
constexpr size_t default_graph_cap = *device::compute_node.graph_cap_bytes();

// Which graphs are kept, within the cap:
// - A step keeps its graphs if the request's next step is of as many tokens, and if they fit beside the others'. Room
//   is made from the KV caches that are idle longest, never from one that stepped since this one's last step.
// - A KV cache's graphs go together: when its shape changes, when room is made, and with the KV cache.
struct GraphCache final : KvCacheWatch {
	size_t cap = default_graph_cap;
	GraphStats stats;
	std::map<GraphKey, std::unique_ptr<BuiltGraph>> graphs;

	struct KvCacheEntry {
		KvCache *kv_cache = nullptr;
		StepShape shape;            // of its last step, and so of its graphs
		size_t bytes = 0;           // of its graphs
		size_t reserved_bytes = 0;  // while its step is under way: what it began to keep
		// of its graphs with the one that was refused, for its next step to reckon with
		size_t bytes_with_refused = 0;
		uint64_t last_step_number = 0;      // when its last step began, by the cache's clock
		uint64_t previous_step_number = 0;  // when the step before that began
		bool is_stepping = false;
		bool has_refused_graph = false;  // a graph of this step was not kept: so neither are the rest
	};
	std::map<uint64_t, KvCacheEntry> kv_caches;
	uint64_t started_step_count = 0;
	size_t max_alone_bytes[2] = {};  // the most that one KV cache's graphs took, of decode steps and of chunks

	GraphCache() = default;
	GraphCache(const GraphCache &) = delete;
	GraphCache &operator=(const GraphCache &) = delete;
	~GraphCache();

	// A step begins, and it is under way until end. may_keep: the caller lets it keep its graphs.
	// next_has_same_size: the request's next step is of as many tokens. Returns whether it keeps them.
	bool begin(KvCache &kv_cache, const StepShape &shape, bool may_keep, bool next_has_same_size);
	void end(uint64_t kv_cache);
	// Null: none is kept.
	BuiltGraph *find(const GraphKey &key);
	// Keeps the graph, whose bytes the caller has set, and makes room for it. Null: it is not kept, and stays the
	// caller's.
	BuiltGraph *keep(const GraphKey &key, std::unique_ptr<BuiltGraph> &graph);
	// What the KV caches other than the asker keep, or began to keep.
	size_t count_others_bytes(const KvCacheEntry &asker) const;
	// Drops the graphs of the KV caches that are idle longest, until `need` bytes fit beside the others' or none
	// may go.
	void make_room(const KvCacheEntry &asker, size_t need);
	size_t drop(KvCacheEntry &entry);  // the KV cache's graphs: returns how many they were
	void evict(KvCacheEntry &entry);   // drops them to stay within the cap, and counts them so
	void on_destroyed(KvCache &kv_cache) override;
};

}  // namespace model
