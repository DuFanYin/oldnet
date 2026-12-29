// Tests of which graphs a Runner keeps (model/run/graph_cache.h).
#include "model/run/graph_cache.h"

#include <cstddef>
#include <memory>

#include "model/kv_cache.h"
#include "model/step/built.h"
#include "tests/check.h"

using namespace model;

namespace {

// What a step is begun with (GraphCache::begin): both so, or the one said otherwise with a !.
constexpr bool may_keep = true, next_has_same_size = true;

struct TestKvCache : KvCache {
	explicit TestKvCache(uint64_t id_) { id = id_; }
};

// n_kv, n_pool: an attention layer's.
StepShape shape_of(int token_count, int n_kv = 0, int n_pool = 0) { return StepShape{ token_count, n_kv, n_pool }; }

GraphKey key_of(const KvCache &kv_cache, const StepShape &shape, int place)
{
	return GraphKey{ kv_cache.id, GraphShape{ shape.token_count, shape.n_kv, shape.n_pool, 0, place, 0, 0 } };
}

// Gives the cache a graph of so many bytes, as Runner::take_graph gives one that it has built. Returns whether it is
// kept.
bool keep_graph(GraphCache &cache, const KvCache &kv_cache, const StepShape &shape, int place, size_t bytes)
{
	auto graph = std::make_unique<BuiltGraph>();
	graph->bytes = bytes;
	const BuiltGraph *kept = cache.keep(key_of(kv_cache, shape, place), graph);
	return kept && !graph && kept->bytes == bytes;
}

size_t count_kept(const GraphCache &cache, const KvCache &kv_cache)
{
	size_t count = 0;
	for (const auto &[key, graph] : cache.graphs)
		count += key.kv_cache == kv_cache.id;
	return count;
}

// A step of graph_count graphs of so many bytes each, as Runner::run_step goes. is_next_alike: the next is of as many
// tokens. Returns whether the step keeps its graphs, as it begins.
bool run_step(
	GraphCache &cache, KvCache &kv_cache, const StepShape &shape, bool is_next_alike, int graph_count, size_t bytes)
{
	const bool keeps = cache.begin(kv_cache, shape, may_keep, is_next_alike);
	for (int place = 0; place < graph_count; place++)
		if (keeps && !cache.find(key_of(kv_cache, shape, place)))
			keep_graph(cache, kv_cache, shape, place, bytes);
	cache.end(kv_cache.id);
	return keeps;
}

}  // namespace

// Room is made from the KV caches that are idle since the step before of the one that asks, the least recent first.
TEST(graph_cache_makes_room_from_the_kv_cache_idle_longest)
{
	TestKvCache first(1), second(2), third(3), fourth(4);
	GraphCache cache;
	cache.cap = 100;
	CHECK(run_step(cache, first, shape_of(1), next_has_same_size, 1, 30));
	CHECK(run_step(cache, second, shape_of(1), next_has_same_size, 1, 30));
	CHECK(run_step(cache, third, shape_of(1), next_has_same_size, 1, 30));
	CHECK(cache.stats.bytes == 90 && cache.stats.kept == 3);
	// It has had no step before, so none is idle since.
	CHECK(!run_step(cache, fourth, shape_of(1), next_has_same_size, 1, 30));
	CHECK(count_kept(cache, first) == 1 && count_kept(cache, second) == 1 && count_kept(cache, third) == 1 &&
		count_kept(cache, fourth) == 0);
	CHECK(cache.stats.evicted == 0);
	CHECK(run_step(cache, first, shape_of(1), next_has_same_size, 1, 30));
	CHECK(cache.stats.again == 1);
	// The second and the third are idle since, and the second stepped longer ago.
	CHECK(run_step(cache, fourth, shape_of(1), next_has_same_size, 1, 30));
	CHECK(count_kept(cache, first) == 1 && count_kept(cache, second) == 0 && count_kept(cache, third) == 1 &&
		count_kept(cache, fourth) == 1);
	CHECK(cache.stats.evicted == 1 && cache.stats.bytes == 90 && cache.stats.kept == 3);
}

TEST(graph_cache_makes_no_room_from_a_step_under_way)
{
	TestKvCache waiting(1), second(2), third(3);
	GraphCache cache;
	cache.cap = 70;
	CHECK(cache.begin(waiting, shape_of(1), may_keep, next_has_same_size));
	CHECK(keep_graph(cache, waiting, shape_of(1), 0, 30));
	CHECK(run_step(cache, second, shape_of(1), next_has_same_size, 1, 30));
	CHECK(!run_step(cache, third, shape_of(1), next_has_same_size, 1, 30));
	CHECK(run_step(cache, third, shape_of(1), next_has_same_size, 1, 30));
	CHECK(count_kept(cache, waiting) == 1 && count_kept(cache, second) == 0 && count_kept(cache, third) == 1);
	cache.end(waiting.id);
}

// A step may build more graphs than the step before: more of its experts are this node's.
TEST(graph_cache_makes_room_within_a_step_too)
{
	TestKvCache idle(1), growing(2);
	GraphCache cache;
	cache.cap = 100;
	CHECK(run_step(cache, idle, shape_of(1), next_has_same_size, 1, 50));
	CHECK(run_step(cache, growing, shape_of(1), next_has_same_size, 1, 40));
	CHECK(cache.begin(growing, shape_of(1), may_keep, next_has_same_size));
	CHECK(keep_graph(cache, growing, shape_of(1), 1, 30));
	cache.end(growing.id);
	CHECK(count_kept(cache, idle) == 0 && count_kept(cache, growing) == 2 && cache.stats.evicted == 1 &&
		cache.stats.bytes == 70);
}

// The graphs of the shape before go as the shape changes. They do not count as evicted, for nothing would run them
// again.
TEST(graph_cache_keeps_the_graphs_of_the_latest_shape)
{
	TestKvCache kv_cache(1);
	GraphCache cache;
	const StepShape shape{ 1, 256, 2 };
	CHECK(run_step(cache, kv_cache, shape, next_has_same_size, 2, 10));
	CHECK(count_kept(cache, kv_cache) == 2 && cache.stats.again == 0);
	CHECK(run_step(cache, kv_cache, shape, next_has_same_size, 2, 10));
	CHECK(count_kept(cache, kv_cache) == 2 && cache.stats.again == 2);
	StepShape changed[3] = { shape, shape, shape };
	changed[0].token_count = 2;
	changed[1].n_kv = 512;
	changed[2].n_pool = 3;
	for (const StepShape &other : changed) {
		CHECK(cache.begin(kv_cache, other, may_keep, next_has_same_size));
		CHECK(count_kept(cache, kv_cache) == 0 && cache.stats.bytes == 0 && cache.stats.kept == 0);
		CHECK(keep_graph(cache, kv_cache, other, 0, 10));
		cache.end(kv_cache.id);
		CHECK(count_kept(cache, kv_cache) == 1);
		CHECK(run_step(cache, kv_cache, shape, next_has_same_size, 2, 10));
		CHECK(count_kept(cache, kv_cache) == 2 && cache.stats.bytes == 20);
	}
	CHECK(cache.stats.evicted == 0 && cache.stats.again == 2);
}

// As its shape changes its graphs go, but the room for the new ones is taken already.
TEST(graph_cache_counts_a_step_under_way_for_what_it_began_to_keep)
{
	TestKvCache growing(1), other(2);
	GraphCache cache;
	cache.cap = 100;
	CHECK(run_step(cache, growing, shape_of(1, 256), next_has_same_size, 2, 30));
	CHECK(cache.begin(growing, shape_of(1, 512), may_keep, next_has_same_size));
	CHECK(cache.stats.bytes == 0);
	CHECK(!run_step(cache, other, shape_of(1), next_has_same_size, 1, 50));
	CHECK(keep_graph(cache, growing, shape_of(1, 512), 0, 30));
	CHECK(keep_graph(cache, growing, shape_of(1, 512), 1, 30));
	cache.end(growing.id);
	CHECK(count_kept(cache, growing) == 2 && count_kept(cache, other) == 0);
}

// Decode steps and chunks are two kinds. Once one KV cache's graphs of a kind are over the cap alone, no KV cache keeps
// that kind, and none makes room for it.
TEST(graph_cache_keeps_no_kind_that_is_over_the_cap_alone)
{
	TestKvCache first(1), second(2), chunks(3);
	GraphCache cache;
	cache.cap = 100;
	CHECK(run_step(cache, chunks, shape_of(8), next_has_same_size, 1, 10));
	CHECK(cache.begin(first, shape_of(1), may_keep, next_has_same_size));
	CHECK(keep_graph(cache, first, shape_of(1), 0, 60));
	CHECK(!keep_graph(cache, first, shape_of(1), 1, 60));
	cache.end(first.id);
	CHECK(count_kept(cache, first) == 1 && cache.max_alone_bytes[0] == 120 && cache.stats.most == 70);
	CHECK(!run_step(cache, first, shape_of(1), next_has_same_size, 2, 60));
	CHECK(count_kept(cache, first) == 0 && cache.stats.evicted == 1 && cache.stats.bytes == 10);
	CHECK(!run_step(cache, second, shape_of(1), next_has_same_size, 1, 60));
	CHECK(!run_step(cache, second, shape_of(1), next_has_same_size, 1, 60));
	CHECK(count_kept(cache, second) == 0 && count_kept(cache, chunks) == 1 && cache.stats.evicted == 1);
	CHECK(run_step(cache, second, shape_of(8), next_has_same_size, 1, 10));
	CHECK(count_kept(cache, second) == 1);
}

// Once a graph of a step does not fit, the rest of the step is not kept either: a kept graph reads what the one before
// it carries. The KV cache counts for what its graphs would have taken with that one.
TEST(graph_cache_is_within_its_cap_from_the_first_step)
{
	TestKvCache first(1), second(2);
	GraphCache cache;
	cache.cap = 100;
	CHECK(cache.begin(first, shape_of(1), may_keep, next_has_same_size));
	CHECK(keep_graph(cache, first, shape_of(1), 0, 30));
	CHECK(keep_graph(cache, first, shape_of(1), 1, 40));
	CHECK(!keep_graph(cache, first, shape_of(1), 2, 50));  // 120 with it
	CHECK(!keep_graph(cache, first, shape_of(1), 3, 10));  // 80 with it, but it is after one that is not kept
	cache.end(first.id);
	CHECK(count_kept(cache, first) == 2 && cache.stats.bytes == 70 && cache.stats.most == 70 &&
		cache.max_alone_bytes[0] == 120);
	CHECK(!run_step(cache, first, shape_of(1), next_has_same_size, 4, 30));
	CHECK(count_kept(cache, first) == 0 && cache.stats.evicted == 2 && cache.stats.bytes == 0);
	CHECK(!run_step(cache, second, shape_of(1), next_has_same_size, 1, 10));
	CHECK(cache.graphs.empty() && cache.stats.most == 70);
}

// Its graphs are within the cap alone, but do not fit beside the others' that cannot go.
TEST(graph_cache_keeps_a_kv_caches_graphs_once_there_is_room_beside_the_others)
{
	TestKvCache chunks(1), decode(2);
	GraphCache cache;
	cache.cap = 100;
	CHECK(cache.begin(chunks, shape_of(8), may_keep, next_has_same_size));
	CHECK(keep_graph(cache, chunks, shape_of(8), 0, 60));
	CHECK(run_step(cache, decode, shape_of(1), next_has_same_size, 2, 30));
	CHECK(count_kept(cache, decode) == 1 && cache.stats.bytes == 90 && cache.stats.most == 90 &&
		cache.max_alone_bytes[0] == 60);
	cache.end(chunks.id);
	// The other one stepped since, so it stays. The two graphs, 60 bytes, do not fit beside it.
	CHECK(run_step(cache, chunks, shape_of(8), next_has_same_size, 1, 60));
	CHECK(!run_step(cache, decode, shape_of(1), next_has_same_size, 2, 30));
	CHECK(count_kept(cache, decode) == 0 && count_kept(cache, chunks) == 1 && cache.stats.evicted == 1);
	// It is idle since, so it makes room.
	CHECK(run_step(cache, decode, shape_of(1), next_has_same_size, 2, 30));
	CHECK(count_kept(cache, decode) == 2 && count_kept(cache, chunks) == 0 && cache.stats.evicted == 2 &&
		cache.stats.bytes == 60 && cache.stats.most == 90);
}

TEST(graph_cache_drops_the_graphs_of_a_kv_cache_that_goes)
{
	TestKvCache outlives(3);
	{
		GraphCache cache;
		TestKvCache stays(1);
		auto goes = std::make_unique<TestKvCache>(2);
		CHECK(run_step(cache, stays, shape_of(1), next_has_same_size, 2, 10));
		CHECK(run_step(cache, *goes, shape_of(1), next_has_same_size, 3, 10));
		CHECK(goes->watch == &cache && cache.stats.kept == 5);
		goes.reset();
		CHECK(cache.kv_caches.count(2) == 0 && cache.stats.kept == 2 && cache.stats.bytes == 20 &&
			cache.stats.evicted == 0);
		CHECK(count_kept(cache, stays) == 2);
		CHECK(run_step(cache, outlives, shape_of(1), next_has_same_size, 1, 10));
		CHECK(outlives.watch == &cache);
	}
	CHECK(outlives.watch == nullptr);
}

// A step keeps its graphs if the next step is of as many tokens, or if it has graphs of its shape already.
TEST(graph_cache_keeps_only_what_may_run_again)
{
	TestKvCache kv_cache(1);
	GraphCache cache;
	CHECK(!run_step(cache, kv_cache, shape_of(8), !next_has_same_size, 2, 10));
	CHECK(count_kept(cache, kv_cache) == 0);
	CHECK(run_step(cache, kv_cache, shape_of(8), next_has_same_size, 2, 10));
	CHECK(count_kept(cache, kv_cache) == 2);
	CHECK(run_step(cache, kv_cache, shape_of(8), !next_has_same_size, 3, 10));  // the last chunk, of the same size
	CHECK(count_kept(cache, kv_cache) == 3 && cache.stats.again == 2);
	CHECK(!run_step(cache, kv_cache, shape_of(1), !next_has_same_size, 1, 10));  // the last decode step
	CHECK(count_kept(cache, kv_cache) == 0 && cache.stats.evicted == 0);
	CHECK(!cache.begin(kv_cache, shape_of(1), !may_keep, next_has_same_size));  // the caller does not let it
	cache.end(kv_cache.id);
	cache.cap = 0;
	CHECK(!cache.begin(kv_cache, shape_of(1), may_keep, next_has_same_size));
	cache.end(kv_cache.id);
	CHECK(cache.graphs.empty());
}
