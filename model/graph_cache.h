// The graphs a Runner keeps to run again, and which ones it keeps (docs/compute.md). The
// policy is bookkeeping alone: it reads a kept graph's bytes (Built::bytes, which the Runner sets), never
// the graph, so tests/model_tests.cpp checks it with sizes and no model.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>

#include "model/built.h"
#include "model/model.h"
#include "model/runner.h"

// A step's shape, as its graphs are: the layers it computes and whether the first takes the tokens (the
// model's, which model-check narrows to one layer at a time), its tokens, and with an attention layer the
// cells attention reads and QSA's pooled blocks (0, 0 on a node with none: every context's graphs are the
// same).
struct Shape {
	int first = 0, last = -1;
	bool embd = false;
	int T = 0, n_kv = 0, n_pool = 0;
	bool operator==(const Shape &o) const
	{
		return std::tie(first, last, embd, T, n_kv, n_pool) ==
		       std::tie(o.first, o.last, o.embd, o.T, o.n_kv, o.n_pool);
	}
};

// A graph's sequence, shape and place: a kept graph is run again only for the same key, and only while
// its state's steps are of the shape it was built for (a state's graphs go when its shape changes, the
// layers it computes included: GraphCache::begin). state: the State whose tensors it reads and writes
// (State::id). place: -1 a whole step, 3 il + 0, 1, 2 a split layer's graphs, 3 n_layer the last one.
// n_new: the blocks the step's QSA inputs pool (0 on a node with no attention layer); mx: this node's
// experts per token (graph C); flags: the first graph's input, the head's logits.
struct GraphKey {
	uint64_t state;
	int T, n_kv, n_pool, n_new, place, mx, flags;
	bool operator<(const GraphKey &o) const
	{
		return std::tie(state, T, n_kv, n_pool, n_new, place, mx, flags) <
		       std::tie(o.state, o.T, o.n_kv, o.n_pool, o.n_new, o.place, o.mx, o.flags);
	}
};

// The graphs kept for steps run again, by state, shape and place:
//   - Which steps keep theirs: a step followed by one of as many tokens (StepIn::again, from the
//     request's division into steps, protocol/division.h): a decode step but the last, a prompt's chunk
//     followed by one of its length. A graph kept has an allocator and a buffer of its own, dearer to
//     build and to run the first time than one built in the Runner's scratch: it is built so only to be
//     run again. A step not followed by one of its length runs the graphs its state keeps of its shape
//     (the step before it was of its length), and keeps any it builds beside them (a kept graph reads
//     what the one before it carries); with none, it builds its graphs in the scratch.
//   - A state's graphs are of the shape of its last step: when the shape changes (more cells or pooled
//     blocks every few hundred positions, the prompt done, the state restored elsewhere, other layers) the
//     older ones go, as they do not come back.
//   - What is kept stays within the cap (bytes of metadata and buffers), from a kind's first step on. As a
//     step begins, its state keeps its graphs if they fit beside what the others keep: the state counted at
//     its graphs' bytes, or at what they would have taken with one not kept (below) if more, or with none
//     at the most one state's graphs of that kind (decode steps, chunks) have taken; a state whose step is
//     under way counted at what it began to keep if more (its graphs are being built: steps yield at the
//     all-reduces). Room is made first from the states idle since its step before, the least recently
//     stepped first, never from one stepped since (a node's requests step in turn, so the state least
//     recently stepped is often the next to step) nor from one whose step is under way (a step's graphs
//     read each other's outputs). A state that does not fit gives its graphs up and builds them each step
//     until there is room: the states that fit keep theirs, rather than every state rebuilding every
//     step. Once one state's graphs of a kind were over the cap alone, no state keeps that kind.
//   - A graph built to be kept is kept only if it fits beside what is kept, room made for it as for a
//     step. One that does not (a kind's first graphs, not measured before; a state's graphs grown within
//     its step: a new count of experts a token, a new QSA block) is not kept: the Runner runs it once and
//     frees it, and the rest of the step keeps none, as a kept graph reads what the one before it
//     carries. What the state's graphs would have taken with it counts as they would have: for its
//     next step, and for the kind's most.
//   - A state's graphs go together (a kept graph reads what the one before it carries straight from that
//     graph's buffer), and with the state (State::watch).
struct GraphCache final : StateWatch {
	size_t cap = GRAPH_CAP;
	GraphStats stats;
	std::map<GraphKey, std::unique_ptr<Built>> graphs;

	struct Of {			// a state's
		State *st = nullptr;
		Shape shape;		// its last step's, which its graphs are of
		size_t bytes = 0;	// its graphs'
		size_t want = 0;	// while its step is under way and keeps: what it began to keep
		size_t would = 0;	// its graphs' with one not kept (keep), since they last went: counted so as
					// its next step begins
		uint64_t began = 0;	// when its last step began, on the cache's clock
		uint64_t before = 0;	// when the step before it began: only states idle since make room for it
		bool stepping = false;	// its step is under way
		bool refused = false;	// a graph of its step under way was not kept: nor is the rest of the step's
	};
	std::map<uint64_t, Of> states;
	uint64_t clock = 0;
	size_t alone[2] = {};		// the most one state's graphs have taken, of decode steps and of chunks

	GraphCache() = default;
	GraphCache(const GraphCache &) = delete;
	GraphCache &operator=(const GraphCache &) = delete;
	~GraphCache();

	// A step of st of shape sh begins (st's step is under way until end); again: st's next step is of as
	// many tokens. True: it keeps its graphs, if the caller lets it (may).
	bool begin(State &st, const Shape &sh, bool may, bool again);
	void end(uint64_t state);

	// the graph kept for k, if one is (counted as run again)
	Built *find(const GraphKey &k);
	// b kept for k, its bytes (Built::bytes) set by the caller, room made for it first; or, if it does not
	// fit beside what is kept or a graph of the step was not kept before it, nullptr: b stays the caller's,
	// to run once and free
	Built *keep(const GraphKey &k, std::unique_ptr<Built> &b);

	// What the states but o keep, a state whose step is under way at what it began to keep if more
	size_t others(const Of &o) const;
	// Room for o to keep need bytes: the graphs of states idle since o's step before go, the least
	// recently stepped first
	void room(const Of &o, size_t need);
	// o's graphs go; evicted: to stay within the cap
	void drop(Of &o, bool evicted);

	void gone(State &st) override;
};
