// Tests of which graphs a Runner keeps (model/run/graph_cache.h).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "tests/model/harness.h"
#include "base/clock.h"
#include "device/pad.h"
#include "ggml-cpu.h"
#include "layout/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"

using namespace base;
using namespace model;

// a step of T tokens of layers 0-0, with the tokens; n_kv, n_pool: an attention layer's
static StepShape shape(int T, int n_kv = 0, int n_pool = 0)
{
	return StepShape{ 0, 0, true, T, n_kv, n_pool };
}

static GraphKey key(const SequenceState &st, const StepShape &sh, int place)
{
	return GraphKey{ st.id, sh.T, sh.n_kv, sh.n_pool, 0, place, 0, 0 };
}

// a graph of `bytes` for st at place, given the cache to keep as Runner::graph gives one it has built: whether
// it is kept
static bool keep(GraphCache &c, const SequenceState &st, const StepShape &sh, int place, size_t bytes)
{
	auto b = std::make_unique<BuiltGraph>();
	b->bytes = bytes;
	BuiltGraph *kept = c.keep(key(st, sh, place), b);
	return kept && !b && kept->bytes == bytes;
}

// the graphs kept for st
static size_t kept(const GraphCache &c, const SequenceState &st)
{
	size_t n = 0;
	for (const auto &[k, b] : c.graphs)
		n += k.state == st.id;
	return n;
}

// A step of st of shape sh with n graphs of `bytes` each, as Runner::step goes: a graph kept for its place
// is run again, any other is built, and given the cache to keep if the step keeps its graphs. Returns whether
// it keeps them (as it begins).
static bool step(GraphCache &c, SequenceState &st, const StepShape &sh, bool again, int n, size_t bytes)
{
	const bool keeps = c.begin(st, sh, true, again);
	for (int place = 0; place < n; place++)
		if (keeps && !c.find(key(st, sh, place)))
			keep(c, st, sh, place, bytes);
	c.end(st.id);
	return keeps;
}

// Over the cap, room is made from the states idle since the asking state's step before, the least
// recently stepped first; never from one stepped since, nor from one whose step is under way.
void test_cache_room()
{
	GraphCache c;
	c.cap = 100;
	SequenceState a, b, x, d;
	a.id = 1, b.id = 2, x.id = 3, d.id = 4;
	CHECK(step(c, a, shape(1), true, 1, 30));
	CHECK(step(c, b, shape(1), true, 1, 30));
	CHECK(step(c, x, shape(1), true, 1, 30));
	CHECK(c.stats.bytes == 90 && c.stats.kept == 3);
	// d's first step: no state is idle since its step before (it has none), so it makes no room, and does
	// not fit
	CHECK(!step(c, d, shape(1), true, 1, 30));
	CHECK(kept(c, a) == 1 && kept(c, b) == 1 && kept(c, x) == 1 && kept(c, d) == 0);
	CHECK(c.stats.evicted == 0);
	// a steps again and runs its graph
	CHECK(step(c, a, shape(1), true, 1, 30));
	CHECK(c.stats.again == 1);
	// d's second step: b and x were idle since d's first; b, stepped longer ago, goes; a stepped since
	CHECK(step(c, d, shape(1), true, 1, 30));
	CHECK(kept(c, a) == 1 && kept(c, b) == 0 && kept(c, x) == 1 && kept(c, d) == 1);
	CHECK(c.stats.evicted == 1 && c.stats.bytes == 90 && c.stats.kept == 3);

	// a state whose step is under way is not evicted, though it stepped longest ago
	GraphCache u;
	u.cap = 70;
	SequenceState p, q, r;
	p.id = 1, q.id = 2, r.id = 3;
	CHECK(u.begin(p, shape(1), true, true));	// p's step under way: it waits in an all-reduce
	CHECK(keep(u, p, shape(1), 0, 30));
	CHECK(step(u, q, shape(1), true, 1, 30));
	CHECK(!step(u, r, shape(1), true, 1, 30));
	CHECK(step(u, r, shape(1), true, 1, 30));
	CHECK(kept(u, p) == 1 && kept(u, q) == 0 && kept(u, r) == 1);
	u.end(p.id);

	// a graph kept within a step (its state's graphs grow: more experts a token) makes room as a step
	// begins does
	GraphCache g;
	g.cap = 100;
	SequenceState e, f;
	e.id = 1, f.id = 2;
	CHECK(step(g, e, shape(1), true, 1, 50));
	CHECK(step(g, f, shape(1), true, 1, 40));
	CHECK(g.begin(f, shape(1), true, true));
	CHECK(keep(g, f, shape(1), 1, 30));
	g.end(f.id);
	CHECK(kept(g, e) == 0 && kept(g, f) == 2 && g.stats.evicted == 1 && g.stats.bytes == 70);
}

// A state keeps only graphs of its latest shape: when any of the shape changes, its graphs go (not
// evicted: they would not come back) and it keeps the new shape's.
void test_cache_latest_shape()
{
	GraphCache c;
	SequenceState a;
	a.id = 1;
	const StepShape s0{ 0, 3, true, 1, 256, 2 };
	CHECK(step(c, a, s0, true, 2, 10));
	CHECK(kept(c, a) == 2 && c.stats.again == 0);
	CHECK(step(c, a, s0, true, 2, 10));	// the same shape: run again
	CHECK(kept(c, a) == 2 && c.stats.again == 2);
	StepShape changed[6] = { s0, s0, s0, s0, s0, s0 };
	changed[0].first = 1;
	changed[1].last = 2;
	changed[2].embd = false;
	changed[3].T = 2;
	changed[4].n_kv = 512;
	changed[5].n_pool = 3;
	for (const StepShape &sh : changed) {
		CHECK(c.begin(a, sh, true, true));
		CHECK(kept(c, a) == 0 && c.stats.bytes == 0 && c.stats.kept == 0);
		CHECK(keep(c, a, sh, 0, 10));
		c.end(a.id);
		CHECK(kept(c, a) == 1);
		CHECK(step(c, a, s0, true, 2, 10));	// back to s0: those go, s0's are built again
		CHECK(kept(c, a) == 2 && c.stats.bytes == 20);
	}
	CHECK(c.stats.evicted == 0 && c.stats.again == 2);
}

// Once one state's graphs of a kind (decode steps, chunks) were over the cap alone, no state keeps that
// kind, and none makes room for it; the other kind is still kept.
void test_cache_over_alone()
{
	GraphCache c;
	c.cap = 100;
	SequenceState a, b, x;
	a.id = 1, b.id = 2, x.id = 3;
	CHECK(step(c, x, shape(8), true, 1, 10));	// a chunk's graphs
	// a's decode graphs, measured within its step: over the cap alone, the second not kept
	CHECK(c.begin(a, shape(1), true, true));
	CHECK(keep(c, a, shape(1), 0, 60));
	CHECK(!keep(c, a, shape(1), 1, 60));
	c.end(a.id);
	CHECK(kept(c, a) == 1 && c.alone[0] == 120 && c.stats.most == 70);
	// a's next step: its graph goes (evicted, as its graphs would not fit) and it keeps none
	CHECK(!step(c, a, shape(1), true, 2, 60));
	CHECK(kept(c, a) == 0 && c.stats.evicted == 1 && c.stats.bytes == 10);
	// nor does another state of that kind, which makes no room for them: x's chunk graphs stay
	CHECK(!step(c, b, shape(1), true, 1, 60));
	CHECK(!step(c, b, shape(1), true, 1, 60));
	CHECK(kept(c, b) == 0 && kept(c, x) == 1 && c.stats.evicted == 1);
	// a chunk's graphs are still kept
	CHECK(step(c, b, shape(8), true, 1, 10));
	CHECK(kept(c, b) == 1);
}

// The cap holds from a kind's first step on: a graph that does not fit beside what is kept is not kept, nor
// is the rest of its step's (a kept graph reads what the one before it carries), and what is kept is never
// over the cap. The state is counted at what its graphs would have taken with it: at its next step, and for
// the kind's most.
void test_cache_cap_held()
{
	GraphCache c;
	c.cap = 100;
	SequenceState a, b;
	a.id = 1, b.id = 2;
	// a's first decode step, of graphs of 30, 40, 50 and 10: the third does not fit (120), and the fourth,
	// which would (80), is not kept either
	CHECK(c.begin(a, shape(1), true, true));
	CHECK(keep(c, a, shape(1), 0, 30));
	CHECK(keep(c, a, shape(1), 1, 40));
	CHECK(!keep(c, a, shape(1), 2, 50));
	CHECK(!keep(c, a, shape(1), 3, 10));
	c.end(a.id);
	CHECK(kept(c, a) == 2 && c.stats.bytes == 70 && c.stats.most == 70 && c.alone[0] == 120);
	// its next step: its graphs would be over the cap alone, so they go and it keeps none; nor does another
	// state of that kind
	CHECK(!step(c, a, shape(1), true, 4, 30));
	CHECK(kept(c, a) == 0 && c.stats.evicted == 2 && c.stats.bytes == 0);
	CHECK(!step(c, b, shape(1), true, 1, 10));
	CHECK(c.graphs.empty() && c.stats.most == 70);

	// within the cap alone, not beside another state's graphs that cannot go
	GraphCache u;
	u.cap = 100;
	SequenceState p, q;
	p.id = 1, q.id = 2;
	CHECK(u.begin(p, shape(8), true, true));	// p's chunk graphs, its step under way
	CHECK(keep(u, p, shape(8), 0, 60));
	CHECK(step(u, q, shape(1), true, 2, 30));	// q's decode graphs: the second does not fit beside p's
	CHECK(kept(u, q) == 1 && u.stats.bytes == 90 && u.stats.most == 90 && u.alone[0] == 60);
	u.end(p.id);
	// p steps again; then q, counted at what its graphs would take (60), does not fit beside p, which
	// stepped since q's step before: its graph goes, and it does not build one to keep that would not be
	CHECK(step(u, p, shape(8), true, 1, 60));
	CHECK(!step(u, q, shape(1), true, 2, 30));
	CHECK(kept(u, q) == 0 && kept(u, p) == 1 && u.stats.evicted == 1);
	// q's next step: p, idle since q's step before, makes room, and q keeps both its graphs
	CHECK(step(u, q, shape(1), true, 2, 30));
	CHECK(kept(u, q) == 2 && kept(u, p) == 0 && u.stats.evicted == 2 && u.stats.bytes == 60 && u.stats.most == 90);
}

// When a state goes, its graphs go; when the cache goes first, the state is no longer watched.
void test_cache_state_goes()
{
	SequenceState s;
	s.id = 3;
	{
		GraphCache c;
		SequenceState a;
		a.id = 1;
		auto b = std::make_unique<SequenceState>();
		b->id = 2;
		CHECK(step(c, a, shape(1), true, 2, 10));
		CHECK(step(c, *b, shape(1), true, 3, 10));
		CHECK(b->watch == &c && c.stats.kept == 5);
		b.reset();
		CHECK(c.states.count(2) == 0 && c.stats.kept == 2 && c.stats.bytes == 20 && c.stats.evicted == 0);
		CHECK(kept(c, a) == 2);
		CHECK(step(c, s, shape(1), true, 1, 10));
		CHECK(s.watch == &c);
	}
	CHECK(s.watch == nullptr);
}

// A step keeps its graphs only when its state's next step is of as many tokens (again), or when its state
// keeps graphs of its shape (the step before was of its length: it runs them, and keeps any it builds
// beside them); and only if the caller lets it and the cap is not 0.
void test_cache_again()
{
	GraphCache c;
	SequenceState a;
	a.id = 1;
	CHECK(!step(c, a, shape(8), false, 2, 10));	// a prompt's last chunk, the first
	CHECK(kept(c, a) == 0);
	CHECK(step(c, a, shape(8), true, 2, 10));	// a chunk followed by one of its length
	CHECK(kept(c, a) == 2);
	CHECK(step(c, a, shape(8), false, 3, 10));	// the last chunk, of the same length
	CHECK(kept(c, a) == 3 && c.stats.again == 2);
	CHECK(!step(c, a, shape(1), false, 1, 10));	// the last decode step: those go, none kept
	CHECK(kept(c, a) == 0 && c.stats.evicted == 0);
	CHECK(!c.begin(a, shape(1), false, true));	// the caller does not let it (probes)
	c.end(a.id);
	c.cap = 0;
	CHECK(!c.begin(a, shape(1), true, true));
	c.end(a.id);
	CHECK(c.graphs.empty());
}
