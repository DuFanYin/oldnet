// Unit tests of the model's parts that need no model file: which graphs a Runner keeps (GraphCache,
// graph_cache.h: its bookkeeping, with graphs of given sizes and no ggml graph in them), the rows a
// step reads of the tables (step_rows, ple_rows, on made-up hyper-parameters), and how the device's time
// is charged (CpuPad, pad.h: storage, the roofline, work outside a graph, the cache, a product's calibrated
// compute, weights in a file mapping). What needs the model's weights is model-check's. Exits 1 on the first failure.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "base/clock.h"
#include "ggml-cpu.h"
#include "model/graph.h"
#include "model/graph_cache.h"
#include "model/pad.h"
#include "model/tables.h"

static int checks = 0;

#define CHECK(c)                                                                     \
	do {                                                                         \
		checks++;                                                            \
		if (!(c)) {                                                          \
			fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
			exit(1);                                                     \
		}                                                                    \
	} while (0)

// ---- which graphs a Runner keeps

// a step of T tokens of layers 0-0, with the tokens; n_kv, n_pool: an attention layer's
static Shape shape(int T, int n_kv = 0, int n_pool = 0)
{
	return Shape{ 0, 0, true, T, n_kv, n_pool };
}

static GraphKey key(const State &st, const Shape &sh, int place)
{
	return GraphKey{ st.id, sh.T, sh.n_kv, sh.n_pool, 0, place, 0, 0 };
}

// a graph of `bytes` for st at place, given the cache to keep as Runner::graph gives one it has built: whether
// it is kept
static bool keep(GraphCache &c, const State &st, const Shape &sh, int place, size_t bytes)
{
	auto b = std::make_unique<Built>();
	b->bytes = bytes;
	Built *kept = c.keep(key(st, sh, place), b);
	return kept && !b && kept->bytes == bytes;
}

// the graphs kept for st
static size_t kept(const GraphCache &c, const State &st)
{
	size_t n = 0;
	for (const auto &[k, b] : c.graphs)
		n += k.state == st.id;
	return n;
}

// A step of st of shape sh with n graphs of `bytes` each, as Runner::step goes: a graph kept for its place
// is run again, any other is built, and given the cache to keep if the step keeps its graphs. Returns whether
// it keeps them (as it begins).
static bool step(GraphCache &c, State &st, const Shape &sh, bool again, int n, size_t bytes)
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
static void test_cache_room()
{
	GraphCache c;
	c.cap = 100;
	State a, b, x, d;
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
	State p, q, r;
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
	State e, f;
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
static void test_cache_latest_shape()
{
	GraphCache c;
	State a;
	a.id = 1;
	const Shape s0{ 0, 3, true, 1, 256, 2 };
	CHECK(step(c, a, s0, true, 2, 10));
	CHECK(kept(c, a) == 2 && c.stats.again == 0);
	CHECK(step(c, a, s0, true, 2, 10));	// the same shape: run again
	CHECK(kept(c, a) == 2 && c.stats.again == 2);
	Shape changed[6] = { s0, s0, s0, s0, s0, s0 };
	changed[0].first = 1;
	changed[1].last = 2;
	changed[2].embd = false;
	changed[3].T = 2;
	changed[4].n_kv = 512;
	changed[5].n_pool = 3;
	for (const Shape &sh : changed) {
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
static void test_cache_over_alone()
{
	GraphCache c;
	c.cap = 100;
	State a, b, x;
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
static void test_cache_cap_held()
{
	GraphCache c;
	c.cap = 100;
	State a, b;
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
	State p, q;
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
static void test_cache_state_goes()
{
	State s;
	s.id = 3;
	{
		GraphCache c;
		State a;
		a.id = 1;
		auto b = std::make_unique<State>();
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
static void test_cache_again()
{
	GraphCache c;
	State a;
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

// ---- the rows a step reads

// PLE n-grams of up to 3 tokens, 2 heads each of 2- and 3-grams, token 2 the end of a text
static Hparams ple_hparams()
{
	Hparams hp{};
	hp.ple_ngram = 3;
	hp.ple_per_gram = 2;
	hp.ple_heads = 4;
	hp.ple_eos = 2;
	hp.ple_mult = { 3, 5, 9 };
	hp.ple_off = { 0, 10, 20, 30 };
	hp.ple_vocab = { 7, 5, 11, 13 };
	return hp;
}

// A token's rows: its n-gram with the tokens before it, cut at the text's start and at an end of text
// before it (the rest of the n-gram taken as ends of text), the products xor-ed, per head modulo its
// vocabulary plus its offset. Worked by hand.
static void test_ple_rows()
{
	const Hparams hp = ple_hparams();
	const std::vector<int32_t> toks = { 4, 5, 2, 9 };
	const std::vector<int32_t> want = {
		6, 11, 29, 37,	// 4 (2, 2): 12 ^ 10 = 6; 6 ^ 18 = 20
		6, 12, 29, 39,	// 5, 4 (2): 15 ^ 20 = 27; 27 ^ 18 = 9
		3, 11, 24, 37,	// 2, 5, 4: 6 ^ 25 = 31; 31 ^ 36 = 59
		3, 12, 23, 33,	// 9 (2, 2), cut at the 2 before it: 27 ^ 10 = 17; 17 ^ 18 = 3
	};
	std::vector<int32_t> rows;
	ple_rows(hp, toks, 4, rows);
	CHECK(rows == want);
	// a step of the last two tokens: their n-grams reach back into the tokens before the step
	ple_rows(hp, toks, 2, rows);
	CHECK(rows == std::vector<int32_t>(want.begin() + 8, want.end()));
}

// The rows each table is read at: the step's tokens for the embeddings, their n-grams for the PLE table,
// only for the tables this node reads
static void test_step_rows()
{
	const Hparams hp = ple_hparams();
	const std::vector<int32_t> toks = { 4, 5, 2, 9 };
	TableInfo tables[TAB_N];
	tables[TAB_EMBD].there = tables[TAB_PLE].there = true;
	StepRows r;
	step_rows(hp, tables, toks, 3, r);
	std::vector<int32_t> ple;
	ple_rows(hp, toks, 3, ple);
	CHECK(r.ids[TAB_EMBD] == std::vector<int32_t>({ 5, 2, 9 }));
	CHECK(r.ids[TAB_PLE] == ple && ple.size() == 12);
	tables[TAB_PLE].there = false;
	step_rows(hp, tables, toks, 1, r);
	CHECK(r.ids[TAB_EMBD] == std::vector<int32_t>({ 9 }) && r.ids[TAB_PLE].empty());
	tables[TAB_EMBD].there = false;
	tables[TAB_PLE].there = true;
	step_rows(hp, tables, toks, 1, r);
	ple_rows(hp, toks, 1, ple);
	CHECK(r.ids[TAB_EMBD].empty() && r.ids[TAB_PLE] == ple);
}

// ---- how the device's time is charged

// a Milk-V Duo 256M's numbers, as emulator/devices.py gives them
static Device duo()
{
	Device d;
	d.ops = d.sw = 21.4;
	d.gbs = 0.4;
	d.cache = 512 * 1024;
	d.storage = Storage{ 20, 0.5 };
	return d;
}

// this thread's CPU busy for ns
static void busy(uint64_t ns)
{
	const uint64_t end = thread_cpu_ns() + ns;
	while (thread_cpu_ns() < end) {
	}
}

// A read from the device's storage: its CPU (the kernel standing for the storage) is not padded, and the
// device waits the storage's time for it, until the step's work is due; the CPU not emulated, sleeping
static void test_pad_storage()
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	const uint64_t want = pad.dev.storage.ns(17, 3328);	// a decode step's rows on shard 0 of 14 x 16
	const uint64_t t0 = mono_ns();
	pad.resume();
	busy(1000000);
	pad.point();
	const uint64_t padded = pad.n.pad_ns;
	CHECK(padded >= 21400000 && padded < 30000000);		// 1 ms of work and more, at 21.4
	busy(1000000);						// the read's CPU
	pad.storage(17, 3328, 1000000);
	pad.point();
	CHECK(pad.n.pad_ns - padded < 2140000);			// not the read's 21.4 ms
	CHECK(pad.n.storage_ops == 17 && pad.n.storage_bytes == 3328 && pad.n.storage_ns == want);
	CHECK(pad.n.storage_cpu_ns >= 1000000);
	pad.settle();
	const uint64_t took = mono_ns() - t0;
	CHECK(took >= padded + 1000000 + want);			// the work, its padding and the storage
	CHECK(took < padded + 1000000 + want + 15000000);	// and not the read's CPU padded too

	pad.dev = Device{};					// not emulated, the storage still waited for
	pad.dev.storage = Storage{ 20, 0.5 };
	pad.resume();
	uint64_t t = mono_ns();
	pad.point();
	pad.storage(17, 3328, 0);
	CHECK(mono_ns() - t >= want);
	t = mono_ns();
	pad.point();
	pad.storage(17, 3328, want);				// what the host took of it, not again
	CHECK(mono_ns() - t < want / 2);
}

// One rule for every op: on the device it takes as long as its slowest resource, its compute or its memory
// (the bytes it reads from it at the device's bandwidth), and the overhead of running an op alone; never
// their sum
static void test_pad_roofline()
{
	CHECK(CpuPad::roofline(22400000, 0, 8000000, 0.4) == 22400000);		// compute: 22.4 > 20 ms
	CHECK(CpuPad::roofline(22400000, 0, 16000000, 0.4) == 40000000);		// memory: 40 > 22.4 ms
	CHECK(CpuPad::roofline(20160000, 100000, 0, 0.4) == 100000 + 20160000);	// and the overhead
	CHECK(CpuPad::roofline(20160000, 100000, 4000000, 0.4) == 100000 + 20160000);
	CHECK(CpuPad::roofline(20160000, 100000, 9000000, 0.4) == 100000 + 22500000);
	CHECK(CpuPad::roofline(0, 100, 0, 0.4) == 100);				// an op of no work
	CHECK(CpuPad::roofline(22400000, 0, 8000000, 0) == 22400000);		// no memory modelled
}

// Work outside a graph on bytes of memory (a state saved or loaded) is charged by the same rule: its CPU
// padded, and its bytes, all read from the device's memory, at its bandwidth if they take longer
static void test_pad_work()
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	pad.resume();
	busy(1000000);
	pad.work(8000000);					// 8 MB at 0.4 GB/s: 20 ms, under 22.4 x 1 ms
	CHECK(pad.n.cold_ops == 1 && pad.n.cold_bytes == 8000000 && pad.n.mem_ns == 20000000);
	CHECK(pad.n.pad_ns >= 21400000 && pad.n.bound_ns == 0);	// 1 ms of CPU and more, padded
	pad.n = {};
	busy(1000000);
	pad.work(80000000);					// 80 MB: 200 ms, the memory the longer
	CHECK(pad.n.cold_ops == 1 && pad.n.mem_ns == 200000000);
	CHECK(pad.n.bound_ns + pad.n.pad_ns > 190000000 && pad.n.bound_ns + pad.n.pad_ns < 200000000);
	pad.n = {};
	busy(1000000);
	pad.work(100000);					// less than the cache: from memory all the same
	CHECK(pad.n.cold_ops == 1 && pad.n.mem_ns == 250000 && pad.n.pad_ns >= 21400000 && pad.n.bound_ns == 0);
}

// The device's cache holds the address ranges the ops touched, the least recently used out first; what is
// in it is not read from memory again; a range larger than it streams through and leaves nothing
static void test_pad_cache_ranges()
{
	Cache c;
	c.cap = 1000;
	CHECK(c.touch(0, 400) == 400 && c.touch(0, 400) == 0);		// the second time, in it
	CHECK(c.touch(100, 200) == 0 && c.touch(300, 500) == 100);	// a part of it; partly
	CHECK(c.held() == 500);
	CHECK(c.touch(1000, 1600) == 600 && c.held() == 600);		// [0, 500) out: least recently used
	CHECK(c.touch(0, 100) == 100);
	CHECK(c.touch(1000, 1600) == 0 && c.held() == 700);
	CHECK(c.touch(5000, 6001) == 1001 && c.held() == 0);		// larger than the cache: streamed
	CHECK(c.touch(1000, 1600) == 600);
	c.fill(500);							// bytes of work outside a graph
	CHECK(c.held() == 0 && c.touch(1000, 1600) == 600);
	c.touch(0, 300);
	c.fill(500);							// room made: the least recent out
	CHECK(c.held() == 300 && c.touch(0, 300) == 0);
	c.clear();
	CHECK(c.held() == 0 && c.touch(0, 300) == 300);
}

// The weights' product, run as a node runs it: its weights, its activations and its output read from the
// device's memory unless the cache holds them (no rule of their own for weights: used again in the step,
// they are in it); the cache empty at each step's start
static void test_pad_cache_reuse()
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);	// 64 KiB
	ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);	// 4 KiB
	ggml_set_f32(wt, 0.5f);
	ggml_set_f32(x, 2);
	ggml_tensor *y = ggml_mul_mat(ctx, wt, x);				// 64 x 4: 1 KiB
	ggml_tensor *z = ggml_add(ctx, y, y);
	ggml_tensor *x2 = ggml_scale(ctx, x, 2);
	ggml_tensor *y2 = ggml_mul_mat(ctx, wt, x2);				// the weights again
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, z);
	ggml_build_forward_expand(gf, y2);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	CpuPad pad(w);
	pad.dev = duo();
	pad.calibrate(be, 4);
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	for (int step = 0; step < 2; step++) {
		trace.clear();
		pad.n = {};
		pad.resume();
		pad.begin();
		pad.compute(be, gf);
		CHECK(trace.size() == 4);
		CHECK(trace[0].product && trace[0].bytes == ggml_nbytes(wt));
		CHECK(trace[0].cold == ggml_nbytes(wt) + ggml_nbytes(x) + ggml_nbytes(y));	// all of it, cold
		CHECK(trace[1].cold == ggml_nbytes(z));						// y in the cache
		CHECK(trace[2].cold == ggml_nbytes(x2));					// x in the cache
		CHECK(trace[3].product && trace[3].cold == ggml_nbytes(y2));			// weights in the cache
		CHECK(pad.n.cold_ops == 4 && pad.n.cold_bytes == trace[0].cold + trace[1].cold + trace[2].cold +
										trace[3].cold);
	}
	CHECK(ggml_get_f32_1d(z, 0) == 512 && ggml_get_f32_1d(y2, 0) == 512);
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// A product reading weights: its compute is the device's factor times the host's cost of its weights in a
// core's cache at its columns, measured once (calibrate()), not its CPU this time: the same every time it
// runs, whatever the host was doing meanwhile; its memory as any op's
static void test_pad_product()
{
	ggml_init_params ip = { 32 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 256);	// 2 MiB: more than the cache
	ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
	ggml_set_f32(wt, 0.5f);
	ggml_set_f32(x, 2);
	ggml_tensor *y = ggml_mul_mat(ctx, wt, x);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, y);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	CpuPad pad(w);
	pad.dev = duo();
	pad.dev.gbs = 400;				// a memory fast enough that the product is compute-bound
	pad.calibrate(be, 8);
	CHECK(pad.costs.kinds.size() == 1 && pad.costs.kinds[0].by_cols.size() == 8 && pad.costs.over > 0);
	const ProductCosts::Kind &k = pad.costs.kinds[0];
	CHECK(k.type == GGML_TYPE_F32 && k.k == 2048 && k.fixed.size() == 8);
	for (double c : k.by_cols)
		CHECK(c > 0 && c < 1);			// ns a byte: in a core's cache, far under 1
	CHECK(ProductCosts::at(k, 9) >= k.by_cols[7]);	// past the table, carried on
	CHECK(k.fixed[7] > 0);				// 8 columns of 2048 made ready to multiply
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * ProductCosts::ns(k, (double)ggml_nbytes(wt), 8));
	std::vector<uint64_t> device;
	std::vector<char> junk(64 << 20);
	for (int i = 0; i < 6; i++) {
		trace.clear();
		pad.n = {};
		pad.resume();
		pad.begin();
		if (i % 2)
			memset(junk.data(), i, junk.size());	// the host's caches taken: its CPU for it grows
		pad.compute(be, gf);
		CHECK(trace.size() == 1 && trace[0].product && trace[0].compute == want);
		CHECK(trace[0].over == pad.costs.over && trace[0].device == pad.costs.over + want);
		CHECK(pad.n.mm_bytes == ggml_nbytes(wt));
		device.push_back(trace[0].device);
	}
	CHECK(ggml_get_f32_1d(y, 0) == 2048.0f);
	CHECK(std::count(device.begin(), device.end(), device[0]) == 6);	// the same each time
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Experts (MUL_MAT_ID) are a kind of their own, measured as MUL_MAT_ID multiplies them: a chosen expert's bytes
// at the tokens chosen for it, and the product beyond them once, at its input's rows
static void test_pad_product_experts()
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *we = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1024, 4);	// 4 experts of 1 MiB
	ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 3);		// 3 tokens
	ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 3);		// 2 experts a token
	ggml_set_f32(we, 0.5f);
	ggml_set_f32(x, 2);
	const int32_t chosen[6] = { 0, 1, 0, 2, 0, 1 };		// expert 0 3 tokens, 1 2, 2 1, 3 none
	memcpy(ids->data, chosen, sizeof(chosen));
	ggml_tensor *y = ggml_mul_mat_id(ctx, we, x, ids);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, y);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["e"] = we;
	CpuPad pad(w);
	pad.dev = duo();
	pad.calibrate(be, 4);
	CHECK(pad.costs.kinds.size() == 1);
	const ProductCosts::Kind &k = pad.costs.kinds[0];
	CHECK(k.experts && k.k == 256 && k.by_cols.size() == 4 && k.fixed.size() == 4 && pad.costs.find(we) == &k);
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	pad.resume();
	pad.begin();
	pad.compute(be, gf);
	const double per = (double)(ggml_nbytes(we) / 4);
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * (per * (ProductCosts::at(k, 3) + ProductCosts::at(k, 2) +
									  ProductCosts::at(k, 1)) + ProductCosts::fixed_at(k, 3)));
	CHECK(trace.size() == 1 && trace[0].product && trace[0].bytes == 3 * per && trace[0].compute == want);
	CHECK(ggml_get_f32_1d(y, 0) == 256.0f);
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Weights of one type but two row lengths are two kinds (a product's cost beyond its weights' bytes, making
// its columns ready, follows the row length), each found for its own weights
static void test_pad_costs_by_row_length()
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 128), *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 512);
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(b, 0.5f);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["a"] = a;
	w.index["b"] = b;
	CpuPad pad(w);
	pad.dev = duo();
	pad.calibrate(be, 2);
	CHECK(pad.costs.kinds.size() == 2);
	const ProductCosts::Kind *ka = pad.costs.find(a), *kb = pad.costs.find(b);
	CHECK(ka && kb && ka != kb && ka->k == 2048 && kb->k == 512);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// With the CPU emulated no graph may read weights in a file mapping (its page faults would be padded as
// compute): a node computing on such weights dies; the same graph on weights of its own is computed
static void test_pad_mapped()
{
	for (int mapped = 0; mapped < 2; mapped++) {
		fflush(stdout);
		const pid_t pid = fork();
		if (pid == 0) {
			if (!freopen("/dev/null", "w", stderr))
				_exit(2);
			ggml_init_params ip = { 1 << 20, nullptr, false };
			ggml_context *ctx = ggml_init(ip);
			ggml_tensor *a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4), *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
			ggml_set_f32(a, 1);
			ggml_set_f32(b, 2);
			ggml_tensor *c = ggml_add(ctx, a, b);
			ggml_cgraph *gf = ggml_new_graph(ctx);
			ggml_build_forward_expand(gf, c);
			ggml_backend_t be = ggml_backend_cpu_init();
			Weights w;
			w.mapped = mapped;
			CpuPad pad(w);
			pad.dev = duo();
			pad.resume();
			pad.compute(be, gf);
			_exit(ggml_get_f32_1d(c, 3) == 3 ? 0 : 3);
		}
		int st = 0;
		waitpid(pid, &st, 0);
		CHECK(WIFEXITED(st) && WEXITSTATUS(st) == (mapped ? 1 : 0));
	}
}

int main()
{
	test_cache_room();
	test_cache_latest_shape();
	test_cache_over_alone();
	test_cache_cap_held();
	test_cache_state_goes();
	test_cache_again();
	test_ple_rows();
	test_step_rows();
	test_pad_storage();
	test_pad_roofline();
	test_pad_work();
	test_pad_cache_ranges();
	test_pad_cache_reuse();
	test_pad_product();
	test_pad_product_experts();
	test_pad_costs_by_row_length();
	test_pad_mapped();
	printf("model-tests: %d checks passed\n", checks);
	return 0;
}
