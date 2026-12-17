// Unit tests of the model's parts that need no model file: which graphs a Runner keeps (GraphCache,
// graph_cache.h: its bookkeeping, with graphs of given sizes and no ggml graph in them), the rows a
// step reads of the tables (step_rows, ple_rows, on made-up hyper-parameters), how the device's time is
// charged (CpuPad, pad.h: storage and a read of it ahead, the roofline, work outside a graph, the cache, a
// product's calibrated compute, the products' table as a plan carries it, the other ops' by their instructions and
// their table, measuring them, weights in a file mapping), the division
// of the layers among stages (divide_layers, budget.h, on made-up costs), and the PLE layer's convolution op against
// llama.cpp's ops. What needs the model's weights is model-check's. Exits 1 on the first failure.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "base/clock.h"
#include "ggml-cpu.h"
#include "model/cost/budget.h"
#include "model/graph/graph.h"
#include "model/graph/inputs.h"
#include "model/run/graph_cache.h"
#include "model/run/pad.h"
#include "model/run/runner.h"
#include "model/stage_plan.h"
#include "model/tables.h"

using namespace base;
using namespace model;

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
static void test_cache_room()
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
static void test_cache_latest_shape()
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
static void test_cache_over_alone()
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
static void test_cache_cap_held()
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
static void test_cache_state_goes()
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
static void test_cache_again()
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

// a Milk-V Duo 256M's numbers, as src/emulator/devices.py gives them
static Device duo()
{
	Device d;
	d.ops = d.sw = 21.4;
	d.gbs = 0.4;
	d.cache = 512 * 1024;
	d.storage = StorageSpec{ 20, 0.5 };
	return d;
}

// this thread's CPU busy for ns
static void busy(uint64_t ns)
{
	const uint64_t end = thread_cpu_ns() + ns;
	while (thread_cpu_ns() < end) {
	}
}

// this thread retiring n instructions in user mode (and up to some thousands more)
static void retire(uint64_t n)
{
	volatile uint64_t x = 0;
	const uint64_t end = thread_instructions() + n;
	while (thread_instructions() < end)
		for (int i = 0; i < 1000; i++)
			x = x + i;
}

// "op <kind>" and x for each of 8 tokens
static std::string op_line(const std::string &kind, double x)
{
	std::string l = "op " + kind;
	for (int T = 1; T <= 8; T++)
		l += " " + std::to_string(x);
	return l;
}

// a made-up table of the other ops' costs, for steps of up to 8 tokens: 1 ns an instruction outside graphs (a
// million instructions: 1 ms of the host's), over instructions of an op alone, and the op lines given
static OpCosts made_up_ops(const std::vector<std::string> &ops, uint64_t over = 0)
{
	std::vector<std::string> ls = { "ops 8 " + std::to_string(over) + " 1" };
	ls.insert(ls.end(), ops.begin(), ops.end());
	OpCosts t;
	std::string why;
	if (!t.parse(ls, why)) {
		fprintf(stderr, "made_up_ops: %s\n", why.c_str());
		exit(1);
	}
	return t;
}

// The device's CPU is charged by the instructions the host retires: this thread's are counted (the kernel lets a
// process count its own: kernel.perf_event_paranoid 2 or less)
static void test_instructions_counted()
{
	if (thread_instructions_fd() < 0)
		fprintf(stderr, "this thread's instructions are not counted (kernel.perf_event_paranoid above 2?)\n");
	CHECK(thread_instructions_fd() >= 0);
	const uint64_t a = thread_instructions();
	retire(1000000);
	const uint64_t b = thread_instructions();
	CHECK(b - a >= 1000000 && b - a < 1100000);
}

// A read from the device's storage: its CPU (the kernel standing for the storage) is not padded, and the
// device waits the storage's time for it, until the step's work is due; the CPU not emulated, sleeping
static void test_pad_storage()
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	CHECK(pad.use(made_up_ops({}), 8).empty());
	const uint64_t want = pad.dev.storage.ns(17, 3328);	// a decode step's rows on shard 0 of 14 x 16
	const uint64_t t0 = device_ns();
	pad.resume();
	retire(1000000);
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
	const uint64_t took = device_ns() - t0;
	CHECK(took >= padded + 1000000 + want);			// the work, its padding and the storage
	CHECK(took < padded + 1000000 + want + 15000000);	// and not the read's CPU padded too

	pad.dev = Device{};					// not emulated, the storage still waited for
	pad.dev.storage = StorageSpec{ 20, 0.5 };
	pad.resume();
	uint64_t t = device_ns();
	pad.point();
	pad.storage(17, 3328, 0);
	CHECK(device_ns() - t >= want);
	t = device_ns();
	pad.point();
	pad.storage(17, 3328, want);				// what the host took of it, not again
	CHECK(device_ns() - t < want / 2);
}

// A read ahead of the work that wants it (a prompt's next chunk's rows): the device's compute goes on meanwhile and
// waits only where the rows are used, for what is left of the read; the storage does one read at a time, so a read
// after it waits for it too; the CPU not emulated, the read ahead slept for where it is used
static void test_pad_storage_ahead()
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	CHECK(pad.use(made_up_ops({}), 8).empty());
	const uint64_t small = pad.dev.storage.ns(17, 3328), big = pad.dev.storage.ns(136, 26624);	// 14 x 16's
	CHECK(small < 15000000 && big > 60000000);
	const uint64_t t0 = device_ns();
	pad.resume();
	const uint64_t r1 = pad.storage_ahead(17, 3328, 0);
	CHECK(r1 >= t0 + small && r1 < device_ns() + small);	// from where the work is
	CHECK(pad.n.storage_ns == small && pad.n.ahead_ops == 17 && pad.n.storage_ops == 17);
	retire(1000000);					// 21.4 ms and more on the device: the read done
	pad.point();
	pad.wait_storage(r1);
	CHECK(pad.n.storage_wait_ns == 0);
	const uint64_t r2 = pad.storage_ahead(136, 26624, 0);
	pad.point();
	pad.wait_storage(r2);					// used at once: all of it waited for
	CHECK(pad.n.storage_wait_ns <= big && pad.n.storage_wait_ns + 2000000 >= big);
	const uint64_t r3 = pad.storage_ahead(136, 26624, 0);
	pad.point();
	pad.storage(17, 3328, 0);				// after the read ahead, which it waits for
	pad.point();
	const uint64_t waited = pad.n.storage_wait_ns;
	pad.wait_storage(r3);					// done before the read after it
	CHECK(pad.n.storage_wait_ns == waited);
	pad.settle();
	CHECK(device_ns() - t0 >= 21400000 + 2 * big + small);

	pad.dev = Device{};					// not emulated: slept where it is used
	pad.dev.storage = StorageSpec{ 20, 0.5 };
	pad.n = {};
	pad.resume();
	const uint64_t t = device_ns();
	const uint64_t r4 = pad.storage_ahead(17, 3328, 0);
	CHECK(device_ns() - t < small / 2);
	pad.point();
	pad.wait_storage(r4);
	CHECK(device_ns() - t >= small && pad.n.storage_wait_ns > 0);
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

// Work outside a graph on bytes of memory (a state saved or loaded) is charged by the same rule: what its
// instructions cost the host, padded, and its bytes, all read from the device's memory, at its bandwidth if they
// take longer
static void test_pad_work()
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	CHECK(pad.use(made_up_ops({}), 8).empty());
	pad.resume();
	retire(1000000);
	pad.work(8000000);					// 8 MB at 0.4 GB/s: 20 ms, under 22.4 x 1 ms
	CHECK(pad.n.cold_ops == 1 && pad.n.cold_bytes == 8000000 && pad.n.mem_ns == 20000000);
	CHECK(pad.n.pad_ns >= 21400000 && pad.n.bound_ns == 0);	// 1 ms of the host's and more, padded
	pad.n = {};
	retire(1000000);
	pad.work(80000000);					// 80 MB: 200 ms, the memory the longer
	CHECK(pad.n.cold_ops == 1 && pad.n.mem_ns == 200000000);
	CHECK(pad.n.bound_ns + pad.n.pad_ns > 190000000 && pad.n.bound_ns + pad.n.pad_ns < 200000000);
	pad.n = {};
	retire(1000000);
	pad.work(100000);					// less than the cache: from memory all the same
	CHECK(pad.n.cold_ops == 1 && pad.n.mem_ns == 250000 && pad.n.pad_ns >= 21400000 && pad.n.bound_ns == 0);
}

// The device's cache holds the address ranges the ops touched, the least recently used out first; what is
// in it is not read from memory again; a range larger than it streams through and leaves nothing
static void test_pad_cache_ranges()
{
	DeviceCache c;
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
	pad.calibrate(be, 4, 1);
	CHECK(pad.use(made_up_ops({ op_line("ADD:f32:f32", 1), op_line("SCALE:f32:f32", 1) }), 4).empty());
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	for (int step = 0; step < 2; step++) {
		trace.clear();
		pad.n = {};
		pad.resume();
		pad.begin();
		pad.compute(be, gf, 4);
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
	pad.calibrate(be, 8, 1);
	CHECK(pad.costs.kinds.size() == 1 && pad.costs.kinds[0].by_cols.size() == 8 && pad.costs.over > 0);
	const MatmulCosts::Kind &k = pad.costs.kinds[0];
	CHECK(k.type == GGML_TYPE_F32 && k.k == 2048 && k.fixed.size() == 8);
	for (double c : k.by_cols)
		CHECK(c > 0 && c < 1);			// ns a byte: in a core's cache, far under 1
	// k.fixed is not checked here: an F32 input to F32 weights is multiplied as it is (nothing made ready),
	// so its fixed cost is about nothing and its fit comes out zero or above by noise alone
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * pad.costs.ns(k, (double)ggml_nbytes(wt), 8));
	std::vector<uint64_t> device;
	std::vector<char> junk(64 << 20);
	for (int i = 0; i < 6; i++) {
		trace.clear();
		pad.n = {};
		pad.resume();
		pad.begin();
		if (i % 2)
			memset(junk.data(), i, junk.size());	// the host's caches taken: its CPU for it grows
		pad.compute(be, gf, 8);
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
// at the tokens chosen for it, and the product beyond them at its shape (tokens, experts a token, the input a
// row a token)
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
	pad.calibrate(be, 4, 2);
	CHECK(pad.costs.kinds.size() == 1);
	const MatmulCosts::Kind &k = pad.costs.kinds[0];
	CHECK(k.experts && k.k == 256 && k.by_cols.size() == 4 && k.fixed.size() == 2 * 2 * 4 && pad.costs.find(we) == &k);
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	pad.resume();
	pad.begin();
	pad.compute(be, gf, 3);
	const double per = (double)(ggml_nbytes(we) / 4);
	const MatmulCosts &c = pad.costs;
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * (per * (c.at(k, 3) + c.at(k, 2) + c.at(k, 1)) +
							      c.fixed_id(k, false, 2, 3)));	// a row a token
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
	pad.calibrate(be, 2, 1);
	CHECK(pad.costs.kinds.size() == 2);
	const MatmulCosts::Kind *ka = pad.costs.find(a), *kb = pad.costs.find(b);
	CHECK(ka && kb && ka != kb && ka->k == 2048 && kb->k == 512);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// whether f() ends the program (die), in a child
static bool dies(const std::function<void()> &f)
{
	fflush(stdout);
	const pid_t pid = fork();
	if (pid == 0) {
		if (!freopen("/dev/null", "w", stderr))
			_exit(2);
		f();
		_exit(0);
	}
	int st = 0;
	waitpid(pid, &st, 0);
	return !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

// The table made once for a run goes to every node as the plan's lines and comes back the same, number for
// number; lines that are not a table are refused
static void test_pad_costs_lines()
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 256), *e = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 64, 4);
	ggml_set_name(a, "a");
	ggml_set_name(e, "e");
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(e, 0.5f);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	const MatmulCosts m = MatmulCosts::measure(be, { a, e }, 3, 2);
	CHECK(m.kinds.size() == 2 && m.cols == 3 && m.n_used == 2);
	const std::vector<std::string> ls = m.lines();
	CHECK(ls.size() == 3 && ls[0].rfind("products 3 2 ", 0) == 0);
	MatmulCosts back;
	std::string why;
	CHECK(back.parse(ls, why) && back.lines() == ls && back.over == m.over && back.kinds.size() == 2);
	for (size_t i = 0; i < 2; i++)
		CHECK(back.kinds[i].by_cols == m.kinds[i].by_cols && back.kinds[i].fixed == m.kinds[i].fixed &&
		      back.kinds[i].buft == "plain" && back.kinds[i].type == GGML_TYPE_F32);
	CHECK(back.find(a) == &back.kinds[0] && back.find(e) == &back.kinds[1]);
	auto refused = [&](std::vector<std::string> v) {
		MatmulCosts c;
		std::string w;
		return !c.parse(v, w) && !w.empty();
	};
	CHECK(refused({ ls[1], ls[0] }));				// a kind before the extent
	CHECK(refused({ ls[0], ls[1] + " 1" }));			// a number too many
	CHECK(refused({ ls[0], ls[1].substr(0, ls[1].rfind(' ')) }));	// one too few
	CHECK(refused({ ls[0], ls[1], ls[1] }));			// a kind twice
	CHECK(refused({ ls[0], "product q9_X CPU 512 dense 1 1 1 1 1 1" }));	// no such type
	CHECK(refused({ "products 0 2 100" }));
	CHECK(refused({}));
	ggml_backend_free(be);
	ggml_free(ctx);
}

// A node given a table (the plan's) charges by it and measures nothing: a made-up table's numbers come out in
// the device's time. It refuses a table without the kind of one of its weights, or for smaller steps than its
// own; and a product past the table (more columns than it was made for) is not guessed at: it dies.
static void test_pad_uses_table()
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 64);	// 128 KiB
	ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 3);
	ggml_set_name(wt, "w");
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
	pad.dev.gbs = 400;				// compute-bound
	MatmulCosts t;
	std::string why;
	CHECK(t.parse({ "products 4 8 300", "product f32 plain 512 dense 0.5 0.25 0.125 0.0625 1000 2000 3000 4000" }, why));
	CHECK(pad.use(t, 4, 8).empty() && pad.costs.over == 300);
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	pad.resume();
	pad.begin();
	pad.compute(be, gf, 3);
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * ((double)ggml_nbytes(wt) * 0.125 + 3000));	// 3 columns
	CHECK(trace.size() == 1 && trace[0].product && trace[0].compute == want && trace[0].device == 300 + want);
	MatmulCosts other;
	CHECK(other.parse({ "products 4 8 300", "product f32 plain 256 dense 0.5 0.25 0.125 0.0625 1 2 3 4" }, why));
	const std::string missing = pad.use(other, 4, 8);	// rows of 256 only
	CHECK(missing.find("w, f32 plain (rows of 512)") == 0);
	CHECK(!pad.use(t, 8, 8).empty());			// steps of 8 tokens, a table of 4
	CHECK(!pad.use(t, 4, 9).empty());
	MatmulCosts small;
	CHECK(small.parse({ "products 2 8 300", "product f32 plain 512 dense 0.5 0.25 1000 2000" }, why));
	CHECK(dies([&] {
		CpuPad p(w);
		p.dev = duo();
		p.use(small, 2, 8);				// the caller's steps of 2: a step of 3 is past it
		p.resume();
		p.compute(be, gf, 3);
	}));
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// The other ops' table goes to every node as the plan's lines and comes back the same, number for number; lines that
// are not a table are refused; a kind not in it, or a step of more tokens than it was made for, is not guessed at
static void test_op_costs_lines()
{
	OpCosts t;
	std::string why;
	CHECK(t.parse({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25", "op UNARY.SILU:f32:f32 0.125 0.0625" }, why));
	CHECK(t.cols == 2 && t.over == 120 && t.sw == 0.75 && t.kinds.size() == 2);
	CHECK(t.at("ADD:f32:f32", 2) == 0.25 && t.at("UNARY.SILU:f32:f32", 1) == 0.125);
	OpCosts back;
	CHECK(back.parse(t.lines(), why) && back.lines() == t.lines() && back.kinds == t.kinds && back.sw == t.sw);
	auto refused = [&](std::vector<std::string> v) {
		OpCosts c;
		std::string w;
		return !c.parse(v, w) && !w.empty();
	};
	CHECK(refused({ "op ADD:f32:f32 0.5 0.25", "ops 2 120 0.75" }));			// a kind before the extent
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25 1" }));		// a number too many
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5" }));			// one too few
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25", "op ADD:f32:f32 0.5 0.25" }));	// twice
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 -1" }));			// below 0
	CHECK(refused({ "ops 0 120 0.75" }));
	CHECK(refused({}));
	CHECK(dies([&] { t.at("MUL:f32:f32", 1); }));
	CHECK(dies([&] { t.at("ADD:f32:f32", 3); }));
}

// ADD, SILU, a reshape (nothing to do) and SCALE of [4096, 8]
static ggml_cgraph *four_ops(ggml_context *ctx, ggml_tensor **c)
{
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 8), *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 8);
	ggml_set_f32(a, 1);
	ggml_set_f32(b, 2);
	*c = ggml_add(ctx, a, b);
	ggml_tensor *f = ggml_scale(ctx, ggml_reshape_2d(ctx, ggml_silu(ctx, *c), 8192, 4), 2);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, f);
	return gf;
}

// Another op is charged what the instructions it retires cost the host by the table (its kind's, at the step's
// tokens; beyond those of running an op alone), times the device's factor: not its CPU, which a busy host makes
// more, so the same every time it runs. An op that does nothing costs running one alone (the products' table's).
// A table for smaller steps than the node's is refused.
static void test_pad_ops_by_instructions()
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *c = nullptr;
	ggml_cgraph *gf = four_ops(ctx, &c);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	pad.dev.gbs = 400;				// compute-bound
	MatmulCosts none;
	std::string why;
	CHECK(none.parse({ "products 8 8 300" }, why) && pad.use(none, 8, 8).empty());
	const OpCosts t = made_up_ops({ "op ADD:f32:f32 1 1 1 1 1 1 1 0.5", op_line("UNARY.SILU:f32:f32", 2),
					 op_line("SCALE:f32:f32", 0.25) }, 40);
	CHECK(!pad.use(t, 9).empty() && pad.use(t, 8).empty());
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	std::vector<char> junk(64 << 20);
	std::vector<uint64_t> cpu;
	std::vector<std::vector<uint64_t>> instr;	// each run's, op by op
	for (int i = 0; i < 4; i++) {
		trace.clear();
		pad.resume();
		pad.begin();
		if (i % 2)
			memset(junk.data(), i, junk.size());	// the host's caches taken
		pad.compute(be, gf, 8);
		CHECK(trace.size() == 4);
		uint64_t c_sum = 0;
		instr.emplace_back();
		for (const OpTrace &o : trace) {
			instr.back().push_back(o.instr);
			c_sum += o.cpu;
			if (o.op == GGML_OP_RESHAPE) {
				CHECK(o.device == 300);
				continue;
			}
			const double k = o.op == GGML_OP_ADD ? 0.5 : o.op == GGML_OP_UNARY ? 2 : 0.25;
			const double host = k * (double)(o.instr - 40);
			CHECK(o.instr > 40 && o.compute == (uint64_t)(host + pad.dev.ops * host) && o.device == 300 + o.compute);
		}
		cpu.push_back(c_sum);
		pad.settle();
	}
	CHECK(ggml_get_f32_1d(c, 0) == 3);
	// the first run does some of ggml's work once (an op's first run, some thousands of instructions); from then on
	// each op's count the same, the host's caches taken or not, but now and then a few more (in 300 runs of this test
	// 13 had one, up to 6 an op of 1794-55883; never fewer): what the CPU's counter gives
	for (size_t k = 0; k < 4; k++) {
		uint64_t lo = UINT64_MAX, hi = 0;
		for (size_t i = 1; i < instr.size(); i++) {
			lo = std::min(lo, instr[i][k]);
			hi = std::max(hi, instr[i][k]);
		}
		CHECK(hi - lo <= 32);
	}
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Measuring the ops (samples set): nothing charged, nothing slept; each kind's ops at the step's tokens summed (the
// products apart), the least instructions of an op that does nothing, and the work outside graphs
static void test_pad_samples()
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *c = nullptr;
	ggml_cgraph *gf = four_ops(ctx, &c);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 16);
	ggml_set_f32(wt, 0.5f);
	ggml_build_forward_expand(gf, ggml_mul_mat(ctx, wt, c));	// a product: not an op of the table
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	CpuPad pad(w);
	pad.dev = duo();
	OpSamples s;
	pad.samples = &s;
	pad.resume();
	pad.begin();
	pad.compute(be, gf, 8);
	retire(100000);
	pad.point();
	CHECK(pad.settle() < 1000000 && pad.n.pad_ns == 0);
	CHECK(s.ops.size() == 3 && s.ops.count({ "ADD:f32:f32", 8 }) && s.ops.count({ "UNARY.SILU:f32:f32", 8 }) &&
	      s.ops.count({ "SCALE:f32:f32", 8 }));
	for (const auto &[k, x] : s.ops)
		CHECK(x.n == 1 && x.instr > 0 && x.cpu > 0);
	CHECK(s.over > 0 && s.over < 100000);		// the reshape's
	CHECK(s.sw.n == 1 && s.sw.instr >= 100000);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// The table of several runs: each kind at each T its least ns an instruction over the runs, beyond running an op
// alone (the products' CPU of it, the runs' least instructions of it); a T not seen takes the nearest T's, the lower
// on a tie; the work outside graphs its least
static void test_op_samples_least()
{
	OpSamples a, b;
	a.over = 50;
	b.over = 40;
	a.ops[{ "ADD:f32:f32", 1 }] = { 2, 2 * 100 + 1000, 2 * 40 + 1000 };	// 1 ns an instruction
	b.ops[{ "ADD:f32:f32", 1 }] = { 1, 100 + 500, 40 + 1000 };		// 0.5: the least
	a.ops[{ "ADD:f32:f32", 3 }] = { 1, 100 + 3000, 40 + 1000 };		// 3
	a.sw = { 3, 900, 1000 };
	b.sw = { 1, 800, 1000 };
	const OpCosts t = OpSamples::least({ a, b }, 5, 100);
	CHECK(t.cols == 5 && t.over == 40 && t.sw == 0.8 && t.kinds.size() == 1);
	CHECK(t.kinds.at("ADD:f32:f32") == std::vector<double>({ 0.5, 0.5, 3, 3, 3 }));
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
			if (!pad.use(made_up_ops({ op_line("ADD:f32:f32", 1) }), 1).empty())
				_exit(4);
			pad.resume();
			pad.compute(be, gf, 1);
			_exit(ggml_get_f32_1d(c, 3) == 3 ? 0 : 3);
		}
		int st = 0;
		waitpid(pid, &st, 0);
		CHECK(WIFEXITED(st) && WEXITSTATUS(st) == (mapped ? 1 : 0));
	}
}

// ---- the division of the layers among stages

// made-up costs of L layers (MiB-ish numbers, some alike so that divisions tie), the PLE layer 1 (an all-reduce more
// than the rest's six), a node's rows of the head, the head's mix heavy to hold and light to read; each layer's graphs
// (one shape of one count of QSA blocks), a chunk's rest growing with its layer, so that a stage's grow with its layers
static ModelCosts made_up(int L, unsigned seed)
{
	ModelCosts c;
	c.layer.resize(L);
	for (int il = 0; il < L; il++) {
		seed = seed * 1103515245u + 12345u;
		ModelCosts::CostItem &p = c.layer[il];
		p.held = 10 + (seed >> 16) % 4 * 5;
		p.read = p.held / 2 + (seed >> 20) % 3;
		p.state = (seed >> 24) % 2;
		p.load.read = (seed >> 26) % 3;
		p.allreduces = il == 1 ? 7 : 6;
	}
	c.tokens = 2;
	c.graph_meta = 11;
	c.head_rows.held = 4;
	c.head_rows.read = 4;
	c.head_mix.held = 22;
	c.head_mix.read = 6;
	c.ple_layers = { 1 };
	c.embd_table = 100;
	c.ple_table = 1000;
	// a chunk's (k 0) and a decode step's (1): layer il's opening graph as a stage's first, as another, its rest; the
	// last graph without and with the head (each one graph: kept, in the scratch)
	GraphTable t;
	t.carry = 1;
	for (int k = 0; k < 2; k++) {
		StepGraphs sg;
		sg.layer.resize(L);
		for (int il = 0; il < L; il++) {
			sg.layer[il].open_first.graph(k ? 2 : 5, k ? 1 : 3);
			sg.layer[il].open_inner.graph(k ? 1 : 4, k ? 1 : 2);
			sg.layer[il].rest.graph(k ? 3 : 6 + il, k ? 2 : 4 + il);
		}
		sg.last[0].graph(k ? 1 : 2, 1);
		sg.last[1].graph(k ? 2 : 3, 1);
		t.split[k] = { { sg } };
	}
	c.graphs = { t };
	return c;
}

// Against every division of L layers into G stages, with a node's memory none, one that only the lightest fit,
// more, and less than any: of those whose heaviest node fits it (with none given or none fitting, of the
// lightest), the slowest stage's pace (the all-reduces its layers' steps wait at) as fast as any, then the stage that reads
// most of a chunk (the head's rows and mix left out) as light as any of those, then the heaviest node as light as any, then the
// least sum of those reads' squares, and of the divisions that do all four, the one whose last stage begins
// earliest (then the stage before it, ...)
static void test_divide_layers()
{
	const MemoryOverhead b = { 3, 4, 7, 9 };
	int faster = 0;	// divisions given a memory not the lightest
	for (unsigned seed = 1; seed <= 6; seed++)
		for (int L = 1; L <= 9; L++) {
			const ModelCosts c = made_up(L, seed);
			for (int G = 1; G <= L; G++) {
				// every division's (pace, most read, peak, sum of squares, the stages' first layers from the
				// last back)
				using Division = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, std::vector<int>>;
				std::vector<Division> all;
				std::vector<int> first = { 0 };
				std::function<void(int)> go = [&](int a) {
					if ((int)first.size() == G) {
						first.push_back(L);
						uint64_t pace = 0, most = 0, peak = 0, sq = 0;
						for (int k = 0; k < G; k++) {
							const StageCost s = stage_cost(c, first[k], first[k + 1]);
							const uint64_t read = s.read - c.head_rows.read - (k == G - 1 ? c.head_mix.read : 0);
							uint64_t ars = 0;
							for (int il = first[k]; il < first[k + 1]; il++)
								ars += (uint64_t)c.layer[il].allreduces;
							pace = std::max(pace, ars);
							most = std::max(most, read);
							peak = std::max(peak, node_peak(s, b));
							sq += read * read;
						}
						all.emplace_back(pace, most, peak, sq, std::vector<int>(first.rbegin() + 1, first.rend()));
						first.pop_back();
						return;
					}
					for (int x = a + 1; x <= L - (G - (int)first.size()); x++) {
						first.push_back(x);
						go(x);
						first.pop_back();
					}
				};
				go(0);
				uint64_t lightest = ~0ull;
				for (const Division &d : all)
					lightest = std::min(lightest, std::get<2>(d));
				for (uint64_t memory : { (uint64_t)0, lightest, lightest + 15, lightest + 60, lightest - 1 }) {
					const uint64_t fit = memory && lightest <= memory ? memory : lightest;
					std::optional<Division> best;
					for (const Division &d : all)
						if (std::get<2>(d) <= fit && (!best || d < *best))
							best = d;
					const Stages st = divide_layers(c, G, b, memory);
					std::vector<int> back(st.first.rbegin() + 1, st.first.rend());
					CHECK(st.G() == G && st.begin(0) == 0 && st.end(G - 1) == L);
					CHECK(back == std::get<4>(*best));
					faster += memory > lightest && std::get<2>(*best) > lightest;
				}
			}
		}
	CHECK(faster > 0);	// the memory does choose faster divisions, not only the lightest
	// a stage holds the tables of its layers (in its storage), which it reads no more of a token; every stage its rows
	// of the head, the last the head's mix
	const ModelCosts c = made_up(4, 7);
	const StageCost s0 = stage_cost(c, 0, 1), s1 = stage_cost(c, 1, 3), s2 = stage_cost(c, 3, 4);
	CHECK(s0.tables == 100 && s1.tables == 1000 && s2.tables == 0);
	CHECK(s0.held == c.layer[0].held + 4 && s0.read == c.layer[0].read + 4);
	CHECK(s1.read == c.layer[1].read + c.layer[2].read + 4 && s1.held == c.layer[1].held + c.layer[2].held + 4);
	CHECK(s2.held == c.layer[3].held + 22 + 4 && s2.read == c.layer[3].read + 6 + 4 && s2.layers == 1);
	// a step's scratch: the graphs' metadata, the largest graph's buffer built in the scratch and the largest kept (one
	// refused), of either kind (a chunk's rest of the stage's last layer), the CarryBuffer; the graphs kept, the more of a
	// kind's (a chunk's: the opening graph, each layer's rest, the next layers' openings, the last graph, and on the
	// last stage the last graph with the head too)
	CHECK(s0.scratch == 11 + 4 + 6 + 1 && s1.scratch == 11 + 6 + 8 + 1 && s2.scratch == 11 + 7 + 9 + 1);
	CHECK(s0.graphs_need == 5 + 6 + 2 && s1.graphs_need == 5 + 7 + 4 + 8 + 2 && s2.graphs_need == 5 + 9 + 2 + 3);
	// a node's peak: the larger of running (weights, state, per layer, on the PLE layer's stage its own all-reduce's
	// values, scratch, graphs kept, besides) and loading (weights, the loader's buffers, besides), each with the page
	// tables of what it maps
	const uint64_t loading = s1.held + s1.load.bytes() + (4u << 20);
	const uint64_t running = s1.held + s1.state + 2 * 3 + 5 + s1.scratch + s1.graphs + 7;
	CHECK(s1.graphs > 0 && s1.graphs == s1.graphs_need && s1.ple && !s0.ple && !s2.ple);
	CHECK(node_peak(s1, { 3, 5, 7, 4u << 20 }) == loading + page_tables(loading));
	CHECK(node_peak(s1, { 3, 5, 7, 0 }) == running + page_tables(running));
	const uint64_t running2 = s2.held + s2.state + 3 + s2.scratch + s2.graphs + 7;
	CHECK(node_peak(s2, { 3, 5, 7, 0 }) == std::max(running2 + page_tables(running2),
						     s2.held + s2.load.bytes() + page_tables(s2.held + s2.load.bytes())));
	CHECK(page_tables(512u << 20) == (1u << 20) + (72u << 10));
}

// The graphs a node keeps (graphs_kept) and a step's scratch (scratch_bytes), at P 2 on a made-up measured table of
// 4 layers, layer 2 an attention layer: of a kind, the most of its shapes, each its counts of QSA blocks completed
// summed (a stage with no attention layer: one shape and count), each a stage's layers' graphs, the first layer's
// opening graph as the stage's first, the last graph without the head but on the last stage, with it there (a
// chunk's both); the more of the two kinds; at most the cap. The scratch: the graphs' metadata, the largest graph
// built in the scratch and the largest kept (one refused) of all of them, the CarryBuffer, the table rows of its stage's
// tables, the head's graph.
static void test_graphs_kept()
{
	ModelCosts c = made_up(4, 7);
	c.P = 2;
	c.tokens = 8;
	c.layer[2].attention = true;
	// a step's graphs: layer il's opening graph as a stage's first f, as another i, its rest r; the last graph
	// without the head l0, with it l1 (each one graph, as kept and in the scratch, of the given scale)
	auto step = [](uint64_t x) {
		StepGraphs sg;
		sg.layer.resize(4);
		for (int il = 0; il < 4; il++) {
			sg.layer[il].open_first.graph(x * (100 + il), x * (10 + il));
			sg.layer[il].open_inner.graph(x * (200 + il), x * (20 + il));
			sg.layer[il].rest.graph(x * (300 + il), x * (30 + il));
		}
		sg.last[0].graph(x * 50, x * 5);
		sg.last[1].graph(x * 70, x * 7);
		return sg;
	};
	GraphTable t;
	t.carry = 9;
	t.split[0] = { { step(4) } };			// a chunk: one shape, one count of blocks
	t.split[1] = { { step(1), step(2) }, { step(5) } };	// a decode step: two shapes, of two counts and one
	c.graphs = { t };
	// layer 2 (attends): a chunk 4 (102 + 302 + 50) = 1816; a decode step the most of (1 + 2) 454 = 1362 and 5 x 454 =
	// 2270
	CHECK(graphs_kept(c, 2, 3) == 2270);
	// layers 0-1 (no attention): one shape and count: a chunk 4 (100 + 300 + 201 + 301 + 50) = 3808, a decode step 952
	CHECK(graphs_kept(c, 0, 2) == 3808);
	// the last stage, layer 3 (no attention): a chunk with and without the head 4 (103 + 303 + 50 + 70), a decode
	// step with it (one shape and count) 476
	CHECK(graphs_kept(c, 3, 4) == 4 * (103 + 303 + 50 + 70));
	// layers 2-3, the last stage with the attention layer: a decode step's second shape 5 (102 + 302 + 203 + 303 + 70)
	CHECK(graphs_kept(c, 2, 4) == 5 * (102 + 302 + 203 + 303 + 70));
	// a group of ranks of more: the most of them
	GraphTable u = t;
	u.split[1][1][0] = step(6);
	c.graphs = { t, u };
	CHECK(graphs_kept(c, 2, 3) == 6 * 454);
	c.graphs = { t };
	// the cap: a stage is charged its need, at most the cap
	CHECK(stage_cost(c, 2, 3).graphs == stage_cost(c, 2, 3).graphs_need);
	c.graph_cap = 1000;
	CHECK(stage_cost(c, 2, 3).graphs_need == 2270 && stage_cost(c, 2, 3).graphs == 1000);
	c.graph_cap = UINT64_MAX;
	// the scratch: 11, the largest built in it of layer 2's (5 x 32) and kept (5 x 302), the CarryBuffer 9
	const uint64_t s2 = scratch_bytes(c, 2, 3);
	CHECK(s2 == 11 + 5 * 32 + 5 * 302 + 9);
	// ... and the table rows of a chunk's tokens, of layer 0's tables and the PLE layer's: their floats, the largest
	// of their raw rows, and the next chunk's read ahead (both tables' raw rows and their ids); the head's graph
	const uint64_t s0 = scratch_bytes(c, 0, 1), s1 = scratch_bytes(c, 1, 2), s01 = scratch_bytes(c, 0, 2);
	c.rows_embd = 3;
	c.rows_raw_embd = 4;
	c.rows_ple = 7;
	c.rows_raw_ple = 2;
	c.rows_ids_embd = 5;
	c.rows_ids_ple = 6;
	CHECK(scratch_bytes(c, 0, 1) == s0 + 8 * (3 + 4 + 4 + 5) && scratch_bytes(c, 1, 2) == s1 + 8 * (7 + 2 + 2 + 6));
	CHECK(scratch_bytes(c, 0, 2) == s01 + 8 * (3 + 7 + 4 + 4 + 5 + 2 + 6) && scratch_bytes(c, 2, 3) == s2);
	c.head_graph = 50;	// the graph of its rows of the head, on every stage
	CHECK(scratch_bytes(c, 2, 3) == s2 + 50 && scratch_bytes(c, 0, 1) == s0 + 8 * (3 + 4 + 4 + 5) + 50);
}

// A stage's plan (stage_plan.h), for every range of a model's 40 layers, the PLE layer at 1, and P 1 to 16: each
// layer's subgraphs in a step's order (the PLE layer's share with P > 1 on the PLE layer, then the attention's mix, its
// input, the mixer, the FFN's mix, its input, the router, the experts) and the last subgraph after them; each at its
// place, rising; the first of a layer opens it; the PLE layer whole in the attention's mix with P = 1; an all-reduce
// after each but the router and the last, numbered from 0 in order; a subgraph that reads the all-reduce before it (the
// attention's mix after the PLE share, the mix's inputs) has one, numbered one less than its own (build_subgraph,
// model/graph/subgraph.h)
static void test_stage_plan()
{
	Hparams hp{};
	hp.n_layer = 40;
	hp.n_embd = 2048;
	hp.hc = 4;
	hp.hc_lr = 24;
	hp.n_expert = 256;
	hp.ple_layers = { 1 };
	using K = SubgraphKind;
	for (int P : { 1, 2, 4, 8, 16 })
		for (int first = 0; first < hp.n_layer; first++)
			for (int last = first; last < hp.n_layer; last++) {
				const StagePlan plan = stage_plan(hp, P, first, last);
				CHECK(plan.first == first && plan.last == last && plan.P == P);
				std::vector<K> want;
				std::vector<int> il_of;
				for (int il = first; il <= last; il++)
					for (K k : { K::PLE, K::ATTN_MIX, K::ATTN_IN, K::MIXER, K::FFN_MIX, K::FFN_IN, K::ROUTER, K::EXPERTS })
						if (k != K::PLE || (P > 1 && hp.is_ple(il))) {
							want.push_back(k);
							il_of.push_back(il);
						}
				want.push_back(K::LAST);
				il_of.push_back(last);
				CHECK(plan.subgraphs.size() == want.size());
				if (plan.subgraphs.size() != want.size())
					continue;
				uint32_t number = 0;
				for (size_t i = 0; i < want.size(); i++) {
					const Subgraph &p = plan.subgraphs[i];
					CHECK(p.kind == want[i] && p.il == il_of[i]);
					CHECK(p.place == (p.kind == K::LAST ? LAYER_GRAPHS * hp.n_layer : LAYER_GRAPHS * p.il + (int)p.kind));
					CHECK(i == 0 || p.place > plan.subgraphs[i - 1].place);
					CHECK(p.opens == (p.kind != K::LAST && (i == 0 || plan.subgraphs[i - 1].il != p.il)));
					CHECK(p.ple_inline == (P == 1 && p.kind == K::ATTN_MIX && hp.is_ple(p.il)));
					CHECK(p.ar.has_value() == (p.kind != K::ROUTER && p.kind != K::LAST));
					if (p.ar) {
						CHECK(p.ar_number == number && plan.allreduces.at(number) == *p.ar);
						number++;
					}
					if ((p.kind == K::ATTN_MIX && !p.opens) || p.kind == K::ATTN_IN || p.kind == K::FFN_IN) {
						const Subgraph &before = plan.subgraphs.at(i - 1);
						CHECK(before.ar && before.ar_number + 1 == p.ar_number);
					}
				}
				CHECK(plan.allreduces.size() == number);
			}
}

// The mixes, the FFN's input and the PLE layer's products are split by shares of n_embd (embd_share): the P shares
// are n_embd's columns once each, in rank order; a node holds each mix's projection down's inputs and its up's rows
// of its share in every stream, the router's inputs of it, the PLE key's rows of it in every stream and the PLE
// value's rows of it; a mix's all-reduce carries the projection (hc_lr + hc floats), the mixer's input all-reduce
// n_embd floats a token, the FFN's input all-reduce n_embd floats and the logits, the PLE layer's n_embd floats and
// two a stream; a step's all-reduces are numbered in its order
static void test_embd_share()
{
	Hparams hp{};
	hp.n_embd = 64;
	hp.hc = 4;
	hp.hc_lr = 16;
	hp.n_expert = 8;
	for (int P : { 1, 2, 4, 8 }) {
		int64_t next = 0;
		std::vector<int> rows((size_t)hp.hc * hp.n_embd, 0), down((size_t)hp.hc * hp.n_embd, 0), cols(hp.n_embd, 0);
		for (int r = 0; r < P; r++) {
			const auto [lo, hi] = embd_share(hp, P, r);
			CHECK(lo == next && hi - lo == hp.n_embd / P);
			next = hi;
			const TensorRanges up = split_ranges(hp, "blk.3.hc_ffn_up.weight", P, r), in = split_ranges(hp, "blk.3.ffn_gate_inp.weight", P, r);
			const TensorRanges dn = split_ranges(hp, "blk.3.hc_ffn_down_inject.weight", P, r);
			const TensorRanges adn = split_ranges(hp, "blk.3.hc_attn_down_inject.weight", P, r),
				  aup = split_ranges(hp, "blk.3.hc_attn_up.weight", P, r);
			const TensorRanges pk = split_ranges(hp, "blk.1.ple_key.weight", P, r), pv = split_ranges(hp, "blk.1.ple_value.weight", P, r),
				  pc = split_ranges(hp, "blk.1.ple_conv1d.weight", P, r);
			CHECK(pc.dim == -1);	// the convolution whole
			if (P == 1) {	// whole
				CHECK(up.dim == -1 && in.dim == -1 && dn.dim == -1 && adn.dim == -1 && aup.dim == -1 && pk.dim == -1 &&
				      pv.dim == -1);
				continue;
			}
			CHECK(up.dim == 1 && (int)up.segs.size() == hp.hc && in.dim == 0 && in.segs.size() == 1);
			CHECK(dn.dim == 0 && dn.segs == up.segs && adn.dim == 0 && adn.segs == up.segs);
			CHECK(aup.dim == 1 && aup.segs == up.segs);
			// the PLE key's rows of the share in each stream, its value's of the share
			CHECK(pk.dim == 1 && pk.segs == up.segs && pv.dim == 1 && pv.segs == in.segs);
			for (const auto &[a, b] : dn.segs)
				for (int64_t i = a; i < b; i++)
					down[i]++;
			for (int64_t i = in.segs[0].first; i < in.segs[0].second; i++)
				cols[i]++;
			CHECK(in.segs[0].first == lo && in.segs[0].second == hi);
			for (int st = 0; st < hp.hc; st++) {
				CHECK(up.segs[st].first == st * hp.n_embd + lo && up.segs[st].second == st * hp.n_embd + hi);
				for (int64_t i = up.segs[st].first; i < up.segs[st].second; i++)
					rows[i]++;
			}
		}
		CHECK(next == hp.n_embd);
		for (int v : P > 1 ? rows : std::vector<int>{})
			CHECK(v == 1);
		for (int v : P > 1 ? down : std::vector<int>{})
			CHECK(v == 1);
		for (int v : P > 1 ? cols : std::vector<int>{})
			CHECK(v == 1);
	}
	// a layer's all-reduces (stage_plan.h), a value's floats and a node's own of them at P 2: a mix's projection down
	// added (hc_lr + hc = 20); the mixer's input put together of the shares (an n_embd / P each); the mixer's partial
	// sums added (n_embd); the FFN's input put together, then the router's logits added (n_expert); the experts'
	// partial sums added; with the PLE layer (layer 1) split, before them its value put together of the shares, then
	// per stream the key's two sums added. A node's partial sum: its own share, then what is added.
	hp.n_layer = 5;
	hp.ple_layers = { 1 };
	const std::vector<AllreduceSpec> layer = { { 0, 20 }, { 32, 0 }, { 0, 64 }, { 0, 20 }, { 32, 8 }, { 0, 64 } };
	std::vector<AllreduceSpec> want = layer;
	want.push_back({ 32, 8 });
	for (int il = 1; il <= 2; il++)
		want.insert(want.end(), layer.begin(), layer.end());
	const StagePlan two = stage_plan(hp, 2, 0, 2);
	CHECK(two.allreduces == want);
	CHECK(want[1].value(2) == 64 && want[1].partial() == 32 && want[4].value(2) == 72 && want[4].partial() == 40 &&
	      want[5].partial() == 64 && want[6].value(2) == 72 && want[6].partial() == 40);
	CHECK(stage_plan(hp, 4, 1, 1).allreduces.at(0) == (AllreduceSpec{ 16, 8 }) &&
	      stage_plan(hp, 4, 1, 1).allreduces.at(0).partial() == 24);
	// a step's all-reduces numbered in its order from 0, the head's after the layers': six a layer, the PLE layer's
	// first in its layer with P > 1; with P = 1 none of the PLE layer
	CHECK(two.allreduces.size() == 19 && stage_plan(hp, 1, 0, 2).allreduces.size() == 18);
	CHECK(stage_plan(hp, 2, 1, 1).allreduces.size() == 7 && stage_plan(hp, 2, 2, 3).allreduces.size() == 12);
}

// The PLE layer's convolution as one op (ModelOps::ple_conv) gives the bits of what llama.cpp computes it as, im2col then a
// BF16 product (the graph it replaced): on values of every size and sign, some that BF16 rounds to even, some
// subnormal, channel counts no thread count divides, a decode step's T, a chunk's, one of more channels than the op
// takes at once and one whose channel's inputs are more than it takes at once (CONV_TILE), on 1 and 4 threads
static void test_ple_conv()
{
	Hparams hp{};
	hp.ple_ngram = 3;
	hp.ple_conv_k = 4;
	const int K = hp.ple_conv_k, d = hp.ple_ngram;
	uint64_t seed = 12345;
	auto rnd = [&] {	// in [0, 1)
		seed = seed * 6364136223846793005ull + 1442695040888963407ull;
		return (double)(seed >> 11) / (double)(1ull << 53);
	};
	for (const int T : { 1, 8, 16, 300, 4200 })
		for (const int C : { 1, 7, 1003 })
			for (const int threads : { 1, 4 }) {
				if ((int64_t)T * C > 400000)
					continue;
				const int L = T + d * (K - 1);
				ggml_init_params ip = { 64 << 20, nullptr, false };
				ggml_context *ctx = ggml_init(ip);
				ggml_tensor *padded = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, C, 1);
				ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, C);
				float *xp = (float *)padded->data;
				for (int i = 0; i < L * C; i++) {
					const double u = rnd();
					float v = (float)((rnd() - 0.5) * pow(10.0, 8 * u - 4));
					if (i % 97 == 5)
						v = 1e-40f * (float)(rnd() - 0.5);	// subnormal
					else if (i % 89 == 7) {	// halfway between two BF16 values, of v's size (a product of
						uint32_t b;	// any size could overflow a float, which no step's values do)
						memcpy(&b, &v, 4);
						b = (b & 0xffff0000u) | 0x8000u;
						memcpy(&v, &b, 4);
					}
					xp[i] = v;
				}
				ggml_bf16_t *wp = (ggml_bf16_t *)w->data;
				for (int i = 0; i < K * C; i++)
					wp[i] = ggml_fp32_to_bf16((float)((rnd() - 0.5) * 4));
				// llama.cpp's
				ggml_tensor *p2 = ggml_reshape_3d(ctx, padded, L, 1, C);
				ggml_tensor *kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
				ggml_tensor *im = ggml_im2col(ctx, kshape, p2, 1, 0, 0, 0, d, 0, false, GGML_TYPE_F32);
				ggml_tensor *xi = ggml_reshape_4d(ctx, im, K, T, C, 1);
				ggml_tensor *y = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, w, K, 1, C), xi);
				y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3));
				// the op
				ModelOps g{ ctx, hp, T, nullptr };
				ggml_tensor *z = g.ple_conv(padded, w);
				ggml_cgraph *gf = ggml_new_graph(ctx);
				ggml_build_forward_expand(gf, y);
				ggml_build_forward_expand(gf, z);
				CHECK(ggml_graph_compute_with_ctx(ctx, gf, threads) == GGML_STATUS_SUCCESS);
				CHECK(ggml_nelements(y) == (int64_t)C * T && ggml_nelements(z) == (int64_t)C * T);
				CHECK(memcmp(y->data, z->data, ggml_nbytes(z)) == 0);
				// and the op is the sum it says, near enough
				for (int c = 0; c < C; c += 101)
					for (int t = 0; t < T; t++) {
						double s = 0, a = 0;
						for (int k = 0; k < K; k++) {
							const double p = (double)ggml_bf16_to_fp32(wp[c * K + k]) * xp[c * L + t + k * d];
							s += p;
							a += fabs(p);
						}
						CHECK(fabs(((float *)z->data)[t * C + c] - s) <= 0.01 * a + 1e-30);
					}
				ggml_free(ctx);
			}
}

int main()
{
	test_embd_share();
	test_stage_plan();
	test_cache_room();
	test_cache_latest_shape();
	test_cache_over_alone();
	test_cache_cap_held();
	test_cache_state_goes();
	test_cache_again();
	test_ple_rows();
	test_step_rows();
	test_instructions_counted();
	test_pad_storage();
	test_pad_storage_ahead();
	test_pad_roofline();
	test_pad_work();
	test_pad_cache_ranges();
	test_pad_cache_reuse();
	test_pad_product();
	test_pad_product_experts();
	test_pad_costs_by_row_length();
	test_pad_costs_lines();
	test_pad_uses_table();
	test_op_costs_lines();
	test_pad_ops_by_instructions();
	test_pad_samples();
	test_op_samples_least();
	test_pad_mapped();
	test_divide_layers();
	test_graphs_kept();
	test_ple_conv();	// last: its threads (OpenMP's) would hang a child forked after it
	printf("model-tests: %d checks passed\n", checks);
	return 0;
}
