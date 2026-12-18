// Emulating a slower device (docs/compute.md, Nodes as devices): each resource charged by its own model,
// with the device's numbers (device/device.h, from the plan), and an op taking as long as its slowest resource
// (roofline()). Compute: a product reading weights, the device's factor (1 + ops) times what it costs the host
// with its weights in a core's cache, measured once for a run (MatmulCosts: use()) or by the node (calibrate());
// any other op, the factor times what the instructions it retires cost the host with its data in a core's cache
// (OpCosts, measured once for a run); the rest of its work (building graphs, handling results), 1 + sw times what its
// instructions cost so. Not the thread's CPU: that is more when the host is busy (the core's other thread, the
// memory). Memory: the bytes an op reads and writes that are not in the device's cache
// (DeviceCache) at its bandwidth. Storage: a read from the device's storage on this thread (a table's rows) waits the storage's
// latency and its bytes at its rate; its CPU, the kernel's work standing in for the storage, is not compute.
// With the CPU emulated, graphs run op by op, the same ops in the same order: the same numbers.
//
// The node computes at the host's speed and adds up when the work would be done on the device; settle()
// sleeps until then, before what it computed goes out. Its thread is free meanwhile. With the device's one core
// (core, device/core.h): the compute is low work, pushed back by the high work its protocol and its kernel's network
// work are charged while it runs; settle() sleeps until that ends.
#pragma once
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "device/device.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model/weights.h"

namespace model {

struct PadCounts {
	uint64_t mem_ns = 0, pad_ns = 0;	// the ops' memory time (their cold bytes at the device's
						// bandwidth); padding added (the device's compute beyond the
						// host's CPU)
	uint64_t bound_ns = 0;			// of mem_ns, what is beyond the ops' compute (the device
						// waiting on its memory)
	uint64_t mm_bytes = 0;			// bytes of weights the products read
	uint64_t slept_ns = 0, late_ns = 0;	// ns slept; ns woken after the work was due
	uint64_t cold_ops = 0, cold_bytes = 0;	// ops (and work outside graphs) with bytes not in the cache,
						// and those bytes
	uint64_t pad_ops_ns = 0;		// of pad_ns, the graph ops'
	uint64_t storage_ops = 0, storage_bytes = 0;	// reads from the device's storage
	uint64_t storage_ns = 0;		// the device's time for them
	uint64_t storage_cpu_ns = 0;		// this thread's CPU in them (not padded)
	uint64_t ahead_ops = 0;			// of the reads, those ahead of the step wanting them (storage_ahead)
	uint64_t storage_wait_ns = 0;		// the device waiting for a read ahead (wait_storage)
};

// One op of a graph run op by op, as it was charged (pad-bench --ops)
struct OpTrace {
	int op = 0;				// ggml_op
	std::string name;			// the tensor's
	bool product = false;			// a product reading weights
	uint64_t bytes = 0;			// a product: its weights read; another op: what it reads and writes
	uint64_t cold = 0;			// of what it reads and writes, the bytes not in the cache
	uint64_t cpu = 0, wall = 0, over = 0;	// on the host; over: of cpu, running an op alone
	uint64_t compute = 0;			// the device's compute for it
	uint64_t device = 0;			// the device's time charged for it
	uint64_t moved = 0;			// the meter's bytes over the op (0 without a meter)
	uint64_t instr = 0;			// the instructions it retired on the host (base::thread_instructions)
};

// Between two ops of a graph, the step computing it may let the CPU go to another state's step and take it
// again (model/run/runner.h's CpuTurn): wanted asks whether it is to (cheap: asked after every op), give does it.
struct YieldPoint {
	virtual bool wanted() = 0;
	virtual void give() = 0;
};

// The device's cache: the address ranges the ops touched, least recently used out first, holding at most cap
// bytes. A range larger than the cache streams through it and leaves nothing (nor anything else) in it.
struct DeviceCache {
	size_t cap = 0;
	// of [lo, hi), the bytes not in the cache; then [lo, hi) is in it, the most recently used
	uint64_t touch(uintptr_t lo, uintptr_t hi);
	void fill(uint64_t bytes);	// bytes of something else go through it (work outside graphs)
	void clear();
	size_t held() const { return size; }

private:
	struct Range {
		uintptr_t lo, hi;
	};
	std::list<Range> lru;					// the most recent first
	std::map<uintptr_t, std::list<Range>::iterator> at;	// by lo; the ranges do not overlap
	size_t size = 0;
	void evict(size_t keep);	// least recent out until at most keep bytes are held
};

// The host's cost of a product reading weights with them in a core's cache: ns a byte of weights, and ns a
// product beyond its weights' bytes (making its columns ready to multiply, its setup), by the weights' type,
// buffer type (CPU_REPACK: interleaved, the layout ggml's repacked kernels read), row length and product
// (experts, weights of more than one matrix, are multiplied by MUL_MAT_ID, which multiplies an expert's
// columns one at a time), and the columns multiplied. Measured (measure()) on the first rows of each kind of weights
// for every product a step can have: 1 to cols columns, and of experts 1 to n_used of them chosen by each of 1
// to cols tokens. Made once for a run, before its nodes start, for every node alike (the plan's products lines,
// runtime/run_plan.h: experiments.run, pad-bench --calibrate); a node whose plan has none measures its own.
struct MatmulCosts {
	struct Kind {
		int type = 0;				// ggml_type
		std::string buft;			// the name of its buffer type ("plain": none)
		int64_t k = 0;				// the weights' row length
		bool experts = false;			// multiplied by MUL_MAT_ID (more than one matrix)
		std::vector<double> by_cols;		// [n - 1]: ns a byte at n columns (of experts, of an expert)
		// ns a product beyond its bytes: dense, [n - 1] at n columns; experts, [(s n_used + m - 1) cols + T - 1]
		// for T tokens choosing m experts each, with the input one row a token (s 0: up and gate) or one row a
		// chosen expert (s 1: down)
		std::vector<double> fixed;
	};
	int cols = 0, n_used = 0;	// the products measured: columns, experts a token
	std::vector<Kind> kinds;
	uint64_t over = 0;		// CPU of running an op alone (the least of many empty ops)
	const Kind *find(const ggml_tensor *w) const;	// the kind of weights w, or none
	const Kind *find_kind(const Kind &k) const;	// the kind of k's type, buffer type, row length and product
	// ns a byte of a kind's weights at n columns; ns a dense product beyond its bytes at n columns; ns a product
	// of experts beyond its bytes, T tokens choosing m each, the input a row a chosen expert (each) or a token.
	// Past the table: none was measured, it dies.
	double at(const Kind &k, int64_t n) const;
	double fixed_at(const Kind &k, int64_t n) const;
	double fixed_id(const Kind &k, bool each, int64_t m, int64_t T) const;
	double ns(const Kind &k, double bytes, int64_t n) const { return bytes * at(k, n) + fixed_at(k, n); }
	std::string str() const;	// for a log
	// The plan's lines (runtime/run_plan.h): "products <cols> <n_used> <over ns>", then a line a kind, "product
	// <type> <buffer type> <row length> dense|experts" and its by_cols and fixed, in order
	std::vector<std::string> lines() const;
	// a table from such lines; false, and why, if they are not one
	bool parse(const std::vector<std::string> &lines, std::string &why);
	// Measures them for these weights (each kind's largest matrix, its first rows: of experts, of every expert)
	// on be: its first rows, 128 and 512 KiB of them (in a core's cache; of experts, of the first's) multiplied by 1 to cols
	// columns by the kind's product, the least CPU of several runs each: a byte the difference between the two
	// over the difference in their bytes, a product the fewer rows' less their bytes and running an op alone; of
	// experts the product beyond the bytes measured again at each shape the steps multiply them in, on 8 rows
	// of each expert. stop, if set, is asked between kinds: true, it returns what it has.
	static MatmulCosts measure(ggml_backend_t be, const std::vector<const ggml_tensor *> &weights, int cols,
				    int n_used, const std::function<bool()> &stop = {});
};

// The host's cost of the ops that are not products reading weights, and of the work outside graphs, by the
// instructions they retire in user mode (base::thread_instructions): ns an instruction on a core whose other thread is
// idle, the op's data in its cache (the least of several runs; its host's waits for memory are not compute: the
// device's memory is charged apart). By kind (kind_of: the ggml op, its sub-op, the types of its result and its first
// input) and by the tokens of the step, 1 to cols (as the products by columns). Made once for a run, before its nodes
// start, with the products' (the plan's ops and op lines, runtime/run_plan.h: experiments.run, pad-bench
// --calibrate), from steps of a shard of each stage (OpSamples).
struct OpCosts {
	int cols = 0;			// steps of 1 to cols tokens (0: no table)
	uint64_t over = 0;		// instructions of running an op alone (the least on ops that do nothing)
	double sw = 0;			// ns an instruction of the work outside graphs
	std::map<std::string, std::vector<double>> kinds;	// [T - 1]: ns an instruction in a step of T tokens
	static std::string kind_of(const ggml_tensor *t);	// e.g. "UNARY.SILU:f32:f32"
	double at(const std::string &kind, int T) const;	// not in the table: it dies (nothing is guessed)
	std::string str() const;	// for a log
	// "ops <cols> <instructions of an op alone> <ns an instruction outside graphs>", then a line a kind, "op <kind>
	// <ns an instruction at 1 token> ... <at cols>"
	std::vector<std::string> lines() const;
	bool parse(const std::vector<std::string> &lines, std::string &why);	// false, and why, if not one
};

// What CpuPad saw while it measured (samples set, nothing charged): of each kind of op at each step's tokens, its
// ops, their CPU and their instructions, summed; of the work outside graphs, its CPU and instructions; the
// least instructions of an op that does nothing. least() makes the table of several runs of the same steps.
struct OpSamples {
	struct Sum {
		uint64_t n = 0, cpu = 0, instr = 0;
	};
	std::map<std::pair<std::string, int>, Sum> ops;
	Sum sw;
	uint64_t over = UINT64_MAX;
	// Each kind at each T its least ns an instruction over the runs, beyond running an op alone (over_cpu ns of CPU:
	// MatmulCosts::over; the runs' least instructions): steps of 1 to cols tokens; a T a kind was not seen at takes
	// the nearest T's. Of the work outside graphs, the least too.
	static OpCosts least(const std::vector<OpSamples> &runs, int cols, uint64_t over_cpu);
};

// How busy the other hardware thread of the core this thread runs on was between start() and line()
// (/proc/stat, in the kernel's ticks of 10 ms)
struct SiblingLoad {
	int cpu = -1, sibling = -1;
	uint64_t busy = 0, total = 0, t0 = 0;
	void start();
	std::string line() const;	// "CPU 8, its core's other thread CPU 40 0% busy (0 of 2 ticks) over 0.02 s"
	static void ticks(int cpu, uint64_t &busy, uint64_t &total);	// so far (/proc/stat)
};

struct CpuPad {
	base::Device dev;			// the device: the plan's (none: the host's own speed, no storage time)
	bool settle_spin = false;	// settle() spins until the work is due (pad-bench: to tell the thread
					// being idle from the rest)
	PadCounts n;			// since the caller last cleared them
	std::vector<OpTrace> *trace = nullptr;	// each op computed with the CPU emulated appended, if set
	std::function<uint64_t()> meter;	// a count of bytes moved to and from memory, read around each op
						// for the trace, if set (resctrl's mbm_total_bytes)
	MatmulCosts costs;		// calibrate()'s, or use()'s
	OpCosts op_costs;		// use()'s
	// set: the ops' and the work's CPU and instructions summed into it, nothing charged (OpCosts measured)
	OpSamples *samples = nullptr;
	// the device's one core (none: the compute has it to itself): its work from resume() to settle() is low work there
	// (CpuPad's device time but the storage's waits), which settle() waits the end of
	base::SharedCore *core = nullptr;

	explicit CpuPad(const Weights &w);
	~CpuPad();
	CpuPad(const CpuPad &) = delete;
	CpuPad &operator=(const CpuPad &) = delete;

	bool on() const { return dev.padded(); }
	// The device's time for an op: as long as its slowest resource, its compute or reading cold bytes from its
	// memory at gbs; and over (running an op alone, on the host)
	static uint64_t roofline(uint64_t compute, uint64_t over, uint64_t cold, double gbs);
	// With the CPU emulated, once, before the first step: costs measured for these weights (MatmulCosts::measure),
	// for steps of up to cols tokens choosing n_used experts each; what the other thread of its core did
	// meanwhile (SiblingLoad). Or use() a table made for every node (the plan's): what it has no kind of, of
	// these weights, or of the steps (cols, n_used), "" if nothing. Either way a product's compute is then the
	// same every time it runs.
	std::string calibrate(ggml_backend_t be, int cols, int n_used, const std::function<bool()> &stop = {});
	std::string use(const MatmulCosts &table, int cols, int n_used);
	// ... and the other ops' and the work's (the plan's, or measured: OpSamples): what is wrong, "" if nothing (steps of
	// up to cols tokens; the host counting this thread's instructions)
	std::string use(const OpCosts &table, int cols);
	// whole, or op by op with padding, in a step of T tokens; between ops, between's (if any). Whole, between is asked
	// from ggml's abort callback on be, which is set for the compute (a CPU backend of one thread: ggml calls it after
	// each op and the other threads would wait in a barrier meanwhile), and never aborts. An op that reads a
	// file mapping (weights mapped, model-check's mmap mode) would pad its page faults, the kernel reading the
	// file, as compute: with the CPU emulated, none may (it dies)
	void compute(ggml_backend_t be, ggml_cgraph *gf, int T, YieldPoint *between = nullptr);
	void begin();			// a step begins: the cache is empty (what ran between steps took it)
	void point();			// pads this thread's work since the last point or graph (sw), by its instructions
	// Reads of the device's storage, ops of them, bytes in all, done on this thread since the last point,
	// in host_ns of wall clock: its CPU is not padded, and the device waits dev.storage for it (added to when
	// the work is due; the CPU not emulated, slept now, less host_ns), after what its storage was given before
	// (storage_ahead). Call point() before the read.
	void storage(uint64_t ops, uint64_t bytes, uint64_t host_ns);
	// ... a read ahead of the work that wants it (a prompt's next chunk's table rows): the device's compute goes on
	// meanwhile, its storage doing the read once it has done what it was given before. Returns when the storage
	// has it (the device's clock, ns), for wait_storage before it is used.
	uint64_t storage_ahead(uint64_t ops, uint64_t bytes, uint64_t host_ns);
	// the device waits until then (a read ahead done; the CPU not emulated, slept now). Call point() before.
	void wait_storage(uint64_t ready);
	// The work since the last point was on bytes of memory outside a graph (a state saved or loaded: what
	// it reads and writes): padded as an op on them (sw), all of them read from the device's memory
	void work(uint64_t bytes);
	void resume();			// another thread ran meanwhile (a step that waited at an all-reduce goes
					// on; the Runner, and so this, is shared by its requests' threads):
					// this thread's work counts from now, and the work is due from now
	uint64_t settle();		// waits until the work so far is due (before its result goes out); the
					// ns it waited. Until the next resume() it does no work (on the core: none)

private:
	std::unordered_set<const ggml_tensor *> weights;	// products reading them are calibrated
	bool mapped = false;			// some of them are in a file mapping
	DeviceCache cache;
	bool marked = false;			// since resume() (or a table taken): what this thread does counts
	uint64_t mark = 0, cpu_mark = 0;	// its instructions and its CPU time at the last point
	void marks();				// ... now
	uint64_t due = 0;			// when the work so far would be done on the device
	uint64_t start = 0;			// ... from when (resume, settle)
	uint64_t waits = 0;			// ... of it, waiting for the device's storage (not on its core)
	uint64_t storage_free = 0;		// when the device's storage has done the reads it was given
	ggml_context *one_ctx = nullptr;	// a graph of one op
	ggml_cgraph *one = nullptr;
	// of the weights, those a product may read: any, a vector too (the shared expert's gate is one row, and once
	// the router is cut no matrix of the node's has its kind: f32 rows of n_embd)
	std::vector<const ggml_tensor *> products() const;
	void add(uint64_t ns);			// padding, added to when the work is due
	// work of host ns of CPU, compute ns on the device, over (running an op alone), cold bytes read from
	// the device's memory: the roofline added to when the work is due; returns the padding
	uint64_t charge(uint64_t host, uint64_t compute, uint64_t over, uint64_t cold);
	uint64_t product_compute(const ggml_tensor *t, uint64_t *bytes) const;	// ns on the device
	uint64_t cold_of(const ggml_tensor *t, uint64_t *bytes);	// what an op reads and writes
};

}	// namespace model
