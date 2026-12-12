// Emulating a slower device (docs/compute.md, Nodes as devices): each resource charged by its own model,
// with the device's numbers (base/device.h, from the plan). Compute: this thread's CPU times the device's
// factor, 1 + ops for graph ops and 1 + sw for the rest of its work (building graphs, handling results).
// Memory: what an op reads from the device's memory at its bandwidth: a product's weights (never in a core's
// cache from one step to the next), another op's data when it is more than a core's cache. Storage: a read
// from the device's storage on this thread (a table's rows) waits the storage's latency and its bytes at its
// rate; its CPU, the kernel's work standing in for the storage, is not compute. With the CPU emulated, graphs
// run op by op, the same ops in the same order: the same numbers.
//
// Slept (the default of emulated runs): the node computes at the host's speed and adds up when the work would
// be done on the device, an op taking as long as its slowest resource (roofline()); settle() sleeps until
// then, before what it computed goes out. Its thread is free meanwhile. Spun (kept to compare with): the
// padding is spun after each op and at each point, the products reading weights not padded, taking what the
// node's bandwidth cap (resctrl) makes them take; the node's thread is busy all the time.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

#include "base/device.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model/weights.h"

struct PadCounts {
	uint64_t mem_ns = 0, pad_ns = 0;	// the ops' memory time (products reading weights, ops on data
						// beyond the cache); padding added (the device's compute beyond
						// the host's CPU)
	uint64_t bound_ns = 0;			// slept: of mem_ns, what is beyond the ops' compute (the device
						// waiting on its memory)
	uint64_t mm_bytes = 0;			// slept: bytes the products reading weights read
	uint64_t slept_ns = 0, late_ns = 0;	// slept: ns slept; ns woken after the work was due
	uint64_t big_ops = 0, big_cpu_ns = 0;	// ops on data beyond a core's cache, and their CPU
	uint64_t pad_ops_ns = 0;		// of pad_ns, the graph ops'
	uint64_t storage_ops = 0, storage_bytes = 0;	// reads from the device's storage
	uint64_t storage_ns = 0;		// the device's time for them
	uint64_t storage_cpu_ns = 0;		// this thread's CPU in them (not padded)
};

// One op of a graph run op by op, as it was charged (pad-bench --ops)
struct OpTrace {
	int op = 0;				// ggml_op
	std::string name;			// the tensor's
	bool product = false;			// a product reading weights
	bool big = false;			// its data counted as beyond a core's cache
	uint64_t bytes = 0;			// what it reads: a product its weights, another op what it touches
	uint64_t cpu = 0, wall = 0, over = 0;	// on the host; over: of cpu, running an op alone
	uint64_t device = 0;			// the device's time charged for it
	uint64_t moved = 0;			// the meter's bytes over the op (0 without a meter)
};

// Between two ops of a graph, the step computing it may let the CPU go to another state's step and take it
// again (model/runner.h's Turn): wanted asks whether it is to (cheap: asked after every op), give does it.
struct Between {
	virtual bool wanted() = 0;
	virtual void give() = 0;
};

struct CpuPad {
	Device dev;			// the device: the plan's (none: the host's own speed, no storage time)
	bool settle_spin = false;	// slept, but settle() spins until the work is due (to tell the
					// thread being idle from the rest)
	PadCounts n;			// since the caller last cleared them
	std::vector<OpTrace> *trace = nullptr;	// each op computed with the CPU emulated appended, if set
	std::function<uint64_t()> meter;	// a count of bytes moved to and from memory, read around each op
						// for the trace, if set (resctrl's mbm_total_bytes)

	explicit CpuPad(const Weights &w);
	~CpuPad();
	CpuPad(const CpuPad &) = delete;
	CpuPad &operator=(const CpuPad &) = delete;

	bool on() const { return dev.padded(); }
	// The device's time for an op (slept): as long as its slowest resource, its compute (the host's CPU less
	// over, the cost of running an op alone, times 1 + factor) or reading cold bytes from its memory at gbs;
	// and over
	static uint64_t roofline(uint64_t cpu, uint64_t over, uint64_t cold, double factor, double gbs);
	// whole, or op by op with padding; between ops, between's (if any). Whole, between is asked from ggml's
	// abort callback on be, which is set for the compute (a CPU backend of one thread: ggml calls it after
	// each op and the other threads would wait in a barrier meanwhile), and never aborts. An op that reads a
	// file mapping (weights mapped, model-check's mmap mode) would pad its page faults, the kernel reading the
	// file, as compute: with the CPU emulated, none may (it dies)
	void compute(ggml_backend_t be, ggml_cgraph *gf, Between *between = nullptr);
	void point();			// pads this thread's CPU work since the last point or graph (sw)
	// A read of ops pieces of the device's storage, bytes in all, done on this thread since the last point,
	// in host_ns of wall clock: its CPU is not padded, and the device waits dev.storage for it: spun, what is
	// left of that after host_ns is spun; slept, added to when the work is due; the CPU not emulated, slept
	// now. Call point() before the read.
	void storage(uint64_t ops, uint64_t bytes, uint64_t host_ns);
	// The CPU since the last point was work on bytes of memory outside a graph (a state saved or loaded: what
	// it reads and writes): padded as an op on them (sw), the bytes beyond a core's cache at the device's
	// bandwidth
	void work(uint64_t bytes);
	void resume();			// another thread ran meanwhile (a step that waited at an all-reduce goes
					// on; the Runner, and so this, is shared by its requests' threads):
					// this thread's CPU counts from now, and slept, the work is due from now
	uint64_t settle();		// slept: waits until the work so far is due (before its result goes
					// out); the ns it waited

private:
	std::unordered_set<const ggml_tensor *> weights;	// products reading them are memory bound
	bool mapped = false;			// some of them are in a file mapping
	uint64_t mark = 0;			// this thread's CPU time at the last point
	uint64_t due = 0;			// slept: when the work so far would be done on the device
	uint64_t op_overhead = UINT64_MAX;	// CPU of running one op alone, beyond the op (least seen)
	ggml_context *one_ctx = nullptr;	// a graph of one op
	ggml_cgraph *one = nullptr;
	void add(uint64_t ns);			// padding: spun now, or added to when the work is due
	// work of cpu ns (over of it the cost of running an op alone), cold of its bytes read from the device's
	// memory, padded at factor (slept: the roofline added to when the work is due): returns the padding
	uint64_t slept(uint64_t cpu, uint64_t over, uint64_t cold, double factor);
	// spun: work of cpu ns (over as above; wall ns of wall clock) on bytes of memory, padded at factor
	// less the time its data beyond the cache takes under the cap: returns the padding
	uint64_t spun(uint64_t cpu, uint64_t wall, uint64_t over, uint64_t bytes, double factor);
	static uint64_t weight_bytes(const ggml_tensor *t);	// what a product reading weights reads
	static size_t touched(const ggml_tensor *t);		// what another op reads and writes
};
