// Emulating a slower CPU (the design notes): wall time added per ns of this thread's
// CPU, for graph ops other than the products reading weights (ops) and for the rest of its work,
// building graphs and handling results (sw). With either set, graphs run op by op, the same ops in
// the same order: the same numbers.
//
// Spun (the default): the padding is spun after each op and at each point, and the products reading
// weights take what the node's bandwidth cap (resctrl) makes them take; the node's thread is busy
// all the time. Slept (the design notes): the node computes at the host's speed and adds up
// when the work would be done on the device (the products reading weights: the bytes they read / bw);
// settle() sleeps until then, before what it computed goes out. Its thread is free meanwhile.
#pragma once
#include <cstdint>
#include <unordered_set>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/weights.h"

struct PadCounts {
	uint64_t mem_ns = 0, pad_ns = 0;	// memory bound (products reading weights, ops on data beyond
						// the cache); padding added
	uint64_t mm_bytes = 0;			// slept: bytes the products reading weights read
	uint64_t slept_ns = 0, late_ns = 0;	// slept: ns slept; ns woken after the work was due
	uint64_t big_ops = 0, big_cpu_ns = 0;	// ops on data beyond a core's cache, and their CPU
	uint64_t pad_ops_ns = 0;		// of pad_ns, the graph ops'
};

// Between two ops of a graph, the step computing it may let the CPU go to another state's step and take it
// again (model/runner.h's Turn): wanted asks whether it is to (cheap: asked after every op), give does it.
struct Between {
	virtual bool wanted() = 0;
	virtual void give() = 0;
};

struct CpuPad {
	double ops = 0, sw = 0;
	double bw = 0;			// the node's memory bandwidth, bytes per wall-clock ns: ops on data
					// beyond a core's cache spend bytes / bw on memory, not padded
	bool sleep = false;		// slept rather than spun
	bool settle_spin = false;	// slept, but settle() spins until the work is due (to tell the
					// thread being idle from the rest)
	PadCounts n;			// since the caller last cleared them

	explicit CpuPad(const Weights &w);
	~CpuPad();
	CpuPad(const CpuPad &) = delete;
	CpuPad &operator=(const CpuPad &) = delete;

	bool on() const { return ops > 0 || sw > 0; }
	// whole, or op by op with padding; between ops, between's (if any). Whole, between is asked from ggml's
	// abort callback on be, which is set for the compute (a CPU backend of one thread: ggml calls it after
	// each op and the other threads would wait in a barrier meanwhile), and never aborts
	void compute(ggml_backend_t be, ggml_cgraph *gf, Between *between = nullptr);
	void point();			// pads this thread's CPU work since the last point or graph (sw)
	void resume();			// another thread ran meanwhile (a step that waited at an all-reduce goes
					// on; the Runner, and so this, is shared by its requests' threads):
					// this thread's CPU counts from now, and slept, the work is due from now
	uint64_t settle();		// slept: waits until the work so far is due (before its result goes
					// out); the ns it waited

private:
	std::unordered_set<const ggml_tensor *> weights;	// products reading them are memory bound
	uint64_t mark = 0;			// this thread's CPU time at the last point
	uint64_t due = 0;			// slept: when the work so far would be done on the device
	uint64_t op_overhead = UINT64_MAX;	// CPU of running one op alone, beyond the op (least seen)
	ggml_context *one_ctx = nullptr;	// a graph of one op
	ggml_cgraph *one = nullptr;
	void add(uint64_t ns);			// padding: spun now, or added to when the work is due
	static uint64_t weight_bytes(const ggml_tensor *t);	// what a product reading weights reads
	static size_t touched(const ggml_tensor *t);		// what another op reads and writes
};
