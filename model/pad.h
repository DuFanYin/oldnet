// Emulating a slower CPU (the design notes): wall time added per ns of this thread's
// CPU, for graph ops other than the products reading weights (ops) and for the rest of its work,
// building graphs and handling results (sw). With either set, graphs run op by op, the same ops in
// the same order: the same numbers.
#pragma once
#include <cstdint>
#include <unordered_set>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/weights.h"

struct CpuPad {
	double ops = 0, sw = 0;
	double bw = 0;			// the node's memory bandwidth, bytes per wall-clock ns: ops on data
					// beyond a core's cache spend bytes / bw on memory, not padded
	uint64_t mem_ns = 0, pad_ns = 0;	// since the caller last cleared them: memory bound (products
						// reading weights, ops on data beyond the cache); padding added

	explicit CpuPad(const Weights &w);
	~CpuPad();
	CpuPad(const CpuPad &) = delete;
	CpuPad &operator=(const CpuPad &) = delete;

	bool on() const { return ops > 0 || sw > 0; }
	void compute(ggml_backend_t be, ggml_cgraph *gf);	// whole, or op by op with padding
	void point();			// pads this thread's CPU work since the last point or graph (sw)
	void resume() { mark = 0; }	// another thread ran meanwhile: what comes before the next point
					// is not padded (a step that waited at an all-reduce goes on)

private:
	std::unordered_set<const ggml_tensor *> weights;	// products reading them are memory bound
	uint64_t mark = 0;			// this thread's CPU time at the last point
	uint64_t op_overhead = UINT64_MAX;	// CPU of running one op alone, beyond the op (least seen)
	ggml_context *one_ctx = nullptr;	// a graph of one op
	ggml_cgraph *one = nullptr;
};
