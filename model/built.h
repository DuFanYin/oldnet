// A step's graph with what it takes and gives: Runner (runner.cpp) builds and runs them, GraphCache
// (graph_cache.h) keeps those to be run again.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model/graph.h"

// The host data a graph's inputs take, by kind; a graph has the kinds it uses.
// IN_EMBD, IN_PLE: the tables' rows the step reads (tables.h), as floats
enum In { IN_EMBD, IN_HIDDEN, IN_CUR, IN_PLE, IN_POS, IN_MASK, IN_KV_IDX, IN_LID, IN_LW, IN_N };

// What split layers carry from one graph to the next: the residual stream [n_embd, hc, T], the
// mixer's weights [hc, T] and the FFN's [hc, T] (the FFN's input comes summed, through the host).
enum Carried { C_RES, C_INJ, C_FINJ, C_N };

struct Inputs {
	const void *data[IN_N] = {};
	int T = 0, n_past = 0, n_kv = 0;	// for QSA's inputs
};

// A graph with what it takes and gives: built for one step (in the Runner's scratch: its metadata in
// the scratch's memory, its tensors in the scratch's buffer), or kept with metadata and a buffer of its
// own, so that its tensors stay where they are. A kept graph is placed by the scratch's allocator and
// then moved to its buffer (Runner::graph), which is the allocator's plan for it: it keeps no allocator,
// so what it holds is its metadata and that buffer (bytes), what the cache counts and the budget charges.
struct Built {
	std::vector<uint8_t> mem;	// a kept graph's metadata
	ggml_context *ctx = nullptr;
	ggml_cgraph *gf = nullptr;
	ggml_backend_buffer_t buf = nullptr;	// a kept graph's tensors
	size_t bytes = 0;		// a kept graph's metadata and buffer
	bool ran = false;		// run before: its QSA inputs hold an earlier step's values
	ggml_tensor *in[IN_N] = {};
	ggml_tensor *carried[C_N] = {};	// a kept graph's values for the next graphs, in its buffer
	std::vector<ggml_tensor *> outs, stores;
	std::vector<std::pair<std::string, ggml_tensor *>> named;	// probes (G::probe)
	QsaIn qi;
	bool has_qi = false;

	Built() = default;
	Built(const Built &) = delete;
	Built &operator=(const Built &) = delete;
	~Built()
	{
		if (buf)
			ggml_backend_buffer_free(buf);
		if (ctx)
			ggml_free(ctx);
	}
};

// What a builder uses: the ops (g), and inputs, outputs and writes at the end, recorded in b.
struct Builder {
	Built &b;
	G g;
	const Hparams &hp;
	int T;

	// the graph's input of kind k: made at its first use, shared after (the positions, the cells
	// and the mask by every attention layer of the graph)
	ggml_tensor *in(In k, ggml_type t, int64_t n0, int64_t n1 = 1, int64_t n2 = 1)
	{
		if (!b.in[k]) {
			b.in[k] = ggml_new_tensor_3d(b.ctx, t, n0, n1, n2);
			ggml_set_input(b.in[k]);
		}
		return b.in[k];
	}

	// an output to read back; a view gets a copy (the allocator does not keep a view's source)
	ggml_tensor *out(ggml_tensor *t)
	{
		if (t->view_src)
			t = ggml_cont(b.ctx, t);
		ggml_set_output(t);
		b.outs.push_back(t);
		return t;
	}

	// t into dst (a carried value) when the graph has computed everything else
	void store(ggml_tensor *t, ggml_tensor *dst) { b.stores.push_back(ggml_cpy(b.ctx, t, dst)); }

	const QsaIn &qsa(int n_past, int n_kv)
	{
		if (!b.has_qi)
			b.qi.build(b.ctx, hp, n_past, T, n_kv);
		b.has_qi = true;
		return b.qi;
	}
};
