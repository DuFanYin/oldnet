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
#include "model/step/graph.h"

namespace model {

// The host data a graph's inputs take, by kind; a graph has the kinds it uses.
// in_embd, in_ple: the tables' rows the step reads (tables.h), as floats
enum InputKind { in_embd, in_hidden, in_cur, in_ple, in_pos, in_mask, in_kv_idx, in_lid, in_lw, in_n };

// What split layers carry from one graph to the next: the residual stream [n_embd, hc, T], the
// mixer's weights [hc, T] and the FFN's [hc, T] (the FFN's input comes summed, through the host).
enum CarriedKind { c_res, c_inj, c_finj, c_n };

struct GraphInputs {
	const void *data[in_n] = {};
	int T = 0, n_past = 0, n_kv = 0;  // for QSA's inputs
};

// A graph with what it takes and gives: built for one step (in the Runner's scratch: its metadata in
// the scratch's memory, its tensors in the scratch's buffer), or kept with metadata and a buffer of its
// own, so that its tensors stay where they are. A kept graph is placed by the scratch's allocator and
// then moved to its buffer (Runner::take_graph), which is the allocator's plan for it: it keeps no allocator,
// so what it holds is its metadata and that buffer (bytes), what the cache counts and the budget charges.
struct BuiltGraph {
	std::vector<uint8_t> mem;  // a kept graph's metadata
	ggml_context *ctx = nullptr;
	ggml_cgraph *gf = nullptr;
	ggml_backend_buffer_t buf = nullptr;  // a kept graph's tensors
	size_t bytes = 0;                     // a kept graph's metadata and buffer
	bool ran = false;                     // run before: its QSA inputs hold an earlier step's values
	ggml_tensor *in[in_n] = {};
	ggml_tensor *carried[c_n] = {};  // a kept graph's values for the next graphs, in its buffer
	std::vector<ggml_tensor *> outs, stores;
	std::vector<std::pair<std::string, ggml_tensor *>> named;  // probes (ModelOps::probe)
	QsaInputs qi;
	bool has_qi = false;

	BuiltGraph() = default;
	BuiltGraph(const BuiltGraph &) = delete;
	BuiltGraph &operator=(const BuiltGraph &) = delete;
	~BuiltGraph()
	{
		if (buf)
			ggml_backend_buffer_free(buf);
		if (ctx)
			ggml_free(ctx);
	}
};

// What a builder uses: the ops (g), and the graph's inputs, outputs, writes at the end and carried values, recorded in
// b.
struct GraphBuilder {
	BuiltGraph &b;
	ModelOps g;
	const Hparams &hp;
	int T;
	// The values carried from the graphs before it (CarriedKind), where they are: from[k], a kept graph's output or
	// a CarryBuffer's tensor (a step that keeps no graphs carries them in a buffer of its own: Runner). kept: this
	// graph is built to be kept, so what it carries on stays in its buffer, an output the next graphs read.
	ggml_tensor *const *from = nullptr;
	bool kept = false;

	// the graph's input of kind k: made at its first use, shared after (the positions, the cells
	// and the mask by every attention layer of the graph)
	ggml_tensor *in(InputKind k, ggml_type t, int64_t n0, int64_t n1 = 1, int64_t n2 = 1)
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

	// what the graph reads of carried value k: in a kept graph, a tensor of its own with from[k]'s data and no
	// sources (a tensor with sources would bring the graph that computed it along); else from[k], the CarryBuffer's
	ggml_tensor *carried(CarriedKind k)
	{
		if (!kept)
			return from[k];
		ggml_tensor *a = ggml_new_tensor(b.ctx, from[k]->type, GGML_MAX_DIMS, from[k]->ne);
		a->data = from[k]->data;
		a->buffer = from[k]->buffer;
		return a;
	}
	// t carried on as value k: into the CarryBuffer at the graph's end, or in a kept graph an output the next
	// graphs read
	void carry(CarriedKind k, ggml_tensor *t)
	{
		if (!kept) {
			store(t, from[k]);
			return;
		}
		if (t->view_src)
			t = ggml_cont(b.ctx, t);
		ggml_set_output(t);
		b.stores.push_back(t);  // computed with the rest; the next graphs read it
		b.carried[k] = t;
	}

	const QsaInputs &qsa(int n_past, int n_kv)
	{
		if (!b.has_qi)
			b.qi.build(b.ctx, hp, n_past, T, n_kv);
		b.has_qi = true;
		return b.qi;
	}
};

}  // namespace model
