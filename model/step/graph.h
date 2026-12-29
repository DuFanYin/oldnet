// The model's ops on ggml (llama.cpp src/models/qwen4exp.cpp at dd3417b): the hyper-connection
// mixing, Gated DeltaNet, QSA with its indexer, the router and the experts, the PLE layer and the
// output head, on the inputs a step makes on the host (inputs.h). subgraph.h puts them together
// into the graph of each subgraph of a stage's plan (model/step/stage_plan.h), which the Runner (model/run/runner.h)
// runs.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "ggml.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/step/inputs.h"

namespace model {

// Builds the model's ops into ctx for T tokens. hp: the hyper-parameters with this node's share of
// the heads. watched_tensors: where watch() keeps named tensors for checking (null: off).
struct ModelOps {
	ggml_context *ctx;
	const ShardHparams &hp;
	int T;
	std::vector<std::pair<std::string, ggml_tensor *>> *watched_tensors;

	// keep t for checking under llama.cpp's name for it ("<name>-<il>" inside a layer); free when off.
	// A view gets a copy of its own: its memory is its source's, which the allocator may reuse once
	// the source's last reader is done, whatever flags the view carries. The copies are added to
	// the graph at the end (Runner::build_graph), so the computation itself does not change.
	ggml_tensor *watch(ggml_tensor *t, const char *name, int il = -1);

	ggml_tensor *norm(ggml_tensor *x, ggml_tensor *w);

	// RMSNorm over one hc stream, then the [n_embd, hc] gamma (stored flat)
	ggml_tensor *grouped_norm(ggml_tensor *x, ggml_tensor *w);

	struct Mix {
		ggml_tensor *cur, *inject;
	};

	// hyper-connection pre-mix of a layer: [n_embd, hc, T] -> mixed [n_embd, T] and scatter weights [hc, T], in
	// three steps (hc_norm, hc_down, hc_up), which a split layer runs with an all-reduce between the last two.
	// watched_il: watch hc_norm/hc_gate/hc_mixed of layer watched_il. Only the FFN mix is watched:
	// llama.cpp gives both mixes of a layer the same names and dump-ref keeps the second one.
	Mix hc_mix(ggml_tensor *x, ggml_tensor *w_norm, ggml_tensor *w_down, ggml_tensor *w_up, int watched_il = -1);
	// The head's mix, [n_embd, T]: it has no inject, and llama.cpp makes its gate and the streams' mean of ops of
	// their own, where a layer's are one op.
	ggml_tensor *hc_head_mix(ggml_tensor *x, ggml_tensor *w_norm, ggml_tensor *w_down, ggml_tensor *w_up);
	// every stream normed: [hc x n_embd, T]
	ggml_tensor *hc_norm(ggml_tensor *x, ggml_tensor *w_norm, int watched_il = -1);
	// the mix's projection down, scaled 1/hc: [hc_lr + hc, T] (the head's: hc_lr). w_down with the inputs
	// of a share of n_embd in each stream (split_ranges: n = its inputs / hc), from share_lo: the projection of
	// that share's inputs, a partial sum of the whole's
	ggml_tensor *hc_down(ggml_tensor *xn, ggml_tensor *w_down, int64_t share_lo = 0);
	// the mix of the projection li: w_up with the rows of a share of n_embd in each stream (split_ranges: n = its
	// rows / hc), from share_lo: mixed is that share [n, T], each of its numbers as the whole mix's
	Mix hc_up(ggml_tensor *xn, ggml_tensor *li, ggml_tensor *w_up, int64_t share_lo, int watched_il = -1);

	// res + block * 2*sigmoid(inject), every stream with its own weight (one fused op)
	ggml_tensor *hc_combine(ggml_tensor *res, ggml_tensor *block, ggml_tensor *inject);

	struct MoeRoute {
		ggml_tensor *sel, *wts;  // I32 [n_used, T]: the experts in order; F32 [1, n_used, T]: their weights
	};

	// the router: every token's n_used experts and their normalized weights, of its logits [n_expert, T] (the
	// router's product, summed over the nodes of a split layer)
	MoeRoute route_logits(ggml_tensor *logits, int il);

	// the routed experts: ids [n, T] of the stacked experts held, weights [1, n, T]; their weighted
	// outputs added in order
	ggml_tensor *experts(const LayerWeights &l, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *wts, int il);

	// the shared expert (this node's rows of it if split), gated
	ggml_tensor *shared(const LayerWeights &l, ggml_tensor *x, int il);

	ggml_tensor *l2norm(ggml_tensor *x);

	// [cols, C] history + this step's [C, T] (as x, possibly a view) -> [cols + T, C];
	// the last cols columns go back into the KV cache
	ggml_tensor *with_history(ggml_tensor *state, ggml_tensor *x3, std::vector<ggml_tensor *> &stores);

	// Gated DeltaNet in two halves: the projections give the conv's input qkv3 [qkv, T, 1], z, the
	// decay g and beta [1, Hv, T, 1]; the recurrence takes qkv3, g and beta, updates the conv history
	// and the KV cache, and gives the output [S, Hv, T, 1].
	struct DeltaNetInputs {
		ggml_tensor *qkv3, *z, *g, *beta;
	};
	DeltaNetInputs deltanet_in(const LayerWeights &l, ggml_tensor *x, int il);
	ggml_tensor *deltanet_recur(const LayerWeights &l, KvCache &kv, int il, ggml_tensor *qkv3, ggml_tensor *g,
		ggml_tensor *beta, std::vector<ggml_tensor *> &stores);
	ggml_tensor *deltanet(
		const LayerWeights &l, KvCache &kv, int il, ggml_tensor *x, std::vector<ggml_tensor *> &stores);

	ggml_tensor *rope(ggml_tensor *x, ggml_tensor *pos);

	// QSA's selection as a mask over the n_kv cells attention reads: the indexer scores every
	// block of kpool cells wholly at or before the token with a pooled key, the top qsa_budget /
	// kpool blocks and the token's incomplete block stay (0), the rest is -inf. The raw keys and the
	// pooled keys are kept in f16, as in llama.cpp's indexer cache.
	ggml_tensor *qsa_mask(ggml_cgraph *gf, const LayerWeights &l, KvCache &kv, int il, ggml_tensor *x,
		ggml_tensor *pos, const QsaInputs &qi, int n_kv);

	// QSA (or, for a layer without an indexer, causal attention with `mask`) over n_kv cells; this
	// step's keys and values go to the cells kv_idx (I64 [T]) holds, so that the graph does not
	// depend on the position and can be run again
	ggml_tensor *attention(ggml_cgraph *gf, const LayerWeights &l, KvCache &kv, int il, ggml_tensor *x,
		ggml_tensor *pos, ggml_tensor *mask, ggml_tensor *kv_idx, int n_kv, const QsaInputs &qi);

	// the PLE layer on res, its n-gram table's rows emb [ple_dim * ple_heads, T] (tables.h)
	ggml_tensor *ple(const LayerWeights &l, KvCache &kv, ggml_tensor *emb, ggml_tensor *res,
		std::vector<ggml_tensor *> &stores);
	// ... split: of a share of n_embd from share_lo (split_ranges: ple_value's rows of it, ple_key's rows of it in
	// each stream), the value's share [n, T] and per stream the key's sums over the share [2 hc, T]: its squares
	// (hc), then its products with the key's norm weight and the query (hc). Summed over the shares they give the
	// score (ple_score): the key's RMS norm and its product with the query are of the whole stream, a sum's scale
	struct PlePart {
		ggml_tensor *value, *sums;
	};
	PlePart ple_part(const LayerWeights &l, ggml_tensor *emb, ggml_tensor *res, int64_t share_lo);
	// the score [1, hc, T] of the key's sums over the whole stream [2 hc, T] (a view may do)
	ggml_tensor *ple_score(ggml_tensor *sums);
	// the rest of the PLE layer on res, of the value [n_embd, T] and the score s [1, hc, T]: the gate, the
	// history's convolution, the residual added
	ggml_tensor *ple_rest(const LayerWeights &l, KvCache &kv, ggml_tensor *value, ggml_tensor *s, ggml_tensor *res,
		std::vector<ggml_tensor *> &stores);
	// its convolution, depthwise and dilated (ple_ngram), of padded [hist + T, hc_dim] (each channel's history,
	// then its T new values) by the kernel w [ple_conv_k, hc_dim] (BF16): [hc_dim, T], one op of its own with the
	// bits of llama.cpp's im2col and BF16 product (unfused_kernels.h, ple_conv_rows)
	ggml_tensor *ple_conv(ggml_tensor *padded, ggml_tensor *w);
};
// The output head in two: its input, the head's mix of the hidden state res [n_embd, hc, T] (the last
// layer's node: ModelShard::has_head_mix), [n_embd, T] of every position or [n_embd, 1] of the last one (the head
// is per token, so taking the last position first gives the same numbers); and this node's rows of it on
// that input [n_embd, T]: their logits [rows, T]. Every shard holds rows (head_rows) and computes them on
// the last stage's input.
ggml_tensor *head_input_graph(ModelOps &g, const Model &m, ggml_tensor *res, bool all_positions);
ggml_tensor *head_rows_graph(ModelOps &g, const Model &m, ggml_tensor *input);

// Of an op of ours on ggml (GGML_OP_CUSTOM), which: "hc_post", "hc_pre" or "ple_conv"; else null
const char *custom_op_name(const ggml_tensor *t);

}  // namespace model
