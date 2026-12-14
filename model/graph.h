// The pieces of the model's graph on ggml (llama.cpp src/models/qwen4exp.cpp at dd3417b): the
// hyper-connection mixing, Gated DeltaNet, QSA with its indexer, the router and the experts, the
// PLE layer and the output head, and the host-side inputs they read. Runner (runner.h) puts them
// together into a step's graphs.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "ggml.h"
#include "model/model.h"

// QSA's inputs for one step, shared by a graph's QSA layers. One sequence, cell i = position i,
// blocks of kpool cells in order; docs/compute.md (Long context) says what llama.cpp computes.
struct QsaIn {
	ggml_tensor *k_idxs = nullptr;		// I64 [T]: the cells of this step's tokens
	ggml_tensor *new_cells = nullptr;	// I32 [kpool * n_new]: members of the blocks this step completes
	ggml_tensor *new_rows = nullptr;	// I64 [n_new]: their block numbers
	ggml_tensor *new_pos = nullptr;		// I32 [4 * n_new]: rope position of each, its first member, in all 4 sections
	ggml_tensor *pool_ids = nullptr;	// I32 [n_pool]: the blocks to score, in order; padding reads block 0
	ggml_tensor *pool_mask = nullptr;	// F16 [n_pool, T]: 0 where a block lies wholly at or before the token
	ggml_tensor *pool_idxs = nullptr;	// I32 [kpool, n_pool]: each block's cells, n_kv for padding
	ggml_tensor *tail_idxs = nullptr;	// I32 [kpool - 1, T]: the token's incomplete block back from it, n_kv for none
	int n_pool = 0, n_new = 0, n_top = 0;
	std::vector<int64_t> k_idxs_v, new_rows_v;
	std::vector<int32_t> new_cells_v, new_pos_v, pool_ids_v, pool_idxs_v, tail_idxs_v;
	std::vector<ggml_fp16_t> pool_mask_v;

	struct Shape {
		int n_pool, n_new, n_top;
	};
	static Shape shape(const Hparams &hp, int n_past, int T);	// what the step's inputs look like

	// the inputs in ctx for a step's shape, and their values (fill: again, for a step of the same
	// shape, as a graph built once is run again)
	void build(ggml_context *ctx, const Hparams &hp, int n_past, int T, int n_kv);
	void fill(const Hparams &hp, int n_past, int T, int n_kv);

	void set() const;
};
// Builds the model's ops into ctx for T tokens. hp: the hyper-parameters with this node's share of
// the heads. probes: where probe() keeps named tensors for checking (null: off).
struct G {
	ggml_context *ctx;
	const Hparams &hp;
	int T;
	std::vector<std::pair<std::string, ggml_tensor *>> *probes;

	// keep t for checking under llama.cpp's name for it ("<name>-<il>" inside a layer); free when off.
	// A view gets a copy of its own: its memory is its source's, which the allocator may reuse once
	// the source's last reader is done, whatever flags the view carries. The copies are added to
	// the graph at the end (Runner::step), so the computation itself does not change.
	ggml_tensor *probe(ggml_tensor *t, const char *name, int il = -1);

	ggml_tensor *norm(ggml_tensor *x, ggml_tensor *w);

	// RMSNorm over one hc stream, then the [n_embd, hc] gamma (stored flat)
	ggml_tensor *grouped_norm(ggml_tensor *x, ggml_tensor *w);

	struct Mix {
		ggml_tensor *cur, *inject;
	};

	// hyper-connection pre-mix: [n_embd, hc, T] -> mixed [n_embd, T] and scatter weights [hc, T], in three steps
	// (hc_norm, hc_down, hc_up), which a split layer runs with an all-reduce between the last two.
	// fused: the sigmoid gate and the stream mean as one op, as llama.cpp does inside the layers.
	// probe_il: probe hc_norm/hc_gate/hc_mixed of layer probe_il. Only the FFN mix is probed:
	// llama.cpp gives both mixes of a layer the same names and dump-ref keeps the second one.
	Mix hc_mix(ggml_tensor *x, ggml_tensor *w_norm, ggml_tensor *w_down, ggml_tensor *w_up, bool has_inject, bool fused,
		   int probe_il = -1);
	// every stream normed: [hc x n_embd, T]
	ggml_tensor *hc_norm(ggml_tensor *x, ggml_tensor *w_norm, int probe_il = -1);
	// the mix's projection down, scaled 1/hc: [hc_lr + hc, T] (with inject, else hc_lr). w_down with the inputs
	// of a share of n_embd in each stream (split_cut: n = its inputs / hc), from share_lo: the projection of that
	// share's inputs, a partial sum of the whole's
	ggml_tensor *hc_down(ggml_tensor *xn, ggml_tensor *w_down, int64_t share_lo = 0);
	// the mix of the projection li: w_up with the rows of a share of n_embd in each stream (split_cut: n = its rows
	// / hc), from share_lo: mixed is that share [n, T], each of its numbers as the whole mix's (fused only)
	Mix hc_up(ggml_tensor *xn, ggml_tensor *li, ggml_tensor *w_up, bool has_inject, bool fused, int probe_il = -1,
		  int64_t share_lo = 0);

	// res + block * 2*sigmoid(inject), every stream with its own weight (one fused op)
	ggml_tensor *hc_combine(ggml_tensor *res, ggml_tensor *block, ggml_tensor *inject);

	struct Route {
		ggml_tensor *sel, *wts;		// I32 [n_used, T]: the experts in order; F32 [1, n_used, T]: their weights
	};

	// the router: every token's n_used experts and their normalized weights, of the input x or of its logits
	// [n_expert, T] (the router's product, summed over the nodes of a split layer)
	Route route(const LayerW &l, ggml_tensor *x, int il);
	Route route_logits(ggml_tensor *logits, int il);

	// the routed experts: ids [n, T] of the stacked experts held, weights [1, n, T]; their weighted
	// outputs added in order
	ggml_tensor *experts(const LayerW &l, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *wts, int il);

	// the shared expert (this node's rows of it if split), gated
	ggml_tensor *shared(const LayerW &l, ggml_tensor *x, int il);

	ggml_tensor *ffn(const LayerW &l, ggml_tensor *x, int il);

	ggml_tensor *l2norm(ggml_tensor *x);

	// [state_cols, C] history + this step's [C, T] (as x, possibly a view) -> [state_cols + T, C];
	// the last state_cols columns go back into the state
	ggml_tensor *with_history(ggml_tensor *state, ggml_tensor *x3, std::vector<ggml_tensor *> &stores);

	// Gated DeltaNet in two halves: the projections give the conv's input qkv3 [qkv, T, 1], z, the
	// decay g and beta [1, Hv, T, 1]; the recurrence takes qkv3, g and beta, updates the conv history
	// and the state, and gives the output [S, Hv, T, 1].
	struct DeltaIn {
		ggml_tensor *qkv3, *z, *g, *beta;
	};
	DeltaIn deltanet_in(const LayerW &l, ggml_tensor *x, int il);
	ggml_tensor *deltanet_recur(const LayerW &l, State &st, int il, ggml_tensor *qkv3, ggml_tensor *g, ggml_tensor *beta,
				    std::vector<ggml_tensor *> &stores);
	ggml_tensor *deltanet(const LayerW &l, State &st, int il, ggml_tensor *x, std::vector<ggml_tensor *> &stores);

	ggml_tensor *rope(ggml_tensor *x, ggml_tensor *pos);

	// QSA's selection as a mask over the n_kv cells attention reads: the indexer scores every
	// block of kpool cells wholly at or before the token with a pooled key, the top qsa_budget /
	// kpool blocks and the token's incomplete block stay (0), the rest is -inf. The raw keys and the
	// pooled keys are kept in f16, as in llama.cpp's indexer cache.
	ggml_tensor *qsa_mask(ggml_cgraph *gf, const LayerW &l, State &st, int il, ggml_tensor *x, ggml_tensor *pos,
			      const QsaIn &qi, int n_kv);

	// QSA (or, for a layer without an indexer, causal attention with `mask`) over n_kv cells; this
	// step's keys and values go to the cells kv_idx (I64 [T]) holds, so that the graph does not
	// depend on the position and can be run again
	ggml_tensor *attention(ggml_cgraph *gf, const LayerW &l, State &st, int il, ggml_tensor *x, ggml_tensor *pos,
			       ggml_tensor *mask, ggml_tensor *kv_idx, int n_kv, const QsaIn &qi);

	// the PLE layer on res, its n-gram table's rows emb [ple_dim * ple_heads, T] (tables.h)
	ggml_tensor *ple(const LayerW &l, State &st, ggml_tensor *emb, ggml_tensor *res, std::vector<ggml_tensor *> &stores);
	// ... split: of a share of n_embd from share_lo (split_cut: ple_value's rows of it, ple_key's rows of it in each
	// stream), the value's share [n, T] and per stream the key's sums over the share [2 hc, T]: its squares (hc), then
	// its products with the key's norm weight and the query (hc). Summed over the shares they give the score
	// (ple_score): the key's RMS norm and its product with the query are of the whole stream, a sum's scale
	struct PlePart {
		ggml_tensor *value, *sums;
	};
	PlePart ple_part(const LayerW &l, ggml_tensor *emb, ggml_tensor *res, int64_t share_lo);
	// the score [1, hc, T] of the key's sums over the whole stream [2 hc, T] (a view may do)
	ggml_tensor *ple_score(ggml_tensor *sums);
	// the rest of the PLE layer on res, of the value [n_embd, T] and the score s [1, hc, T]: the gate, the history's
	// convolution, the residual added
	ggml_tensor *ple_rest(const LayerW &l, State &st, ggml_tensor *value, ggml_tensor *s, ggml_tensor *res,
			      std::vector<ggml_tensor *> &stores);
	// its convolution, depthwise and dilated (ple_ngram), of padded [hist + T, hc_dim] (each channel's history,
	// then its T new values) by the kernel w [ple_conv_k, hc_dim] (BF16): [hc_dim, T], one op of its own with the
	// bits of llama.cpp's im2col and BF16 product (graph.cpp, ple_conv_rows)
	ggml_tensor *ple_conv(ggml_tensor *padded, ggml_tensor *w);
};
// The output head in two: its input, the head's mix of the hidden state res [n_embd, hc, T] (the last
// layer's node: Model::has_head_mix), [n_embd, T] of every position or [n_embd, 1] of the last one (the head
// is per token, so taking the last position first gives the same numbers); and this node's rows of it on
// that input [n_embd, T]: their logits [rows, T]. Every shard holds rows (head_rows) and computes them on
// the last stage's input.
ggml_tensor *head_input_graph(G &g, const Model &m, ggml_tensor *res, bool all_positions);
ggml_tensor *head_rows_graph(G &g, const Model &m, ggml_tensor *input);

// PLE n-gram rows of the T tokens just appended to toks, as llama.cpp computes them: a token's context is
// itself and the ple_ngram - 1 tokens before it (cut at an EOS before it or at the start: EOS from there
// on); for each n from 2 to ple_ngram, mixed = ctx[0] * mult[0] ^ ... ^ ctx[n - 1] * mult[n - 1], and each
// of that n's ple_per_gram heads h reads row mixed % vocab[h] + off[h]
void ple_rows(const Hparams &hp, const std::vector<int32_t> &toks, int T, std::vector<int32_t> &rows);

// The cells attention reads: llama.cpp pads them to 256, and from 512 on a decode step splits them
// over the threads, so the count must be the same
int kv_cells(const State &st, int n_end);

// RoPE positions of T tokens from n_past, in the 4 sections (the last one 0, as llama.cpp's text)
std::vector<int32_t> rope_positions(int n_past, int T);

// the causal mask [n_kv, T]: an attention layer without an indexer reads it
std::vector<ggml_fp16_t> causal_mask(int n_past, int T, int n_kv);
