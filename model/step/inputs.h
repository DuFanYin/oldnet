// The inputs a step's graphs read that are made on the host, for each step (model/run/runner.cpp): its tokens' rope
// positions, the cells attention reads and its causal mask, QSA's inputs, the rows each table is read at, and this
// node's experts of the router's choice. The ops (graph.h) take them as the graph's inputs.
#pragma once
#include <cstdint>
#include <vector>

#include "ggml.h"
#include "model/kv_cache.h"
#include "model/tables.h"

namespace model {

// QSA's inputs for one step, shared by a graph's QSA layers. One sequence, cell i = position i,
// blocks of kpool cells in order; docs/compute.md (Long context) says what llama.cpp computes.
struct QsaInputs {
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

	struct InputShape {
		int n_pool, n_new, n_top;
	};
	static InputShape shape(const Hparams &hp, int n_past, int T);	// what the step's inputs look like

	// the inputs in ctx for a step's shape, and their values (fill: again, for a step of the same
	// shape, as a graph built once is run again)
	void build(ggml_context *ctx, const Hparams &hp, int n_past, int T, int n_kv);
	void fill(const Hparams &hp, int n_past, int T, int n_kv);

	void set() const;
};

// PLE n-gram rows of the T tokens just appended to toks, as llama.cpp computes them: a token's context is
// itself and the ple_ngram - 1 tokens before it (cut at an EOS before it or at the start: EOS from there
// on); for each n from 2 to ple_ngram, mixed = ctx[0] * mult[0] ^ ... ^ ctx[n - 1] * mult[n - 1], and each
// of that n's ple_per_gram heads h reads row mixed % vocab[h] + off[h]
void ple_rows(const Hparams &hp, const std::vector<int32_t> &toks, int T, std::vector<int32_t> &rows);

// The cells attention reads: llama.cpp pads them to 256, and from 512 on a decode step splits them
// over the threads, so the count must be the same
int kv_cells(const KvCache &kv, int n_end);

// RoPE positions of T tokens from n_past, in the 4 sections (the last one 0, as llama.cpp's text)
std::vector<int32_t> rope_positions(int n_past, int T);

// the causal mask [n_kv, T]: an attention layer without an indexer reads it
std::vector<ggml_fp16_t> causal_mask(int n_past, int T, int n_kv);

// The rows each table is read at in a step of T tokens, the tokens just appended to toks: the tokens
// for the embeddings, their n-grams for the PLE table (ple_rows)
struct StepRows {
	std::vector<int32_t> ids[tab_n];
};
void step_rows(const Hparams &hp, const TableInfo tables[tab_n], const std::vector<int32_t> &toks, int T,
	       StepRows &out);
// A step's rows as one buffer, as they are stored (what a node that holds the tables gives one that does not): of each
// table there, in order, its rows at ids.ids[t] one after another. Their bytes, of T tokens (a row a token of the
// embeddings, ple_heads of the PLE table); and read of the model's files (FileRows::read: a bad row throws)
size_t step_rows_bytes(const Hparams &hp, const TableInfo tables[tab_n], int T);
void read_step_rows(FileRows &f, const TableInfo tables[tab_n], const StepRows &ids, std::vector<char> &out);

// This node's experts (h's) of every token, of the router's choice (sel, wts: U a token), in the token's order: ids
// among the node's [mx, T] and weights [1, mx, T], the experts' graph's inputs (in_lid, in_lw), mx the most any token
// has. The rest are padding, with weight 0, which adds nothing: experts the token does not use (a token's ids must
// differ) that other tokens of the step do, so that the products read no expert for the padding alone. There are
// enough: the token with mx uses mx of them. Returns mx.
int local_experts(const ModelShard &h, int U, int T, const std::vector<int32_t> &sel, const std::vector<float> &wts,
		  std::vector<int32_t> &lid, std::vector<float> &lw);

}	// namespace model
