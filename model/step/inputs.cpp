#include "model/step/inputs.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <vector>

namespace model {

QsaInputs::InputShape QsaInputs::shape(const Hparams &hp, int n_past, int T)
{
	const int kp = hp.kpool, n_blocks = (n_past + T) / kp;
	InputShape s;
	s.n_pool = std::max(64, (n_blocks + 1 + 63) / 64 * 64);	// llama.cpp's padding: at least one spare
	s.n_top = std::min(s.n_pool, hp.qsa_budget / kp);
	s.n_new = std::max(0, n_blocks - n_past / kp);		// blocks this step completes
	return s;
}

void QsaInputs::build(ggml_context *ctx, const Hparams &hp, int n_past, int T, int n_kv)
{
	const int kp = hp.kpool;
	const InputShape s = shape(hp, n_past, T);
	n_pool = s.n_pool;
	n_top = s.n_top;
	n_new = s.n_new;
	auto input = [&](ggml_type t, int64_t n0, int64_t n1 = 1) {
		ggml_tensor *x = n1 > 1 ? ggml_new_tensor_2d(ctx, t, n0, n1) : ggml_new_tensor_1d(ctx, t, n0);
		ggml_set_input(x);
		return x;
	};
	k_idxs = input(GGML_TYPE_I64, T);
	if (n_new > 0) {
		new_cells = input(GGML_TYPE_I32, kp * n_new);
		new_rows = input(GGML_TYPE_I64, n_new);
		new_pos = input(GGML_TYPE_I32, 4 * n_new);
	}
	pool_ids = input(GGML_TYPE_I32, n_pool);
	pool_idxs = input(GGML_TYPE_I32, kp, n_pool);
	pool_mask = input(GGML_TYPE_F16, n_pool, T);
	tail_idxs = input(GGML_TYPE_I32, kp - 1, T);
	fill(hp, n_past, T, n_kv);
}

void QsaInputs::fill(const Hparams &hp, int n_past, int T, int n_kv)
{
	const int kp = hp.kpool, n_end = n_past + T, n_blocks = n_end / kp, b_lo = n_past / kp;
	const InputShape s = shape(hp, n_past, T);
	if (s.n_pool != n_pool || s.n_new != n_new || s.n_top != n_top)
		throw std::logic_error(std::format("QSA inputs of another shape ({} {} {}, made for {} {} {})",
		                                   s.n_pool, s.n_new, s.n_top, n_pool, n_new, n_top));
	k_idxs_v.clear();
	new_rows_v.clear();
	new_cells_v.clear();
	pool_ids_v.clear();
	pool_idxs_v.clear();
	tail_idxs_v.clear();
	pool_mask_v.clear();
	for (int i = 0; i < T; i++)
		k_idxs_v.push_back(n_past + i);
	if (n_new > 0) {
		new_pos_v.assign(4 * n_new, 0);
		for (int j = 0; j < n_new; j++) {
			const int b = b_lo + j;
			for (int k = 0; k < kp; k++)
				new_cells_v.push_back(kp * b + k);
			new_rows_v.push_back(b);
			for (int sct = 0; sct < 4; sct++)
				new_pos_v[sct * n_new + j] = kp * b;
		}
	}
	for (int b = 0; b < n_pool; b++) {
		pool_ids_v.push_back(b < n_blocks ? b : 0);
		for (int k = 0; k < kp; k++)
			pool_idxs_v.push_back(b < n_blocks ? kp * b + k : n_kv);
	}
	const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
	for (int t = 0; t < T; t++) {
		const int p = n_past + t, nv = std::min(n_blocks, (p + 1) / kp), n_tail = (p + 1) % kp;
		for (int b = 0; b < n_pool; b++)
			pool_mask_v.push_back(b < nv ? zero : ninf);
		for (int k = 0; k < kp - 1; k++)
			tail_idxs_v.push_back(k < n_tail ? p - k : n_kv);
	}
}

void QsaInputs::set() const
{
	auto put = [](ggml_tensor *t, const void *data, size_t n) {
		if (t && t->buffer)
			ggml_backend_tensor_set(t, data, 0, n);
	};
	put(k_idxs, k_idxs_v.data(), k_idxs_v.size() * sizeof(int64_t));
	put(new_cells, new_cells_v.data(), new_cells_v.size() * sizeof(int32_t));
	put(new_rows, new_rows_v.data(), new_rows_v.size() * sizeof(int64_t));
	put(new_pos, new_pos_v.data(), new_pos_v.size() * sizeof(int32_t));
	put(pool_ids, pool_ids_v.data(), pool_ids_v.size() * sizeof(int32_t));
	put(pool_idxs, pool_idxs_v.data(), pool_idxs_v.size() * sizeof(int32_t));
	put(pool_mask, pool_mask_v.data(), pool_mask_v.size() * sizeof(ggml_fp16_t));
	put(tail_idxs, tail_idxs_v.data(), tail_idxs_v.size() * sizeof(int32_t));
}

// PLE n-gram rows of the T tokens just appended to kv.tokens (inputs.h)
void ple_rows(const Hparams &hp, const std::vector<int32_t> &toks, int T, std::vector<int32_t> &rows)
{
	const int n = hp.ple_ngram, n0 = (int)toks.size() - T;
	rows.assign((size_t)hp.ple_heads * T, 0);
	for (int i = 0; i < T; i++) {
		int64_t c[Hparams::max_ngram];		// n <= max_ngram, checked at load
		const int p = n0 + i;
		c[0] = toks[p];
		bool cut = false;
		for (int s = 1; s < n; s++) {
			int64_t t = (cut || p - s < 0) ? -1 : toks[p - s];
			cut = cut || t < 0 || t == hp.ple_eos;
			c[s] = cut ? hp.ple_eos : t;
		}
		for (int g = 2; g <= n; g++) {
			uint64_t mixed = (uint64_t)c[0] * (uint64_t)hp.ple_mult[0];
			for (int j = 1; j < g; j++)
				mixed ^= (uint64_t)c[j] * (uint64_t)hp.ple_mult[j];
			for (int h0 = 0; h0 < hp.ple_per_gram; h0++) {
				const int h = (g - 2) * hp.ple_per_gram + h0;
				rows[(size_t)i * hp.ple_heads + h] = (int32_t)(mixed % (uint64_t)hp.ple_vocab[h] + hp.ple_off[h]);
			}
		}
	}
}

// The cells attention reads: llama.cpp pads them to 256, and from 512 on a decode step splits them
// over the threads, so the count must be the same
int kv_cells(const KvCache &kv, int n_end)
{
	return std::min(kv.n_ctx, std::max(256, (n_end + 255) / 256 * 256));
}

// RoPE positions of T tokens from n_past, in the 4 sections (the last one 0, as llama.cpp's text)
std::vector<int32_t> rope_positions(int n_past, int T)
{
	std::vector<int32_t> pos(4 * T);
	for (int i = 0; i < T; i++) {
		pos[0 * T + i] = pos[1 * T + i] = pos[2 * T + i] = n_past + i;
		pos[3 * T + i] = 0;
	}
	return pos;
}

// the causal mask [n_kv, T]: an attention layer without an indexer reads it
std::vector<ggml_fp16_t> causal_mask(int n_past, int T, int n_kv)
{
	std::vector<ggml_fp16_t> mask((size_t)n_kv * T);
	const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
	for (int i = 0; i < T; i++)
		for (int j = 0; j < n_kv; j++)
			mask[(size_t)i * n_kv + j] = j <= n_past + i ? zero : ninf;
	return mask;
}

void step_rows(const Hparams &hp, const TableInfo tables[tab_n], const std::vector<int32_t> &toks, int T,
	       StepRows &out)
{
	for (auto &v : out.ids)
		v.clear();
	if (tables[tab_embd].there)
		out.ids[tab_embd].assign(toks.end() - T, toks.end());
	if (tables[tab_ple].there)
		ple_rows(hp, toks, T, out.ids[tab_ple]);
}

size_t step_rows_bytes(const Hparams &hp, const TableInfo tables[tab_n], int T)
{
	return (size_t)T * ((tables[tab_embd].there ? tables[tab_embd].row_bytes : 0) +
			    (tables[tab_ple].there ? (size_t)hp.ple_heads * tables[tab_ple].row_bytes : 0));
}

void read_step_rows(FileRows &f, const TableInfo tables[tab_n], const StepRows &ids, std::vector<char> &out)
{
	size_t bytes = 0;
	for (int t = 0; t < tab_n; t++)
		bytes += tables[t].there ? ids.ids[t].size() * tables[t].row_bytes : 0;
	out.resize(bytes);
	char *at = out.data();
	for (int t = 0; t < tab_n; t++)
		if (tables[t].there) {
			f.read((TableId)t, ids.ids[t].data(), ids.ids[t].size(), at);
			at += ids.ids[t].size() * tables[t].row_bytes;
		}
}

int local_experts(const ModelShard &h, int U, int T, const std::vector<int32_t> &sel, const std::vector<float> &wts,
		  std::vector<int32_t> &lid, std::vector<float> &lw)
{
	auto local = [&](int32_t e) { return e >= h.e_lo && e < h.e_lo + h.n_exp; };
	std::vector<char> used(h.n_exp, 0);	// by any of the step's tokens
	int mx = 0;
	for (int t = 0; t < T; t++) {
		int n = 0;
		for (int k = 0; k < U; k++)
			if (local(sel[t * U + k])) {
				used[sel[t * U + k] - h.e_lo] = 1;
				n++;
			}
		mx = std::max(mx, n);
	}
	lid.assign((size_t)mx * T, 0);
	lw.assign((size_t)mx * T, 0.0f);
	for (int t = 0; t < T; t++) {
		int32_t *ids = lid.data() + (size_t)t * mx;
		int j = 0;
		for (int k = 0; k < U; k++)
			if (local(sel[t * U + k])) {
				ids[j] = sel[t * U + k] - (int32_t)h.e_lo;
				lw[(size_t)t * mx + j] = wts[t * U + k];
				j++;
			}
		const int own = j;
		for (int32_t e = 0; j < mx; e++) {
			if (e == h.n_exp)
				throw std::logic_error(std::format("local_experts: no expert of the step left to pad token {} with",
				                                   t));
			if (used[e] && std::find(ids, ids + own, e) == ids + own)
				ids[j++] = e;
		}
	}
	return mx;
}

}	// namespace model
