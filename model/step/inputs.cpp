#include "model/step/inputs.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"

namespace model {

QsaInputs::InputShape QsaInputs::shape(const UnsplitHparams &hp, int n_past, int T)
{
	const int kp = hp.kpool, n_blocks = (n_past + T) / kp;
	InputShape s;
	s.n_pool = std::max(64, (n_blocks + 1 + 63) / 64 * 64);  // llama.cpp's padding: at least one spare
	s.n_top = std::min(s.n_pool, hp.qsa_budget / kp);
	s.n_new = std::max(0, n_blocks - n_past / kp);  // blocks this step completes
	return s;
}

void QsaInputs::build(ggml_context *ctx, const UnsplitHparams &hp, int n_past, int T, int n_kv)
{
	const int64_t kp = hp.kpool;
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
		new_pos = input(GGML_TYPE_I32, int64_t{ 4 } * n_new);
	}
	pool_ids = input(GGML_TYPE_I32, n_pool);
	pool_idxs = input(GGML_TYPE_I32, kp, n_pool);
	pool_mask = input(GGML_TYPE_F16, n_pool, T);
	tail_idxs = input(GGML_TYPE_I32, kp - 1, T);
	fill(hp, n_past, T, n_kv);
}

void QsaInputs::fill(const UnsplitHparams &hp, int n_past, int T, int n_kv)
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
		new_pos_v.assign(4, n_new);
		for (int j = 0; j < n_new; j++) {
			const int b = b_lo + j;
			for (int k = 0; k < kp; k++)
				new_cells_v.push_back(kp * b + k);
			new_rows_v.push_back(b);
			for (int sct = 0; sct < 4; sct++)
				new_pos_v[sct, j] = kp * b;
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
	put(new_pos, new_pos_v.entries().data(), new_pos_v.entries().size() * sizeof(int32_t));
	put(pool_ids, pool_ids_v.data(), pool_ids_v.size() * sizeof(int32_t));
	put(pool_idxs, pool_idxs_v.data(), pool_idxs_v.size() * sizeof(int32_t));
	put(pool_mask, pool_mask_v.data(), pool_mask_v.size() * sizeof(ggml_fp16_t));
	put(tail_idxs, tail_idxs_v.data(), tail_idxs_v.size() * sizeof(int32_t));
}

void ple_rows(const UnsplitHparams &hp, const std::vector<int32_t> &toks, int T, std::vector<int32_t> &rows)
{
	const int n = hp.ple_ngram;
	rows.clear();
	for (int64_t p = std::ssize(toks) - T; p < std::ssize(toks); p++) {
		int64_t c[UnsplitHparams::max_ngram];  // n <= max_ngram, checked at load
		c[0] = toks[static_cast<size_t>(p)];
		bool cut = false;
		for (int s = 1; s < n; s++) {
			int64_t t = (cut || p - s < 0) ? -1 : toks[static_cast<size_t>(p - s)];
			cut = cut || t < 0 || t == hp.ple_eos;
			c[s] = cut ? hp.ple_eos : t;
		}
		for (int g = 2; g <= n; g++) {
			uint64_t mixed = 0;
			for (int j = 0; j < g; j++)
				mixed ^= static_cast<uint64_t>(c[j]) * hp.ple_mult[j];
			for (int h0 = 0; h0 < hp.ple_per_gram; h0++) {
				const int h = (g - 2) * hp.ple_per_gram + h0;
				// (a head's rows fit: Hparams::load)
				rows.push_back(common::narrow<int32_t>(mixed % hp.ple_vocab[h] + hp.ple_off[h]));
			}
		}
	}
}

int kv_cells(const KvCache &kv, int n_end)
{
	return std::min(kv.n_ctx, std::max(kv_cache_cell_multiple, kv_cache_cells(n_end)));
}

void rope_positions(int n_past, int T, common::Grid<int32_t> &positions)
{
	positions.assign(4, T);
	for (int i = 0; i < T; i++)
		positions[0, i] = positions[1, i] = positions[2, i] = n_past + i;
}

void causal_mask(int n_past, int T, int n_kv, common::Grid<ggml_fp16_t> &mask)
{
	mask.assign(T, n_kv);
	const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
	for (int i = 0; i < T; i++)
		for (int j = 0; j < n_kv; j++)
			mask[i, j] = j <= n_past + i ? zero : ninf;
}

void step_rows(
	const UnsplitHparams &hp, const TableInfo tables[tab_n], const std::vector<int32_t> &toks, int T, StepRows &out)
{
	for (auto &v : out.ids)
		v.clear();
	if (tables[tab_embd].there)
		out.ids[tab_embd].assign(toks.end() - T, toks.end());
	if (tables[tab_ple].there)
		ple_rows(hp, toks, T, out.ids[tab_ple]);
}

size_t step_rows_bytes(const UnsplitHparams &hp, const TableInfo tables[tab_n], int T)
{
	return static_cast<size_t>(T) *
		((tables[tab_embd].there ? tables[tab_embd].row_bytes : 0) +
			(tables[tab_ple].there ? static_cast<size_t>(hp.ple_heads) * tables[tab_ple].row_bytes : 0));
}

int local_experts(const ModelShard &h, const common::Grid<int32_t> &sel, const common::Grid<float> &wts,
	common::Grid<int32_t> &lid, common::Grid<float> &lw)
{
	const int T = sel.rows(), U = sel.columns();
	auto local = [&](int32_t e) { return e >= h.e_lo && e < h.e_lo + h.n_exp; };
	common::IndexedVector<bool> used(h.n_exp, false);  // by any of the step's tokens
	int mx = 0;
	for (int t = 0; t < T; t++) {
		int n = 0;
		for (int k = 0; k < U; k++)
			if (local(sel[t, k])) {
				used[sel[t, k] - h.e_lo] = true;
				n++;
			}
		mx = std::max(mx, n);
	}
	lid.assign(T, mx);
	lw.assign(T, mx);
	for (int t = 0; t < T; t++) {
		int j = 0;
		for (int k = 0; k < U; k++)
			if (local(sel[t, k])) {
				lid[t, j] = sel[t, k] - h.e_lo;
				lw[t, j] = wts[t, k];
				j++;
			}
		const auto ids = lid.row(t).begin(), own_end = ids + j;
		for (int32_t e = 0; j < mx; e++) {
			if (e == h.n_exp)
				throw std::logic_error(std::format(
					"local_experts: no expert of the step left to pad token {} with", t));
			if (used[e] && std::find(ids, own_end, e) == own_end)
				lid[t, j++] = e;
		}
	}
	return mx;
}

}  // namespace model
