#include "model/kv_cache.h"

#include <atomic>

#include "model/model.h"
#include "model/weights.h"

namespace model {

LayerCache layer_cache(ggml_context *ctx, const ShardHparams &hl, int il, int n_cells)
{
	LayerCache s;
	if (hl.is_recurrent(il)) {
		s.conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hl.conv_k - 1, hl.qkv_dim());
		s.ssm = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hl.ssm_state, hl.ssm_state, hl.ssm_vheads);
	} else {
		s.k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.head_dim * hl.n_head_kv, n_cells);
		s.v = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.head_dim * hl.n_head_kv, n_cells);
	}
	if (hl.is_qsa(il)) {
		s.idx_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.idx_dim, n_cells);
		s.idx_pool = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.idx_dim, n_cells / hl.kpool);
	}
	if (hl.is_ple(il))
		s.ple_hist =
			ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (hl.ple_conv_k - 1) * hl.ple_ngram, hl.hc * hl.n_embd);
	return s;
}

void KvCache::init(const Model &m, ggml_backend_t be, int n_ctx_)
{
	static std::atomic<uint64_t> next{ 1 };
	id = next++;
	const ModelShard &shard = m.shard();
	const ShardHparams &hp = shard.shard_hparams;  // this node's share of the heads
	n_ctx = kv_cache_cells(n_ctx_);
	ggml_init_params ip = { ggml_tensor_overhead() * (LayerCache::max_tensors * (shard.last - shard.first + 1) + 1),
		nullptr, true };
	ctx = ggml_init(ip);
	conv.assign(hp.n_layer, nullptr);
	ssm.assign(hp.n_layer, nullptr);
	k.assign(hp.n_layer, nullptr);
	v.assign(hp.n_layer, nullptr);
	idx_raw.assign(hp.n_layer, nullptr);
	idx_pool.assign(hp.n_layer, nullptr);
	for (int il = shard.first; il <= shard.last; il++) {
		const LayerCache ls = layer_cache(ctx, hp, il, n_ctx);
		conv[il] = ls.conv;
		ssm[il] = ls.ssm;
		k[il] = ls.k;
		v[il] = ls.v;
		idx_raw[il] = ls.idx_raw;
		idx_pool[il] = ls.idx_pool;
		if (ls.ple_hist)
			ple_hist = ls.ple_hist;
	}
	if (!be) {  // no data (KvCache::init's note)
		for (ggml_tensor *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
			t->buffer = no_data_buffer();
		return;
	}
	buf = ggml_backend_alloc_ctx_tensors(ctx, be);
	clear();
}

KvCache::~KvCache()
{
	if (watch)
		watch->on_destroyed(*this);
	if (buf)
		ggml_backend_buffer_free(buf);
	if (ctx)
		ggml_free(ctx);
}

void KvCache::clear()
{
	if (buf)
		ggml_backend_buffer_clear(buf, 0);
	tokens.clear();
	n_past = 0;
}

}  // namespace model
