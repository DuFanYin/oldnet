#include "model/kv_cache.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <stdexcept>

#include "model/model.h"
#include "model/weights.h"

namespace model {

LayerCache layer_cache(ggml_context *ctx, const Hparams &hl, int il, int n_cells)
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
		s.ple_hist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (hl.ple_conv_k - 1) * hl.ple_ngram, hl.hc * hl.n_embd);
	return s;
}

void KvCache::init(const Model &m, ggml_backend_t be, int n_ctx_)
{
	static std::atomic<uint64_t> next{ 1 };
	id = next++;
	const Hparams &hp = m.shard.shard_hparams;	// this node's share of the heads
	n_ctx = kv_cache_cells(n_ctx_);
	of = m.shard.key();
	kpool = hp.kpool;
	ggml_init_params ip = { ggml_tensor_overhead() * (LayerCache::tensors_most * (of.last - of.first + 1) + 1), nullptr, true };
	ctx = ggml_init(ip);
	conv.assign(hp.n_layer, nullptr);
	ssm.assign(hp.n_layer, nullptr);
	k.assign(hp.n_layer, nullptr);
	v.assign(hp.n_layer, nullptr);
	idx_raw.assign(hp.n_layer, nullptr);
	idx_pool.assign(hp.n_layer, nullptr);
	for (int il = of.first; il <= of.last; il++) {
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
	if (!be) {	// no data (KvCache::init's note)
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
		watch->gone(*this);
	if (buf)
		ggml_backend_buffer_free(buf);
	if (ctx)
		ggml_free(ctx);
}

// The KV cache's tensors in a fixed order (save, load), each with the bytes of it that a KV cache of
// n_past positions has used: the first n_past cells of those with a row a cell (attention's keys and
// values, the indexer's keys), the first blocks holding them of the pooled keys, and all of the rest
// (the recurrent layers' state, the PLE history: of no position). A KV cache's cells from n_past on
// were never written (init clears them; a step left half done drops the KV cache), so these bytes are
// all of it.
template <class F> static void each_used(const KvCache &s, int n_past, F f)
{
	const int64_t blocks = s.kpool > 0 ? (n_past + s.kpool - 1) / s.kpool : 0;
	auto rows = [&](ggml_tensor *t, int64_t n) { f(t, (size_t)std::min<int64_t>(n, t->ne[1]) * t->nb[1]); };
	for (const auto *vec : { &s.conv, &s.ssm })
		for (ggml_tensor *t : *vec)
			if (t)
				f(t, ggml_nbytes(t));
	for (const auto *vec : { &s.k, &s.v, &s.idx_raw })
		for (ggml_tensor *t : *vec)
			if (t)
				rows(t, n_past);
	for (ggml_tensor *t : s.idx_pool)
		if (t)
			rows(t, blocks);
	if (s.ple_hist)
		f(s.ple_hist, ggml_nbytes(s.ple_hist));
}

static constexpr int32_t kv_cache_magic = 0x54534e4f;	// "ONST"
static constexpr int head_ints = 8;

// the bytes save() writes of n_past positions and so many tokens
static size_t bytes_of(const KvCache &s, int n_past, size_t tokens)
{
	size_t total = (head_ints + tokens) * sizeof(int32_t);
	each_used(s, n_past, [&](ggml_tensor *, size_t n) { total += n; });
	return total;
}

size_t KvCache::saved_bytes(int n) const
{
	return bytes_of(*this, n, (size_t)n);
}

void KvCache::save(std::vector<char> &out) const
{
	const int32_t head[head_ints] = { kv_cache_magic, n_past, (int32_t)tokens.size(), of.first, of.last, of.P, of.rank, n_ctx };
	size_t at = sizeof(head) + tokens.size() * sizeof(int32_t);
	out.resize(bytes_of(*this, n_past, tokens.size()));
	memcpy(out.data(), head, sizeof(head));
	if (!tokens.empty())
		memcpy(out.data() + sizeof(head), tokens.data(), tokens.size() * sizeof(int32_t));
	each_used(*this, n_past, [&](ggml_tensor *t, size_t n) {
		ggml_backend_tensor_get(t, out.data() + at, 0, n);
		at += n;
	});
}

int32_t KvCache::n_past_of(const char *data, size_t n)
{
	int32_t head[8];
	if (n < sizeof(head))
		return -1;
	memcpy(head, data, sizeof(head));
	return head[0] == kv_cache_magic ? head[1] : -1;
}

bool KvCache::fits(const char *data, size_t n) const
{
	int32_t head[8];
	if (n < sizeof(head))
		return false;
	memcpy(head, data, sizeof(head));
	if (head[0] != kv_cache_magic || head[1] < 0 || head[1] > n_ctx || head[2] < 0 || !(ShardKey{ head[3], head[4], head[5], head[6] } == of) ||
	    head[7] != n_ctx)
		return false;
	return n == bytes_of(*this, head[1], (size_t)head[2]);
}

void KvCache::load(const char *data, size_t n)
{
	if (!fits(data, n))
		throw std::runtime_error(std::format("state: {} bytes that are not a KV cache of layers {}-{}, rank {} of {}, {} cells",
		                                     n, of.first, of.last, of.rank, of.P, n_ctx));
	int32_t head[8];
	memcpy(head, data, sizeof(head));
	ggml_backend_buffer_clear(buf, 0);	// the cells from n_past on, as a KV cache that never wrote them
	n_past = head[1];
	const int32_t *tok = (const int32_t *)(data + sizeof(head));
	tokens.assign(tok, tok + head[2]);
	size_t at = sizeof(head) + (size_t)head[2] * sizeof(int32_t);
	each_used(*this, n_past, [&](ggml_tensor *t, size_t b) {
		ggml_backend_tensor_set(t, data + at, 0, b);
		at += b;
	});
}

void KvCache::clear()
{
	if (buf)
		ggml_backend_buffer_clear(buf, 0);
	tokens.clear();
	n_past = 0;
}

}	// namespace model
