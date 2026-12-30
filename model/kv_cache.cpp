#include "model/kv_cache.h"

#include <atomic>
#include <cstring>

#include "common/numbers.h"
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
		const int64_t kv_dim = int64_t{ hl.head_dim } * hl.n_head_kv;
		s.k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_dim, n_cells);
		s.v = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_dim, n_cells);
	}
	if (hl.is_qsa(il)) {
		s.idx_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.idx_dim, n_cells);
		s.idx_pool = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.idx_dim, n_cells / hl.kpool);
	}
	if (hl.is_ple(il))
		s.ple_hist = ggml_new_tensor_2d(
			ctx, GGML_TYPE_F32, int64_t{ hl.ple_conv_k - 1 } * hl.ple_ngram, int64_t{ hl.hc } * hl.n_embd);
	return s;
}

void KvCache::init(const Model &m, ggml_backend_t be, int n_ctx_)
{
	static std::atomic<uint64_t> next{ 1 };
	id = next++;
	const ModelShard &shard = m.shard();
	const ShardHparams &hp = shard.shard_hparams;  // this node's share of the heads
	n_ctx = kv_cache_cells(n_ctx_);
	shard_ = { shard.first, shard.last, shard.P, shard.rank };
	kpool_ = hp.kpool;
	const int max_tensors = LayerCache::max_tensors * (shard.last - shard.first + 1) + 1;
	ggml_init_params ip = { ggml_tensor_overhead() * static_cast<size_t>(max_tensors), nullptr, true };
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

namespace {

// What the saved bytes begin with.
struct SavedHead {
	static constexpr int32_t kv_cache_magic = 0x54534e4f;  // "ONST"
	int32_t magic = kv_cache_magic, n_past = 0, token_count = 0;
	std::array<int32_t, 4> shard = {};
	int32_t n_ctx = 0;
};
static_assert(sizeof(SavedHead) == 8 * sizeof(int32_t));

// Visits every tensor of a layer but the PLE layer's history with the bytes of it that steps of n positions in all have
// filled, from its start on: the rows of n cells, and of the blocks that are complete; all of what has no row a cell.
// The rest is as clear() left it.
template <class F> void each_filled(const LayerCache &layer, int n, int kpool, F &&visit)
{
	const auto visit_rows = [&](ggml_tensor *t, int row_count) {
		if (t)
			visit(t, static_cast<size_t>(row_count) * t->nb[1]);
	};
	const auto visit_whole = [&](ggml_tensor *t) {
		if (t)
			visit(t, ggml_nbytes(t));
	};
	visit_whole(layer.conv);
	visit_whole(layer.ssm);
	visit_rows(layer.k, n);
	visit_rows(layer.v, n);
	visit_rows(layer.idx_raw, n);
	if (layer.idx_pool)
		visit_rows(layer.idx_pool, n / kpool);
}

}  // namespace

SavedBytes saved_bytes(const LayerCache &layer, int kpool)
{
	const auto bytes_after = [&](int n) {
		size_t bytes = layer.ple_hist ? ggml_nbytes(layer.ple_hist) : 0;
		each_filled(layer, n, kpool, [&](const ggml_tensor *, size_t filled) { bytes += filled; });
		return bytes;
	};
	// as many positions as fill a row of each tensor that has rows
	const int block = layer.idx_pool ? kpool : 1;
	const size_t positions = static_cast<size_t>(block), whole = bytes_after(0);
	return { .whole = whole, .per_position = (bytes_after(block) - whole + positions - 1) / positions };
}

// Every layer's tensors (each_filled above), then the PLE layer's history, which is whole at any position.
template <class F> void KvCache::each_filled(int n, F &&visit) const
{
	for (int il = shard_[0]; il <= shard_[1]; il++)
		model::each_filled(LayerCache{ .conv = conv[il],
					   .ssm = ssm[il],
					   .k = k[il],
					   .v = v[il],
					   .idx_raw = idx_raw[il],
					   .idx_pool = idx_pool[il] },
			n, kpool_, visit);
	if (ple_hist)
		visit(ple_hist, ggml_nbytes(ple_hist));
}

size_t KvCache::saved_bytes(int n, size_t token_count) const
{
	size_t bytes = sizeof(SavedHead) + token_count * sizeof(int32_t);
	each_filled(n, [&](const ggml_tensor *, size_t filled) { bytes += filled; });
	return bytes;
}

size_t KvCache::saved_bytes(int n) const { return saved_bytes(n, static_cast<size_t>(n)); }

std::vector<char> KvCache::save() const
{
	std::vector<char> saved;
	saved.reserve(saved_bytes(n_past, tokens.size()));
	auto append = [&](const void *data, size_t bytes) {
		const char *from = static_cast<const char *>(data);
		saved.insert(saved.end(), from, from + bytes);
	};
	const SavedHead head{
		.n_past = n_past, .token_count = common::narrow<int32_t>(tokens.size()), .shard = shard_, .n_ctx = n_ctx
	};
	append(&head, sizeof(head));
	append(tokens.data(), tokens.size() * sizeof(int32_t));
	each_filled(n_past, [&](const ggml_tensor *t, size_t filled) { append(t->data, filled); });
	return saved;
}

bool KvCache::load(std::span<const char> saved)
{
	SavedHead head;
	if (saved.size() < sizeof(head))
		return false;
	memcpy(&head, saved.data(), sizeof(head));
	if (head.magic != SavedHead::kv_cache_magic || head.shard != shard_ || head.n_ctx != n_ctx || head.n_past < 0 ||
		head.n_past > n_ctx || head.token_count < 0 ||
		saved.size() != saved_bytes(head.n_past, static_cast<size_t>(head.token_count)))
		return false;
	// What later steps than the saved ones filled is cleared. The rest is as clear() left it.
	if (n_past > head.n_past)
		each_filled(n_past, [](ggml_tensor *t, size_t filled) { memset(t->data, 0, filled); });
	const char *from = saved.data() + sizeof(head);
	n_past = head.n_past;
	tokens.resize(static_cast<size_t>(head.token_count));
	memcpy(tokens.data(), from, tokens.size() * sizeof(int32_t));
	from += tokens.size() * sizeof(int32_t);
	each_filled(n_past, [&](ggml_tensor *t, size_t filled) {
		memcpy(t->data, from, filled);
		from += filled;
	});
	return true;
}

}  // namespace model
