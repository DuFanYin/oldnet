#include "model/model.h"

#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "base/util.h"

using namespace base;

namespace model {

bool Model::load(const std::string &path, const ShardSpec &spec, bool private_mem, std::function<bool()> stop)
{
	g.open(path);
	if (g.arch != "qwen4exp")
		die("%s: architecture %s, expected qwen4exp", path.c_str(), g.arch.c_str());
	hp.load(g);
	shard = model_shard(hp, spec);
	WeightSpec weight_spec = shard_weight_spec(hp, shard, private_mem);
	weight_spec.stop = std::move(stop);
	g.drop_metadata();	// all read (hp): it does not stay in memory with the weights (a node of 200 MiB: 22 MiB of it)
	malloc_trim(0);		// and goes back to the system before the weights take their place (5 MiB of the heap)
	if (!w.load(g, weight_spec))
		return false;
	wire(g);
	return true;
}

void Model::describe(const GgufModel &src, const ShardSpec &spec)
{
	if (src.arch != "qwen4exp")
		die("architecture %s, expected qwen4exp", src.arch.c_str());
	hp.load(src);
	shard = model_shard(hp, spec);
	w.describe(src, shard_weight_spec(hp, shard, true));
	wire(src);
}

void Model::wire(const GgufModel &src)
{
	bool ple = false;
	for (int64_t l : hp.ple_layers)
		ple = ple || (l >= shard.first && l <= shard.last);
	tables[TAB_EMBD] = table_info(src, TAB_EMBD, shard.has_embd);
	tables[TAB_PLE] = table_info(src, TAB_PLE, ple);
	if (shard.has_head_mix) {
		out_norm = w.get("output_hc_norm.weight");
		out_down = w.get("output_hc_down.weight");
		out_up = w.get("output_hc_up.weight");
	}
	if (shard.has_head)
		output = w.get("output.weight");
	L.assign(hp.n_layer, LayerWeights{});
	for (int il = shard.first; il <= shard.last; il++) {
		auto t = [&](const char *n) { return w.find(strf("blk.%d.%s", il, n)); };
		auto r = [&](const char *n) { return w.get(strf("blk.%d.%s", il, n)); };
		LayerWeights &l = L[il];
		l.hc_attn_norm = r("hc_attn_norm.weight");
		l.hc_attn_down_inject = r("hc_attn_down_inject.weight");
		l.hc_attn_up = r("hc_attn_up.weight");
		l.hc_ffn_norm = r("hc_ffn_norm.weight");
		l.hc_ffn_down_inject = r("hc_ffn_down_inject.weight");
		l.hc_ffn_up = r("hc_ffn_up.weight");
		if (hp.is_recurrent(il)) {
			l.qkvz = r("attn_qkv_gate.weight");
			l.ba = r("ssm_beta_alpha.weight");
			l.ssm_a = r("ssm_a");
			l.ssm_dt = r("ssm_dt.bias");
			l.conv1d = r("ssm_conv1d.weight");
			l.ssm_norm = r("ssm_norm.weight");
			l.ssm_out = r("ssm_out.weight");
		} else {
			l.wq = r("attn_q.weight");
			l.wk = r("attn_k.weight");
			l.wv = r("attn_v.weight");
			l.wo = r("attn_output.weight");
			if (hp.is_qsa(il)) {
				l.idx_q = r("indexer.q_proj.weight");
				l.idx_k = r("indexer.k_proj.weight");
				l.idx_q_norm = r("indexer.q_norm.weight");
				l.idx_k_norm = r("indexer.k_norm.weight");
			}
			l.q_norm = r("attn_q_norm.weight");
			l.k_norm = r("attn_k_norm.weight");
		}
		l.gate_inp = r("ffn_gate_inp.weight");
		l.up_exps = r("ffn_up_exps.weight");
		l.gate_exps = r("ffn_gate_exps.weight");
		l.down_exps = r("ffn_down_exps.weight");
		l.up_sh = t("ffn_up_shexp.weight");
		l.gate_sh = t("ffn_gate_shexp.weight");
		l.down_sh = t("ffn_down_shexp.weight");
		l.gate_inp_sh = t("ffn_gate_inp_shexp.weight");
		if (hp.is_ple(il)) {
			l.ple_key = r("ple_key.weight");
			l.ple_value = r("ple_value.weight");
			l.ple_norm_key = r("ple_norm_key.weight");
			l.ple_norm_query = r("ple_norm_query.weight");
			l.ple_norm_conv = r("ple_norm_conv.weight");
			l.ple_conv1d = r("ple_conv1d.weight");
		}
	}
}

LayerState layer_state(ggml_context *ctx, const Hparams &hl, int il, int n_cells)
{
	LayerState s;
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

void SequenceState::init(const Model &m, ggml_backend_t be, int n_ctx_)
{
	static std::atomic<uint64_t> next{ 1 };
	id = next++;
	const Hparams &hp = m.shard.shard_hparams;	// this node's share of the heads
	n_ctx = state_cells(n_ctx_);
	of = m.shard.key();
	kpool = hp.kpool;
	ggml_init_params ip = { ggml_tensor_overhead() * (LayerState::MOST * (of.last - of.first + 1) + 1), nullptr, true };
	ctx = ggml_init(ip);
	conv.assign(hp.n_layer, nullptr);
	ssm.assign(hp.n_layer, nullptr);
	k.assign(hp.n_layer, nullptr);
	v.assign(hp.n_layer, nullptr);
	idx_raw.assign(hp.n_layer, nullptr);
	idx_pool.assign(hp.n_layer, nullptr);
	for (int il = of.first; il <= of.last; il++) {
		const LayerState ls = layer_state(ctx, hp, il, n_ctx);
		conv[il] = ls.conv;
		ssm[il] = ls.ssm;
		k[il] = ls.k;
		v[il] = ls.v;
		idx_raw[il] = ls.idx_raw;
		idx_pool[il] = ls.idx_pool;
		if (ls.ple_hist)
			ple_hist = ls.ple_hist;
	}
	if (!be) {	// no data (SequenceState::init's note)
		for (ggml_tensor *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
			t->buffer = no_data_buffer();
		return;
	}
	buf = ggml_backend_alloc_ctx_tensors(ctx, be);
	clear();
}

SequenceState::~SequenceState()
{
	if (watch)
		watch->gone(*this);
	if (buf)
		ggml_backend_buffer_free(buf);
	if (ctx)
		ggml_free(ctx);
}

// The state's tensors in a fixed order (save, load), each with the bytes of it that a state of
// n_past positions has used: the first n_past cells of those with a row a cell (attention's keys and
// values, the indexer's keys), the first blocks holding them of the pooled keys, and all of the rest
// (the recurrent layers' state, the PLE history: of no position). A state's cells from n_past on
// were never written (init clears them; a step left half done drops the state), so these bytes are
// all of it.
template <class F> static void each_used(const SequenceState &s, int n_past, F f)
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

static constexpr int32_t STATE_MAGIC = 0x54534e4f;	// "ONST"

void SequenceState::save(std::vector<char> &out) const
{
	const int32_t head[8] = { STATE_MAGIC, n_past, (int32_t)tokens.size(), of.first, of.last, of.P, of.rank, n_ctx };
	size_t at = sizeof(head) + tokens.size() * sizeof(int32_t), total = at;
	each_used(*this, n_past, [&](ggml_tensor *, size_t n) { total += n; });
	out.resize(total);
	memcpy(out.data(), head, sizeof(head));
	if (!tokens.empty())
		memcpy(out.data() + sizeof(head), tokens.data(), tokens.size() * sizeof(int32_t));
	each_used(*this, n_past, [&](ggml_tensor *t, size_t n) {
		ggml_backend_tensor_get(t, out.data() + at, 0, n);
		at += n;
	});
}

int32_t SequenceState::n_past_of(const char *data, size_t n)
{
	int32_t head[8];
	if (n < sizeof(head))
		return -1;
	memcpy(head, data, sizeof(head));
	return head[0] == STATE_MAGIC ? head[1] : -1;
}

bool SequenceState::fits(const char *data, size_t n) const
{
	int32_t head[8];
	if (n < sizeof(head))
		return false;
	memcpy(head, data, sizeof(head));
	if (head[0] != STATE_MAGIC || head[1] < 0 || head[1] > n_ctx || head[2] < 0 || !(ShardKey{ head[3], head[4], head[5], head[6] } == of) ||
	    head[7] != n_ctx)
		return false;
	size_t want = sizeof(head) + (size_t)head[2] * sizeof(int32_t);
	each_used(*this, head[1], [&](ggml_tensor *, size_t b) { want += b; });
	return n == want;
}

void SequenceState::load(const char *data, size_t n)
{
	if (!fits(data, n))
		die("state: %zu bytes that are not a state of layers %d-%d, rank %d of %d, %d cells", n, of.first, of.last, of.rank,
		    of.P, n_ctx);
	int32_t head[8];
	memcpy(head, data, sizeof(head));
	ggml_backend_buffer_clear(buf, 0);	// the cells from n_past on, as a state that never wrote them
	n_past = head[1];
	const int32_t *tok = (const int32_t *)(data + sizeof(head));
	tokens.assign(tok, tok + head[2]);
	size_t at = sizeof(head) + (size_t)head[2] * sizeof(int32_t);
	each_used(*this, n_past, [&](ggml_tensor *t, size_t b) {
		ggml_backend_tensor_set(t, data + at, 0, b);
		at += b;
	});
}

void SequenceState::clear()
{
	if (buf)
		ggml_backend_buffer_clear(buf, 0);
	tokens.clear();
	n_past = 0;
}

}	// namespace model
