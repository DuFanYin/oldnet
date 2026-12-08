// A step's order of ops is part of its correctness. The state is read and written by the step's
// graphs, and ggml runs a graph's nodes in the order they were added:
//   - a QSA layer stores this step's keys and values before its attention reads the cache
//     (added right there, in G::attention);
//   - recurrent state (DeltaNet conv and ssm state, PLE conv history) and the values carried to
//     the next graph are read by the graph and written back at its end (Built::stores, added
//     after the outputs).
// Split into graphs at the syncs, every graph holds whole layers' state reads and writes, so the
// same holds for each. A graph kept for decode steps (the design notes) is the same
// graph run again: what changes from step to step (positions, cells, tokens, experts) comes in
// as inputs, never as a constant in the graph.
#include "model/runner.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <map>
#include <tuple>
#include <unordered_set>

#include "model/graph.h"
#include "model/util.h"

// The host data a graph's inputs take, by kind; a graph has the kinds it uses.
enum In { IN_TOKENS, IN_HIDDEN, IN_CUR, IN_ROWS, IN_POS, IN_MASK, IN_KV_IDX, IN_LID, IN_LW, IN_N };

// What split layers carry from one graph to the next: the residual stream [n_embd, hc, T], the
// mixer's weights [hc, T], the FFN's input [n_embd, T] and weights [hc, T].
enum Carried { C_RES, C_INJ, C_X, C_FINJ, C_N };

struct Inputs {
	const void *data[IN_N] = {};
	int T = 0, n_past = 0, n_kv = 0;	// for QSA's inputs
};

// A graph with what it takes and gives: built for one step (in Runner::graph_mem, allocated by
// the runner's shared allocator), or kept for decode steps with metadata, allocator and buffer of
// its own, so that its tensors stay where they are.
struct Built {
	std::vector<uint8_t> mem;	// a kept graph's metadata
	ggml_context *ctx = nullptr;
	ggml_cgraph *gf = nullptr;
	ggml_gallocr_t ga = nullptr;	// a kept graph's allocator
	ggml_tensor *in[IN_N] = {};
	ggml_tensor *carried[C_N] = {};	// a kept graph's values for the next graphs, in its buffer
	std::vector<ggml_tensor *> outs, stores;
	std::vector<std::pair<std::string, ggml_tensor *>> named;	// probes (G::probe)
	QsaIn qi;
	bool has_qi = false;

	Built() = default;
	Built(const Built &) = delete;
	Built &operator=(const Built &) = delete;
	~Built()
	{
		if (ga)
			ggml_gallocr_free(ga);
		if (ctx)
			ggml_free(ctx);
	}
};

// What a builder uses: the ops (g), and inputs, outputs and writes at the end, recorded in b.
struct Builder {
	Built &b;
	G g;
	const Hparams &hp;
	int T;

	// the graph's input of kind k: made at its first use, shared after (the positions, the cells
	// and the mask by every attention layer of the graph)
	ggml_tensor *in(In k, ggml_type t, int64_t n0, int64_t n1 = 1, int64_t n2 = 1)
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

	const QsaIn &qsa(int n_past, int n_kv)
	{
		if (!b.has_qi)
			b.qi.build(b.ctx, hp, n_past, T, n_kv);
		b.has_qi = true;
		return b.qi;
	}
};

// A graph's sequence, place and shape: a kept graph is run again only for the same key. state:
// the State whose tensors it reads and writes (State::id, 0 for none). place: -1 a whole step, -2
// the head alone, 3 il + 0, 1, 2 a split layer's graphs, 3 n_layer the last one. n_kv, n_pool,
// n_new: the step's attention cells and QSA inputs; mx: this node's experts per token (graph C).
struct GraphKey {
	uint64_t state;
	int place, n_kv, n_pool, n_new, mx, flags;
	bool operator<(const GraphKey &o) const
	{
		return std::tie(state, place, n_kv, n_pool, n_new, mx, flags) <
		       std::tie(o.state, o.place, o.n_kv, o.n_pool, o.n_new, o.mx, o.flags);
	}
};

struct GraphCache {
	std::map<GraphKey, std::unique_ptr<Built>> graphs;
	size_t bytes = 0;			// the kept graphs' buffers and metadata
	size_t most = 0, most_n = 0;		// the most at once (bytes, graphs), for Runner::memory

	static size_t size(const Built &b) { return b.mem.size() + ggml_gallocr_get_buffer_size(b.ga, 0); }

	Built &keep(const GraphKey &k, std::unique_ptr<Built> b)
	{
		bytes += size(*b);
		most = std::max(most, bytes);
		most_n = std::max(most_n, graphs.size() + 1);
		return *(graphs[k] = std::move(b));
	}
	using It = std::map<GraphKey, std::unique_ptr<Built>>::iterator;
	It drop(It it)
	{
		bytes -= size(*it->second);
		return graphs.erase(it);
	}
	void clear()
	{
		graphs.clear();
		bytes = 0;
	}
};

// The carried values of split layers for steps of T tokens that are not kept, in a buffer of the
// node's own (a kept graph's stay in its own buffer, where the next graphs read them).
struct Carry {
	int T = 0;
	ggml_context *ctx = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	ggml_tensor *v[C_N] = {};

	Carry() = default;
	Carry(const Carry &) = delete;
	Carry &operator=(const Carry &) = delete;
	~Carry()
	{
		if (buf)
			ggml_backend_buffer_free(buf);
		if (ctx)
			ggml_free(ctx);
	}
};

namespace {

// a graph of `cap` nodes' metadata
size_t graph_bytes(size_t cap)
{
	return ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false);
}

template <class V> void get(ggml_tensor *t, V &v)
{
	v.resize(ggml_nbytes(t) / sizeof(v[0]));
	ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
}

// This node's experts of every token, in the token's order: ids among the node's [mx, T] and
// weights [1, mx, T], mx the most any token has. The rest are padding: experts the token does not
// use (a token's ids must differ), with weight 0, which add nothing. Returns mx.
int local_experts(const Model &m, int U, int T, const std::vector<int32_t> &sel, const std::vector<float> &wts,
		  std::vector<int32_t> &lid, std::vector<float> &lw)
{
	int mx = 0;
	for (int t = 0; t < T; t++) {
		int n = 0;
		for (int k = 0; k < U; k++)
			n += sel[t * U + k] >= m.e_lo && sel[t * U + k] < m.e_lo + m.n_exp;
		mx = std::max(mx, n);
	}
	lid.assign((size_t)mx * T, 0);
	lw.assign((size_t)mx * T, 0.0f);
	for (int t = 0; t < T; t++) {
		int j = 0;
		for (int k = 0; k < U; k++) {
			const int32_t e = sel[t * U + k];
			if (e >= m.e_lo && e < m.e_lo + m.n_exp) {
				lid[(size_t)t * mx + j] = e - (int32_t)m.e_lo;
				lw[(size_t)t * mx + j] = wts[t * U + k];
				j++;
			}
		}
		for (int32_t pad = 0; j < mx; pad++) {
			bool used = false;
			for (int i = 0; i < j; i++)
				used = used || lid[(size_t)t * mx + i] == pad;
			if (!used)
				lid[(size_t)t * mx + j++] = pad;
		}
	}
	return mx;
}

constexpr size_t STEP_NODES = 32768;	// a whole step's graph, at most
constexpr size_t SPLIT_NODES = 4096;	// a split layer's graph, at most
constexpr size_t KEPT_GRAPHS = 4096;	// more before a step, and the kept graphs are all dropped (old
					// steps' shapes; never within a step, whose graphs read each other)

} // namespace

Runner::Runner(Model &m_, ggml_backend_t be_) : m(m_), be(be_), pad(m_.w), cache(std::make_unique<GraphCache>())
{
	ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
}

Runner::~Runner()
{
	cache.reset();
	carry1.reset();
	carryT.reset();
	ggml_gallocr_free(ga);
}

std::string Runner::memory() const
{
	size_t carried = 0;
	for (const Carry *c : { carry1.get(), carryT.get() })
		if (c && c->buf)
			carried += ggml_backend_buffer_get_size(c->buf);
	const double MiB = 1 << 20;
	return strf("graphs kept, at most %zu (%.1f MiB of buffers and metadata); the steps' graphs %.1f MiB of buffer "
		    "and %.1f MiB of metadata; carried values %.1f MiB",
		    cache->most_n, cache->most / MiB, ggml_gallocr_get_buffer_size(ga, 0) / MiB, graph_mem.size() / MiB,
		    carried / MiB);
}

void Runner::forget(const State &st)
{
	auto &g = cache->graphs;
	for (auto it = g.lower_bound(GraphKey{ st.id, INT32_MIN, 0, 0, 0, 0, 0 }); it != g.end() && it->first.state == st.id;)
		it = cache->drop(it);
}

Carry &Runner::carry(int T)
{
	std::unique_ptr<Carry> &c = T == 1 ? carry1 : carryT;
	if (c && c->T == T)
		return *c;
	const Hparams &hp = m.hl;
	c = std::make_unique<Carry>();
	c->T = T;
	ggml_init_params ip = { C_N * ggml_tensor_overhead(), nullptr, true };
	c->ctx = ggml_init(ip);
	c->v[C_RES] = ggml_new_tensor_3d(c->ctx, GGML_TYPE_F32, hp.n_embd, hp.hc, T);
	c->v[C_INJ] = ggml_new_tensor_2d(c->ctx, GGML_TYPE_F32, hp.hc, T);
	c->v[C_X] = ggml_new_tensor_2d(c->ctx, GGML_TYPE_F32, hp.n_embd, T);
	c->v[C_FINJ] = ggml_new_tensor_2d(c->ctx, GGML_TYPE_F32, hp.hc, T);
	c->buf = ggml_backend_alloc_ctx_tensors(c->ctx, be);
	if (!c->buf)
		die("cannot allocate the carried values");
	return *c;
}

// The graph for k: kept from an earlier decode step, or built now by build. A graph to keep is
// built twice, once to count its tensors and once in metadata of that size.
Built &Runner::graph(const GraphKey &k, bool keep, int T, const Hparams &hp, const std::function<void(Builder &)> &build,
		     std::unique_ptr<Built> &once)
{
	if (keep) {
		auto it = cache->graphs.find(k);
		if (it != cache->graphs.end())
			return *it->second;
	}
	const size_t cap = k.place == -1 ? STEP_NODES : SPLIT_NODES;
	auto make = [&](Built &b, void *mem, size_t bytes, size_t size) {	// graph of size nodes in bytes of metadata
		ggml_init_params ip = { bytes, mem, true };
		b.ctx = ggml_init(ip);
		b.gf = ggml_new_graph_custom(b.ctx, size, false);
		Builder bd{ b, G{ b.ctx, hp, T, probes ? &b.named : nullptr }, hp, T };
		build(bd);
		for (ggml_tensor *t : b.outs)
			ggml_build_forward_expand(b.gf, t);
		for (ggml_tensor *t : b.stores)
			ggml_build_forward_expand(b.gf, t);
		for (const auto &[name, t] : b.named)	// probe copies of views (G::probe)
			ggml_build_forward_expand(b.gf, t);
	};
	if (graph_mem.size() < graph_bytes(cap))
		graph_mem.resize(graph_bytes(cap));
	auto b = std::make_unique<Built>();
	make(*b, graph_mem.data(), graph_bytes(cap), cap);
	if (!keep) {
		if (!ggml_gallocr_alloc_graph(ga, b->gf))
			die("cannot allocate the compute graph");
		once = std::move(b);
		return *once;
	}
	// the metadata it needs: its own tensors, and a graph as large as its nodes or its leafs (its
	// sources that are not nodes: inputs, and tensors of other contexts such as the weights)
	const size_t own = (ggml_used_mem(b->ctx) - ggml_graph_overhead_custom(cap, false)) / ggml_tensor_overhead() + 1;
	std::unordered_set<const ggml_tensor *> nodes, leafs;
	for (int i = 0; i < ggml_graph_n_nodes(b->gf); i++)
		nodes.insert(ggml_graph_node(b->gf, i));
	for (const ggml_tensor *t : nodes)
		for (int j = 0; j < GGML_MAX_SRC && t->src[j]; j++)
			if (!nodes.count(t->src[j]))
				leafs.insert(t->src[j]);
	const size_t size = std::max(nodes.size(), leafs.size()) + 16;
	b = std::make_unique<Built>();
	b->mem.resize(ggml_tensor_overhead() * (own + 4) + ggml_graph_overhead_custom(size, false));
	make(*b, b->mem.data(), b->mem.size(), size);
	b->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
	if (!ggml_gallocr_alloc_graph(b->ga, b->gf))
		die("cannot allocate the compute graph");
	return cache->keep(k, std::move(b));
}

// Run b on the inputs d: set them, compute (with the CPU padded if it is), keep the probes.
// fresh: built for this step (its QSA inputs hold this step's values already). t0: when the
// graph's build (or lookup) began.
void Runner::run(Built &b, const Inputs &d, bool fresh, uint64_t t0)
{
	for (int k = 0; k < IN_N; k++)
		if (b.in[k] && b.in[k]->buffer) {	// inputs no op reads are not allocated
			if (!d.data[k])
				die("a graph's input %d has no data", k);
			ggml_backend_tensor_set(b.in[k], d.data[k], 0, ggml_nbytes(b.in[k]));
		}
	if (b.has_qi) {
		if (!fresh)
			b.qi.fill(m.hl, d.n_past, d.T, d.n_kv);
		b.qi.set();
	}
	pad.point();		// building the graph and the host's work since the last graph
	const uint64_t t1 = mono_ns();
	pad.compute(be, b.gf);
	times.build += t1 - t0;
	times.compute += mono_ns() - t1;
	times.graphs++;
	for (const auto &[name, t] : b.named) {
		if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
			die("probe %s is not contiguous f32", name.c_str());
		Probe p{ name, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, std::vector<float>(ggml_nelements(t)) };
		ggml_backend_tensor_get(t, p.data.data(), 0, ggml_nbytes(t));
		out_probes.push_back(std::move(p));
	}
}

// With an exchange, a layer is three graphs cut where the partial results are summed
// (the design notes, section 4): A, the mixer's mix and this node's heads of the mixer
// -> its part, summed; B, the residual combine, the FFN's mix and the router -> the experts, read
// back; C, this node's experts and rows of the shared expert -> its part, summed. The FFN's
// combine opens the next layer's A (or the last graph, with the head). Between the graphs only the
// parts and the router's choice go through the host; the rest is carried in the node's memory
// (Carry). Without an exchange, the same ops with the experts chosen in the graph, all in one graph.
void Runner::step(State &st, const StepIn &in, StepOut &out, Exchange *ex)
{
	const uint64_t t_start = mono_ns();
	const Hparams &hp = m.hl;
	const int T = in.T, n_past = st.n_past, n_end = n_past + T, n_kv = kv_cells(st, n_end);
	const bool head = m.has_head && !in.skip_head, split = ex != nullptr;
	const int E = hp.n_embd, HC = hp.hc;
	if (T <= 0 || T > UBATCH)
		die("a step of %d tokens: 1 to %d", T, UBATCH);
	if (!m.has_layers())
		die("this node has no layers: Runner::head");
	if (n_end > st.n_ctx)
		die("context %d exceeds %d", n_end, st.n_ctx);
	if (m.has_embd && !in.tokens)
		die("the first node needs the token ids");
	if (!m.has_embd && !in.hidden)
		die("this node needs the hidden state of the node before");
	times = {};
	pad.mem_ns = pad.pad_ns = 0;
	out_probes.clear();
	if (cache->graphs.size() > KEPT_GRAPHS)
		cache->clear();

	const std::vector<int32_t> pos = rope_positions(n_past, T);
	std::vector<int64_t> cells(T);		// where this step's keys and values go
	for (int i = 0; i < T; i++)
		cells[i] = n_past + i;
	std::vector<ggml_fp16_t> mask;		// causal, if a layer attends without an indexer
	for (int il = m.first; il <= m.last; il++)
		if (!hp.is_recurrent(il) && !hp.is_qsa(il)) {
			mask = causal_mask(n_past, T, n_kv);
			break;
		}
	if (in.tokens)
		st.tokens.insert(st.tokens.end(), in.tokens, in.tokens + T);
	std::vector<int32_t> rows;		// PLE n-grams
	for (int il = m.first; il <= m.last; il++)
		if (hp.is_ple(il)) {
			if ((int)st.tokens.size() < n_end)
				die("the PLE layer needs the token ids");
			ple_rows(hp, st.tokens, T, rows);
		}

	Inputs d;
	d.T = T;
	d.n_past = n_past;
	d.n_kv = n_kv;
	d.data[IN_TOKENS] = in.tokens;
	d.data[IN_HIDDEN] = in.hidden;
	d.data[IN_ROWS] = rows.empty() ? nullptr : rows.data();
	d.data[IN_POS] = pos.data();
	d.data[IN_MASK] = mask.empty() ? nullptr : mask.data();
	d.data[IN_KV_IDX] = cells.data();
	const bool keep = T == 1 && !probes;
	const QsaIn::Shape qs = QsaIn::shape(hp, n_past, T);
	const QsaIn no_qsa;			// for attention without an indexer

	// a layer's mixer on x, its writes to the state in stores (rec: a DeltaNet layer's projections)
	auto mixer = [&](Builder &bd, const LayerW &l, int il, ggml_tensor *x, G::DeltaIn *rec = nullptr) {
		if (hp.is_recurrent(il))
			return bd.g.deltanet(l, st, il, x, bd.b.stores, rec);
		ggml_tensor *p = bd.in(IN_POS, GGML_TYPE_I32, 4 * T);
		ggml_tensor *msk = mask.empty() ? nullptr : bd.in(IN_MASK, GGML_TYPE_F16, n_kv, T);
		ggml_tensor *kvi = bd.in(IN_KV_IDX, GGML_TYPE_I64, T);
		return bd.g.attention(bd.b.gf, l, st, il, x, p, msk, kvi, n_kv, hp.is_qsa(il) ? bd.qsa(n_past, n_kv) : no_qsa);
	};
	auto embed = [&](Builder &bd) {		// the first layer's input: the tokens' embeddings, hc times
		ggml_tensor *e = ggml_get_rows(bd.b.ctx, m.tok_embd, bd.in(IN_TOKENS, GGML_TYPE_I32, T));
		return bd.g.probe(ggml_repeat_4d(bd.b.ctx, ggml_reshape_3d(bd.b.ctx, e, E, 1, T), E, HC, T, 1), "hc_init");
	};
	// a graph of this step: the step's shape for all of them, as a kept split graph reads the one
	// before it (built for a step of the same shape)
	auto step_key = [&](int place, int mx, int flags) {
		return GraphKey{ st.id, place, n_kv, qs.n_pool, qs.n_new, mx, flags };
	};
	const int head_flags = (head ? 1 : 0) | (in.all_logits ? 2 : 0);

	if (!split) {
		const GraphKey k = step_key(-1, 0, head_flags);
		std::unique_ptr<Built> once;
		const bool fresh = !keep || !cache->graphs.count(k);
		Built &b = graph(k, keep, T, hp, [&](Builder &bd) {
			G &g = bd.g;
			ggml_tensor *res = m.has_embd ? embed(bd) : bd.in(IN_HIDDEN, GGML_TYPE_F32, E, HC, T);
			for (int il = m.first; il <= m.last; il++) {
				const LayerW &l = m.L[il];
				if (hp.is_ple(il))
					res = g.ple(l, st, m.ple_table, bd.in(IN_ROWS, GGML_TYPE_I32, hp.ple_heads * T), res, bd.b.stores);
				G::Mix am = g.hc_mix(res, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
				res = g.hc_combine(res, mixer(bd, l, il, am.cur), am.inject);
				G::Mix fm = g.hc_mix(res, l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up, true, true, il);
				ggml_tensor *cur = g.probe(g.ffn(l, fm.cur, il), "ffn_out", il);
				res = g.probe(g.hc_combine(res, cur, fm.inject), "l_last", il);
			}
			bd.out(head ? head_graph(g, m, res, in.all_logits) : res);
		}, once);
		run(b, d, fresh, t_start);
		get(b.outs[0], head ? out.logits : out.hidden);
	} else {
		// the carried values the next graph reads: a kept graph's outputs, or else the Carry's tensors
		// (written at the end of each graph)
		ggml_tensor *src[C_N] = {};
		if (!keep)
			for (int k = 0; k < C_N; k++)
				src[k] = carry(T).v[k];
		// what a graph reads of it: a kept graph's output as a tensor of this graph with the same data
		// and no sources (a tensor with sources would bring the graph that computed it along)
		auto carried = [&](Builder &bd, Carried k) {
			if (!keep)
				return src[k];
			ggml_tensor *a = ggml_new_tensor(bd.b.ctx, src[k]->type, GGML_MAX_DIMS, src[k]->ne);
			a->data = src[k]->data;
			a->buffer = src[k]->buffer;
			return a;
		};
		auto carry_out = [&](Builder &bd, Carried k, ggml_tensor *t) {
			if (!keep) {
				bd.store(t, src[k]);
				return;
			}
			if (t->view_src)
				t = ggml_cont(bd.b.ctx, t);
			ggml_set_output(t);
			bd.b.stores.push_back(t);	// computed with the rest; the next graphs read it
			bd.b.carried[k] = t;
		};
		std::vector<float> part, wts, lw;	// a part, then the sum; the router's weights
		std::vector<int32_t> sel, lid;
		auto sum = [&](int il, int k, std::vector<float> &v) {
			const uint64_t t = mono_ns();
			pad.point();		// reading the part back, before it goes out
			const uint64_t t2 = mono_ns();
			times.build += t2 - t;
			const bool on = ex->sum(il, k, v);
			times.wait += mono_ns() - t2;
			return on;
		};
		auto graph_run = [&](const GraphKey &k, const std::function<void(Builder &)> &build, std::unique_ptr<Built> &once) -> Built & {
			const uint64_t t0 = mono_ns();
			const bool fresh = !keep || !cache->graphs.count(k);
			Built &b = graph(k, keep, T, hp, build, once);
			d.data[IN_CUR] = part.data();
			d.data[IN_LID] = lid.empty() ? nullptr : lid.data();
			d.data[IN_LW] = lw.empty() ? nullptr : lw.data();
			run(b, d, fresh, t0);
			for (int c = 0; c < C_N; c++)
				if (b.carried[c])
					src[c] = b.carried[c];
			return b;
		};
		times.build += mono_ns() - t_start;	// the step's own setup
		for (int il = m.first; il <= m.last; il++) {
			const LayerW &l = m.L[il];
			const bool first = il == m.first, rq = record && hp.is_recurrent(il);
			std::unique_ptr<Built> once;
			if (rq && rec_qkv.empty()) {
				rec_qkv.resize(hp.n_layer);
				rec_g.resize(hp.n_layer);
				rec_beta.resize(hp.n_layer);
			}
			// A: the mixer's part (and with record, a DeltaNet layer's projections)
			Built &a = graph_run(step_key(3 * il, 0, first ? (m.has_embd ? 1 : 2) : 0), [&](Builder &bd) {
				G &g = bd.g;
				ggml_tensor *r = first ? (m.has_embd ? embed(bd) : bd.in(IN_HIDDEN, GGML_TYPE_F32, E, HC, T))
						       : g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_FINJ));
				if (hp.is_ple(il))
					r = g.ple(l, st, m.ple_table, bd.in(IN_ROWS, GGML_TYPE_I32, hp.ple_heads * T), r, bd.b.stores);
				G::Mix am = g.hc_mix(r, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
				G::DeltaIn rec{};
				bd.out(mixer(bd, l, il, am.cur, rq ? &rec : nullptr));
				if (rq) {	// for the copies: outputs 1-3
					bd.out(rec.qkv3);
					bd.out(rec.g);
					bd.out(rec.beta);
				}
				carry_out(bd, C_RES, r);
				carry_out(bd, C_INJ, am.inject);
			}, once);
			get(a.outs[0], part);
			if (rq) {
				get(a.outs[1], rec_qkv[il]);
				get(a.outs[2], rec_g[il]);
				get(a.outs[3], rec_beta[il]);
			}
			once.reset();
			if (!sum(il, 0, part)) {
				out.left = true;
				return;
			}

			// B: the residual combine, the FFN's mix, the router -> the experts to the host
			Built &b = graph_run(step_key(3 * il + 1, 0, 0), [&](Builder &bd) {
				G &g = bd.g;
				ggml_tensor *rb = g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_INJ));
				G::Mix fm = g.hc_mix(rb, l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up, true, true, il);
				G::Route rt = g.route(l, fm.cur, il);
				bd.out(rt.sel);
				bd.out(rt.wts);
				carry_out(bd, C_RES, rb);
				carry_out(bd, C_X, fm.cur);
				carry_out(bd, C_FINJ, fm.inject);
			}, once);
			get(b.outs[0], sel);
			get(b.outs[1], wts);
			once.reset();
			routes.resize(hp.n_layer);
			routes[il] = sel;
			const int mx = local_experts(m, hp.n_used, T, sel, wts, lid, lw);

			// C: this node's experts and rows of the shared expert -> its part
			if (mx > 0 || l.up_sh) {
				Built &cg = graph_run(step_key(3 * il + 2, mx, 0), [&](Builder &bd) {
					G &g = bd.g;
					ggml_tensor *o = nullptr, *x = carried(bd, C_X);
					if (mx > 0)
						o = g.experts(l, x, bd.in(IN_LID, GGML_TYPE_I32, mx, T), bd.in(IN_LW, GGML_TYPE_F32, 1, mx, T), il);
					if (l.up_sh)
						o = o ? ggml_add(bd.b.ctx, o, g.shared(l, x, il)) : g.shared(l, x, il);
					bd.out(o);
				}, once);
				get(cg.outs[0], part);
				once.reset();
			} else
				part.assign((size_t)E * T, 0.0f);
			if (!sum(il, 1, part)) {
				out.left = true;
				return;
			}
		}

		// the last combine, then the head (this node's rows) and the hidden state (for the next
		// nodes, and state_hash)
		std::unique_ptr<Built> once;
		Built &f = graph_run(step_key(3 * hp.n_layer, 0, head_flags), [&](Builder &bd) {
			ggml_tensor *r = bd.g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_FINJ));
			bd.out(r);
			if (head)
				bd.out(head_graph(bd.g, m, r, in.all_logits));
		}, once);
		get(f.outs[0], out.hidden);
		if (head)
			get(f.outs[1], out.logits);
		state_hash = 1469598103934665603ull;	// FNV-1a over the words of the hidden state: equal on
		for (float x : out.hidden) {		// the nodes of a split layer
			uint32_t w;
			memcpy(&w, &x, sizeof(w));
			state_hash = (state_hash ^ w) * 1099511628211ull;
		}
		if (head)
			out.hidden.clear();
	}
	const uint64_t tp = mono_ns();	// reading the results back
	pad.point();
	times.build += mono_ns() - tp;
	times.mem = pad.mem_ns;
	times.pad = pad.pad_ns;
	st.n_past += T;
}

namespace {

void put(std::vector<char> &out, const void *p, size_t n)
{
	out.insert(out.end(), (const char *)p, (const char *)p + n);
}

// rows [a, b) of a 2-d state tensor
void put_rows(std::vector<char> &out, const ggml_tensor *t, int64_t a, int64_t b)
{
	const size_t at = out.size(), n = (size_t)(b - a) * t->nb[1];
	out.resize(at + n);
	if (n)
		ggml_backend_tensor_get(t, out.data() + at, a * t->nb[1], n);
}

struct Reader {
	const char *p, *end;
	const char *take(size_t n)
	{
		if ((size_t)(end - p) < n)
			die("replay: the primary's step is %zu bytes short", n - (end - p));
		const char *r = p;
		p += n;
		return r;
	}
	void rows(ggml_tensor *t, int64_t a, int64_t b)
	{
		const size_t n = (size_t)(b - a) * t->nb[1];
		if (n)
			ggml_backend_tensor_set(t, take(n), a * t->nb[1], n);
	}
};

// the blocks of kp cells a step from n_past to n_end completes (QSA pools them)
std::pair<int64_t, int64_t> new_blocks(int n_past, int n_end, int kp)
{
	return { n_past / kp, n_end / kp };
}

} // namespace

void Runner::pack(const State &st, int n_past, int T, std::vector<char> &out) const
{
	const Hparams &hp = m.hl;
	out.clear();
	if ((int)st.tokens.size() < n_past + T || st.n_past != n_past + T)
		die("pack: the state is not after the step %d + %d", n_past, T);
	put(out, st.tokens.data() + n_past, T * sizeof(int32_t));
	for (int il = m.first; il <= m.last; il++) {
		if (hp.is_ple(il)) {		// the history's last min(T, cols) columns
			const ggml_tensor *h = st.ple_hist;
			const int64_t cols = h->ne[0], C = h->ne[1], n = std::min<int64_t>(T, cols);
			std::vector<float> all(cols * C);
			ggml_backend_tensor_get(h, all.data(), 0, ggml_nbytes(h));
			for (int64_t c = 0; c < C; c++)
				put(out, all.data() + c * cols + cols - n, n * sizeof(float));
		}
		if (hp.is_recurrent(il)) {
			if (rec_qkv.empty() || rec_qkv[il].size() != (size_t)hp.qkv_dim() * T ||
			    rec_g[il].size() != (size_t)hp.ssm_vheads * T || rec_beta[il].size() != (size_t)hp.ssm_vheads * T)
				die("pack: layer %d's projections were not recorded for %d tokens", il, T);
			put(out, rec_qkv[il].data(), rec_qkv[il].size() * sizeof(float));
			put(out, rec_g[il].data(), rec_g[il].size() * sizeof(float));
			put(out, rec_beta[il].data(), rec_beta[il].size() * sizeof(float));
			continue;
		}
		put_rows(out, st.k[il], n_past, n_past + T);
		put_rows(out, st.v[il], n_past, n_past + T);
		if (hp.is_qsa(il)) {
			put_rows(out, st.idx_raw[il], n_past, n_past + T);
			const auto [a, b] = new_blocks(n_past, n_past + T, hp.kpool);
			put_rows(out, st.idx_pool[il], a, b);
		}
	}
}

void Runner::replay(State &st, const char *data, size_t n, int T)
{
	const Hparams &hp = m.hl;
	const int n_past = st.n_past;
	if (n_past + T > st.n_ctx)
		die("replay: context %d exceeds %d", n_past + T, st.n_ctx);
	Reader rd{ data, data + n };
	const int32_t *tok = (const int32_t *)rd.take(T * sizeof(int32_t));
	st.tokens.insert(st.tokens.end(), tok, tok + T);
	std::vector<std::tuple<int, const float *, const float *, const float *>> dn;	// layer, qkv, g, beta
	for (int il = m.first; il <= m.last; il++) {
		if (hp.is_ple(il)) {
			ggml_tensor *h = st.ple_hist;
			const int64_t cols = h->ne[0], C = h->ne[1], k = std::min<int64_t>(T, cols);
			std::vector<float> all(cols * C);
			ggml_backend_tensor_get(h, all.data(), 0, ggml_nbytes(h));
			const float *nw = (const float *)rd.take(C * k * sizeof(float));
			for (int64_t c = 0; c < C; c++) {
				float *row = all.data() + c * cols;
				std::memmove(row, row + k, (cols - k) * sizeof(float));
				std::memcpy(row + cols - k, nw + c * k, k * sizeof(float));
			}
			ggml_backend_tensor_set(h, all.data(), 0, ggml_nbytes(h));
		}
		if (hp.is_recurrent(il)) {
			const float *q = (const float *)rd.take((size_t)hp.qkv_dim() * T * sizeof(float));
			const float *g = (const float *)rd.take((size_t)hp.ssm_vheads * T * sizeof(float));
			const float *b = (const float *)rd.take((size_t)hp.ssm_vheads * T * sizeof(float));
			dn.emplace_back(il, q, g, b);
			continue;
		}
		rd.rows(st.k[il], n_past, n_past + T);
		rd.rows(st.v[il], n_past, n_past + T);
		if (hp.is_qsa(il)) {
			rd.rows(st.idx_raw[il], n_past, n_past + T);
			const auto [a, b] = new_blocks(n_past, n_past + T, hp.kpool);
			rd.rows(st.idx_pool[il], a, b);
		}
	}
	if (rd.p != rd.end)
		die("replay: %zu bytes left of the primary's step", (size_t)(rd.end - rd.p));
	times = {};
	pad.mem_ns = pad.pad_ns = 0;
	if (!dn.empty()) {	// the recurrences in one graph, on the primary's projections
		const uint64_t t0 = mono_ns();
		if (graph_mem.size() < graph_bytes(SPLIT_NODES))
			graph_mem.resize(graph_bytes(SPLIT_NODES));
		ggml_init_params ip = { graph_bytes(SPLIT_NODES), graph_mem.data(), true };
		ggml_context *ctx = ggml_init(ip);
		ggml_cgraph *gf = ggml_new_graph_custom(ctx, SPLIT_NODES, false);
		G g{ ctx, hp, T, nullptr };
		std::vector<std::pair<ggml_tensor *, const float *>> ins;
		for (const auto &[il, q, gg, b] : dn) {
			ggml_tensor *tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hp.qkv_dim(), T, 1);
			ggml_tensor *tg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hp.ssm_vheads, T, 1);
			ggml_tensor *tb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hp.ssm_vheads, T, 1);
			for (ggml_tensor *t : { tq, tg, tb })
				ggml_set_input(t);
			ins.insert(ins.end(), { { tq, q }, { tg, gg }, { tb, b } });
			std::vector<ggml_tensor *> stores;
			g.deltanet_recur(m.L[il], st, il, tq, tg, tb, stores);
			for (ggml_tensor *t : stores)
				ggml_build_forward_expand(gf, t);
		}
		if (!ggml_gallocr_alloc_graph(ga, gf))
			die("cannot allocate the replay graph");
		for (const auto &[t, d] : ins)
			ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));
		pad.point();
		const uint64_t t1 = mono_ns();
		pad.compute(be, gf);
		times.build = t1 - t0;
		times.compute = mono_ns() - t1;
		times.graphs = 1;
		ggml_free(ctx);
		const uint64_t tp = mono_ns();
		pad.point();
		times.build += mono_ns() - tp;
		times.mem = pad.mem_ns;
		times.pad = pad.pad_ns;
	}
	st.n_past += T;
}

void Runner::head(const float *hidden, int T, StepOut &out)
{
	const uint64_t t_start = mono_ns();
	const Hparams &hp = m.hp;
	if (!m.has_head || m.has_layers())
		die("Runner::head is for a node with only rows of the head");
	times = {};
	pad.mem_ns = pad.pad_ns = 0;
	if (cache->graphs.size() > KEPT_GRAPHS)
		cache->clear();
	const bool keep = T == 1 && !probes;
	const GraphKey k{ 0, -2, 0, 0, 0, 0, 0 };
	const bool fresh = !keep || !cache->graphs.count(k);
	std::unique_ptr<Built> once;
	Built &b = graph(k, keep, T, hp, [&](Builder &bd) {
		bd.out(head_graph(bd.g, m, bd.in(IN_HIDDEN, GGML_TYPE_F32, hp.n_embd, hp.hc, T), false));
	}, once);
	Inputs d;
	d.T = T;
	d.data[IN_HIDDEN] = hidden;
	run(b, d, fresh, t_start);
	get(b.outs[0], out.logits);
	const uint64_t tp = mono_ns();
	pad.point();
	times.build += mono_ns() - tp;
	times.mem = pad.mem_ns;
	times.pad = pad.pad_ns;
}

int greedy(const float *logits, int n_vocab)
{
	int best = 0;
	for (int i = 1; i < n_vocab; i++)
		if (logits[i] > logits[best])
			best = i;
	return best;
}
