// A step's order of ops is part of its correctness. The state is read and written by the step's
// graphs, and ggml runs a graph's nodes in the order they were added:
//   - a QSA layer stores this step's keys and values before its attention reads the cache
//     (added right there, in G::attention);
//   - recurrent state (DeltaNet conv and ssm state, PLE conv history) is read by its layer and
//     written back at the end of the graph (collected in Graphs::stores, added after the outputs).
// Split into graphs at the syncs, every graph holds whole layers' state reads and writes, so the
// same holds for each.
#include "runner.h"

#include <cstring>

#include "graph.h"
#include "util.h"

namespace {

// The graphs of one step, one at a time: built into Runner::graph_mem, allocated, inputs set from
// host memory, computed (with the CPU padded if it is), outputs and probes read back. Times go to
// Runner::times: a graph's build from begin() (or the step's start) to its compute.
struct Graphs {
	Runner &r;
	const Hparams &hp;
	const int T;
	const size_t n_nodes;		// a graph's capacity
	std::vector<std::pair<std::string, ggml_tensor *>> named;	// probes of the graph (G::probe)
	G g;
	ggml_context *ctx = nullptr;
	ggml_cgraph *gf = nullptr;
	std::vector<std::pair<ggml_tensor *, const void *>> ins;
	std::vector<ggml_tensor *> outs, stores;
	ggml_tensor *pos = nullptr, *mask = nullptr;	// inputs every attention layer of the graph shares
	QsaIn qi;
	bool has_qi = false;
	uint64_t t0 = 0;

	Graphs(Runner &r_, const Hparams &hp_, int T_, size_t n)
		: r(r_), hp(hp_), T(T_), n_nodes(n), g{ nullptr, hp_, T_, r_.probes ? &named : nullptr }
	{
	}

	void begin(uint64_t start = 0)
	{
		t0 = start ? start : mono_ns();
		const size_t need = ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false);
		if (r.graph_mem.size() < need)
			r.graph_mem.resize(need);
		ggml_init_params ip = { need, r.graph_mem.data(), true };
		ctx = g.ctx = ggml_init(ip);
		gf = ggml_new_graph_custom(ctx, n_nodes, false);
		ins.clear();
		outs.clear();
		stores.clear();
		pos = mask = nullptr;
		qi = QsaIn();
		has_qi = false;
	}

	ggml_tensor *in(ggml_type t, int64_t n0, int64_t n1, int64_t n2, const void *data)
	{
		ggml_tensor *x = ggml_new_tensor_3d(ctx, t, n0, n1, n2);
		ggml_set_input(x);
		ins.push_back({ x, data });
		return x;
	}

	ggml_tensor *positions(const std::vector<int32_t> &p)
	{
		if (!pos)
			pos = in(GGML_TYPE_I32, 4 * T, 1, 1, p.data());
		return pos;
	}

	// the causal mask, if the step has a layer that reads it
	ggml_tensor *causal(const std::vector<ggml_fp16_t> &m, int n_kv)
	{
		if (!mask && !m.empty())
			mask = in(GGML_TYPE_F16, n_kv, T, 1, m.data());
		return mask;
	}

	const QsaIn &qsa(int n_past, int n_kv)
	{
		if (!has_qi)
			qi.build(ctx, hp, n_past, T, n_kv);
		has_qi = true;
		return qi;
	}

	// an output to read back; a view gets a copy (the allocator does not keep a view's source)
	ggml_tensor *out(ggml_tensor *t)
	{
		if (t->view_src)
			t = ggml_cont(ctx, t);
		ggml_set_output(t);
		outs.push_back(t);
		return t;
	}

	void compute()
	{
		for (ggml_tensor *t : outs)
			ggml_build_forward_expand(gf, t);
		for (ggml_tensor *t : stores)
			ggml_build_forward_expand(gf, t);
		for (const auto &[name, t] : named)	// probe copies of views (G::probe)
			ggml_build_forward_expand(gf, t);
		if (!ggml_gallocr_alloc_graph(r.ga, gf))
			die("cannot allocate the compute graph");
		for (auto &[t, data] : ins)
			if (t->buffer)		// inputs no op reads are not allocated
				ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
		if (has_qi)
			qi.set();
		r.pad.point();		// building the graph and the host's work since the last graph
		const uint64_t t1 = mono_ns();
		r.pad.compute(r.be, gf);
		r.times.build += t1 - t0;
		r.times.compute += mono_ns() - t1;
		r.times.graphs++;
		for (const auto &[name, t] : named) {
			if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
				die("probe %s is not contiguous f32", name.c_str());
			Probe p{ name, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, std::vector<float>(ggml_nelements(t)) };
			ggml_backend_tensor_get(t, p.data.data(), 0, ggml_nbytes(t));
			r.out_probes.push_back(std::move(p));
		}
		named.clear();
	}

	template <class V> void get(ggml_tensor *t, V &v)
	{
		v.resize(ggml_nbytes(t) / sizeof(v[0]));
		ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
	}

	void end() { ggml_free(ctx); }
};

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

} // namespace

Runner::Runner(Model &m_, ggml_backend_t be_) : m(m_), be(be_), pad(m_.w)
{
	ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
}

Runner::~Runner()
{
	ggml_gallocr_free(ga);
}

// With an exchange, a layer is three graphs cut where the partial results are summed
// (the design notes, section 4): A, the mixer's mix and this node's heads of the mixer
// -> its part, summed; B, the residual combine, the FFN's mix and the router -> the experts, read
// back; C, this node's experts and rows of the shared expert -> its part, summed. The FFN's
// combine opens the next layer's A (or the last graph, with the head). Without one, the same ops
// with the experts chosen in the graph, all in one graph.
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

	const std::vector<int32_t> pos = rope_positions(n_past, T);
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

	Graphs gr(*this, hp, T, split ? 4096 : 32768);
	G &g = gr.g;
	const QsaIn no_qsa;			// for attention without an indexer
	std::vector<float> h_res, h_cur, h_inj, h_x, h_finj, h_wts, lw;	// carried between graphs
	std::vector<int32_t> sel, lid;
	auto sum = [&](int il, int k, std::vector<float> &v) {
		const uint64_t t = mono_ns();
		pad.point();		// reading the part back, before it goes out
		const uint64_t t2 = mono_ns();
		times.build += t2 - t;
		ex->sum(il, k, v);
		times.wait += mono_ns() - t2;
	};

	gr.begin(t_start);
	ggml_tensor *res;
	if (m.has_embd) {
		ggml_tensor *e = ggml_get_rows(gr.ctx, m.tok_embd, gr.in(GGML_TYPE_I32, T, 1, 1, in.tokens));
		res = g.probe(ggml_repeat_4d(gr.ctx, ggml_reshape_3d(gr.ctx, e, E, 1, T), E, HC, T, 1), "hc_init");
	} else
		res = gr.in(GGML_TYPE_F32, E, HC, T, in.hidden);

	for (int il = m.first; il <= m.last; il++) {
		const LayerW &l = m.L[il];
		if (hp.is_ple(il))
			res = g.ple(l, st, m.ple_table, gr.in(GGML_TYPE_I32, hp.ple_heads * T, 1, 1, rows.data()), res, gr.stores);
		G::Mix am = g.hc_mix(res, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
		ggml_tensor *cur, *inj = am.inject;
		if (hp.is_recurrent(il))
			cur = g.deltanet(l, st, il, am.cur, gr.stores);
		else {
			ggml_tensor *p = gr.positions(pos), *msk = gr.causal(mask, n_kv);
			const QsaIn &qi = hp.is_qsa(il) ? gr.qsa(n_past, n_kv) : no_qsa;
			cur = g.attention(gr.gf, l, st, il, am.cur, p, msk, n_past, n_kv, qi);
		}
		if (split) {		// end of A: the mixer's part summed
			ggml_tensor *o_r = gr.out(res), *o_inj = gr.out(inj), *o_c = gr.out(cur);
			gr.compute();
			gr.get(o_r, h_res);
			gr.get(o_inj, h_inj);
			gr.get(o_c, h_cur);
			gr.end();
			sum(il, 0, h_cur);
			gr.begin();		// B
			res = gr.in(GGML_TYPE_F32, E, HC, T, h_res.data());
			cur = gr.in(GGML_TYPE_F32, E, T, 1, h_cur.data());
			inj = gr.in(GGML_TYPE_F32, HC, T, 1, h_inj.data());
		}
		res = g.hc_combine(res, cur, inj);
		G::Mix fm = g.hc_mix(res, l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up, true, true, il);
		ggml_tensor *finj = fm.inject;
		if (!split)
			cur = g.probe(g.ffn(l, fm.cur, il), "ffn_out", il);
		else {			// end of B: the router's experts to the host, which keeps this node's
			G::Route rt = g.route(l, fm.cur, il);
			ggml_tensor *o_r = gr.out(res), *o_x = gr.out(fm.cur), *o_fi = gr.out(finj), *o_sel = gr.out(rt.sel),
				    *o_w = gr.out(rt.wts);
			gr.compute();
			gr.get(o_r, h_res);
			gr.get(o_x, h_x);
			gr.get(o_fi, h_finj);
			gr.get(o_sel, sel);
			gr.get(o_w, h_wts);
			gr.end();
			routes.resize(hp.n_layer);
			routes[il] = sel;
			const int mx = local_experts(m, hp.n_used, T, sel, h_wts, lid, lw);
			gr.begin();		// C: the experts' part, summed
			ggml_tensor *xi = gr.in(GGML_TYPE_F32, E, T, 1, h_x.data()), *o = nullptr;
			if (mx > 0)
				o = g.experts(l, xi, gr.in(GGML_TYPE_I32, mx, T, 1, lid.data()), gr.in(GGML_TYPE_F32, 1, mx, T, lw.data()),
					      il);
			if (l.up_sh)
				o = o ? ggml_add(gr.ctx, o, g.shared(l, xi, il)) : g.shared(l, xi, il);
			if (o) {
				ggml_tensor *o_o = gr.out(o);
				gr.compute();
				gr.get(o_o, h_cur);
			} else
				h_cur.assign((size_t)E * T, 0.0f);
			gr.end();
			sum(il, 1, h_cur);
			gr.begin();		// the next layer's A, or the last graph
			res = gr.in(GGML_TYPE_F32, E, HC, T, h_res.data());
			cur = gr.in(GGML_TYPE_F32, E, T, 1, h_cur.data());
			finj = gr.in(GGML_TYPE_F32, HC, T, 1, h_finj.data());
		}
		res = g.probe(g.hc_combine(res, cur, finj), "l_last", il);
	}

	// the head (this node's rows) or the hidden state for the next node; with an exchange the hidden
	// state also for state_hash
	ggml_tensor *o_res = head && !split ? nullptr : gr.out(res);
	ggml_tensor *o_log = head ? gr.out(head_graph(g, m, res, in.all_logits)) : nullptr;
	gr.compute();
	if (o_res)
		gr.get(o_res, out.hidden);
	if (o_log)
		gr.get(o_log, out.logits);
	gr.end();
	if (split) {
		state_hash = 1469598103934665603ull;	// FNV-1a over the words of the hidden state: equal on
		for (float f : out.hidden) {		// the nodes of a split layer
			uint32_t w;
			memcpy(&w, &f, sizeof(w));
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

void Runner::head(const float *hidden, int T, StepOut &out)
{
	const uint64_t t_start = mono_ns();
	const Hparams &hp = m.hp;
	if (!m.has_head || m.has_layers())
		die("Runner::head is for a node with only rows of the head");
	times = {};
	pad.mem_ns = pad.pad_ns = 0;
	Graphs gr(*this, hp, T, 4096);
	gr.begin(t_start);
	ggml_tensor *o = gr.out(head_graph(gr.g, m, gr.in(GGML_TYPE_F32, hp.n_embd, hp.hc, T, hidden), false));
	gr.compute();
	gr.get(o, out.logits);
	gr.end();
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
