// A step's order of ops is part of its correctness. The state is read and written by the step's
// graphs, and ggml runs a graph's nodes in the order they were added:
//   - a QSA layer stores this step's keys and values before its attention reads the cache
//     (added right there, in G::attention);
//   - recurrent state (DeltaNet conv and ssm state, PLE conv history) and the values carried to
//     the next graph are read by the graph and written back at its end (Built::stores, added
//     after the outputs).
// Split into graphs at the all-reduces, every graph holds whole layers' state reads and writes, so the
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
// IN_EMBD, IN_PLE: the tables' rows the step reads (tables.h), as floats
enum In { IN_EMBD, IN_HIDDEN, IN_CUR, IN_PLE, IN_POS, IN_MASK, IN_KV_IDX, IN_LID, IN_LW, IN_N };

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
// the State whose tensors it reads and writes (State::id, 0 for none). place: -1 a whole step,
// 3 il + 0, 1, 2 a split layer's graphs, 3 n_layer the last one. n_kv, n_pool, n_new: the step's
// attention cells and QSA inputs (0 on a node with no attention layer); mx: this node's experts per
// token (graph C).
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

	static size_t size(const Built &b) { return b.mem.size() + ggml_gallocr_get_buffer_size(b.ga, 0); }

	Built &keep(const GraphKey &k, std::unique_ptr<Built> b)
	{
		bytes += size(*b);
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
		shapes.clear();
		bytes = 0;
	}

	// The graphs kept for a state are of the shape of its last steps (cells, QSA pool; 0, 0 on a node
	// with no attention layer): when they grow (every few hundred positions) or the state is restored
	// elsewhere, the older shapes do not come back, and go.
	std::map<uint64_t, std::pair<int, int>> shapes;
	void reshape(uint64_t state, std::pair<int, int> now)
	{
		auto [it, fresh] = shapes.try_emplace(state, now);
		if (fresh || it->second == now)
			return;
		it->second = now;
		for (auto k = first(state); k != graphs.end() && k->first.state == state;)
			k = (k->first.n_kv == now.first && k->first.n_pool == now.second) ? std::next(k) : drop(k);
	}
	void forget(uint64_t state)
	{
		shapes.erase(state);
		for (auto k = first(state); k != graphs.end() && k->first.state == state;)
			k = drop(k);
	}
	It first(uint64_t state) { return graphs.lower_bound(GraphKey{ state, INT32_MIN, 0, 0, 0, 0, 0 }); }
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
constexpr size_t KEPT_GRAPHS = 4096;	// more before a step, and the kept graphs are dropped (old steps'
					// shapes; never a step's under way, whose graphs read each other)

} // namespace

Runner::Runner(Model &m_, ggml_backend_t be_) : m(m_), be(be_), pad(m_.w), cache(std::make_unique<GraphCache>())
{
	ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
}

Runner::~Runner()
{
	cache.reset();
	ggml_gallocr_free(ga);
}

void Runner::forget(const State &st)
{
	if (stepping.count(st.id))
		die("Runner::forget: a state whose step is under way");
	cache->forget(st.id);
}

RowSource &Runner::row_source()
{
	if (rows)
		return *rows;
	if (!file_rows)
		file_rows = std::make_unique<FileRows>(m.g.paths, m.tables);
	return *file_rows;
}

// The values a step of T tokens carries from graph to graph when its graphs are not kept: the
// step's own, so that another state's step may run while it waits in an all-reduce
std::unique_ptr<Carry> Runner::carry(int T)
{
	const Hparams &hp = m.hl;
	auto c = std::make_unique<Carry>();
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
	return c;
}

// Too many graphs kept (old steps' shapes): those of the states whose step is not under way go
// (a step's graphs read each other's outputs)
void Runner::drop_graphs()
{
	if (cache->graphs.size() <= KEPT_GRAPHS)
		return;
	for (auto it = cache->graphs.begin(); it != cache->graphs.end();)
		if (stepping.count(it->first.state))
			++it;
		else
			it = cache->drop(it);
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

// One step's inputs and shapes, and what its graphs are built from (Runner::step).
struct Runner::StepRun {
	Runner &r;
	State &st;
	const StepIn &in;
	StepOut &out;
	Exchange *ex;
	const Model &m;
	const Hparams &hp;
	const int T, n_past, n_end, n_kv, E, HC;
	const bool head, keep;
	const int head_flags;
	bool attends = false;			// a layer of this node has attention: graphs differ by the context
	std::vector<int32_t> pos;		// rope positions
	std::vector<float> rows[TAB_N];		// the tables' rows the step reads
	std::vector<int64_t> cells;		// where this step's keys and values go
	std::vector<ggml_fp16_t> mask;		// causal, if a layer attends without an indexer
	Inputs d;
	QsaIn::Shape qs;
	const QsaIn no_qsa;			// for attention without an indexer

	StepRun(Runner &r_, State &st_, const StepIn &in_, StepOut &out_, Exchange *ex_)
		: r(r_), st(st_), in(in_), out(out_), ex(ex_), m(r_.m), hp(r_.m.hl), T(in_.T), n_past(st_.n_past),
		  n_end(n_past + T), n_kv(kv_cells(st_, n_end)), E(hp.n_embd), HC(hp.hc), head(m.has_head && !in_.skip_head),
		  keep(T == 1 && !r_.probes), head_flags((head ? 1 : 0) | (in_.all_logits ? 2 : 0))
	{
		for (int il = m.first; il <= m.last; il++)
			attends = attends || !hp.is_recurrent(il);
		qs = QsaIn::shape(hp, n_past, T);
	}

	// the step's inputs; the tokens join the state's. False: the tables' rows could not be had
	bool prepare()
	{
		pos = rope_positions(n_past, T);
		cells.resize(T);
		for (int i = 0; i < T; i++)
			cells[i] = n_past + i;
		for (int il = m.first; il <= m.last; il++)
			if (!hp.is_recurrent(il) && !hp.is_qsa(il)) {
				mask = causal_mask(n_past, T, n_kv);
				break;
			}
		if (in.tokens)
			st.tokens.insert(st.tokens.end(), in.tokens, in.tokens + T);
		if (m.tables[TAB_PLE].there && (int)st.tokens.size() < n_end)
			die("the PLE layer needs the token ids");
		StepRows ids;
		step_rows(hp, m.tables, st.tokens, T, ids);
		RowSource &src = r.row_source();
		for (int t = 0; t < TAB_N; t++) {
			if (!m.tables[t].there)
				continue;
			rows[t].resize(ids.ids[t].size() * m.tables[t].row_len);
			auto read = [&] { return src.read((TableId)t, ids.ids[t].data(), ids.ids[t].size(), rows[t].data()); };
			if (!(src.waits() ? r.away(read) : read()))
				return false;
		}
		d.T = T;
		d.n_past = n_past;
		d.n_kv = n_kv;
		d.data[IN_EMBD] = rows[TAB_EMBD].empty() ? nullptr : rows[TAB_EMBD].data();
		d.data[IN_HIDDEN] = in.hidden;
		d.data[IN_PLE] = rows[TAB_PLE].empty() ? nullptr : rows[TAB_PLE].data();
		d.data[IN_POS] = pos.data();
		d.data[IN_MASK] = mask.empty() ? nullptr : mask.data();
		d.data[IN_KV_IDX] = cells.data();
		return true;
	}

	// a layer's mixer on x, its writes to the state in stores
	ggml_tensor *mixer(Builder &bd, const LayerW &l, int il, ggml_tensor *x)
	{
		if (hp.is_recurrent(il))
			return bd.g.deltanet(l, st, il, x, bd.b.stores);
		ggml_tensor *p = bd.in(IN_POS, GGML_TYPE_I32, 4 * T);
		ggml_tensor *msk = mask.empty() ? nullptr : bd.in(IN_MASK, GGML_TYPE_F16, n_kv, T);
		ggml_tensor *kvi = bd.in(IN_KV_IDX, GGML_TYPE_I64, T);
		return bd.g.attention(bd.b.gf, l, st, il, x, p, msk, kvi, n_kv, hp.is_qsa(il) ? bd.qsa(n_past, n_kv) : no_qsa);
	}

	// the first layer's input: the tokens' embeddings, hc times
	ggml_tensor *embed(Builder &bd)
	{
		ggml_tensor *e = bd.in(IN_EMBD, GGML_TYPE_F32, E, T);
		return bd.g.probe(ggml_repeat_4d(bd.b.ctx, ggml_reshape_3d(bd.b.ctx, e, E, 1, T), E, HC, T, 1), "hc_init");
	}

	ggml_tensor *ple(Builder &bd, const LayerW &l, ggml_tensor *res)
	{
		return bd.g.ple(l, st, bd.in(IN_PLE, GGML_TYPE_F32, hp.ple_dim * hp.ple_heads, T), res, bd.b.stores);
	}

	// a graph of this step: the step's shape for all of them, as a kept split graph reads the one before
	// it (built for a step of the same shape). With no attention layer, every context's graphs are the same
	GraphKey key(int place, int mx, int flags) const
	{
		return attends ? GraphKey{ st.id, place, n_kv, qs.n_pool, qs.n_new, mx, flags }
			       : GraphKey{ st.id, place, 0, 0, 0, mx, flags };
	}
};

bool Runner::away(const std::function<bool()> &wait)
{
	const uint64_t t = mono_ns();
	pad.point();		// what it did up to here, before what it made goes out
	const uint64_t slept = pad.settle();
	const uint64_t t2 = mono_ns();
	times.build += t2 - t - slept;
	times.compute += slept;
	// another state's step may run meanwhile: this one's times and padding put aside
	const StepTimes mine = times;
	const PadCounts padded = pad.n;
	const bool on = wait();
	times = mine;
	pad.n = padded;
	pad.resume();
	times.wait += mono_ns() - t2;
	return on;
}

void Runner::settle_step()
{
	const uint64_t tp = mono_ns();	// reading the results back
	pad.point();
	const uint64_t slept = pad.settle();
	times.build += mono_ns() - tp - slept;
	times.compute += slept;
}

void Runner::step(State &st, const StepIn &in, StepOut &out, Exchange *ex)
{
	const uint64_t t_start = mono_ns();
	if (in.T <= 0 || in.T > UBATCH)
		die("a step of %d tokens: 1 to %d", in.T, UBATCH);
	if (!m.has_layers())
		die("this node has no layers: a node of the head alone is not run");
	if (st.n_past + in.T > st.n_ctx)
		die("context %d exceeds %d", st.n_past + in.T, st.n_ctx);
	if (stepping.count(st.id))
		die("Runner::step: a state whose step is under way");
	if (m.has_embd && !in.tokens)
		die("the first node needs the token ids");
	if (!m.has_embd && !in.hidden)
		die("this node needs the hidden state of the node before");
	StepRun s(*this, st, in, out, ex);
	times = {};
	pad.n = {};
	pad.resume();
	out_probes.clear();
	if (s.keep)
		cache->reshape(st.id, s.attends ? std::pair<int, int>{ s.n_kv, s.qs.n_pool } : std::pair<int, int>{ 0, 0 });
	drop_graphs();
	stepping.insert(st.id);
	struct Done {		// however the step ends
		Runner &r;
		uint64_t id;
		StepOut &out;
		~Done()
		{
			r.stepping.erase(id);
			out.times = r.times;
		}
	} done{ *this, st.id, out };
	if (!s.prepare()) {		// its tokens joined the state, no rows came: it is given up
		out.left = true;
		return;
	}
	if (!ex)
		whole(s, t_start);
	else if (!layers(s, t_start)) {
		out.left = true;
		return;
	}
	settle_step();
	times.late = pad.n.late_ns;
	st.n_past += s.T;
}

// Without an exchange: the same ops as split layers, with the experts chosen in the graph, all in one
// graph.
void Runner::whole(StepRun &s, uint64_t t_start)
{
	const Hparams &hp = s.hp;
	const GraphKey k = s.key(-1, 0, s.head_flags);
	std::unique_ptr<Built> once;
	const bool fresh = !s.keep || !cache->graphs.count(k);
	Built &b = graph(k, s.keep, s.T, hp, [&](Builder &bd) {
		G &g = bd.g;
		ggml_tensor *res = m.has_embd ? s.embed(bd) : bd.in(IN_HIDDEN, GGML_TYPE_F32, s.E, s.HC, s.T);
		for (int il = m.first; il <= m.last; il++) {
			const LayerW &l = m.L[il];
			if (hp.is_ple(il))
				res = s.ple(bd, l, res);
			G::Mix am = g.hc_mix(res, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
			res = g.hc_combine(res, s.mixer(bd, l, il, am.cur), am.inject);
			G::Mix fm = g.hc_mix(res, l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up, true, true, il);
			ggml_tensor *cur = g.probe(g.ffn(l, fm.cur, il), "ffn_out", il);
			res = g.probe(g.hc_combine(res, cur, fm.inject), "l_last", il);
		}
		bd.out(s.head ? head_graph(g, m, res, s.in.all_logits) : res);
	}, once);
	run(b, s.d, fresh, t_start);
	get(b.outs[0], s.head ? s.out.logits : s.out.hidden);
}

// With an exchange, a layer is three graphs cut where the partial results are summed
// (the design notes, section 4): A, the mixer's mix and this node's heads of the mixer
// -> its partial sum, summed; B, the residual combine, the FFN's mix and the router -> the experts, read
// back; C, this node's experts and rows of the shared expert -> its partial sum, summed. The FFN's
// combine opens the next layer's A (or the last graph, with the head). Between the graphs only the
// partial sums and the router's choice go through the host; the rest is carried in the node's memory
// (Carry). False: the exchange said to leave the step.
bool Runner::layers(StepRun &s, uint64_t t_start)
{
	const Hparams &hp = s.hp;
	const int E = s.E, HC = s.HC, T = s.T;
	const bool keep = s.keep;
	// the carried values the next graph reads: a kept graph's outputs, or else the Carry's tensors
	// (written at the end of each graph)
	ggml_tensor *src[C_N] = {};
	std::unique_ptr<Carry> own;
	if (!keep) {
		own = carry(T);
		for (int k = 0; k < C_N; k++)
			src[k] = own->v[k];
	}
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
	std::vector<float> partial, wts, lw;	// a partial sum, then the sum; the router's weights
	std::vector<int32_t> sel, lid;
	auto sum = [&](int il, int k) { return away([&] { return s.ex->sum(il, k, partial); }); };
	auto graph_run = [&](const GraphKey &k, const std::function<void(Builder &)> &build, std::unique_ptr<Built> &once) -> Built & {
		const uint64_t t0 = mono_ns();
		const bool fresh = !keep || !cache->graphs.count(k);
		Built &b = graph(k, keep, T, hp, build, once);
		s.d.data[IN_CUR] = partial.data();
		s.d.data[IN_LID] = lid.empty() ? nullptr : lid.data();
		s.d.data[IN_LW] = lw.empty() ? nullptr : lw.data();
		run(b, s.d, fresh, t0);
		for (int c = 0; c < C_N; c++)
			if (b.carried[c])
				src[c] = b.carried[c];
		return b;
	};
	times.build += mono_ns() - t_start;	// the step's own setup
	for (int il = m.first; il <= m.last; il++) {
		const LayerW &l = m.L[il];
		const bool first = il == m.first;
		std::unique_ptr<Built> once;
		// A: the mixer's partial sum
		Built &a = graph_run(s.key(3 * il, 0, first ? (m.has_embd ? 1 : 2) : 0), [&](Builder &bd) {
			G &g = bd.g;
			ggml_tensor *r = first ? (m.has_embd ? s.embed(bd) : bd.in(IN_HIDDEN, GGML_TYPE_F32, E, HC, T))
					       : g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_FINJ));
			if (hp.is_ple(il))
				r = s.ple(bd, l, r);
			G::Mix am = g.hc_mix(r, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
			bd.out(s.mixer(bd, l, il, am.cur));
			carry_out(bd, C_RES, r);
			carry_out(bd, C_INJ, am.inject);
		}, once);
		get(a.outs[0], partial);
		once.reset();
		if (!sum(il, 0))
			return false;

		// B: the residual combine, the FFN's mix, the router -> the experts to the host
		Built &b = graph_run(s.key(3 * il + 1, 0, 0), [&](Builder &bd) {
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
		if (diag) {
			routes.resize(hp.n_layer);
			routes[il] = sel;
		}
		const int mx = local_experts(m, hp.n_used, T, sel, wts, lid, lw);

		// C: this node's experts and rows of the shared expert -> its partial sum
		if (mx > 0 || l.up_sh) {
			Built &cg = graph_run(s.key(3 * il + 2, mx, 0), [&](Builder &bd) {
				G &g = bd.g;
				ggml_tensor *o = nullptr, *x = carried(bd, C_X);
				if (mx > 0)
					o = g.experts(l, x, bd.in(IN_LID, GGML_TYPE_I32, mx, T), bd.in(IN_LW, GGML_TYPE_F32, 1, mx, T), il);
				if (l.up_sh)
					o = o ? ggml_add(bd.b.ctx, o, g.shared(l, x, il)) : g.shared(l, x, il);
				bd.out(o);
			}, once);
			get(cg.outs[0], partial);
			once.reset();
		} else
			partial.assign((size_t)E * T, 0.0f);
		if (!sum(il, 1))
			return false;
	}

	// the last combine, then the head (this node's rows) and the hidden state (for the next
	// nodes, and state_hash)
	std::unique_ptr<Built> once;
	Built &f = graph_run(s.key(3 * hp.n_layer, 0, s.head_flags), [&](Builder &bd) {
		ggml_tensor *r = bd.g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_FINJ));
		bd.out(r);
		if (s.head)
			bd.out(head_graph(bd.g, m, r, s.in.all_logits));
	}, once);
	get(f.outs[0], s.out.hidden);
	if (s.head)
		get(f.outs[1], s.out.logits);
	if (diag) {
		state_hash = 1469598103934665603ull;	// FNV-1a over the words of the hidden state: equal
		for (float x : s.out.hidden) {		// on the nodes of a split layer
			uint32_t w;
			memcpy(&w, &x, sizeof(w));
			state_hash = (state_hash ^ w) * 1099511628211ull;
		}
	}
	if (s.head)
		s.out.hidden.clear();
	return true;
}

int greedy(const float *logits, int n_vocab)
{
	int best = 0;
	for (int i = 1; i < n_vocab; i++)
		if (logits[i] > logits[best])
			best = i;
	return best;
}
