// A step's order of ops is part of its correctness. The state is read and written by the step's
// graphs, and ggml runs a graph's nodes in the order they were added:
//   - a QSA layer stores this step's keys and values before its attention reads the cache
//     (added right there, in G::attention);
//   - recurrent state (DeltaNet conv and ssm state, PLE conv history) and the values carried to
//     the next graph are read by the graph and written back at its end (Built::stores, added
//     after the outputs).
// Split into graphs at the all-reduces, every graph holds whole layers' state reads and writes, so the
// same holds for each. A graph kept (decode steps, a prompt's chunks: graph_cache.h)
// is the same graph run again: what changes from step to step (positions, cells, tokens, experts)
// comes in as inputs, never as a constant in the graph.
#include "model/runner.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>

#include "base/clock.h"
#include "base/util.h"
#include "ggml-cpu.h"
#include "model/built.h"
#include "model/graph.h"
#include "model/graph_cache.h"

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

// The metadata of graphs as they are built, and the allocator of those not kept: the Runner's, reused
// from step to step, or taken along by a step that lets the CPU go mid-graph (Turn)
struct Runner::Scratch {
	std::vector<uint8_t> mem;
	ggml_gallocr_t ga;

	explicit Scratch(ggml_backend_t be) : ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be))) {}
	Scratch(const Scratch &) = delete;
	Scratch &operator=(const Scratch &) = delete;
	~Scratch() { ggml_gallocr_free(ga); }
	size_t bytes() const { return mem.size() + ggml_gallocr_get_buffer_size(ga, 0); }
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
// weights [1, mx, T], mx the most any token has. The rest are padding, with weight 0, which adds
// nothing: experts the token does not use (a token's ids must differ) that other tokens of the step
// do, so that the products read no expert for the padding alone. There are enough: the token with mx
// uses mx of them. Returns mx.
int local_experts(const Model &m, int U, int T, const std::vector<int32_t> &sel, const std::vector<float> &wts,
		  std::vector<int32_t> &lid, std::vector<float> &lw)
{
	auto local = [&](int32_t e) { return e >= m.e_lo && e < m.e_lo + m.n_exp; };
	std::vector<char> used(m.n_exp, 0);	// by any of the step's tokens
	int mx = 0;
	for (int t = 0; t < T; t++) {
		int n = 0;
		for (int k = 0; k < U; k++)
			if (local(sel[t * U + k])) {
				used[sel[t * U + k] - m.e_lo] = 1;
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
				ids[j] = sel[t * U + k] - (int32_t)m.e_lo;
				lw[(size_t)t * mx + j] = wts[t * U + k];
				j++;
			}
		const int own = j;
		for (int32_t e = 0; j < mx; e++) {
			if (e == m.n_exp)
				die("local_experts: no expert of the step left to pad token %d with", t);
			if (used[e] && std::find(ids, ids + own, e) == ids + own)
				ids[j++] = e;
		}
	}
	return mx;
}

constexpr size_t STEP_NODES = 32768;	// a whole step's graph, at most
constexpr size_t SPLIT_NODES = 4096;	// a split layer's graph, at most

} // namespace

Runner::Runner(Model &m_, ggml_backend_t be_)
	: m(m_), be(be_), pad(m_.w), scratch(std::make_unique<Scratch>(be_)), cache(std::make_unique<GraphCache>())
{
}

Runner::~Runner()
{
	cache.reset();
}

GraphStats Runner::graph_stats() const
{
	return cache->stats;
}

void Runner::each_kept(const std::function<void(const GraphKey &, const Built &)> &f) const
{
	for (const auto &[k, b] : cache->graphs)
		f(k, *b);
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
	c->v[C_FINJ] = ggml_new_tensor_2d(c->ctx, GGML_TYPE_F32, hp.hc, T);
	c->buf = ggml_backend_alloc_ctx_tensors(c->ctx, be);
	if (!c->buf)
		die("cannot allocate the carried values");
	return c;
}

// The metadata a graph built in metadata for cap nodes (b) takes when kept, built again in metadata of its own: its
// own tensors, and a graph as large as its nodes or its leafs (its sources that are not nodes: inputs, and tensors
// of other contexts such as the weights). Its bytes, and the graph's size in nodes.
static std::pair<size_t, size_t> kept_meta(const Built &b, size_t cap)
{
	const size_t own = (ggml_used_mem(b.ctx) - ggml_graph_overhead_custom(cap, false)) / ggml_tensor_overhead() + 1;
	std::unordered_set<const ggml_tensor *> nodes, leafs;
	for (int i = 0; i < ggml_graph_n_nodes(b.gf); i++)
		nodes.insert(ggml_graph_node(b.gf, i));
	for (const ggml_tensor *t : nodes)
		for (int j = 0; j < GGML_MAX_SRC && t->src[j]; j++)
			if (!nodes.count(t->src[j]))
				leafs.insert(t->src[j]);
	const size_t size = std::max(nodes.size(), leafs.size()) + 16;
	return { ggml_tensor_overhead() * (own + 4) + ggml_graph_overhead_custom(size, false), size };
}

// A graph's tensors with no place yet: those an allocator will place, or view (the rest are where they are: a value
// a graph before it carries, read where it is)
static std::vector<ggml_tensor *> unplaced(const Built &b)
{
	std::vector<ggml_tensor *> v;
	for (ggml_tensor *t = ggml_get_first_tensor(b.ctx); t; t = ggml_get_next_tensor(b.ctx, t))
		if (!t->buffer)
			v.push_back(t);
	return v;
}

// A graph an allocator has just placed (b; its tensors that had no place before, fresh), moved to a buffer of its
// own of what they reach there: the end of the last one's block, as the allocator's plan rounds each (a plan made for
// this graph: so its size, ggml_gallocr_reserve_n_size), the tensors it placed and their views given the same
// offsets in it; the rest (views of the weights or the state, other graphs' values) are left. So the graph holds its
// metadata and that buffer, and no allocator. An allocator of the graph's own for the while (passing) is freed before
// the buffer is made, so that the two are not held at once. Its size.
static size_t move_out(Built &b, const std::vector<ggml_tensor *> &fresh, ggml_backend_buffer_type_t buft,
		       ggml_gallocr_t passing = nullptr)
{
	ggml_backend_buffer_t from = nullptr;
	for (ggml_tensor *t : fresh)
		if (t->buffer && !t->view_src) {	// placed (an input no op reads is not)
			if (from && t->buffer != from)
				die("a graph placed in more than one buffer");
			from = t->buffer;
		}
	std::vector<std::pair<ggml_tensor *, size_t>> at;	// the tensors to move, at their offsets
	const size_t align = ggml_backend_buft_get_alignment(buft);
	const char *base = from ? (const char *)ggml_backend_buffer_get_base(from) : nullptr;
	size_t end = 0;
	for (ggml_tensor *t : fresh)
		if (from && t->buffer == from) {
			const size_t off = (size_t)((const char *)t->data - base);
			at.emplace_back(t, off);
			if (!t->view_src)
				end = std::max(end, off + GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align));
		}
	if (passing)
		ggml_gallocr_free(passing);
	if (!from)
		return 0;
	b.buf = ggml_backend_buft_alloc_buffer(buft, end);
	if (!b.buf)
		die("cannot allocate a graph's buffer of %zu bytes", end);
	char *to = (char *)ggml_backend_buffer_get_base(b.buf);
	for (const auto &[t, off] : at) {
		t->data = to + off;
		t->buffer = b.buf;
	}
	return end;
}

void Runner::make(Built &b, void *mem, size_t bytes, size_t size, int T, const Hparams &hp,
		  const std::function<void(Builder &)> &build)
{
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
}

Built &Runner::sized(const GraphKey &k, bool keep, int T, const Hparams &hp, const std::function<void(Builder &)> &build,
		     std::unique_ptr<Built> &once)
{
	once = std::make_unique<Built>();	// what the step goes on with: nothing of it is read while sizing
	for (const SizedGraph &g : sizing->graphs)
		if (g.kept == keep && g.T == k.T && g.n_kv == k.n_kv && g.n_pool == k.n_pool && g.n_new == k.n_new &&
		    g.place == k.place && g.mx == k.mx && g.flags == k.flags)
			return *once;
	const size_t cap = k.place == -1 ? STEP_NODES : SPLIT_NODES;
	std::vector<uint8_t> &mem = scratch->mem;
	if (mem.size() < graph_bytes(cap))
		mem.resize(graph_bytes(cap));
	make(*once, mem.data(), graph_bytes(cap), cap, T, hp, build);
	// what the scratch's allocator plans for it: a kept graph's buffer (of its graph built again in its own metadata,
	// the same nodes in the same order: move_out), the scratch's
	size_t buffer = 0;
	ggml_gallocr_reserve_n_size(scratch->ga, once->gf, nullptr, nullptr, &buffer);
	sizing->graphs.push_back({ k.T, k.n_kv, k.n_pool, k.n_new, k.place, k.mx, k.flags, keep,
				   keep ? kept_meta(*once, cap).first : 0, buffer });
	return *once;
}

// The graph for k: kept from an earlier step, or built now by build. A graph to keep is built twice,
// once to count its tensors and once in metadata of that size (kept_meta), placed by the scratch's allocator
// and moved to a buffer of its own (move_out); one the cache does not keep (GraphCache::keep) is in once, as a
// graph not kept is, and freed with it. Every graph is placed by the scratch's allocator, so the scratch's
// buffer is the largest of them all. The step's graph before it is done with. While sizing, built once a key and
// sized (sized).
Built &Runner::graph(StepRun &s, const GraphKey &k, bool keep, int T, const Hparams &hp,
		     const std::function<void(Builder &)> &build, std::unique_ptr<Built> &once)
{
	give_back(s);
	if (!scratch)		// taken along by a step that let the CPU go mid-graph
		scratch = std::make_unique<Scratch>(be);
	if (sizing)
		return sized(k, keep, T, hp, build, once);
	if (Built *b = keep ? cache->find(k) : nullptr)
		return *b;
	cache->stats.built++;
	const size_t cap = k.place == -1 ? STEP_NODES : SPLIT_NODES;
	std::vector<uint8_t> &mem = scratch->mem;
	if (mem.size() < graph_bytes(cap))
		mem.resize(graph_bytes(cap));
	auto b = std::make_unique<Built>();
	make(*b, mem.data(), graph_bytes(cap), cap, T, hp, build);
	GraphStats &gs = cache->stats;
	gs.work_most = std::max(gs.work_most, ggml_graph_plan(b->gf, 1, nullptr).work_size);
	if (!keep) {
		if (!ggml_gallocr_alloc_graph(scratch->ga, b->gf))
			die("cannot allocate the compute graph");
		gs.scratch_most = std::max(gs.scratch_most, scratch->bytes());
		once = std::move(b);
		return *once;
	}
	const auto [meta, size] = kept_meta(*b, cap);
	b = std::make_unique<Built>();
	b->mem.resize(meta);
	make(*b, b->mem.data(), b->mem.size(), size, T, hp, build);
	// a plan of its own (the allocator would place a graph like the last it placed, of the same nodes, where that
	// one's tensors went: a decode step's where its prompt's chunk's did), then placed by it and moved out
	const std::vector<ggml_tensor *> fresh = unplaced(*b);
	if (!ggml_gallocr_reserve(scratch->ga, b->gf) || !ggml_gallocr_alloc_graph(scratch->ga, b->gf))
		die("cannot allocate the compute graph");
	gs.scratch_most = std::max(gs.scratch_most, scratch->bytes());
	b->bytes = b->mem.size() + move_out(*b, fresh, ggml_backend_get_default_buffer_type(be));	// the cache's count
	if (Built *kept = cache->keep(k, b))
		return *kept;
	gs.refused_most = std::max(gs.refused_most, b->bytes);
	once = std::move(b);
	return *once;
}

size_t graph_meta_bytes(int P)
{
	return graph_bytes(P > 1 ? SPLIT_NODES : STEP_NODES);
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
	const bool head;
	const int head_flags;
	bool keep = false;			// its graphs are kept (GraphCache::begin)
	bool attends = false;			// a layer of this node has attention: graphs differ by the context
	std::vector<int32_t> pos;		// rope positions
	std::vector<char> raw;			// a table's rows as stored
	std::vector<float> rows[TAB_N];		// the tables' rows the step reads, as floats
	std::vector<int64_t> cells;		// where this step's keys and values go
	std::vector<ggml_fp16_t> mask;		// causal, if a layer attends without an indexer
	Inputs d;
	QsaIn::Shape qs;
	const QsaIn no_qsa;			// for attention without an indexer

	std::unique_ptr<Scratch> held;		// the scratch its graph is in, taken along (Mid, in run)

	StepRun(Runner &r_, State &st_, const StepIn &in_, StepOut &out_, Exchange *ex_)
		: r(r_), st(st_), in(in_), out(out_), ex(ex_), m(r_.m), hp(r_.m.hl), T(in_.T), n_past(st_.n_past),
		  n_end(n_past + T), n_kv(kv_cells(st_, n_end)), E(hp.n_embd), HC(hp.hc), head(m.has_head_mix && !in_.skip_head),
		  head_flags((head ? 1 : 0) | (in_.all_positions ? 2 : 0))
	{
		for (int il = m.first; il <= m.last; il++)
			attends = attends || !hp.is_recurrent(il);
		qs = QsaIn::shape(hp, n_past, T);
	}
	~StepRun() { r.give_back(*this); }
	StepRun(const StepRun &) = delete;
	StepRun &operator=(const StepRun &) = delete;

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
		d.T = T;
		d.n_past = n_past;
		d.n_kv = n_kv;
		if (r.sizing)	// no data: no inputs (none is set), no rows read
			return true;
		if (in.tokens)
			st.tokens.insert(st.tokens.end(), in.tokens, in.tokens + T);
		if (m.tables[TAB_PLE].there && (int)st.tokens.size() < n_end)
			die("the PLE layer needs the token ids");
		// the rows' bytes from where they are, then made floats (the CPU's work, padded as the rest). From
		// this node's storage: its CPU is not padded (the kernel's work stands for the storage), the device's
		// storage is waited for, a read a row. Rows read ahead for this state's step (Runner::Ahead), if they are
		// this step's (the same ids), are taken once the storage has them; another state's are left as they are.
		StepRows ids;
		step_rows(hp, m.tables, st.tokens, T, ids);
		RowSource &src = r.row_source();
		Ahead &ah = r.ahead;
		bool have = ah.got && ah.state == st.id;
		for (int t = 0; t < TAB_N && have; t++)
			have = !m.tables[t].there || ah.ids.ids[t] == ids.ids[t];
		if (ah.state == st.id)
			ah.got = false;	// this state's: taken, or not its step's rows
		if (have) {
			r.pad.point();
			r.pad.wait_storage(ah.ready);
		}
		for (int t = 0; t < TAB_N; t++) {
			const TableInfo &ti = m.tables[t];
			if (!ti.there)
				continue;
			const size_t n = ids.ids[t].size();
			if (!have) {
				raw.resize(n * ti.row_bytes);
				auto read = [&] { return src.read((TableId)t, ids.ids[t].data(), n, raw.data()); };
				if (src.waits()) {
					if (!r.away(read))
						return false;
				} else {
					r.pad.point();
					const uint64_t w0 = mono_ns();
					const bool got = read();
					r.pad.storage(n, raw.size(), mono_ns() - w0);
					if (!got)
						return false;
				}
			}
			const char *bytes = have ? ah.raw[t].data() : raw.data();
			rows[t].resize(n * ti.row_len);
			for (size_t i = 0; i < n; i++)
				row_to_float(ti, bytes + i * ti.row_bytes, rows[t].data() + i * ti.row_len);
		}
		// the next step's rows (a prompt's next chunk), from this node's storage: read now, on the device while
		// this step computes (CpuPad::storage_ahead). Not from other nodes' (they would wait here, the step's
		// CPU let go: RemoteRows), nor by a node without the tables.
		bool tables = false;
		for (int t = 0; t < TAB_N; t++)
			tables = tables || m.tables[t].there;
		if (in.next && in.next_T > 0 && tables && !src.waits()) {
			const size_t had = st.tokens.size();
			st.tokens.insert(st.tokens.end(), in.next, in.next + in.next_T);
			step_rows(hp, m.tables, st.tokens, in.next_T, ah.ids);
			st.tokens.resize(had);
			r.pad.point();
			const uint64_t w0 = mono_ns();
			bool got = true;
			uint64_t ops = 0, size = 0;
			for (int t = 0; t < TAB_N; t++) {
				const TableInfo &ti = m.tables[t];
				if (!ti.there)
					continue;
				const size_t n = ah.ids.ids[t].size();
				ah.raw[t].resize(n * ti.row_bytes);
				got = got && src.read((TableId)t, ah.ids.ids[t].data(), n, ah.raw[t].data());
				ops += n;
				size += ah.raw[t].size();
			}
			ah.ready = r.pad.storage_ahead(ops, size, mono_ns() - w0);
			ah.state = st.id;
			ah.got = got;	// if not, the next step reads its own
		}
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

	// the PLE layer's n-gram rows of the step's tokens
	ggml_tensor *ple_rows(Builder &bd) { return bd.in(IN_PLE, GGML_TYPE_F32, hp.ple_dim * hp.ple_heads, T); }

	ggml_tensor *ple(Builder &bd, const LayerW &l, ggml_tensor *res) { return bd.g.ple(l, st, ple_rows(bd), res, bd.b.stores); }

	// the step's shape; with no attention layer, every context's graphs are the same
	Shape shape() const
	{
		return Shape{ m.first, m.last, m.has_embd, T, attends ? n_kv : 0, attends ? qs.n_pool : 0 };
	}

	// a graph of this step: the step's shape for all of them, as a kept split graph reads the one before
	// it (built for a step of the same shape)
	GraphKey key(int place, int mx, int flags) const
	{
		const Shape sh = shape();
		return GraphKey{ st.id, sh.T, sh.n_kv, sh.n_pool, attends ? qs.n_new : 0, place, mx, flags };
	}
};

// The scratch a step took along (Turn) back to the Runner once its graph is done with, the larger one
// kept if the Runner has made another meanwhile
void Runner::give_back(StepRun &s)
{
	if (s.held && (!scratch || s.held->bytes() > scratch->bytes()))
		scratch = std::move(s.held);
	s.held.reset();
}

// Run b on the step's inputs: set them, compute (with the CPU padded if it is; letting it go between ops
// if the step has a turn), keep the probes. t0: when the graph's build (or lookup) began.
void Runner::run(StepRun &s, Built &b, uint64_t t0)
{
	const Inputs &d = s.d;
	for (int k = 0; k < IN_N; k++)
		if (b.in[k] && b.in[k]->buffer) {	// inputs no op reads are not allocated
			if (!d.data[k])
				die("a graph's input %d has no data", k);
			ggml_backend_tensor_set(b.in[k], d.data[k], 0, ggml_nbytes(b.in[k]));
		}
	if (b.has_qi) {
		if (b.ran)	// built for an earlier step: its QSA inputs are that step's
			b.qi.fill(m.hl, d.n_past, d.T, d.n_kv);
		b.qi.set();
	}
	b.ran = true;
	pad.point();		// building the graph and the host's work since the last graph
	// Mid-graph, the CPU let go: what was computed so far settled first (as before what it made goes
	// out), the step's times and padding put aside meanwhile (another step's are counted in them), and
	// a graph not kept takes the scratch it is in along
	struct Mid final : Between {
		Runner &r;
		StepRun &s;
		const bool own;		// the graph's buffer is its own (kept)
		uint64_t waited = 0;
		Mid(Runner &r_, StepRun &s_, bool own_) : r(r_), s(s_), own(own_) {}
		bool wanted() override { return s.in.turn->wanted(); }
		void give() override
		{
			r.pad.settle();
			if (!own && !s.held)
				s.held = std::move(r.scratch);
			const StepTimes mine = r.times;
			const PadCounts padded = r.pad.n;
			const uint64_t w0 = mono_ns();
			s.in.turn->give();
			const uint64_t w = mono_ns() - w0;
			r.times = mine;
			r.pad.n = padded;
			r.pad.resume();
			r.times.wait += w;
			r.times.gave++;
			waited += w;
		}
	} mid(*this, s, b.buf != nullptr);
	Turn *turn = s.in.turn;
	const uint64_t t1 = mono_ns();
	pad.compute(turn && turn->be ? turn->be : be, b.gf, turn ? &mid : nullptr);
	times.build += t1 - t0;
	times.compute += mono_ns() - t1 - mid.waited;
	times.graphs++;
	for (const auto &[name, t] : b.named) {
		if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
			die("probe %s is not contiguous f32", name.c_str());
		Probe p{ name, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, std::vector<float>(ggml_nelements(t)) };
		ggml_backend_tensor_get(t, p.data.data(), 0, ggml_nbytes(t));
		out_probes.push_back(std::move(p));
	}
}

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

void Runner::outside(const std::function<uint64_t()> &f)
{
	pad.resume();
	pad.work(f());
	pad.settle();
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
	if (m.has_embd && !in.tokens)
		die("the first node needs the token ids");
	if (!m.has_embd && !in.hidden)
		die("this node needs the hidden state of the node before");
	StepRun s(*this, st, in, out, ex);
	times = {};
	pad.n = {};
	pad.resume();
	pad.begin();
	out_probes.clear();
	cache->cap = graph_cap;
	s.keep = sizing ? sizing->keep : cache->begin(st, s.shape(), !probes, in.again);
	struct Done {		// however the step ends
		Runner &r;
		uint64_t id;
		StepOut &out;
		~Done()
		{
			r.cache->end(id);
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
	times.storage_ops = pad.n.storage_ops;
	times.ahead_ops = pad.n.ahead_ops;
	times.storage_wait = pad.n.storage_wait_ns;
	st.n_past += s.T;
}

// This node's rows of the head on its input (runner.h): a graph of the product (and its probes), kept for the
// next of as many tokens; on the Runner's backend, padded as a step's work, settled before the logits go out. Its
// probes join the last step's.
void Runner::head(const float *input, int T, std::vector<float> &logits)
{
	if (!m.has_head)
		die("this node has no rows of the head");
	if (T <= 0 || T > UBATCH)
		die("the head on %d tokens: 1 to %d", T, UBATCH);
	if (!head_built || head_T != T || head_probes != probes) {
		head_built.reset();
		auto b = std::make_unique<Built>();
		constexpr size_t cap = 16;	// the input, the product, a probe's copy
		b->mem.resize(graph_bytes(cap));
		make(*b, b->mem.data(), b->mem.size(), cap, T, m.hp,
		     [&](Builder &bd) { bd.out(head_rows_graph(bd.g, m, bd.in(IN_CUR, GGML_TYPE_F32, m.hp.n_embd, T))); });
		if (sizing) {	// sized, as kept: its metadata and its allocator's buffer (place -2)
			if (!scratch)
				scratch = std::make_unique<Scratch>(be);
			size_t buffer = 0;
			ggml_gallocr_reserve_n_size(scratch->ga, b->gf, nullptr, nullptr, &buffer);
			sizing->graphs.push_back({ T, 0, 0, 0, -2, 0, 0, true, b->mem.size(), buffer });
			return;
		}
		// placed by an allocator of its own for the while (not the scratch's: another step's graph may be
		// under way in it, the CPU let go mid-graph) and moved to its buffer
		ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(be);
		const std::vector<ggml_tensor *> fresh = unplaced(*b);
		ggml_gallocr_t ga = ggml_gallocr_new(buft);
		if (!ggml_gallocr_alloc_graph(ga, b->gf))
			die("cannot allocate the head's graph");
		b->bytes = b->mem.size() + move_out(*b, fresh, buft, ga);
		head_built = std::move(b);
		head_T = T;
		head_probes = probes;
	}
	Built &b = *head_built;
	pad.resume();
	ggml_backend_tensor_set(b.in[IN_CUR], input, 0, ggml_nbytes(b.in[IN_CUR]));
	pad.point();
	pad.compute(be, b.gf);
	get(b.outs[0], logits);
	for (const auto &[name, t] : b.named) {
		Probe p{ name, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, std::vector<float>(ggml_nelements(t)) };
		ggml_backend_tensor_get(t, p.data.data(), 0, ggml_nbytes(t));
		out_probes.push_back(std::move(p));
	}
	pad.point();
	pad.settle();
}

// Without an exchange: the same ops as split layers, with the experts chosen in the graph, all in one
// graph.
void Runner::whole(StepRun &s, uint64_t t_start)
{
	const Hparams &hp = s.hp;
	const GraphKey k = s.key(-1, 0, s.head_flags);
	std::unique_ptr<Built> once;
	Built &b = graph(s, k, s.keep, s.T, hp, [&](Builder &bd) {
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
		bd.out(s.head ? head_input_graph(g, m, res, s.in.all_positions) : res);
	}, once);
	if (sizing)
		return;
	run(s, b, t_start);
	get(b.outs[0], s.head ? s.out.head_input : s.out.hidden);
}

// With an exchange, a layer is seven graphs cut at its all-reduces (docs/compute.md, Split layers; Allreduce):
// ATTN_MIX, the layer's residual streams (the FFN's combine of the layer before, the token's embedding or the
// stage's input; the PLE layer's rows), every stream normed and the attention mix's projection down of this
// node's share of n_embd -> its partial sum, summed; ATTN_IN, the attention's mix of that share -> the mixer's
// input, put together of the nodes' shares; A, this node's heads of the mixer -> its partial sum, summed; FFN_MIX,
// the residual combine, every stream normed and the FFN mix's projection down, as the attention's -> its partial
// sum, summed; B, the FFN's mix of that share and the router's logits of it -> the FFN's input, put together as
// the mixer's, and the logits summed; R, the router's choice of the summed logits -> the
// experts, read back; C, this node's experts and rows of the shared expert on the summed input -> its partial
// sum, summed. The PLE layer with P > 1 opens with one graph more, PLE: the residual streams and the PLE layer of
// this node's share of n_embd -> its value's share and the key's sums over it, put together and summed; ATTN_MIX
// then takes the residual streams from it and the PLE layer's rest of the sum. The FFN's combine opens the next
// layer (or the last graph, with the head). Between the graphs only the all-reduces' values and the router's
// choice go through the host; the rest is carried in the node's memory (Carry). False: the exchange said to leave
// the step.

int64_t allreduce_floats(const Hparams &hp, int k)
{
	if (k == AR_ATTN_MIX || k == AR_FFN_MIX)
		return (int64_t)hp.hc_lr + hp.hc;
	if (k == AR_PLE)
		return (int64_t)hp.n_embd + 2 * hp.hc;
	return k == AR_FFN_IN ? (int64_t)hp.n_embd + hp.n_expert : hp.n_embd;
}

int64_t allreduce_own_floats(const Hparams &hp, int P, int k)
{
	return k == AR_PLE || k == AR_ATTN_IN || k == AR_FFN_IN ? hp.n_embd / P : 0;
}

int64_t allreduce_partial_floats(const Hparams &hp, int P, int k)
{
	return allreduce_floats(hp, k) - (int64_t)(P - 1) * allreduce_own_floats(hp, P, k);
}

bool has_allreduce(const Hparams &hp, int P, int il, int k)
{
	return k != AR_PLE || (P > 1 && hp.is_ple(il));
}

uint32_t allreduce_number(const Hparams &hp, int P, int first, int il, int k)
{
	uint32_t n = 0;
	for (int l = first; l <= il; l++)
		for (int kk = 0; kk < (l < il ? (int)AR_KINDS : k); kk++)
			n += has_allreduce(hp, P, l, kk) ? 1 : 0;
	return n;
}

bool Runner::layers(StepRun &s, uint64_t t_start)
{
	const Hparams &hp = s.hp;
	const int E = s.E, HC = s.HC, T = s.T;
	bool keep = s.keep;
	// the carried values the next graph reads: a kept graph's outputs, or else the Carry's tensors
	// (written at the end of each graph). Sizing, the Carry's either way: a kept graph reads them as it would read
	// the graph's before it, in a buffer not its own
	ggml_tensor *src[C_N] = {};
	std::unique_ptr<Carry> own;
	if (!keep || sizing) {
		own = carry(T);
		for (int k = 0; k < C_N; k++)
			src[k] = own->v[k];
		if (sizing)
			sizing->carry = std::max<uint64_t>(sizing->carry, ggml_backend_buffer_get_size(own->buf));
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
	std::vector<float> added;	// what a partial sum adds after the node's share: B's router's logits, the PLE
					// layer's key sums
	std::vector<int32_t> sel, lid;
	const int64_t NE = hp.n_expert;
	const int64_t e_lo = embd_share(hp, m.P, m.rank).first;	// this node's share of the FFN's input
	// all-reduce k: partial, this node's partial sum (its own share first), then the value. Of shares, the value is
	// rank by rank, each share token by token; the graphs read it token by token, each token's shares in rank order
	// (its n_embd), the rest after as it is
	std::vector<float> shares;
	auto sum = [&](int il, int k) {
		if (sizing)
			return true;
		const size_t own = (size_t)allreduce_own_floats(hp, m.P, k) * T;
		if (!away([&] { return s.ex->sum(il, k, partial, own); }) || !s.ex->finish(il, k, partial))
			return false;
		if (own && T > 1) {
			const size_t n = own / T;
			shares.assign(partial.begin(), partial.begin() + (long)(own * m.P));
			for (int r = 0; r < m.P; r++)
				for (int t = 0; t < T; t++)
					std::copy_n(shares.data() + ((size_t)r * T + t) * n, n, partial.data() + (size_t)t * E + r * n);
		}
		return true;
	};
	auto graph_run = [&](const GraphKey &k, const std::function<void(Builder &)> &build, std::unique_ptr<Built> &once) -> Built & {
		const uint64_t t0 = mono_ns();
		Built &b = graph(s, k, keep, T, hp, build, once);
		if (sizing)
			return b;
		s.d.data[IN_CUR] = partial.data();
		s.d.data[IN_LID] = lid.empty() ? nullptr : lid.data();
		s.d.data[IN_LW] = lw.empty() ? nullptr : lw.data();
		run(s, b, t0);
		for (int c = 0; c < C_N; c++)
			if (b.carried[c])
				src[c] = b.carried[c];
		if (keep && once) {	// built to be kept and not kept (GraphCache::keep): neither is the rest of
					// the step, and what it carries goes on in a Carry, as a step's that keeps none
			own = carry(T);
			for (int c = 0; c < C_N; c++) {
				ggml_tensor *to = own->v[c];
				if (src[c] && (src[c]->type != to->type || ggml_nelements(src[c]) != ggml_nelements(to) ||
					       !ggml_is_contiguous(src[c])))
					die("carried value %d: not as a Carry holds it", c);
				if (src[c])	// both in host memory, as carried() reads them
					memcpy(to->data, src[c]->data, ggml_nbytes(to));
				src[c] = to;
			}
			keep = false;
		}
		return b;
	};
	// graph b's output i, read back (sizing: nothing is computed, nothing read)
	auto read = [&](Built &b, int i, auto &v) {
		if (!sizing)
			get(b.outs[i], v);
	};
	times.build += mono_ns() - t_start;	// the step's own setup
	for (int il = m.first; il <= m.last; il++) {
		const LayerW &l = m.L[il];
		const bool first = il == m.first;
		std::unique_ptr<Built> once;
		// the layer's residual streams: the FFN's combine of the layer before, the token's embedding or the stage's input
		auto opening = [&](Builder &bd) {
			return first ? (m.has_embd ? s.embed(bd) : bd.in(IN_HIDDEN, GGML_TYPE_F32, E, HC, T))
				     : bd.g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_FINJ));
		};
		const int open_flags = first ? (m.has_embd ? 1 : 2) : 0;
		// PLE (the PLE layer split): the layer's residual streams, the PLE layer's value of this node's share and the key's
		// sums over it
		const bool ple_split = has_allreduce(hp, m.P, il, AR_PLE);
		if (ple_split) {
			Built &pg = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_PLE, 0, open_flags), [&](Builder &bd) {
				ggml_tensor *r = opening(bd);
				const G::PlePart p = bd.g.ple_part(l, s.ple_rows(bd), r, e_lo);
				bd.out(p.value);
				bd.out(p.sums);
				carry_out(bd, C_RES, r);
			}, once);
			read(pg, 0, partial);	// this node's share of the value, then the key's sums over it
			read(pg, 1, added);
			once.reset();
			partial.insert(partial.end(), added.begin(), added.end());
			if (!sum(il, AR_PLE))
				return false;
		}

		// ATTN_MIX: the layer's residual streams (the PLE layer's on them), every stream normed, the attention mix's
		// projection down of this node's share
		Built &am = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_ATTN_MIX, 0, ple_split ? 0 : open_flags), [&](Builder &bd) {
			G &g = bd.g;
			ggml_tensor *r;
			if (ple_split) {	// the PLE layer's rest, of the sum: the value [n_embd, T], then the key's sums [2 hc, T]
				ggml_tensor *in = bd.in(IN_CUR, GGML_TYPE_F32, allreduce_floats(hp, AR_PLE) * T);
				ggml_tensor *value = ggml_view_2d(bd.b.ctx, in, E, T, ggml_row_size(in->type, E), 0);
				ggml_tensor *sums = ggml_view_2d(bd.b.ctx, in, 2 * HC, T, ggml_row_size(in->type, 2 * HC),
								 ggml_row_size(in->type, (int64_t)E * T));
				r = g.ple_rest(l, s.st, value, g.ple_score(sums), carried(bd, C_RES), bd.b.stores);
			} else {
				r = opening(bd);
				if (hp.is_ple(il))
					r = s.ple(bd, l, r);
			}
			bd.out(g.hc_down(g.hc_norm(r, l.hc_attn_norm), l.hc_attn_down_inject, e_lo));
			carry_out(bd, C_RES, r);
		}, once);
		read(am, 0, partial);
		once.reset();
		if (!sum(il, AR_ATTN_MIX))
			return false;

		// ATTN_IN: the attention's mix of this node's share of the summed projection
		Built &ai = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_ATTN_IN, 0, 0), [&](Builder &bd) {
			G &g = bd.g;
			G::Mix mix = g.hc_up(g.hc_norm(carried(bd, C_RES), l.hc_attn_norm),
					     bd.in(IN_CUR, GGML_TYPE_F32, allreduce_floats(hp, AR_ATTN_MIX), T), l.hc_attn_up, true,
					     true, -1, e_lo);
			bd.out(mix.cur);
			carry_out(bd, C_INJ, mix.inject);
		}, once);
		read(ai, 0, partial);	// this node's share of the input
		once.reset();
		if (!sum(il, AR_ATTN_IN))
			return false;

		// A: this node's heads of the mixer on the summed input -> the mixer's partial sum
		Built &a = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_A, 0, 0), [&](Builder &bd) {
			bd.out(s.mixer(bd, l, il, bd.in(IN_CUR, GGML_TYPE_F32, E, T)));
		}, once);
		read(a, 0, partial);
		once.reset();
		if (!sum(il, AR_MIXER))
			return false;

		// FFN_MIX: the residual combine, every stream normed, the FFN mix's projection down of this node's share
		Built &mg = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_FFN_MIX, 0, 0), [&](Builder &bd) {
			G &g = bd.g;
			ggml_tensor *rb = g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_INJ));
			bd.out(g.hc_down(g.hc_norm(rb, l.hc_ffn_norm, il), l.hc_ffn_down_inject, e_lo));
			carry_out(bd, C_RES, rb);
		}, once);
		read(mg, 0, partial);
		once.reset();
		if (!sum(il, AR_FFN_MIX))
			return false;

		// B: the FFN's mix of this node's share of the summed projection, the router's logits of it
		Built &b = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_B, 0, 0), [&](Builder &bd) {
			G &g = bd.g;
			G::Mix fm = g.hc_up(g.hc_norm(carried(bd, C_RES), l.hc_ffn_norm),
					    bd.in(IN_CUR, GGML_TYPE_F32, allreduce_floats(hp, AR_FFN_MIX), T), l.hc_ffn_up, true,
					    true, il, e_lo);
			bd.out(fm.cur);
			bd.out(ggml_mul_mat(bd.b.ctx, l.gate_inp, fm.cur));
			carry_out(bd, C_FINJ, fm.inject);
		}, once);
		read(b, 0, partial);	// this node's share of the input, then the logits of it
		read(b, 1, added);
		once.reset();
		partial.insert(partial.end(), added.begin(), added.end());
		if (!sum(il, AR_FFN_IN))
			return false;

		// R: the router's choice of the summed logits -> the experts to the host
		Built &rg = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_R, 0, 0), [&](Builder &bd) {
			ggml_tensor *in = bd.in(IN_CUR, GGML_TYPE_F32, (E + NE) * T);
			G::Route rt = bd.g.route_logits(ggml_view_2d(bd.b.ctx, in, NE, T, ggml_row_size(in->type, NE),
								    ggml_row_size(in->type, (int64_t)E * T)), il);
			bd.out(rt.sel);
			bd.out(rt.wts);
		}, once);
		read(rg, 0, sel);
		read(rg, 1, wts);
		once.reset();
		if (diag) {
			routes.resize(hp.n_layer);
			routes[il] = sel;
		}
		const int mx = sizing ? sizing->mx : local_experts(m, hp.n_used, T, sel, wts, lid, lw);

		// C: this node's experts and rows of the shared expert on the summed input -> its partial sum
		if (mx > 0 || l.up_sh) {
			Built &cg = graph_run(s.key(LAYER_GRAPHS * il + GRAPH_C, mx, 0), [&](Builder &bd) {
				G &g = bd.g;
				ggml_tensor *o = nullptr, *x = bd.in(IN_CUR, GGML_TYPE_F32, E, T);	// the sum's first part
				if (mx > 0)
					o = g.experts(l, x, bd.in(IN_LID, GGML_TYPE_I32, mx, T), bd.in(IN_LW, GGML_TYPE_F32, 1, mx, T), il);
				if (l.up_sh)
					o = o ? ggml_add(bd.b.ctx, o, g.shared(l, x, il)) : g.shared(l, x, il);
				bd.out(o);
			}, once);
			read(cg, 0, partial);
			once.reset();
		} else
			partial.assign((size_t)E * T, 0.0f);
		if (!sum(il, AR_EXPERTS))
			return false;
	}

	// the last combine, then the head's input and the hidden state (for the next nodes, and state_hash)
	std::unique_ptr<Built> once;
	Built &f = graph_run(s.key(LAYER_GRAPHS * hp.n_layer, 0, s.head_flags), [&](Builder &bd) {
		ggml_tensor *r = bd.g.hc_combine(carried(bd, C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), carried(bd, C_FINJ));
		bd.out(r);
		if (s.head)
			bd.out(head_input_graph(bd.g, m, r, s.in.all_positions));
	}, once);
	read(f, 0, s.out.hidden);
	if (s.head)
		read(f, 1, s.out.head_input);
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
