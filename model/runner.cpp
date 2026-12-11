// A step's order of ops is part of its correctness. The state is read and written by the step's
// graphs, and ggml runs a graph's nodes in the order they were added:
//   - a QSA layer stores this step's keys and values before its attention reads the cache
//     (added right there, in G::attention);
//   - recurrent state (DeltaNet conv and ssm state, PLE conv history) and the values carried to
//     the next graph are read by the graph and written back at its end (Built::stores, added
//     after the outputs).
// Split into graphs at the all-reduces, every graph holds whole layers' state reads and writes, so the
// same holds for each. A graph kept (decode steps, a prompt's chunks: the design notes)
// is the same graph run again: what changes from step to step (positions, cells, tokens, experts)
// comes in as inputs, never as a constant in the graph.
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

// A graph with what it takes and gives: built for one step (in the Runner's scratch: its metadata in
// the scratch's memory, allocated by its allocator), or kept with metadata, allocator and buffer of its
// own, so that its tensors stay where they are.
struct Built {
	std::vector<uint8_t> mem;	// a kept graph's metadata
	ggml_context *ctx = nullptr;
	ggml_cgraph *gf = nullptr;
	ggml_gallocr_t ga = nullptr;	// a kept graph's allocator
	size_t bytes = 0;		// a kept graph's metadata and buffer
	bool ran = false;		// run before: its QSA inputs hold an earlier step's values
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

// A step's shape, as its graphs are: the layers it computes and whether the first takes the tokens (the
// model's, which model-check narrows to one layer at a time), its tokens, and with an attention layer the
// cells attention reads and QSA's pooled blocks (0, 0 on a node with none: every context's graphs are the
// same).
struct Shape {
	int first = 0, last = -1;
	bool embd = false;
	int T = 0, n_kv = 0, n_pool = 0;
	bool operator==(const Shape &o) const
	{
		return std::tie(first, last, embd, T, n_kv, n_pool) ==
		       std::tie(o.first, o.last, o.embd, o.T, o.n_kv, o.n_pool);
	}
};

// A graph's sequence, shape and place: a kept graph is run again only for the same key, and only while
// its state's steps are of the shape it was built for (a state's graphs go when its shape changes, the
// layers it computes included: GraphCache::begin). state: the State whose tensors it reads and writes
// (State::id). place: -1 a whole step, 3 il + 0, 1, 2 a split layer's graphs, 3 n_layer the last one.
// n_new: the blocks the step's QSA inputs pool (0 on a node with no attention layer); mx: this node's
// experts per token (graph C); flags: the first graph's input, the head's logits.
struct GraphKey {
	uint64_t state;
	int T, n_kv, n_pool, n_new, place, mx, flags;
	bool operator<(const GraphKey &o) const
	{
		return std::tie(state, T, n_kv, n_pool, n_new, place, mx, flags) <
		       std::tie(o.state, o.T, o.n_kv, o.n_pool, o.n_new, o.place, o.mx, o.flags);
	}
};

// The graphs kept for steps run again, by state, shape and place (the design notes):
//   - Which steps keep theirs: a step followed by one of as many tokens (StepIn::again, from the
//     request's division into steps, protocol/layout.h): a decode step but the last, a prompt's chunk
//     followed by one of its length. A graph kept has an allocator and a buffer of its own, dearer to
//     build and to run the first time than one built in the Runner's scratch: it is built so only to be
//     run again. A step not followed by one of its length runs the graphs its state keeps of its shape
//     (the step before it was of its length), and keeps any it builds beside them (a kept graph reads
//     what the one before it carries); with none, it builds its graphs in the scratch.
//   - A state's graphs are of the shape of its last step: when the shape changes (more cells or pooled
//     blocks every few hundred positions, the prompt done, the state restored elsewhere, other layers) the
//     older ones go, as they do not come back.
//   - What is kept stays within the cap (bytes of metadata and buffers). As a step begins, its state keeps
//     its graphs if they fit beside what the others keep, a state whose step is under way counted at
//     what it began to keep if more (its graphs are being built: steps yield at the all-reduces), and a
//     state with none counted at the most one state's graphs of that kind (decode steps, chunks) have
//     taken. Room is made first from the states idle since its step before, the least recently stepped
//     first, never from one stepped since (a node's requests step in turn, so the state least recently
//     stepped is often the next to step) nor from one whose step is under way (a step's graphs read each
//     other's outputs). A state that does not fit gives its graphs up and builds them each step until
//     there is room: the states that fit keep theirs, rather than every state rebuilding every step.
//     Once one state's graphs of a kind were over the cap alone, no state keeps that kind. So the cache
//     is over the cap only while the first graphs of a kind are measured (several states' steps at
//     once), or while a state's graphs grow within its step (a new count of experts a token, a new QSA
//     block); a graph kept makes room as a step begins does.
//   - A state's graphs go together (a kept graph reads what the one before it carries straight from that
//     graph's buffer), and with the state (State::watch).
struct GraphCache final : StateWatch {
	size_t cap = GRAPH_CAP;
	GraphStats stats;
	std::map<GraphKey, std::unique_ptr<Built>> graphs;

	struct Of {			// a state's
		State *st = nullptr;
		Shape shape;		// its last step's, which its graphs are of
		size_t bytes = 0;	// its graphs'
		size_t want = 0;	// while its step is under way and keeps: what it began to keep
		uint64_t began = 0;	// when its last step began, on the cache's clock
		uint64_t before = 0;	// when the step before it began: only states idle since make room for it
		bool stepping = false;	// its step is under way
	};
	std::map<uint64_t, Of> states;
	uint64_t clock = 0;
	size_t alone[2] = {};		// the most one state's graphs have taken, of decode steps and of chunks

	GraphCache() = default;
	GraphCache(const GraphCache &) = delete;
	GraphCache &operator=(const GraphCache &) = delete;
	~GraphCache()
	{
		for (auto &[id, o] : states)
			o.st->watch = nullptr;
	}

	// A step of st of shape sh begins (st's step is under way until end); again: st's next step is of as
	// many tokens. True: it keeps its graphs, if the caller lets it (may).
	bool begin(State &st, const Shape &sh, bool may, bool again)
	{
		if (st.watch && st.watch != this)
			die("Runner::step: a state whose graphs another Runner keeps");
		auto [it, fresh] = states.try_emplace(st.id);
		Of &o = it->second;
		if (fresh) {
			o.st = &st;
			st.watch = this;
		}
		if (o.stepping)
			die("Runner::step: a state whose step is under way");
		if (!(sh == o.shape)) {
			drop(o, false);
			o.shape = sh;
		}
		o.before = o.began;
		o.began = ++clock;
		o.stepping = true;
		const size_t most = alone[sh.T > 1];
		const size_t need = o.bytes ? o.bytes : most;	// what its graphs take, or would
		// graphs of this shape kept by the step before: run, with any built beside them kept too
		const bool keeps = may && cap > 0 && (again || o.bytes > 0) && most <= cap;
		if (keeps)
			room(o, need);
		if (most > cap || others(o) + need > cap) {	// its graphs, if any, go
			drop(o, true);
			return false;
		}
		if (keeps)
			o.want = need;
		return keeps;
	}

	void end(uint64_t state)
	{
		auto it = states.find(state);
		if (it != states.end()) {
			it->second.stepping = false;
			it->second.want = 0;
		}
	}

	Built *find(const GraphKey &k)
	{
		auto it = graphs.find(k);
		if (it == graphs.end())
			return nullptr;
		stats.again++;
		return it->second.get();
	}

	Built &keep(const GraphKey &k, std::unique_ptr<Built> b)
	{
		b->bytes = b->mem.size() + ggml_gallocr_get_buffer_size(b->ga, 0);
		Of &o = states.at(k.state);
		room(o, o.bytes + b->bytes);
		o.bytes += b->bytes;
		alone[o.shape.T > 1] = std::max(alone[o.shape.T > 1], o.bytes);
		stats.bytes += b->bytes;
		stats.most = std::max(stats.most, stats.bytes);
		Built &kept = *(graphs[k] = std::move(b));
		stats.kept = graphs.size();
		return kept;
	}

	// What the states but o keep, a state whose step is under way at what it began to keep if more
	size_t others(const Of &o) const
	{
		size_t n = 0;
		for (const auto &[id, s] : states)
			if (&s != &o)
				n += std::max(s.bytes, s.want);
		return n;
	}

	// Room for o to keep need bytes: the graphs of states idle since o's step before go, the least
	// recently stepped first
	void room(const Of &o, size_t need)
	{
		while (others(o) + need > cap) {
			Of *old = nullptr;
			for (auto &[id, s] : states)
				if (!s.stepping && s.bytes > 0 && s.began < o.before && (!old || s.began < old->began))
					old = &s;
			if (!old)
				return;
			drop(*old, true);
		}
	}

	// o's graphs go; evicted: to stay within the cap
	void drop(Of &o, bool evicted)
	{
		const uint64_t id = o.st->id;
		size_t n = 0;
		for (auto k = graphs.lower_bound(GraphKey{ id, INT_MIN, 0, 0, 0, 0, 0, 0 });
		     k != graphs.end() && k->first.state == id; n++) {
			stats.bytes -= k->second->bytes;
			k = graphs.erase(k);
		}
		o.bytes = 0;
		stats.kept = graphs.size();
		if (evicted)
			stats.evicted += n;
	}

	void gone(State &st) override
	{
		auto it = states.find(st.id);
		if (it == states.end())
			return;
		if (it->second.stepping)
			die("a state goes away while its step is under way");
		drop(it->second, false);
		states.erase(it);
		st.watch = nullptr;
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

// The graph for k: kept from an earlier step, or built now by build. A graph to keep is built twice,
// once to count its tensors and once in metadata of that size. The step's graph before it is done with.
Built &Runner::graph(StepRun &s, const GraphKey &k, bool keep, int T, const Hparams &hp,
		     const std::function<void(Builder &)> &build, std::unique_ptr<Built> &once)
{
	give_back(s);
	if (!scratch)		// taken along by a step that let the CPU go mid-graph
		scratch = std::make_unique<Scratch>(be);
	if (Built *b = keep ? cache->find(k) : nullptr)
		return *b;
	cache->stats.built++;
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
	std::vector<uint8_t> &mem = scratch->mem;
	if (mem.size() < graph_bytes(cap))
		mem.resize(graph_bytes(cap));
	auto b = std::make_unique<Built>();
	make(*b, mem.data(), graph_bytes(cap), cap);
	if (!keep) {
		if (!ggml_gallocr_alloc_graph(scratch->ga, b->gf))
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
	std::vector<float> rows[TAB_N];		// the tables' rows the step reads
	std::vector<int64_t> cells;		// where this step's keys and values go
	std::vector<ggml_fp16_t> mask;		// causal, if a layer attends without an indexer
	Inputs d;
	QsaIn::Shape qs;
	const QsaIn no_qsa;			// for attention without an indexer

	std::unique_ptr<Scratch> held;		// the scratch its graph is in, taken along (Mid, in run)

	StepRun(Runner &r_, State &st_, const StepIn &in_, StepOut &out_, Exchange *ex_)
		: r(r_), st(st_), in(in_), out(out_), ex(ex_), m(r_.m), hp(r_.m.hl), T(in_.T), n_past(st_.n_past),
		  n_end(n_past + T), n_kv(kv_cells(st_, n_end)), E(hp.n_embd), HC(hp.hc), head(m.has_head && !in_.skip_head),
		  head_flags((head ? 1 : 0) | (in_.all_logits ? 2 : 0))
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
	} mid(*this, s, b.ga != nullptr);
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
	out_probes.clear();
	cache->cap = graph_cap;
	s.keep = cache->begin(st, s.shape(), !probes, in.again);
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
	st.n_past += s.T;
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
		bd.out(s.head ? head_graph(g, m, res, s.in.all_logits) : res);
	}, once);
	run(s, b, t_start);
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
	auto sum = [&](int il, int k) { return away([&] { return s.ex->sum(il, k, partial); }) && s.ex->finish(il, k, partial); };
	auto graph_run = [&](const GraphKey &k, const std::function<void(Builder &)> &build, std::unique_ptr<Built> &once) -> Built & {
		const uint64_t t0 = mono_ns();
		Built &b = graph(s, k, keep, T, hp, build, once);
		s.d.data[IN_CUR] = partial.data();
		s.d.data[IN_LID] = lid.empty() ? nullptr : lid.data();
		s.d.data[IN_LW] = lw.empty() ? nullptr : lw.data();
		run(s, b, t0);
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
