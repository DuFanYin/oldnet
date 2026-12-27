// A step's order of ops is part of its correctness. The KV cache is read and written by the step's
// graphs, and ggml runs a graph's nodes in the order they were added:
//   - a QSA layer stores this step's keys and values before its attention reads the cache
//     (added right there, in ModelOps::attention);
//   - recurrent state (DeltaNet conv and ssm state, PLE conv history) and the values carried to
//     the next graph are read by the graph and written back at its end (BuiltGraph::stores, added
//     after the outputs).
// Split into graphs at the all-reduces, every graph holds whole layers' state reads and writes, so the
// same holds for each. A graph kept (decode steps, a prompt's chunks: graph_cache.h)
// is the same graph run again: what changes from step to step (positions, cells, tokens, experts)
// comes in as inputs, never as a constant in the graph.
#include "model/run/runner.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>
#include <unordered_set>

#include "device/clock.h"
#include "ggml-cpu.h"
#include "model/run/graph_cache.h"
#include "model/step/built.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/subgraph.h"

using namespace device;

namespace model {

// The carried values of split layers for steps of T tokens that are not kept, in a buffer of the
// node's own (a kept graph's stay in its own buffer, where the next graphs read them).
struct CarryBuffer {
	int T = 0;
	int most = 0;         // the tokens its buffer was made for
	bool reused = false;  // the Runner's, given back as its step ends (Runner::carry); else the step's (sizing)
	ggml_context *ctx = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	ggml_tensor *v[c_n] = {};

	CarryBuffer() = default;
	CarryBuffer(const CarryBuffer &) = delete;
	CarryBuffer &operator=(const CarryBuffer &) = delete;
	~CarryBuffer()
	{
		if (buf)
			ggml_backend_buffer_free(buf);
		if (ctx)
			ggml_free(ctx);
	}
};

// The metadata of graphs as they are built, and the allocator of those not kept: the Runner's, reused
// from step to step, or taken along by a step that lets the CPU go mid-graph (CpuTurn)
struct Runner::Scratch {
	std::vector<uint8_t> mem;
	ggml_gallocr_t ga;

	explicit Scratch(ggml_backend_t be)
		: ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)))
	{
	}
	Scratch(const Scratch &) = delete;
	Scratch &operator=(const Scratch &) = delete;
	~Scratch() { ggml_gallocr_free(ga); }
	size_t bytes() const { return mem.size() + ggml_gallocr_get_buffer_size(ga, 0); }
};

namespace {

// a graph of `cap` nodes' metadata
size_t graph_bytes(size_t cap) { return ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false); }

template <class V> void get(ggml_tensor *t, V &v)
{
	v.resize(ggml_nbytes(t) / sizeof(v[0]));
	ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
}

constexpr size_t graph_nodes = 4096;  // a graph of a step's, at most

}  // namespace

// The step's time and its device's (runner.h): every call of the pad's (CpuPad) a step makes, and every count of its
// times. A step begins, its own setup; a graph is computed; the CPU is let go and taken again (let_go, between:
// Suspension); the step ends. Work outside steps (outside, alone).
struct Runner::StepClock {
	CpuPad &pad;
	StepTimes t;  // the step under way's (put aside while it lets the CPU go)
	int T = 0;    // ... its tokens

	explicit StepClock(CpuPad &p)
		: pad(p)
	{
	}
	void begin(int T_)  // a step of T_ tokens begins: the device's cache is empty (what ran between steps took it)
	{
		t = {};
		T = T_;
		pad.n = {};
		pad.resume();
		pad.begin();
	}
	void setup(uint64_t t_start) { t.build += device_ns() - t_start; }  // the step's own, from starts_at on
	// a graph computed on be, its build (or lookup) begun at t0: the building and the host's work since the graph
	// before padded first; between (if any) called between its ops, away the time it let the CPU go (not compute)
	void graph(uint64_t t0, ggml_backend_t be, ggml_cgraph *gf, const std::function<void()> &between,
		const uint64_t &away)
	{
		pad.point();
		const uint64_t t1 = device_ns();
		pad.compute(be, gf, T, between);
		t.build += t1 - t0;
		t.compute += device_ns() - t1 - away;
		t.graphs++;
	}
	// The step lets the CPU go (another state's step may use the Runner meanwhile, and so this clock and the pad):
	// its times and padding put aside, and taken up again when it has the CPU back, its CPU counted from then, the
	// time away added to its waiting (and to *away, if given)
	struct Suspension {
		StepClock &c;
		const StepTimes mine;
		const int T;
		const PadCounts padded;
		uint64_t *away;
		const uint64_t t0;
		explicit Suspension(StepClock &c_, uint64_t *away_ = nullptr)
			: c(c_),
			  mine(c_.t),
			  T(c_.T),
			  padded(c_.pad.n),
			  away(away_),
			  t0(device_ns())
		{
		}
		~Suspension()
		{
			const uint64_t w = device_ns() - t0;
			c.t = mine;
			c.T = T;
			c.pad.n = padded;
			c.pad.resume();
			c.t.wait += w;
			if (away)
				*away += w;
		}
		Suspension(const Suspension &) = delete;
		Suspension &operator=(const Suspension &) = delete;
	};
	// what the step did so far (building, reading results back) padded and settled: the device has made it
	void settle()
	{
		const uint64_t t0 = device_ns();
		pad.point();
		const uint64_t slept = pad.settle();
		t.build += device_ns() - t0 - slept;
		t.compute += slept;
	}
	// ... while wait() blocks (an all-reduce), what it gives there made first. Returns what wait returns
	bool let_go(const std::function<bool()> &wait)
	{
		settle();
		Suspension a(*this);
		return wait();
	}
	// ... and goes on: something it made goes out, and it waits for nothing
	void goes_out()
	{
		settle();
		pad.resume();
	}
	// ... mid-graph, between two ops (CpuTurn): what was computed so far settled first. The time it was away
	uint64_t between(const std::function<void()> &give)
	{
		pad.settle();
		uint64_t w = 0;
		{
			Suspension a(*this, &w);
			give();
		}
		t.gave++;
		return w;
	}
	// the step ends: what it did since its last graph settled, and what the device counted of it
	void end()
	{
		settle();
		t.late_ns = pad.n.late_ns;
		t.storage_ops = pad.n.storage_ops;
		t.ahead_ops = pad.n.ahead_ops;
		t.storage_wait_ns = pad.n.storage_wait_ns;
	}
	// work outside a step (Runner::outside)
	void outside(const std::function<uint64_t()> &f)
	{
		pad.resume();
		pad.work(f());
		pad.settle();
	}
	// a graph outside a step (the head's rows, on T_ tokens' input): its inputs set, computed on be, its results
	// read, padded as a step's work and settled before they go out
	void alone(ggml_backend_t be, ggml_cgraph *gf, int T_, const std::function<void()> &set,
		const std::function<void()> &get)
	{
		pad.resume();
		set();
		pad.point();
		pad.compute(be, gf, T_);
		get();
		pad.point();
		pad.settle();
	}
};

Runner::Runner(Model &m_, ggml_backend_t be_)
	: m(m_),
	  be(be_),
	  pad(m_.w),
	  rows(m_.g.paths, m_.tables),
	  scratch(std::make_unique<Scratch>(be_)),
	  cache(std::make_unique<GraphCache>()),
	  clock(std::make_unique<StepClock>(pad))
{
}

Runner::~Runner() { cache.reset(); }

GraphStats Runner::graph_stats() const { return cache->stats; }

void Runner::each_kept(const std::function<void(const GraphKey &, const BuiltGraph &)> &f) const
{
	for (const auto &[k, b] : cache->graphs)
		f(k, *b);
}

// The values a step of T tokens carries from graph to graph when its graphs are not kept: the
// step's own, so that another state's step may run while it waits in an all-reduce
static void carried_of(CarryBuffer &c, const Hparams &hp, int T)
{
	c.T = T;
	c.v[c_res] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, hp.n_embd, hp.hc, T);
	c.v[c_inj] = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, hp.hc, T);
	c.v[c_finj] = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, hp.hc, T);
}

std::unique_ptr<CarryBuffer> Runner::made_carry(int T)
{
	auto c = std::make_unique<CarryBuffer>();
	ggml_init_params ip = { c_n * ggml_tensor_overhead(), nullptr, true };
	c->ctx = ggml_init(ip);
	carried_of(*c, m.shard.shard_hparams, T);
	c->buf = ggml_backend_alloc_ctx_tensors(c->ctx, be);
	if (!c->buf)
		throw std::runtime_error("cannot allocate the carried values");
	c->most = T;
	return c;
}

// A step ended gave its buffer back: its tensors are made again for T tokens in its metadata, and placed in its buffer
// if it was made for as many tokens or more (a decode step's in a chunk's); else it is made anew for T. As many are
// kept as steps carried at once (one with one stream: the budget's, scratch_bytes), each of the most tokens a step of
// it carried
std::unique_ptr<CarryBuffer> Runner::carry(int T)
{
	std::unique_ptr<CarryBuffer> c;
	if (!carries.empty()) {
		c = std::move(carries.back());
		carries.pop_back();
	}
	if (!c || c->most < T)
		c = made_carry(T);
	else {
		ggml_reset(c->ctx);
		carried_of(*c, m.shard.shard_hparams, T);
		ggml_tallocr at = ggml_tallocr_new(c->buf);
		for (ggml_tensor *t : c->v)
			if (ggml_tallocr_alloc(&at, t) != GGML_STATUS_SUCCESS)
				throw std::runtime_error("cannot place the carried values");
	}
	c->reused = true;
	return c;
}

// The metadata a graph built in metadata for cap nodes (b) takes when kept, built again in metadata of its own: its
// own tensors, and a graph as large as its nodes or its leafs (its sources that are not nodes: inputs, and tensors
// of other contexts such as the weights). Its bytes, and the graph's size in nodes.
static std::pair<size_t, size_t> kept_meta(const BuiltGraph &b, size_t cap)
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
static std::vector<ggml_tensor *> unplaced(const BuiltGraph &b)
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
// offsets in it; the rest (views of the weights or the KV cache, other graphs' values) are left. So the graph holds its
// metadata and that buffer, and no allocator. An allocator of the graph's own for the while (passing) is freed before
// the buffer is made, so that the two are not held at once. Its size.
static size_t move_out(BuiltGraph &b, const std::vector<ggml_tensor *> &fresh, ggml_backend_buffer_type_t buft,
	ggml_gallocr_t passing = nullptr)
{
	ggml_backend_buffer_t from = nullptr;
	for (ggml_tensor *t : fresh)
		if (t->buffer && !t->view_src) {  // placed (an input no op reads is not)
			if (from && t->buffer != from)
				throw std::logic_error("a graph placed in more than one buffer");
			from = t->buffer;
		}
	std::vector<std::pair<ggml_tensor *, size_t>> at;  // the tensors to move, at their offsets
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
		throw std::runtime_error(std::format("cannot allocate a graph's buffer of {} bytes", end));
	char *to = (char *)ggml_backend_buffer_get_base(b.buf);
	for (const auto &[t, off] : at) {
		t->data = to + off;
		t->buffer = b.buf;
	}
	return end;
}

void Runner::make(BuiltGraph &b, void *mem, size_t bytes, size_t size, int T, const Hparams &hp,
	const std::function<void(GraphBuilder &)> &build)
{
	ggml_init_params ip = { bytes, mem, true };
	b.ctx = ggml_init(ip);
	b.gf = ggml_new_graph_custom(b.ctx, size, false);
	GraphBuilder bd{ b, ModelOps{ b.ctx, hp, T, probes ? &b.named : nullptr }, hp, T, nullptr, false };
	build(bd);
	for (ggml_tensor *t : b.outs)
		ggml_build_forward_expand(b.gf, t);
	for (ggml_tensor *t : b.stores)
		ggml_build_forward_expand(b.gf, t);
	for (const auto &[name, t] : b.named)  // probe copies of views (ModelOps::probe)
		ggml_build_forward_expand(b.gf, t);
}

size_t graph_meta_bytes() { return graph_bytes(graph_nodes); }

std::shared_ptr<const StagePlan> Runner::plan()
{
	const ModelShard &h = m.shard;
	if (!h.has_layers())
		throw std::logic_error("this node has no layers: no stage's plan");
	if (!plan_ || plan_->first != h.first || plan_->last != h.last || plan_->P != h.P || handoff_ != h.handoff) {
		plan_ = std::make_shared<const StagePlan>(stage_plan(m.hp, h.P, h.splits, h.first, h.last, h.handoff));
		handoff_ = h.handoff;
	}
	return plan_;
}

void Runner::StepVectors::clear()
{
	pos.clear();
	for (std::vector<float> &v : rows)
		v.clear();
	cells.clear();
	mask.clear();
	for (std::vector<float> *v : { &partial, &added, &shares, &wts, &lw })
		v->clear();
	sel.clear();
	lid.clear();
}

// One step's inputs and shapes, what its graphs are built from (SubgraphStep: the step as its subgraphs' graphs see
// it), and what its walk carries from one graph to the next (Runner::step). Its host vectors (StepVectors) and its
// CarryBuffer are the Runner's, taken as it begins and given back as it ends.
struct Runner::StepRun : SubgraphStep, Runner::StepVectors {
	Runner &r;
	const StepInput &in;
	StepOutput &out;
	Communicator *ex;
	const int head_flags;
	bool keep = false;     // its graphs are kept (GraphCache::begin; not, from one the cache refused)
	bool attends = false;  // a layer of this node has attention: graphs differ by the context
	GraphInputs d;
	QsaInputs::InputShape qs;

	// what the walk carries: the carried values the next graph reads (a kept graph's outputs, else the
	// CarryBuffer's tensors, written at the end of each graph)
	ggml_tensor *src[c_n] = {};
	std::unique_ptr<CarryBuffer> own;

	std::unique_ptr<Scratch> held;  // the scratch its graph is in, taken along (run, between two ops)

	StepRun(Runner &r_, KvCache &kv_, const StepInput &in_, StepOutput &out_, Communicator *ex_,
		const StagePlan &plan_)
		: SubgraphStep(r_.m, plan_, kv_, in_.T, r_.m.shard.has_head_mix && !in_.skip_head, in_.all_positions),
		  r(r_),
		  in(in_),
		  out(out_),
		  ex(ex_),
		  head_flags((head ? 1 : 0) | (in_.all_positions ? 2 : 0))
	{
		for (int il = m.shard.first; il <= m.shard.last; il++)
			attends = attends || !hp.is_recurrent(il);
		qs = QsaInputs::shape(hp, n_past, T);
		if (!r.vectors.empty()) {
			static_cast<StepVectors &>(*this) = std::move(r.vectors.back());
			r.vectors.pop_back();
			StepVectors::clear();
		}
	}
	~StepRun()
	{
		r.give_back(*this);
		r.vectors.push_back(std::move(static_cast<StepVectors &>(*this)));
		if (own && own->reused)
			r.carries.push_back(std::move(own));
	}
	StepRun(const StepRun &) = delete;
	StepRun &operator=(const StepRun &) = delete;

	// the step's inputs: their shapes, then its data (x: its tokens join the KV cache, its tables' rows are read).
	// False: the rows given are not the step's (RowReader::step)
	bool prepare(StepExecutor &x);
	bool read_data()
	{
		if (in.tokens)
			kv.tokens.insert(kv.tokens.end(), in.tokens, in.tokens + T);
		if (m.tables[tab_ple].there && (int)kv.tokens.size() < n_end)
			throw std::logic_error("the PLE layer needs the token ids");
		// the rows' bytes from where they are, then made floats (RowReader), and the next step's (a prompt's
		// next chunk) read ahead of it
		StepRows ids;
		step_rows(hp, m.tables, kv.tokens, T, ids);
		if (!r.rows.step(kv.id, ids, r.pad, in.rows, rows))
			return false;
		if (in.next && in.next_T > 0 && r.rows.reads_ahead()) {
			const size_t had = kv.tokens.size();
			kv.tokens.insert(kv.tokens.end(), in.next, in.next + in.next_T);
			StepRows next;
			step_rows(hp, m.tables, kv.tokens, in.next_T, next);
			kv.tokens.resize(had);
			r.rows.ahead(kv.id, next, r.pad);
		}
		d.data[in_embd] = rows[tab_embd].empty() ? nullptr : rows[tab_embd].data();
		d.data[in_hidden] = in.hidden;
		d.data[in_ple] = rows[tab_ple].empty() ? nullptr : rows[tab_ple].data();
		d.data[in_pos] = pos.data();
		d.data[in_mask] = mask.empty() ? nullptr : mask.data();
		d.data[in_kv_idx] = cells.data();
		return true;
	}

	// the step's shape; with no attention layer, every context's graphs are the same
	StepShape shape() const
	{
		return StepShape{ m.shard.first, m.shard.last, m.shard.has_embd, T, attends ? n_kv : 0,
			attends ? qs.n_pool : 0 };
	}

	// a graph of this step: the step's shape for all of them, as a kept graph reads the one before it (built for a
	// step of the same shape)
	GraphKey key(int place, int mx, int flags) const
	{
		const StepShape sh = shape();
		return GraphKey{ kv.id, sh.T, sh.n_kv, sh.n_pool, attends ? qs.n_new : 0, place, mx, flags };
	}
	// a subgraph's graph's flags: the stage's opening one's input (1 the embeddings, 2 the stage before's), the
	// last one's head's input (head_flags)
	int flags(const Subgraph &p) const
	{
		if (p.kind == SubgraphKind::last)
			return head_flags;
		return p.opens && p.il == plan.first ? (m.shard.has_embd ? 1 : 2) : 0;
	}
};

// How a step's walk of its plan is carried out (Runner::walk): ComputingExecutor computes it; SizingExecutor builds
// each graph once a key and sizes it with the scratch's allocator, computing nothing (Sizing, runner.h)
struct Runner::StepExecutor {
	virtual ~StepExecutor() = default;
	virtual bool keeps(StepRun &s) = 0;  // its graphs are kept
	virtual bool data(StepRun &s) = 0;   // its tokens and rows (false: the rows not had)
	virtual std::unique_ptr<CarryBuffer> carry(
		StepRun &s) = 0;  // a buffer of the carried values, if they are in one
	// the graph for k: kept, or built now by build (into once if not kept)
	virtual BuiltGraph &graph(StepRun &s, const GraphKey &k, const std::function<void(GraphBuilder &)> &build,
		std::unique_ptr<BuiltGraph> &once) = 0;
	// b run on the step's inputs (its build or lookup begun at t0); refused: built to be kept, and not kept
	virtual void run(StepRun &s, BuiltGraph &b, uint64_t t0, bool refused) = 0;
	virtual void read(BuiltGraph &b, int i, std::vector<float> &v) = 0;  // b's output i
	virtual void read(BuiltGraph &b, int i, std::vector<int32_t> &v) = 0;
	virtual bool sum(StepRun &s, const Subgraph &p) = 0;  // p's all-reduce (false: the step is left)
	// the handoff (Communicator): what the stage hands on but the sum (the step's out.hidden), its partial sum (the
	// step's partial); the stage before's sum into the step's partial, its size (false: the step is left)
	virtual void hand_on(StepRun &s) = 0;
	virtual void give(StepRun &s) = 0;
	virtual bool handed_sum(StepRun &s) = 0;
	virtual int experts(StepRun &s) = 0;  // this node's experts a token, of the router's choice
};

bool Runner::StepRun::prepare(StepExecutor &x)
{
	pos = rope_positions(n_past, T);
	cells.resize(T);
	for (int i = 0; i < T; i++)
		cells[i] = n_past + i;
	if (masked)
		mask = causal_mask(n_past, T, n_kv);
	d.T = T;
	d.n_past = n_past;
	d.n_kv = n_kv;
	return x.data(*this);
}

struct Runner::ComputingExecutor final : Runner::StepExecutor {
	Runner &r;
	explicit ComputingExecutor(Runner &r_)
		: r(r_)
	{
	}

	bool keeps(StepRun &s) override { return r.cache->begin(s.kv, s.shape(), !r.probes, s.in.again); }
	bool data(StepRun &s) override { return s.read_data(); }
	// a step that keeps no graphs carries its values in a CarryBuffer of its own, so that another state's step may
	// run while it waits in an all-reduce (a kept graph's stay in its own buffer, where the next graphs read them)
	std::unique_ptr<CarryBuffer> carry(StepRun &s) override { return s.keep ? nullptr : r.carry(s.T); }

	// Kept from an earlier step, or built now. A graph to keep is built twice, once to count its tensors and once
	// in metadata of that size (kept_meta), placed by the scratch's allocator and moved to a buffer of its own
	// (move_out); one the cache does not keep (GraphCache::keep) is in once, as a graph not kept is, and freed with
	// it. Every graph is placed by the scratch's allocator, so the scratch's buffer is the largest of them all.
	BuiltGraph &graph(StepRun &s, const GraphKey &k, const std::function<void(GraphBuilder &)> &build,
		std::unique_ptr<BuiltGraph> &once) override
	{
		if (BuiltGraph *b = s.keep ? r.cache->find(k) : nullptr)
			return *b;
		GraphStats &gs = r.cache->stats;
		gs.built++;
		std::vector<uint8_t> &mem = r.scratch->mem;
		if (mem.size() < graph_bytes(graph_nodes))
			mem.resize(graph_bytes(graph_nodes));
		auto b = std::make_unique<BuiltGraph>();
		r.make(*b, mem.data(), graph_bytes(graph_nodes), graph_nodes, s.T, s.hp, build);
		gs.work_most = std::max(gs.work_most, ggml_graph_plan(b->gf, 1, nullptr).work_size);
		if (!s.keep) {
			if (!ggml_gallocr_alloc_graph(r.scratch->ga, b->gf))
				throw std::runtime_error("cannot allocate the compute graph");
			gs.scratch_most = std::max(gs.scratch_most, r.scratch->bytes());
			once = std::move(b);
			return *once;
		}
		const auto [meta, size] = kept_meta(*b, graph_nodes);
		b = std::make_unique<BuiltGraph>();
		b->mem.resize(meta);
		r.make(*b, b->mem.data(), b->mem.size(), size, s.T, s.hp, build);
		// a plan of its own (the allocator would place a graph like the last it placed, of the same nodes,
		// where that one's tensors went: a decode step's where its prompt's chunk's did), then placed by it and
		// moved out
		const std::vector<ggml_tensor *> fresh = unplaced(*b);
		if (!ggml_gallocr_reserve(r.scratch->ga, b->gf) || !ggml_gallocr_alloc_graph(r.scratch->ga, b->gf))
			throw std::runtime_error("cannot allocate the compute graph");
		gs.scratch_most = std::max(gs.scratch_most, r.scratch->bytes());
		b->bytes = b->mem.size() +
			move_out(*b, fresh, ggml_backend_get_default_buffer_type(r.be));  // the cache's count
		if (BuiltGraph *kept = r.cache->keep(k, b))
			return *kept;
		gs.refused_most = std::max(gs.refused_most, b->bytes);
		once = std::move(b);
		return *once;
	}

	void run(StepRun &s, BuiltGraph &b, uint64_t t0, bool refused) override
	{
		s.d.data[in_cur] = s.partial.data();
		s.d.data[in_lid] = s.lid.empty() ? nullptr : s.lid.data();
		s.d.data[in_lw] = s.lw.empty() ? nullptr : s.lw.data();
		r.run(s, b, t0);
		for (int c = 0; c < c_n; c++)
			if (b.carried[c])
				s.src[c] = b.carried[c];
		if (s.keep &&
			refused) {  // built to be kept and not kept (GraphCache::keep): neither is the rest of the
				    // step, and what it carries goes on in a CarryBuffer, as a step's that keeps none
			s.own = r.carry(s.T);
			for (int c = 0; c < c_n; c++) {
				ggml_tensor *to = s.own->v[c];
				if (s.src[c] &&
					(s.src[c]->type != to->type || ggml_nelements(s.src[c]) != ggml_nelements(to) ||
						!ggml_is_contiguous(s.src[c])))
					throw std::logic_error(
						std::format("carried value {}: not as a Carry holds it", c));
				if (s.src[c])  // both in host memory, as carried() reads them
					memcpy(to->data, s.src[c]->data, ggml_nbytes(to));
				s.src[c] = to;
			}
			s.keep = false;
		}
	}

	void read(BuiltGraph &b, int i, std::vector<float> &v) override { get(b.outs[i], v); }
	void read(BuiltGraph &b, int i, std::vector<int32_t> &v) override { get(b.outs[i], v); }

	// The partial sum through the exchange, the CPU let go meanwhile; then the value. Of shares, the value is rank
	// by rank, each share token by token; the graphs read it token by token, each token's shares in rank order (its
	// n_embd), the rest after as it is. Without an exchange (one node a layer) the partial sum is the value.
	bool sum(StepRun &s, const Subgraph &p) override
	{
		if (!s.ex)
			return true;
		const size_t own = (size_t)p.ar->own * s.T;
		if (!r.clock->let_go([&] { return s.ex->sum(p.ar_number, s.partial, own); }) ||
			!s.ex->finish(p.ar_number, s.partial))
			return false;
		if (own && s.T > 1) {
			const size_t n = own / s.T;
			const int P = s.plan.P;
			s.shares.assign(s.partial.begin(), s.partial.begin() + (long)(own * P));
			for (int k = 0; k < P; k++)
				for (int t = 0; t < s.T; t++)
					std::copy_n(s.shares.data() + ((size_t)k * s.T + t) * n, n,
						s.partial.data() + (size_t)t * s.E + k * n);
		}
		return true;
	}

	void hand_on(StepRun &s) override
	{
		r.clock->goes_out();
		s.ex->hand_on(s.out.hidden);
	}
	void give(StepRun &s) override
	{
		r.clock->goes_out();
		s.ex->give(std::move(s.partial));
	}
	// the CPU let go while it waits, then held for what the exchange does with it (finish), as at sum
	bool handed_sum(StepRun &s) override
	{
		return r.clock->let_go([&] { return s.ex->handed_sum(s.partial); }) &&
			s.ex->finish(handoff_number, s.partial);
	}

	int experts(StepRun &s) override
	{
		return local_experts(r.m.shard, r.m.hp.n_used, s.T, s.sel, s.wts, s.lid, s.lw);
	}
};

struct Runner::SizingExecutor final : Runner::StepExecutor {
	Runner &r;
	Sizing *z;
	SizingExecutor(Runner &r_, Sizing *z_)
		: r(r_),
		  z(z_)
	{
	}

	bool keeps(StepRun &) override { return z->keep; }
	bool data(StepRun &) override { return true; }  // no data: no input is set, no row read
	// the CarryBuffer's either way: a kept graph reads its values as it would read the graph's before it, in a
	// buffer not its own; sized too
	std::unique_ptr<CarryBuffer> carry(StepRun &s) override
	{
		auto c = r.made_carry(s.T);
		z->carry = std::max<uint64_t>(z->carry, ggml_backend_buffer_get_size(c->buf));
		return c;
	}

	// built once a key (z->graphs), in the scratch, and sized; what the step goes on with: nothing of it is read
	BuiltGraph &graph(StepRun &s, const GraphKey &k, const std::function<void(GraphBuilder &)> &build,
		std::unique_ptr<BuiltGraph> &once) override
	{
		once = std::make_unique<BuiltGraph>();
		for (const SizedGraph &g : z->graphs)
			if (g.kept == s.keep && g.T == k.T && g.n_kv == k.n_kv && g.n_pool == k.n_pool &&
				g.n_new == k.n_new && g.place == k.place && g.mx == k.mx && g.flags == k.flags)
				return *once;
		std::vector<uint8_t> &mem = r.scratch->mem;
		if (mem.size() < graph_bytes(graph_nodes))
			mem.resize(graph_bytes(graph_nodes));
		r.make(*once, mem.data(), graph_bytes(graph_nodes), graph_nodes, s.T, s.hp, build);
		// what the scratch's allocator plans for it: a kept graph's buffer (of its graph built again in its own
		// metadata, the same nodes in the same order: move_out), the scratch's
		size_t buffer = 0;
		ggml_gallocr_reserve_n_size(r.scratch->ga, once->gf, nullptr, nullptr, &buffer);
		z->graphs.push_back({ k.T, k.n_kv, k.n_pool, k.n_new, k.place, k.mx, k.flags, s.keep,
			s.keep ? kept_meta(*once, graph_nodes).first : 0, buffer });
		return *once;
	}

	void run(StepRun &, BuiltGraph &, uint64_t, bool) override {}
	void read(BuiltGraph &, int, std::vector<float> &) override {}
	void read(BuiltGraph &, int, std::vector<int32_t> &) override {}
	bool sum(StepRun &, const Subgraph &) override { return true; }
	void hand_on(StepRun &) override {}
	void give(StepRun &) override {}
	bool handed_sum(StepRun &) override { return true; }
	int experts(StepRun &) override { return z->mx; }
};

// The scratch a step took along (CpuTurn) back to the Runner once its graph is done with, the larger one
// kept if the Runner has made another meanwhile
void Runner::give_back(StepRun &s)
{
	if (s.held && (!scratch || s.held->bytes() > scratch->bytes()))
		scratch = std::move(s.held);
	s.held.reset();
}

// The graph for k (StepExecutor::graph); the step's graph before it is done with
BuiltGraph &Runner::graph(StepExecutor &x, StepRun &s, const GraphKey &k,
	const std::function<void(GraphBuilder &)> &build, std::unique_ptr<BuiltGraph> &once)
{
	give_back(s);
	if (!scratch)  // taken along by a step that let the CPU go mid-graph
		scratch = std::make_unique<Scratch>(be);
	return x.graph(s, k, build, once);
}

// Run b on the step's inputs: set them, compute (with the CPU padded if it is; letting it go between ops
// if the step has a turn), keep the probes. t0: when the graph's build (or lookup) began.
void Runner::run(StepRun &s, BuiltGraph &b, uint64_t t0)
{
	const GraphInputs &d = s.d;
	for (int k = 0; k < in_n; k++)
		if (b.in[k] && b.in[k]->buffer) {  // inputs no op reads are not allocated
			if (!d.data[k])
				throw std::runtime_error(std::format("a graph's input {} has no data", k));
			ggml_backend_tensor_set(b.in[k], d.data[k], 0, ggml_nbytes(b.in[k]));
		}
	if (b.has_qi) {
		if (b.ran)  // built for an earlier step: its QSA inputs are that step's
			b.qi.fill(m.shard.shard_hparams, d.n_past, d.T, d.n_kv);
		b.qi.set();
	}
	b.ran = true;
	// Mid-graph, between two ops, the CPU let go if another step wants it (StepClock::between); a graph not kept
	// (its buffer not its own) takes the scratch it is in along
	CpuTurn *turn = s.in.turn;
	const bool own = b.buf != nullptr;
	uint64_t waited = 0;
	std::function<void()> between;
	if (turn)
		between = [&] {
			if (!turn->wanted())
				return;
			if (!own && !s.held)
				s.held = std::move(scratch);
			waited += clock->between([turn] { turn->give(); });
		};
	clock->graph(t0, turn && turn->be ? turn->be : be, b.gf, between, waited);
	keep_probes(b);
}

void Runner::keep_probes(const BuiltGraph &b)
{
	for (const auto &[name, t] : b.named) {
		if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
			throw std::runtime_error(std::format("probe {} is not contiguous f32", name));
		Probe p{ name, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, std::vector<float>(ggml_nelements(t)) };
		ggml_backend_tensor_get(t, p.data.data(), 0, ggml_nbytes(t));
		out_probes.push_back(std::move(p));
	}
}

void Runner::outside(const std::function<uint64_t()> &f) { clock->outside(f); }

void Runner::step(KvCache &kv, const StepInput &in, StepOutput &out, Communicator *ex)
{
	const uint64_t t_start = device_ns();
	if (in.T <= 0 || in.T > ubatch)
		throw std::logic_error(std::format("a step of {} tokens: 1 to {}", in.T, ubatch));
	if (!m.shard.has_layers())
		throw std::logic_error("this node has no layers: a node of the head alone is not run");
	if (kv.n_past + in.T > kv.n_ctx)
		throw std::runtime_error(std::format("context {} exceeds {}", kv.n_past + in.T, kv.n_ctx));
	if (m.shard.has_embd && !in.tokens)
		throw std::logic_error("the first node needs the token ids");
	if (!m.shard.has_embd && !in.hidden)
		throw std::logic_error("this node needs the hidden state of the node before");
	if (!ex && m.shard.P > 1)
		throw std::logic_error(
			std::format("a step of layers split over {} nodes needs an exchange", m.shard.P));
	const std::shared_ptr<const StagePlan> held = plan();  // this step's, to its end
	StepRun s(*this, kv, in, out, ex, *held);
	ComputingExecutor live(*this);
	SizingExecutor sized(*this, sizing);
	StepExecutor &x = sizing ? static_cast<StepExecutor &>(sized) : static_cast<StepExecutor &>(live);
	clock->begin(in.T);
	out_probes.clear();
	cache->cap = graph_cap;
	s.keep = x.keeps(s);
	struct StepEnd {  // however the step ends
		Runner &r;
		uint64_t id;
		StepOutput &out;
		~StepEnd()
		{
			r.cache->end(id);
			out.times = r.clock->t;
		}
	} done{ *this, kv.id, out };
	if (!s.prepare(x) || !walk(s, x, t_start)) {  // the rows given not the step's, or the exchange said to leave:
						      // its tokens joined the KV cache, which is given up
		out.left = true;
		return;
	}
	clock->end();
	kv.n_past += s.T;
}

// A step walks its plan (stage_plan.h), a graph a piece, cut at the all-reduces and at the router's choice.
// Between the graphs only the all-reduces' values and the router's choice go
// through the host; the rest is carried in the node's memory (a kept graph's buffer, or a CarryBuffer). With a handoff
// the step waits for the stage before's sum first, and a stage that hands one on gives what it hands on as soon as
// it is made (Subgraph::gives_handed), and ends with its partial sum (Communicator). False: the exchange said to leave
// the step.
bool Runner::walk(StepRun &s, StepExecutor &x, uint64_t t_start)
{
	s.own = x.carry(s);
	if (s.own)
		for (int k = 0; k < c_n; k++)
			s.src[k] = s.own->v[k];
	clock->setup(t_start);
	if (s.plan.handed_in) {
		s.partial.assign((size_t)s.plan.handed_in->value(s.plan.P) * s.T, 0.0f);
		if (!x.handed_sum(s))
			return false;
	}
	int mx = 0;  // this node's experts a token, of the router's choice of the layer
	for (const Subgraph &p : s.plan.subgraphs) {
		if (p.kind == SubgraphKind::experts && mx == 0 &&
			!m.L[p.il].up_sh)  // none of this node's: a partial sum of 0
			s.partial.assign((size_t)s.E * s.T, 0.0f);
		else {
			std::unique_ptr<BuiltGraph> once;  // a graph not kept: done with once its outputs are read
			const uint64_t t0 = device_ns();
			BuiltGraph &b =
				graph(x, s, s.key(p.place, p.kind == SubgraphKind::experts ? mx : 0, s.flags(p)),
					[&](GraphBuilder &bd) {
				bd.from = s.src;  // where the values the graphs before it carry are
				bd.kept = s.keep;
				build_subgraph(bd, s, p, mx);
			}, once);
			x.run(s, b, t0, once != nullptr);
			switch (p.kind) {
			case SubgraphKind::ple:     // this node's share of the value, then the key's sums over it
			case SubgraphKind::ffn_in:  // this node's share of the input, then the router's logits of it
				x.read(b, 0, s.partial);
				x.read(b, 1, s.added);
				s.partial.insert(s.partial.end(), s.added.begin(), s.added.end());
				break;
			case SubgraphKind::router:
				x.read(b, 0, s.sel);
				x.read(b, 1, s.wts);
				break;
			case SubgraphKind::last:  // the hidden state (for the next stage, and the watch), the head's
						  // input
				x.read(b, 0, s.out.hidden);
				if (s.head)
					x.read(b, 1, s.out.head_input);
				break;
			default:
				x.read(b, 0, s.partial);
			}
			if (p.gives_handed) {  // what the stage hands on but the handoff's sum, given at once
				const int at = (int)b.outs.size() - 2;
				x.read(b, at, s.out.hidden);
				x.read(b, at + 1, s.added);
				s.out.hidden.insert(s.out.hidden.end(), s.added.begin(), s.added.end());
				x.hand_on(s);
			}
		}
		if (p.kind == SubgraphKind::router) {
			if (watch)
				watch->routed(p.il, s.sel);
			mx = x.experts(s);
		}
		if (p.ar && !x.sum(s, p))
			return false;
		if (p.hands_on)
			x.give(s);
	}
	if (watch)
		watch->ended(s.out.hidden);
	if (s.head)
		s.out.hidden.clear();
	return true;
}

// This node's rows of the head on its input (runner.h): a graph of the product (and its probes), kept for the
// next of as many tokens; on the Runner's backend, padded as a step's work, settled before the logits go out. Its
// probes join the last step's.
void Runner::head(const float *input, int T, std::vector<float> &logits)
{
	if (!m.shard.has_head)
		throw std::logic_error("this node has no rows of the head");
	if (T <= 0 || T > ubatch)
		throw std::logic_error(std::format("the head on {} tokens: 1 to {}", T, ubatch));
	if (!head_built || head_T != T || head_probes != probes) {
		head_built.reset();
		auto b = std::make_unique<BuiltGraph>();
		constexpr size_t cap = 16;  // the input, the product, a probe's copy
		b->mem.resize(graph_bytes(cap));
		make(*b, b->mem.data(), b->mem.size(), cap, T, m.hp, [&](GraphBuilder &bd) {
			bd.out(head_rows_graph(bd.g, m, bd.in(in_cur, GGML_TYPE_F32, m.hp.n_embd, T)));
		});
		if (sizing) {  // sized, as kept: its metadata and its allocator's buffer (place -2)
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
			throw std::runtime_error("cannot allocate the head's graph");
		b->bytes = b->mem.size() + move_out(*b, fresh, buft, ga);
		head_built = std::move(b);
		head_T = T;
		head_probes = probes;
	}
	BuiltGraph &b = *head_built;
	clock->alone(
		be, b.gf, T, [&] { ggml_backend_tensor_set(b.in[in_cur], input, 0, ggml_nbytes(b.in[in_cur])); }, [&] {
		get(b.outs[0], logits);
		keep_probes(b);
	});
}

int greedy(const float *logits, int n_vocab)
{
	int best = 0;
	for (int i = 1; i < n_vocab; i++)
		if (logits[i] > logits[best])
			best = i;
	return best;
}

}  // namespace model
