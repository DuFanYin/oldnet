#include "model/graph_sizes.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

#include "base/util.h"
#include "ggml-cpu.h"
#include "model/graph.h"
#include "model/model.h"
#include "model/runner.h"

void GraphAgg::add(const GraphAgg &o)
{
	kept += o.kept;
	kept_most = std::max(kept_most, o.kept_most);
	scratch_most = std::max(scratch_most, o.scratch_most);
}

namespace {

// The steps of T tokens of a state of n_ctx cells whose last position is in its last 256 cells, by their shape (of
// the same cells, all of them: kv_cells; QSA's pooled blocks, QsaIn::shape), in rising order: a step (its n_past) of
// each count of blocks they complete, in rising order
std::vector<std::vector<int>> near_end(const Hparams &hl, int n_ctx, int T)
{
	std::map<int, std::map<int, int>> by;	// pooled blocks -> blocks completed -> a step's n_past
	for (int n_past = std::max(0, n_ctx - 256 - T + 1); n_past + T <= n_ctx; n_past++) {
		const QsaIn::Shape s = QsaIn::shape(hl, n_past, T);
		by[s.n_pool].emplace(s.n_new, n_past);
	}
	std::vector<std::vector<int>> out;
	for (const auto &[pool, steps] : by) {
		out.emplace_back();
		for (const auto &[n_new, n_past] : steps)
			out.back().push_back(n_past);
	}
	return out;
}

struct NoExchange final : Exchange {
	bool sum(int, int, std::vector<float> &, size_t) override { return true; }
};

} // namespace

void sized_step(Runner &r, State &st, int n_past, int T, bool skip_head)
{
	static const std::vector<int32_t> tokens(UBATCH, 0);
	static const float hidden = 0;	// a node before's input: never read
	st.n_past = n_past;
	StepIn in;
	in.tokens = tokens.data();
	in.hidden = &hidden;
	in.T = T;
	in.skip_head = skip_head;
	StepOut out;
	NoExchange ex;
	r.step(st, in, out, r.m.P > 1 ? &ex : nullptr);
}

namespace {

// Steps from n_past of T tokens on r, sizing into z: with each count of the node's experts a token (none to the most a
// token has on the node; whole layers choose them in their graph), without the head's input and, if heads, with it
void sized_steps(Runner &r, State &st, Sizing &z, int n_past, int T, bool heads)
{
	r.sizing = &z;
	const int mx_most = r.m.P > 1 ? std::min(r.m.hp.n_used, (int)r.m.n_exp) : 0;
	for (int mx = 0; mx <= mx_most; mx++) {
		z.mx = mx;
		sized_step(r, st, n_past, T, true);
		if (heads)
			sized_step(r, st, n_past, T, false);
	}
	r.sizing = nullptr;
}

// A Runner sizing graphs on m, with a state of ctx positions
struct Sizer {
	State st;
	Runner r;
	Sizer(Model &m, ggml_backend_t be, int ctx) : r(m, be) { st.init(m, nullptr, ctx); }
	// the graphs of steps from n_past of T tokens (sized_steps), built to be kept or in the scratch
	std::vector<SizedGraph> steps(int n_past, int T, bool keep, bool heads, uint64_t *carry = nullptr)
	{
		Sizing z;
		z.keep = keep;
		sized_steps(r, st, z, n_past, T, heads);
		if (carry)
			*carry = std::max(*carry, z.carry);
		return z.graphs;
	}
};

// the ranks of P whose shares of every layer's tensor (split_cut) are the first of their kind
std::vector<int> rank_kinds(const GgufModel &g, const Hparams &hp, int P)
{
	std::vector<int> firsts;
	std::vector<std::vector<int64_t>> seen;
	for (int r = 0; r < P; r++) {
		std::vector<int64_t> sig;
		for (const auto &[name, ti] : g.tensors) {
			if (name.rfind("blk.", 0) != 0)
				continue;
			const Cut c = split_cut(hp, name, P, r);
			sig.push_back(c.dim);
			for (const auto &[lo, hi] : c.segs)
				sig.push_back(hi - lo);
			sig.push_back(-2);
		}
		if (std::find(seen.begin(), seen.end(), sig) == seen.end()) {
			seen.push_back(sig);
			firsts.push_back(r);
		}
	}
	return firsts;
}

// Split layers (P > 1), rank r: every layer's graphs on the whole model's layers (each layer's opening graph as
// another's: the layer before's combine, but layer 0's, the stage's first), and each layer's opening graph as a
// stage's first again on that layer alone
GraphTable split_table(const GgufModel &g, const Hparams &hp, int P, int r, int ctx, int tokens, ggml_backend_t be)
{
	const int L = hp.n_layer, n_ctx = state_cells(ctx), Ts[2] = { tokens, 1 };
	GraphTable t;
	Model all;
	all.describe(g, Slice{ 0, L - 1, 0, 0, P, r });
	Sizer on_all(all, be, ctx);
	auto opening = [&](int il) { return LAYER_GRAPHS * il + (has_allreduce(hp, P, il, AR_PLE) ? GRAPH_PLE : GRAPH_ATTN_MIX); };
	for (int k = 0; k < 2; k++) {
		const std::vector<std::vector<int>> shapes = near_end(all.hl, n_ctx, Ts[k]);
		t.split[k].resize(shapes.size());
		for (size_t si = 0; si < shapes.size(); si++)
			for (int n_past : shapes[si]) {
				StepGraphs sg;
				sg.layer.resize(L);
				// each graph's bytes kept and the scratch's buffer for it, by place, experts and flags: the
				// scratch's allocator places it either way (Runner::graph), so the larger of the two
				std::map<std::tuple<int, int, int>, std::pair<uint64_t, uint64_t>> got;
				for (bool keep : { true, false })
					for (const SizedGraph &x : on_all.steps(n_past, Ts[k], keep, true, &t.carry)) {
						auto &[kept, scratch] = got[{ x.place, x.mx, x.flags }];
						if (keep)
							kept = x.meta + x.buffer;
						scratch = std::max(scratch, x.buffer);
					}
				for (const auto &[key, v] : got) {
					const auto [place, mx, flags] = key;
					if (place == LAYER_GRAPHS * L)
						sg.last[flags & 1].graph(v.first, v.second);
					else if (place != opening(place / LAYER_GRAPHS))
						sg.layer[place / LAYER_GRAPHS].rest.graph(v.first, v.second);
					else if (place / LAYER_GRAPHS == 0)
						sg.layer[0].open_first.graph(v.first, v.second);
					else
						sg.layer[place / LAYER_GRAPHS].open_inner.graph(v.first, v.second);
				}
				t.split[k][si].push_back(std::move(sg));
			}
		// each layer but the first as a stage's first: its opening graph, its input the stage before's
		for (int il = 1; il < L; il++) {
			Model one;
			one.describe(g, Slice{ il, il, 0, 0, P, r });
			Sizer on_one(one, be, ctx);
			for (size_t si = 0; si < shapes.size(); si++)
				for (size_t vi = 0; vi < shapes[si].size(); vi++) {
					uint64_t kept = 0, scratch = 0;
					for (bool keep : { true, false })
						for (const SizedGraph &x : on_one.steps(shapes[si][vi], Ts[k], keep, false))
							if (x.place == opening(il)) {
								if (keep)
									kept = x.meta + x.buffer;
								scratch = std::max(scratch, x.buffer);
							}
					t.split[k][si][vi].layer[il].open_first.graph(kept, scratch);
				}
		}
		// a recurrent layer's graphs, and the last graph, are of no cells or blocks: the same in every shape (a
		// stage with no attention layer is charged its steps' graphs once, model/budget.cpp)
		for (const std::vector<StepGraphs> &shape : t.split[k])
			for (const StepGraphs &sg : shape) {
				const StepGraphs &first = t.split[k][0][0];
				bool same = sg.last[0] == first.last[0] && sg.last[1] == first.last[1];
				for (int il = 0; il < L; il++)
					same = same && (!hp.is_recurrent(il) || sg.layer[il] == first.layer[il]);
				if (!same)
					die("graph sizes: a recurrent layer's graphs, or the last, differ with the cells attention reads");
			}
	}
	return t;
}

// Whole layers (P = 1): a stage's one graph a step, for every range of layers
GraphTable whole_table(const GgufModel &g, const Hparams &hp, int ctx, int tokens, ggml_backend_t be)
{
	const int L = hp.n_layer, n_ctx = state_cells(ctx), Ts[2] = { tokens, 1 };
	GraphTable t;
	for (int k = 0; k < 2; k++)
		t.whole[k].assign(L, std::vector<GraphAgg>(L + 1));
	std::vector<std::vector<int>> shapes[2];
	for (int k = 0; k < 2; k++)
		shapes[k] = near_end(hp, n_ctx, Ts[k]);
	for (int a = 0; a < L; a++)
		for (int b = a + 1; b <= L; b++) {
			Model m;
			m.describe(g, Slice{ a, b - 1, 0, 0, 1, 0 });
			Sizer on(m, be, ctx);
			bool attends = false;
			for (int il = a; il < b; il++)
				attends = attends || !hp.is_recurrent(il);
			for (int k = 0; k < 2; k++) {
				// a stage with no attention layer: every step's graph alike, of one shape
				const std::vector<std::vector<int>> steps =
					attends ? shapes[k] : std::vector<std::vector<int>>{ { n_ctx - Ts[k] } };
				GraphAgg &w = t.whole[k][a][b];
				for (const std::vector<int> &shape : steps) {
					GraphAgg s;
					for (int n_past : shape)	// the last stage: a chunk's with and without the head, a decode step's with
						for (const SizedGraph &x : on.steps(n_past, Ts[k], true, b == L)) {
							if (b == L && k == 1 && !(x.flags & 1))
								continue;
							s.graph(x.meta + x.buffer, x.buffer);
						}
					w.kept = std::max(w.kept, s.kept);
					w.kept_most = std::max(w.kept_most, s.kept_most);
					w.scratch_most = std::max(w.scratch_most, s.scratch_most);
				}
			}
		}
	return t;
}

std::mutex memo_lock;

} // namespace

std::vector<GraphTable> graph_tables(const GgufModel &g, int P, int ctx, int tokens)
{
	static std::map<std::tuple<std::string, int, int, int>, std::vector<GraphTable>> memo;
	const auto key = std::make_tuple(g.paths.at(0), P, ctx, tokens);
	std::lock_guard<std::mutex> l(memo_lock);
	if (auto it = memo.find(key); it != memo.end())
		return it->second;
	Hparams hp;
	hp.load(g);
	ggml_backend_t be = ggml_backend_cpu_init();
	std::vector<GraphTable> out;
	if (P == 1)
		out.push_back(whole_table(g, hp, ctx, tokens, be));
	else
		for (int r : rank_kinds(g, hp, P))
			out.push_back(split_table(g, hp, P, r, ctx, tokens, be));
	ggml_backend_free(be);
	return memo[key] = out;
}

uint64_t head_graph_bytes(const GgufModel &g, int64_t rows)
{
	static std::map<std::pair<std::string, int64_t>, uint64_t> memo;
	const auto key = std::make_pair(g.paths.at(0), rows);
	std::lock_guard<std::mutex> l(memo_lock);
	if (auto it = memo.find(key); it != memo.end())
		return it->second;
	Model m;
	m.describe(g, Slice{ -1, -1, 0, rows, 1, 0 });
	ggml_backend_t be = ggml_backend_cpu_init();
	Sizing z;
	{
		Runner r(m, be);
		r.sizing = &z;
		std::vector<float> logits;
		r.head(nullptr, 1, logits);
	}
	ggml_backend_free(be);
	if (z.graphs.size() != 1)
		die("graph sizes: the head's graph not sized");
	return memo[key] = z.graphs[0].meta + z.graphs[0].buffer;
}
