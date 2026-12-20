#include "model/costs/graph_sizes.h"

#include <algorithm>
#include <format>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#include "ggml-cpu.h"
#include "model/step/inputs.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/runner.h"
#include "model/step/stage_plan.h"

namespace model {

void GraphTotals::add(const GraphTotals &o)
{
	kept += o.kept;
	kept_most = std::max(kept_most, o.kept_most);
	scratch_most = std::max(scratch_most, o.scratch_most);
}

namespace {

// The steps of T tokens of a state of n_cells cells whose last position is in its last 256 cells, by their shape (of
// the same cells, all of them: kv_cells; QSA's pooled blocks, QsaInputs::shape), in rising order: a step (its n_past) of
// each count of blocks they complete, in rising order
std::vector<std::vector<int>> near_end(const Hparams &hl, int n_cells, int T)
{
	std::map<int, std::map<int, int>> by;	// pooled blocks -> blocks completed -> a step's n_past
	for (int n_past = std::max(0, n_cells - 256 - T + 1); n_past + T <= n_cells; n_past++) {
		const QsaInputs::InputShape s = QsaInputs::shape(hl, n_past, T);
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

struct NoExchange final : Communicator {
	bool sum(uint32_t, std::vector<float> &, size_t) override { return true; }
	void hand_on(const std::vector<float> &) override {}
	void give(std::vector<float> &&) override {}
	bool handed_sum(std::vector<float> &) override { return true; }
};

} // namespace

void sized_step(Runner &r, KvCache &kv, int n_past, int T, bool skip_head)
{
	static const std::vector<int32_t> tokens(ubatch, 0);
	static const float hidden = 0;	// a node before's input: never read
	kv.n_past = n_past;
	StepInput in;
	in.tokens = tokens.data();
	in.hidden = &hidden;
	in.T = T;
	in.skip_head = skip_head;
	StepOutput out;
	NoExchange ex;
	r.step(kv, in, out, r.m.shard.P > 1 ? &ex : nullptr);
}

namespace {

// Steps from n_past of T tokens on r, sizing into z: with each count of the node's experts a token (none to the most a
// token has on the node), without the head's input and, if heads, with it
void sized_steps(Runner &r, KvCache &kv, Sizing &z, int n_past, int T, bool heads)
{
	r.sizing = &z;
	const int mx_most = std::min(r.m.hp.n_used, (int)r.m.shard.n_exp);
	for (int mx = 0; mx <= mx_most; mx++) {
		z.mx = mx;
		sized_step(r, kv, n_past, T, true);
		if (heads)
			sized_step(r, kv, n_past, T, false);
	}
	r.sizing = nullptr;
}

// A Runner sizing graphs on m, with a state of n_ctx positions
struct GraphSizer {
	KvCache kv;
	Runner r;
	GraphSizer(Model &m, ggml_backend_t be, int n_ctx) : r(m, be) { kv.init(m, nullptr, n_ctx); }
	// the graphs of steps from n_past of T tokens (sized_steps), built to be kept or in the scratch
	std::vector<SizedGraph> steps(int n_past, int T, bool keep, bool heads, uint64_t *carry = nullptr)
	{
		Sizing z;
		z.keep = keep;
		sized_steps(r, kv, z, n_past, T, heads);
		if (carry)
			*carry = std::max(*carry, z.carry);
		return z.graphs;
	}
};

// the ranks of P whose shares of every layer's tensor (split_ranges) are the first of their kind
std::vector<int> rank_kinds(const GgufModel &g, const Hparams &hp, int P, const Splits &sp)
{
	std::vector<int> firsts;
	std::vector<std::vector<int64_t>> seen;
	for (int r = 0; r < P; r++) {
		std::vector<int64_t> sig;
		for (const auto &[name, ti] : g.tensors) {
			if (name.rfind("blk.", 0) != 0)
				continue;
			const TensorRanges c = split_ranges(hp, name, P, sp, r);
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

// Rank r of P: every layer's graphs on the whole model's layers (each layer's opening graph as another's: the layer
// before's combine, but layer 0's, the stage's first), and each layer's opening graph as a stage's first again on that
// layer alone
GraphTable split_table(const GgufModel &g, const Hparams &hp, int P, const Splits &sp, int r, int n_ctx, int tokens,
		       ggml_backend_t be)
{
	const int L = hp.n_layer, n_cells = kv_cache_cells(n_ctx), Ts[2] = { tokens, 1 };
	GraphTable t;
	Model all;
	all.describe(g, ShardSpec{ 0, L - 1, 0, 0, P, r, sp });
	GraphSizer on_all(all, be, n_ctx);
	// the plan's subgraphs by their graphs' place: which layer, and whether it opens it
	std::map<int, const Subgraph *> subgraph_at;
	const StagePlan plan = stage_plan(hp, P, sp, 0, L - 1, true);
	for (const Subgraph &p : plan.subgraphs)
		subgraph_at[p.place] = &p;
	auto opening = [&](int il) {
		for (const Subgraph &p : plan.subgraphs)
			if (p.il == il && p.opens)
				return p.place;
		throw std::runtime_error(std::format("graph sizes: layer {} has no opening subgraph", il));
	};
	for (int k = 0; k < 2; k++) {
		const std::vector<std::vector<int>> shapes = near_end(all.shard.shard_hparams, n_cells, Ts[k]);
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
					const Subgraph &p = *subgraph_at.at(place);
					if (p.kind == SubgraphKind::last)
						sg.last[flags & 1].graph(v.first, v.second);
					else if (!p.opens)
						sg.layer[p.il].rest.graph(v.first, v.second);
					else if (p.il == 0)
						sg.layer[0].open_first.graph(v.first, v.second);
					else
						sg.layer[p.il].open_inner.graph(v.first, v.second);
				}
				t.split[k][si].push_back(std::move(sg));
			}
		// each layer but the first as a stage's first: its opening graph, its input the stage before's
		for (int il = 1; il < L; il++) {
			Model one;
			one.describe(g, ShardSpec{ il, il, 0, 0, P, r, sp });
			GraphSizer on_one(one, be, n_ctx);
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
		// stage with no attention layer is charged its steps' graphs once, model/costs/layer_costs.cpp)
		for (const std::vector<StepGraphs> &shape : t.split[k])
			for (const StepGraphs &sg : shape) {
				const StepGraphs &first = t.split[k][0][0];
				bool same = sg.last[0] == first.last[0] && sg.last[1] == first.last[1];
				for (int il = 0; il < L; il++)
					same = same && (!hp.is_recurrent(il) || sg.layer[il] == first.layer[il]);
				if (!same)
					throw std::runtime_error("graph sizes: a recurrent layer's graphs, or the last, differ with the cells attention reads");
			}
	}
	return t;
}

std::mutex memo_lock;

} // namespace

std::vector<GraphTable> graph_tables(const GgufModel &g, int P, const Splits &sp, int n_ctx, int tokens)
{
	static std::map<std::tuple<std::string, int, bool, bool, int, int>, std::vector<GraphTable>> memo;
	const auto key = std::make_tuple(g.paths.at(0), P, sp.mixes, sp.ple, n_ctx, tokens);
	std::lock_guard<std::mutex> l(memo_lock);
	if (auto it = memo.find(key); it != memo.end())
		return it->second;
	Hparams hp;
	hp.load(g);
	ggml_backend_t be = ggml_backend_cpu_init();
	std::vector<GraphTable> out;
	for (int r : rank_kinds(g, hp, P, sp))
		out.push_back(split_table(g, hp, P, sp, r, n_ctx, tokens, be));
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
	m.describe(g, ShardSpec{ -1, -1, 0, rows, 1, 0, {} });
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
		throw std::runtime_error("graph sizes: the head's graph not sized");
	return memo[key] = z.graphs[0].meta + z.graphs[0].buffer;
}

}	// namespace model
