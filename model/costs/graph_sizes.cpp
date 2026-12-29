#include "model/costs/graph_sizes.h"

#include <algorithm>
#include <format>
#include <initializer_list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#include "common/indexed_vector.h"
#include "ggml-cpu.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/runner.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"

namespace model {

using planning::GraphTable;
using planning::GraphTotals;
using planning::LayerGraphs;
using planning::StepGraphs;

namespace {

// The steps of T tokens that end in the last kv_cache_cell_multiple cells of a KV cache of n_cells cells (all of them
// read every cell: kv_cells). By their count of pooled blocks (QsaInputs::shape), rising: one step (its n_past) of each
// count of blocks completed, rising
std::vector<std::vector<int>> near_end(const UnsplitHparams &hl, int n_cells, int T)
{
	std::map<int, std::map<int, int>> by;  // pooled blocks -> blocks completed -> a step's n_past
	for (int n_past = std::max(0, n_cells - kv_cache_cell_multiple - T + 1); n_past + T <= n_cells; n_past++) {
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

}  // namespace

void size_step_at(Runner &runner, KvCache &kv_cache, Sizing &sizing, const StepToSize &step)
{
	static const std::vector<int32_t> tokens(ubatch, 0);
	static const float hidden = 0;  // a node before's input: never read
	kv_cache.n_past = step.first_position;
	StepInput input;
	input.tokens = tokens.data();
	input.hidden_state = &hidden;
	input.token_count = step.token_count;
	input.skips_head = step.skips_head;
	runner.size_step(kv_cache, input, sizing);
}

namespace {

// Sizes the graphs of steps on a model, of a KV cache of n_ctx positions
class GraphSizer {
public:
	GraphSizer(Model &model, ggml_backend_t be, int n_ctx)
		: model_(model),
		  runner_(model, be)
	{
		kv_cache_.init(model, nullptr, n_ctx);
	}
	// The graphs of the steps, built to be kept or in the scratch: with each count of the node's experts a token,
	// none to the most a token has on the node
	Sizing size(std::initializer_list<StepToSize> steps, bool keep)
	{
		Sizing sizing;
		sizing.keeps_graphs = keep;
		const int max_experts = std::min(model_.hp.n_used, model_.shard().n_exp);
		for (sizing.expert_count = 0; sizing.expert_count <= max_experts; sizing.expert_count++)
			for (const StepToSize &step : steps)
				size_step_at(runner_, kv_cache_, sizing, step);
		return sizing;
	}

private:
	const Model &model_;
	KvCache kv_cache_;
	Runner runner_;
};

// the ranks of P whose shares of every tensor that a layer may have (the tensor table's rows) are the first of their
// kind
std::vector<int> rank_kinds(const Hparams &hp, int P, const Splits &sp)
{
	std::vector<int> firsts;
	std::vector<std::vector<int64_t>> seen;
	for (int r = 0; r < P; r++) {
		std::vector<int64_t> sig;
		for (const LayerTensor &row : layer_tensors()) {
			const TensorRanges c = split_ranges(hp, row, P, sp, r);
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
GraphTable split_table(
	const GgufModel &g, const Hparams &hp, int P, const Splits &sp, int r, int n_ctx, int tokens, ggml_backend_t be)
{
	const int L = hp.n_layer, n_cells = kv_cache_cells(n_ctx), Ts[2] = { tokens, 1 };
	GraphTable t;
	Model all;
	all.describe(g, ShardSpec::of_layers(0, L - 1).without_head_rows().split_over(P, r, sp));
	GraphSizer on_all(all, be, n_ctx);
	// the plan's subgraphs by their graphs' place: which layer, and whether it opens it
	std::map<int, const Subgraph *> subgraph_at;
	const StagePlan plan = stage_plan(hp, P, sp, 0, L - 1, StageEnds::handoff);
	for (const Subgraph &p : plan.subgraphs)
		subgraph_at[p.place] = &p;
	auto opening = [&](int il) {
		for (const Subgraph &p : plan.subgraphs)
			if (p.il == il && p.opens)
				return p.place;
		throw std::runtime_error(std::format("graph sizes: layer {} has no opening subgraph", il));
	};
	for (const planning::StepKind k : { planning::prompt_chunk, planning::decode_step }) {
		const std::vector<std::vector<int>> shapes = near_end(all.shard().shard_hparams, n_cells, Ts[k]);
		t.by_step_kind[k].resize(shapes.size());
		for (size_t si = 0; si < shapes.size(); si++)
			for (int n_past : shapes[si]) {
				const StepToSize headless{
					.first_position = n_past, .token_count = Ts[k], .skips_head = true
				};
				StepToSize with_head = headless;
				with_head.skips_head = false;
				StepGraphs sg;
				common::IndexedVector<LayerGraphs> layer(L);
				// each graph's bytes kept and the scratch's buffer for it, by place, experts and flags:
				// the scratch's allocator places it either way (Runner::take_graph), so the larger of
				// the two
				std::map<std::tuple<int, int, int>, std::pair<uint64_t, uint64_t>> got;
				for (bool keep : { true, false }) {
					const Sizing sizing = on_all.size({ headless, with_head }, keep);
					t.carry = std::max(t.carry, sizing.carry_bytes);
					for (const SizedGraph &x : sizing.graphs) {
						auto &[kept, scratch] =
							got[{ x.shape.place, x.shape.expert_count, x.shape.flags }];
						if (keep)
							kept = x.metadata_bytes + x.buffer_bytes;
						scratch = std::max(scratch, x.buffer_bytes);
					}
				}
				for (const auto &[key, v] : got) {
					const auto [place, mx, flags] = key;
					const Subgraph &p = *subgraph_at.at(place);
					if (p.kind == SubgraphKind::last)
						sg.last[flags & 1].add_graph(v.first, v.second);
					else if (!p.opens)
						layer[p.il].rest.add_graph(v.first, v.second);
					else if (p.il == 0)
						layer[0].open_first.add_graph(v.first, v.second);
					else
						layer[p.il].open_inner.add_graph(v.first, v.second);
				}
				sg.layer = std::move(layer);
				t.by_step_kind[k][si].push_back(std::move(sg));
			}
		// each layer but the first as a stage's first: its opening graph, its input the stage before's
		for (int il = 1; il < L; il++) {
			Model one;
			one.describe(g, ShardSpec::of_layers(il, il).without_head_rows().split_over(P, r, sp));
			GraphSizer on_one(one, be, n_ctx);
			for (size_t si = 0; si < shapes.size(); si++)
				for (size_t vi = 0; vi < shapes[si].size(); vi++) {
					uint64_t kept = 0, scratch = 0;
					const StepToSize headless{ .first_position = shapes[si][vi],
						.token_count = Ts[k],
						.skips_head = true };
					for (bool keep : { true, false }) {
						const Sizing sizing = on_one.size({ headless }, keep);
						for (const SizedGraph &x : sizing.graphs)
							if (x.shape.place == opening(il)) {
								if (keep)
									kept = x.metadata_bytes + x.buffer_bytes;
								scratch = std::max(scratch, x.buffer_bytes);
							}
					}
					LayerGraphs &layer = t.by_step_kind[k][si][vi].layer[il];
					layer.open_first.add_graph(kept, scratch);
				}
		}
		// a recurrent layer's graphs, and the last graph, are of no cells or blocks: the same in every shape
		// (planning/stage.cpp, kind_graphs, takes the first for a stage with no attention layer)
		for (const std::vector<StepGraphs> &shape : t.by_step_kind[k])
			for (const StepGraphs &sg : shape) {
				const StepGraphs &first = t.by_step_kind[k][0][0];
				bool same = sg.last[0] == first.last[0] && sg.last[1] == first.last[1];
				for (int il = 0; il < L; il++) {
					same = same && (!hp.is_recurrent(il) || sg.layer[il] == first.layer[il]);
				}
				if (!same)
					throw std::runtime_error(
						"graph sizes: a recurrent layer's graphs, or the last, differ with the cells attention reads");
			}
	}
	return t;
}

std::mutex memo_lock;

}  // namespace

std::vector<GraphTable> graph_tables(const GgufModel &g, int P, const Splits &sp, int n_ctx, int tokens)
{
	static std::map<std::tuple<std::string, int, bool, bool, int, int>, std::vector<GraphTable>> memo;
	const auto key = std::make_tuple(g.index.paths.at(0), P, sp.mixes, sp.ple, n_ctx, tokens);
	std::lock_guard<std::mutex> l(memo_lock);
	if (auto it = memo.find(key); it != memo.end())
		return it->second;
	Hparams hp;
	hp.load(g);
	ggml_backend_t be = ggml_backend_cpu_init();
	std::vector<GraphTable> out;
	for (int r : rank_kinds(hp, P, sp))
		out.push_back(split_table(g, hp, P, sp, r, n_ctx, tokens, be));
	ggml_backend_free(be);
	return memo[key] = out;
}

uint64_t head_graph_bytes(const GgufModel &g, int64_t rows)
{
	static std::map<std::pair<std::string, int64_t>, uint64_t> memo;
	const auto key = std::make_pair(g.index.paths.at(0), rows);
	std::lock_guard<std::mutex> l(memo_lock);
	if (auto it = memo.find(key); it != memo.end())
		return it->second;
	Model m;
	m.describe(g, ShardSpec::of_head_rows(0, rows));
	ggml_backend_t be = ggml_backend_cpu_init();
	Sizing z;
	Runner(m, be).size_head(1, z);
	ggml_backend_free(be);
	if (z.graphs.size() != 1)
		throw std::runtime_error("graph sizes: the head's graph not sized");
	return memo[key] = z.graphs[0].metadata_bytes + z.graphs[0].buffer_bytes;
}

}  // namespace model
