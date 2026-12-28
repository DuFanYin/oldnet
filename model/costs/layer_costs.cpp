#include "model/costs/layer_costs.h"

#include <algorithm>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>

#include "ggml.h"
#include "model/costs/graph_sizes.h"
#include "model/costs/splits.h"
#include "model/kv_cache.h"
#include "model/run/runner.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"
#include "model/tensor_part.h"
#include "model/tensor_table.h"
#include "model/weights.h"

namespace model {

using planning::ModelData;

// the largest of an item's load buffers and those of one more tensor of it
static void update_max_load_buffers(ModelData::Item &p, const LoadBuffers &b)
{
	p.load_read = std::max(p.load_read, b.read);
	p.load_gather = std::max(p.load_gather, b.gather);
}

ModelData model_costs(const GgufModel &g, int P, int S, int n_ctx, int tokens, const Splits &sp)
{
	Hparams hp;
	hp.load(g);
	ModelData c;
	c.P = P;
	c.S = S;
	c.n_ctx = n_ctx;
	c.tokens = std::max(tokens, 1);
	const ShardHparams hl = model_shard(hp, ShardSpec::whole().split_over(P, 0, sp)).shard_hparams;
	// the all-reduces' values a token: of a layer's kinds (the PLE layer's own apart, with its products split), as
	// the plan of all the layers has them, and what a chunk step of each layer waits at them
	const StagePlan plan = stage_plan(hp, P, sp, 0, hp.n_layer - 1, true);
	bool seen[(int)SubgraphKind::last] = {};
	for (const Subgraph &p : plan.subgraphs) {
		if (!p.allreduce || seen[(int)p.kind])
			continue;
		seen[(int)p.kind] = true;
		const uint64_t b = (uint64_t)p.allreduce->sum(P) * sizeof(float);
		c.max_sum_bytes_per_token = std::max(c.max_sum_bytes_per_token, b);
		(p.kind == SubgraphKind::ple ? c.ple_sum_bytes_per_token : c.sums_bytes_per_token) += b;
		c.allreduces_layer += p.kind != SubgraphKind::ple;
		c.max_partial_sum_bytes_per_token = std::max(
			c.max_partial_sum_bytes_per_token, (uint64_t)p.allreduce->partial_sum() * sizeof(float));
		if (p.kind == SubgraphKind::mixer)
			c.partial_sum_bytes_per_token = b;
	}
	c.stage_output_bytes_per_token = (uint64_t)stage_output_floats(hp, P) * sizeof(float);
	c.handoff_bytes_per_token = P > 1 ? (uint64_t)hp.n_embd * sizeof(float) : 0;
	c.embd_bytes_per_token = (uint64_t)hp.n_embd * sizeof(float);
	c.graph_meta = graph_meta_bytes();
	c.layer.assign(hp.n_layer, {});
	c.ple_layers = hp.ple_layers;
	if (S < P || S % P)
		throw std::runtime_error(std::format("{} shards of {} a stage", S, P));
	{
		const TableInfo e = table_info(g.index, tab_embd, true), p = table_info(g.index, tab_ple, true);
		c.rows_embd = (uint64_t)e.row_len * sizeof(float);
		c.rows_raw_embd = e.row_bytes;
		c.rows_ple = (uint64_t)hp.ple_heads * p.row_len * sizeof(float);
		c.rows_raw_ple = (uint64_t)hp.ple_heads * p.row_bytes;
		c.rows_ids_embd = sizeof(int32_t);
		c.rows_ids_ple = (uint64_t)hp.ple_heads * sizeof(int32_t);
	}
	for (int k = 0; k < P; k++) {
		std::vector<ModelData::Item> on(hp.n_layer);
		ModelData::Item mix;
		for (const auto &[name, ti] : g.index.tensors) {
			const std::optional<TensorRow> row = find_tensor(name);
			ModelData::Item *p = !row                     ? nullptr
				: row->scope == TensorScope::layer    ? &on.at(row->layer)
				: row->scope == TensorScope::head_mix ? &mix
								      : nullptr;
			if (!p)
				continue;
			const TensorRanges ranges = node_ranges(hp, name, P, sp, k, 0, 0);
			const uint64_t b = tensor_buffer_bytes(name, ti, ranges);
			const bool routed = row->is_routed();
			p->weights += b;
			p->experts += routed ? b : 0;
			p->read += routed ? b * hp.n_used / hp.n_expert : b;
			update_max_load_buffers(*p,
				load_buffers(name, ti, ranges, row->is_repackable() && may_repack(name, ti, ranges)));
		}
		auto update_max = [](ModelData::Item &to, const ModelData::Item &x) {
			to.weights = std::max(to.weights, x.weights);
			to.experts = std::max(to.experts, x.experts);
			to.read = std::max(to.read, x.read);
			to.load_read = std::max(to.load_read, x.load_read);
			to.load_gather = std::max(to.load_gather, x.load_gather);
		};
		for (int il = 0; il < hp.n_layer; il++)
			update_max(c.layer[il], on[il]);
		update_max(c.head_mix, mix);
	}
	int64_t max_rows = 0;                                      // of the S shards' rows of the head
	if (const TensorInfo *out = g.index.find(head_rows_name))  // the rows of each of the S shards
		for (int q = 0; q < S; q++) {
			const auto [lo, hi] = head_rows(S, q, hp.n_vocab);
			const TensorRanges ranges = node_ranges(hp, head_rows_name, P, sp, 0, lo, hi);
			const uint64_t b = tensor_buffer_bytes(head_rows_name, *out, ranges);
			c.head_rows.weights = std::max(c.head_rows.weights, b);
			c.head_rows.read = std::max(c.head_rows.read, b);
			update_max_load_buffers(c.head_rows,
				load_buffers(head_rows_name, *out, ranges, may_repack(head_rows_name, *out, ranges)));
			max_rows = std::max(max_rows, hi - lo);
		}
	// a request's KV cache: its tensors as KvCache::init makes them, in a buffer of ggml's CPU alignment
	const ggml_init_params ip = { ggml_tensor_overhead() * LayerCache::max_tensors, nullptr, true };
	for (int il = 0; il < hp.n_layer; il++) {
		ggml_context *ctx = ggml_init(ip);
		const LayerCache s = layer_cache(ctx, hl, il, kv_cache_cells(n_ctx));
		for (const ggml_tensor *t : { s.conv, s.ssm, s.k, s.v, s.idx_raw, s.idx_pool, s.ple_hist })
			c.layer[il].kv_cache += t ? GGML_PAD(ggml_nbytes(t), 32) : 0;
		c.layer[il].attention = !hp.is_recurrent(il);
		ggml_free(ctx);
	}
	for (const Subgraph &p : plan.subgraphs)  // a step waits at none with one node a layer
		if (P > 1 && p.allreduce)
			c.layer[p.il].allreduces.push_back(bytes_per_token(*p.allreduce));
	auto table = [&](TableId t) {
		const TensorInfo *info = g.index.find(table_names[t]);
		return info ? (uint64_t)info->nbytes : 0;
	};
	c.embd_table = table(tab_embd);
	c.ple_table = table(tab_ple);
	// a step's graphs, and the head's rows', as built (graph_sizes.h)
	c.graphs = graph_tables(g, P, sp, n_ctx, c.tokens);
	c.head_graph = max_rows > 0 ? head_graph_bytes(g, max_rows) : 0;
	return c;
}

}  // namespace model
