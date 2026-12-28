#include "model/costs/layer_costs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

#include "ggml.h"
#include "model/costs/graph_sizes.h"
#include "model/costs/splits.h"
#include "model/kv_cache.h"
#include "model/run/runner.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"

namespace model {

using planning::allreduce_ms;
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
	const Hparams hl = model_shard(hp, ShardSpec{ 0, -1, 0, -1, P, 0, sp }).shard_hparams;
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
		const TableInfo e = table_info(g, tab_embd, true), p = table_info(g, tab_ple, true);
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
		for (const auto &[name, ti] : g.tensors) {
			int il = -1;
			ModelData::Item *p = sscanf(name.c_str(), "blk.%d.", &il) == 1    ? &on.at(il)
				: name.rfind("output", 0) == 0 && name != "output.weight" ? &mix
											  : nullptr;
			if (!p)
				continue;
			const TensorRanges ranges = node_ranges(hp, name, P, sp, k, 0, 0);
			const uint64_t b = tensor_buffer_bytes(name, ti, ranges);
			const bool routed = name.find("_exps.") != std::string::npos;
			p->weights += b;
			p->experts += routed ? b : 0;
			p->read += routed ? b * hp.n_used / hp.n_expert : b;
			update_max_load_buffers(*p,
				load_buffers(
					name, ti, ranges, weight_repackable(name) && may_repack(name, ti, ranges)));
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
	int64_t max_rows = 0;                                                    // of the S shards' rows of the head
	if (auto out = g.tensors.find("output.weight"); out != g.tensors.end())  // the rows of each of the S shards
		for (int q = 0; q < S; q++) {
			const auto [lo, hi] = head_rows(S, q, hp.n_vocab);
			const TensorRanges ranges = node_ranges(hp, out->first, P, sp, 0, lo, hi);
			const uint64_t b = tensor_buffer_bytes(out->first, out->second, ranges);
			c.head_rows.weights = std::max(c.head_rows.weights, b);
			c.head_rows.read = std::max(c.head_rows.read, b);
			update_max_load_buffers(c.head_rows,
				load_buffers(out->first, out->second, ranges,
					weight_repackable(out->first) && may_repack(out->first, out->second, ranges)));
			max_rows = std::max(max_rows, hi - lo);
		}
	// a request's state: its tensors as KvCache::init makes them, in a buffer of ggml's CPU alignment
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
		auto it = g.tensors.find(table_names[t]);
		return it == g.tensors.end() ? 0 : (uint64_t)it->second.nbytes;
	};
	c.embd_table = table(tab_embd);
	c.ple_table = table(tab_ple);
	// a step's graphs, and the head's rows', as built (graph_sizes.h)
	c.graphs = graph_tables(g, P, sp, n_ctx, c.tokens);
	c.head_graph = max_rows > 0 ? head_graph_bytes(g, max_rows) : 0;
	return c;
}

double decode_step_ms(const Hparams &hparams, const Splits &splits, int P, const std::vector<StageReads> &stages,
	const planning::Speeds &speeds)
{
	const device::NetworkSpec &network = speeds.network;
	const double one_way_ms = network.delay_ms;
	const double output_bits = (double)stage_output_floats(hparams, P) * sizeof(float) * 8;
	const double output_ms = output_bits / (network.up_mbit * 1e3);
	double ms = 3 * one_way_ms;
	for (const StageReads &stage : stages) {
		ms += planning::read_ms(speeds, stage.bytes);
		const StagePlan plan = stage_plan(hparams, P, splits, stage.first, stage.last, true);
		if (stage.last < hparams.n_layer - 1)
			ms += output_ms +
				(plan.handoff ? allreduce_ms(network, P, bytes_per_token(*plan.handoff), 1,
							{ .is_handoff = true })
					      : one_way_ms);
		for (const AllreduceSpec &allreduce : plan.allreduces)
			ms += allreduce_ms(network, P, bytes_per_token(allreduce), 1);
	}
	return ms;
}

}  // namespace model
