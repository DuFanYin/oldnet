// A step's mathematics subgraph by subgraph: the graph of each subgraph of a stage's plan (model/step/stage_plan.h says
// what each is), the model's ops (graph.h) on the inputs it reads, giving its outputs and the values it carries on to
// the next (built.h, GraphBuilder). The Runner (model/run/runner.h) walks the plan, and has a subgraph's graph built
// here when it has none kept to run again.
#pragma once
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/step/built.h"
#include "model/step/stage_plan.h"

namespace model {

// A step as its subgraphs' graphs are built for it (model/run/runner.cpp's StepRun is one): the model, the stage's
// plan, the KV cache its graphs read and write, and its tokens and context
struct SubgraphStep {
	const Model &m;
	const StagePlan &plan;
	KvCache &kv;
	const ShardHparams &hp;  // the layers' (ModelShard::shard_hparams: this node's share of the heads)
	const int T, n_past, n_end, n_kv, E, HC;
	const bool head;  // the head's input made: the last layer's node (ModelShard::has_head_mix), unless skipped
	const bool all_positions;  // ... of every position, else of the last one
	const bool masked;         // a layer attends without an indexer: it reads the causal mask (in_mask)
	const QsaInputs no_qsa;    // for attention without an indexer

	SubgraphStep(const Model &m, const StagePlan &plan, KvCache &kv, int T, bool head, bool all_positions);
};

// A subgraph's graph for step s, into bd: its ops, the inputs it reads (in_cur the value of the all-reduce before it,
// or the router's input), its outputs and the values it carries on. mx: this node's experts a token, of the router's
// choice (experts)
void build_subgraph(GraphBuilder &bd, const SubgraphStep &s, const Subgraph &p, int mx);

}  // namespace model
