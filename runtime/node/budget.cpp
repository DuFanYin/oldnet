#include "runtime/node/budget.h"

#include <algorithm>
#include <format>
#include <print>
#include <stdexcept>

#include "model/costs/layer_costs.h"
#include "model/costs/splits.h"
#include "model/run/runner.h"
#include "model/step/stage_plan.h"

using namespace model;
using namespace protocol;

namespace runtime {

ModelBudget layout_budget(const GgufModel &g, const Layout &layout, const device::NetworkSpec &net, const Settings &set, int64_t graph_cap,
			  const device::DeviceSpec &dev, const Stages *given)
{
	ModelBudget b;
	b.splits = choose_splits(g, layout.P, Speeds{ net, dev.gbs });
	const planning::ModelData data = model_costs(g, layout.P, layout.S, set.n_ctx, set.chunk_len, b.splits);
	const uint64_t cap = graph_cap < 0 ? default_graph_cap : graph_cap == INT64_MAX ? UINT64_MAX : (uint64_t)graph_cap;
	static_cast<planning::Budget &>(b) = planning::layout_budget(data, layout, net, set, cap, dev, given ? &given->first : nullptr);
	Hparams hp;
	hp.load(g);
	const auto bytes = [](const AllreduceSpec &a) { return AllreduceBytes{ (size_t)a.own * sizeof(float), (size_t)a.added * sizeof(float) }; };
	const Stages stages = b.stages();
	b.shape = ModelShape(stages.G());
	for (int s = 0; s < stages.G(); s++) {
		ModelShape::Stage &of = b.shape.stages[(size_t)s];
		const StagePlan sp = stage_plan(hp, layout.P, stages.splits, stages.begin(s), stages.end(s) - 1, true);
		for (const AllreduceSpec &a : sp.allreduces)
			of.allreduces.push_back(bytes(a));
		if (sp.handoff)
			of.handoff = bytes(*sp.handoff);
		const bool ple = std::any_of(hp.ple_layers.begin(), hp.ple_layers.end(), [&](int64_t l) { return l >= stages.begin(s) && l < stages.end(s); });
		of.rows_history = ple ? hp.ple_ngram - 1 : 0;
		of.shard_bytes = b.node.at((size_t)s).stage.held;
		of.tables_bytes = b.node.at((size_t)s).stage.tables;
	}
	return b;
}

ModelBudget plan_budget(const GgufModel &g, const RunPlan &p)
{
	if (p.division.empty())
		return layout_budget(g, p.layout, p.net, p.set, p.graph_cap, p.dev);
	Hparams hp;
	hp.load(g);
	Stages given;
	given.first.push_back(0);
	given.first.insert(given.first.end(), p.division.begin(), p.division.end());
	given.first.push_back(hp.n_layer);
	if (given.first[given.first.size() - 2] >= hp.n_layer)
		throw std::runtime_error(std::format("plan: a division of {} layers: first layers below {}", hp.n_layer, hp.n_layer));
	return layout_budget(g, p.layout, p.net, p.set, p.graph_cap, p.dev, &given);
}

ModelBudget plan_budget(const RunPlan &p)
{
	GgufModel g;
	g.open(p.model);
	return plan_budget(g, p);
}

void ModelBudget::print(FILE *f) const
{
	planning::Budget::print(f);
	// what of a layer is split over a stage's shards (model/costs/splits.h), as model-check --splits takes it
	std::println(f, "splits: {}", splits.mixes ? (splits.ple ? "mixes,ple" : "mixes") : (splits.ple ? "ple" : "none"));
}

std::vector<std::string> budget_lines(const RunPlan &p, const ModelBudget &b)
{
	const Settings s = b.settings(p.set);
	std::string tables;
	for (int g : b.table_stages)
		tables += std::format("{}{}", tables.empty() ? "" : ",", g);
	std::vector<std::string> lines{ std::format("set steps_in_flight {}", s.steps_in_flight), std::format("set retention_steps {}", s.retention_steps),
					std::format("set checkpoint_every {}", s.checkpoint_every), std::format("tables {}", tables.empty() ? "none" : tables) };
	for (size_t g = 0; g < b.shape.stages.size(); g++) {
		const ModelShape::Stage &of = b.shape.stages[g];
		std::string line = std::format("stage {} weights {} tables {} history {} handoff {} {} allreduces", g, of.shard_bytes, of.tables_bytes, of.rows_history, of.handoff.own, of.handoff.added);
		for (const AllreduceBytes &a : of.allreduces)
			line += std::format(" {} {}", a.own, a.added);
		lines.push_back(std::move(line));
	}
	return lines;
}

std::string plan_differs(const RunPlan &p, const ModelBudget &b)
{
	const Settings s = b.settings(p.set);
	if (s.steps_in_flight == p.set.steps_in_flight && s.retention_steps == p.set.retention_steps && s.checkpoint_every == p.set.checkpoint_every &&
	    b.table_stages == p.layout.table_stages && b.shape == p.shape)
		return "";
	std::string lines;
	for (const std::string &l : budget_lines(p, b))
		lines += std::format("{}{}", lines.empty() ? "" : "; ", l);
	return std::format("the plan's budget takes other steps in flight or kept, checkpoint interval or tables' stages, or its model another shape, than the plan says: "
			   "the plan is to say: {}",
			   lines);
}

}	// namespace runtime
