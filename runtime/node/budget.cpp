#include "runtime/node/budget.h"

#include <format>
#include <print>
#include <stdexcept>

#include "model/costs/layer_costs.h"
#include "model/costs/splits.h"
#include "model/run/runner.h"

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

std::vector<std::string> budget_lines(const RunPlan &p, const planning::Budget &b)
{
	const Settings s = b.settings(p.set);
	std::string tables;
	for (int g : b.table_stages)
		tables += std::format("{}{}", tables.empty() ? "" : ",", g);
	return { std::format("set steps_in_flight {}", s.steps_in_flight), std::format("set retention_steps {}", s.retention_steps),
		 std::format("set checkpoint_every {}", s.checkpoint_every), std::format("tables {}", tables.empty() ? "none" : tables) };
}

std::string plan_differs(const RunPlan &p, const planning::Budget &b)
{
	const Settings s = b.settings(p.set);
	if (s.steps_in_flight == p.set.steps_in_flight && s.retention_steps == p.set.retention_steps && s.checkpoint_every == p.set.checkpoint_every &&
	    b.table_stages == p.layout.table_stages)
		return "";
	std::string lines;
	for (const std::string &l : budget_lines(p, b))
		lines += std::format("{}{}", lines.empty() ? "" : "; ", l);
	return std::format("the plan's budget takes other steps in flight or kept, checkpoint interval or tables' stages than the plan says: the plan is to say: {}",
			   lines);
}

}	// namespace runtime
