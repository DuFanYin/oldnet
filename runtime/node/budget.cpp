#include "runtime/node/budget.h"

#include <algorithm>
#include <format>
#include <print>
#include <stdexcept>
#include <utility>

#include "model/costs/layer_costs.h"
#include "model/costs/splits.h"
#include "model/run/runner.h"
#include "model/step/stage_plan.h"

using namespace model;
using namespace protocol;

namespace runtime {

namespace {

AllreduceBytes bytes_of(const AllreduceSpec &allreduce)
{
	return { (size_t)allreduce.own * sizeof(float), (size_t)allreduce.added * sizeof(float) };
}

// The model's shape at one stage of a budget.
ModelShape::StageShape stage_shape(
	const Hparams &hparams, const planning::ModelData &data, const ModelBudget &budget, int P, int stage)
{
	const Stages stages = budget.stages();
	const int64_t first = stages.begin(stage), end = stages.end(stage);
	const StagePlan plan = stage_plan(hparams, P, stages.splits, first, end - 1, true);
	ModelShape::StageShape shape;
	for (const AllreduceSpec &allreduce : plan.allreduces)
		shape.allreduces.push_back(bytes_of(allreduce));
	if (plan.handoff)
		shape.handoff = bytes_of(*plan.handoff);
	shape.output_bytes_per_token = stage + 1 < stages.G() ? data.hand_token : data.embd_token;
	const bool reads_ple =
		std::ranges::any_of(hparams.ple_layers, [&](int64_t layer) { return layer >= first && layer < end; });
	shape.row_history_tokens = reads_ple ? hparams.ple_ngram - 1 : 0;
	shape.weights_bytes = budget.node.at((size_t)stage).stage.held;
	shape.tables_bytes = budget.node.at((size_t)stage).stage.tables;
	return shape;
}

}  // namespace

ModelBudget layout_budget(const GgufModel &gguf, const Layout &layout, const device::NetworkSpec &network,
	const Settings &settings, int64_t graph_cap, const device::Devices &devices, const Stages *given)
{
	ModelBudget budget;
	budget.splits = choose_splits(gguf, layout.P, Speeds{ network, devices.nominal().memory_gbs });
	const planning::ModelData data =
		model_costs(gguf, layout.P, layout.S, settings.n_ctx, settings.chunk_len, budget.splits);
	const uint64_t max_graph_bytes = graph_cap < 0 ? default_graph_cap
		: graph_cap == INT64_MAX               ? UINT64_MAX
						       : (uint64_t)graph_cap;
	static_cast<planning::Budget &>(budget) = planning::layout_budget(
		data, layout, network, settings, max_graph_bytes, devices, given ? &given->first : nullptr);
	Hparams hparams;
	hparams.load(gguf);
	budget.n_vocab = hparams.n_vocab;
	budget.shape = ModelShape(budget.stages().G());
	for (int stage = 0; stage < budget.stages().G(); stage++)
		budget.shape.stages[(size_t)stage] = stage_shape(hparams, data, budget, layout.P, stage);
	return budget;
}

ModelBudget plan_budget(const GgufModel &gguf, const RunPlan &plan)
{
	if (plan.division.empty())
		return layout_budget(gguf, plan.layout, plan.net, plan.set, plan.graph_cap, plan.devices);
	Hparams hparams;
	hparams.load(gguf);
	if (plan.division.back() >= hparams.n_layer)
		throw std::runtime_error(std::format(
			"plan: a division of {} layers: first layers below {}", hparams.n_layer, hparams.n_layer));
	Stages given;
	given.first = plan.division;
	given.first.insert(given.first.begin(), 0);
	given.first.push_back(hparams.n_layer);
	return layout_budget(gguf, plan.layout, plan.net, plan.set, plan.graph_cap, plan.devices, &given);
}

ModelBudget plan_budget(const RunPlan &plan)
{
	GgufModel gguf;
	gguf.open(plan.model);
	return plan_budget(gguf, plan);
}

void ModelBudget::print(FILE *file) const
{
	planning::Budget::print(file);
	// (in the words that model-check --splits takes)
	std::println(file, "splits: {}",
		splits.mixes ? (splits.ple ? "mixes,ple" : "mixes") : (splits.ple ? "ple" : "none"));
}

std::vector<std::string> budget_lines(const ModelBudget &budget)
{
	std::string tables;
	for (const int stage : budget.table_stages)
		tables += std::format("{}{}", tables.empty() ? "" : ",", stage);
	std::vector<std::string> lines{ std::format("tables {}", tables.empty() ? "none" : tables),
		std::format("vocab {}", budget.n_vocab) };
	for (size_t stage = 0; stage < budget.shape.stages.size(); stage++) {
		const ModelShape::StageShape &shape = budget.shape.stages[stage];
		std::string &line = lines.emplace_back(
			std::format("stage {} weights {} tables {} history {} handoff {} {} handed {} allreduces",
				stage, shape.weights_bytes, shape.tables_bytes, shape.row_history_tokens,
				shape.handoff.own, shape.handoff.added, shape.output_bytes_per_token));
		for (const AllreduceBytes &allreduce : shape.allreduces)
			line += std::format(" {} {}", allreduce.own, allreduce.added);
	}
	return lines;
}

std::optional<std::string> difference_from_plan(const RunPlan &plan, const ModelBudget &budget)
{
	if (budget.table_stages == plan.layout.table_stages && budget.shape == plan.shape &&
		budget.n_vocab == plan.n_vocab)
		return std::nullopt;
	std::string lines;
	for (const std::string &line : budget_lines(budget))
		lines += std::format("{}{}", lines.empty() ? "" : "; ", line);
	return std::format(
		"the plan's budget takes other tables' stages, or its model another shape or other tokens, than the plan says: "
		"the plan is to say: {}",
		lines);
}

}  // namespace runtime
