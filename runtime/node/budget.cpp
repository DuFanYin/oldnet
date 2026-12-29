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
#include "planning/stage.h"
#include "planning/step_time.h"

using namespace model;
using namespace protocol;

namespace runtime {

namespace {

// The model's shape at one stage of a budget.
ModelShape::StageShape stage_shape(
	const Hparams &hparams, const planning::ModelData &data, const ModelBudget &model_budget, int P, int stage)
{
	const Stages stages = model_budget.stages();
	const int first = stages.begin(stage), end = stages.end(stage);
	const StagePlan plan = stage_plan(hparams, P, stages.splits, first, end - 1, StageEnds::handoff);
	ModelShape::StageShape shape;
	for (const AllreduceSpec &allreduce : plan.allreduces)
		shape.allreduces.push_back(bytes_per_token(allreduce));
	if (plan.handoff)
		shape.handoff = bytes_per_token(*plan.handoff);
	shape.output_bytes_per_token =
		stage + 1 < stages.G() ? data.stage_output_bytes_per_token : data.embd_bytes_per_token;
	const bool reads_ple =
		std::ranges::any_of(hparams.ple_layers, [&](int64_t layer) { return layer >= first && layer < end; });
	shape.row_history_tokens = reads_ple ? hparams.ple_ngram - 1 : 0;
	const planning::Budget &budget = model_budget.budget;
	const planning::StageCost &cost = budget.node_by_stage[stage].stage;
	planning::set_stored_sizes(shape, cost);
	if (budget.settings.snapshot_every > 0)
		planning::set_snapshot_sizes(shape, cost);
	return shape;
}

}  // namespace

Splits choose_splits(const GgufModel &gguf, int P, const planning::Speeds &speeds)
{
	if (P < 2)
		return {};
	const auto is_faster = [&](const Splits &family) {
		return planning::is_split_faster(split_effect(gguf, P, family), P, speeds);
	};
	return { .mixes = is_faster({ .mixes = true }), .ple = is_faster({ .ple = true }) };
}

std::string splits_text(const Splits &splits)
{
	return splits.mixes ? (splits.ple ? "mixes,ple" : "mixes") : (splits.ple ? "ple" : "none");
}

ModelBudget layout_budget(const GgufModel &gguf, const planning::Deployment &deployment)
{
	const Layout &layout = deployment.layout;
	const Settings &settings = deployment.settings;
	ModelBudget model_budget;
	model_budget.splits = choose_splits(gguf, layout.P, deployment.speeds());
	const planning::ModelData data =
		model_costs(gguf, layout.P, layout.S, settings.n_ctx, settings.chunk_len, model_budget.splits);
	model_budget.budget = planning::layout_budget(data, deployment);
	Hparams hparams;
	hparams.load(gguf);
	model_budget.n_vocab = hparams.n_vocab;
	model_budget.shape = ModelShape(model_budget.stages().G());
	for (int stage = 0; stage < model_budget.stages().G(); stage++)
		model_budget.shape.stages[stage] = stage_shape(hparams, data, model_budget, layout.P, stage);
	return model_budget;
}

ModelBudget plan_budget(const GgufModel &gguf, const RunPlan &plan)
{
	planning::Deployment deployment{ .layout = plan.layout,
		.network = plan.network,
		.devices = plan.devices,
		.settings = plan.settings,
		.is_timeout_set = plan.is_timeout_set,
		.graph_cap = plan.graph_cap };
	if (!plan.division.empty()) {
		Hparams hparams;
		hparams.load(gguf);
		deployment.division = planning::make_division(plan.division, hparams.n_layer);
	}
	return layout_budget(gguf, deployment);
}

ModelBudget plan_budget(const RunPlan &plan)
{
	GgufModel gguf;
	gguf.open(plan.model);
	return plan_budget(gguf, plan);
}

Stages plan_stages(const GgufModel &gguf, const RunPlan &plan)
{
	RunPlan sized = plan;
	sized.settings.n_ctx = 49;
	device::DeviceSpec device = plan.devices.kinds[0].spec;  // the nominal device
	device.memory_bytes = 0;
	sized.devices = device::Devices(device);
	sized.graph_cap = device::compute_node.graph_cap_bytes();
	return plan_budget(gguf, sized).stages();
}

void ModelBudget::print(FILE *file) const
{
	budget.print(file);
	std::println(file, "splits: {}", splits_text(splits));
}

std::vector<std::string> budget_lines(const ModelBudget &model_budget)
{
	std::string tables;
	for (const int stage : model_budget.budget.table_stages)
		tables += std::format("{}{}", tables.empty() ? "" : ",", stage);
	std::vector<std::string> lines{ std::format("tables {}", tables.empty() ? "none" : tables),
		std::format("vocab {}", model_budget.n_vocab) };
	for (int stage = 0; stage < model_budget.shape.stages.size(); stage++) {
		const ModelShape::StageShape &shape = model_budget.shape.stages[stage];
		const std::string snapshot = shape.snapshot_bytes > 0
			? std::format(" snapshot {} {}", shape.snapshot_bytes, shape.snapshot_position_bytes)
			: "";
		std::string &line = lines.emplace_back(
			std::format("stage {} weights {} tables {} history {} handoff {} {} handed {}{} allreduces",
				stage, shape.weights_bytes, shape.tables_bytes, shape.row_history_tokens,
				shape.handoff.own, shape.handoff.added, shape.output_bytes_per_token, snapshot));
		for (const AllreduceBytes &allreduce : shape.allreduces)
			line += std::format(" {} {}", allreduce.own, allreduce.added);
	}
	lines.push_back(std::format("set failure_timeout_ms {}", model_budget.budget.settings.failure_timeout_ms));
	return lines;
}

std::optional<std::string> difference_from_plan(const RunPlan &plan, const ModelBudget &model_budget)
{
	const planning::Budget &budget = model_budget.budget;
	if (budget.table_stages == plan.layout.table_stages && model_budget.shape == plan.shape &&
		model_budget.n_vocab == plan.n_vocab &&
		budget.settings.failure_timeout_ms == plan.settings.failure_timeout_ms)
		return std::nullopt;
	std::string lines;
	for (const std::string &line : budget_lines(model_budget))
		lines += std::format("{}{}", lines.empty() ? "" : "; ", line);
	return std::format(
		"the plan's budget takes other tables' stages or another failure timeout, or its model another shape or other tokens, "
		"than the plan says: "
		"the plan is to say: {}",
		lines);
}

}  // namespace runtime
