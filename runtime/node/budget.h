// A plan's budget on the plan's model: how the model's layers are divided over the stages and split over a stage's
// shards, and what a node's memory holds, item by item. The planning reckons it (planning/budget.h) from the model's
// data (model/costs/layer_costs.h).
#pragma once
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include "device/devices.h"
#include "device/network.h"
#include "model/gguf_model.h"
#include "model/shard.h"
#include "planning/budget.h"
#include "planning/speeds.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "runtime/run_plan.h"

namespace runtime {

struct ModelBudget {
	planning::Budget budget;     // the planning's: how the layers are divided, and what a node holds
	model::Splits splits;        // what of a layer is split over a stage's shards
	protocol::ModelShape shape;  // the model's shape on the layout, as the protocol goes by it
	int n_vocab = 0;             // how many tokens the model has
	// What a shard is made by: the stages' layers, and what of them is split.
	model::Stages stages() const { return model::Stages{ budget.first, splits }; }
	// The planning's lines, and then what of a layer is split.
	void print(FILE *file) const;
};

// Which families of weights are split over P nodes a stage: those with which a decode step is faster
// (planning::is_split_faster). Every node chooses alike: by the model, P, the network and the memory's bandwidth.
model::Splits choose_splits(const model::GgufModel &gguf, int P, const planning::Speeds &speeds);

// "none", "mixes", "ple" or "mixes,ple": in the words that model-check --splits takes.
std::string splits_text(const model::Splits &splits);

ModelBudget layout_budget(const model::GgufModel &gguf, const planning::Deployment &deployment);
// The budget of a plan, by its own division if it says one. The first opens the plan's model, of which it reads the
// metadata alone.
ModelBudget plan_budget(const RunPlan &plan);
ModelBudget plan_budget(const model::GgufModel &gguf, const RunPlan &plan);
// The plan's stages alone, as plan_budget has them. They are reckoned with a short context and no memory, which do not
// change the division and take little time to size, so whether the plan fits its nodes is not asked here.
model::Stages plan_stages(const model::GgufModel &gguf, const RunPlan &plan);

// The lines of a plan that say what its budget settles: the stages whose layers read a table, how many tokens the model
// has, the model's shape, and the failure timeout (planning::run_settings). The plan has to say them, since a requester
// has no model to reckon a budget by. Whoever makes the plan adds them to it (model-info --budget prints them).
std::vector<std::string> budget_lines(const ModelBudget &model_budget);
// How the plan says other than its budget settles (nothing: it does not). Such a plan is refused.
std::optional<std::string> difference_from_plan(const RunPlan &plan, const ModelBudget &model_budget);

}  // namespace runtime
