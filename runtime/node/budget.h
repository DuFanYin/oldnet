// A plan's budget on the plan's model: how the model's layers are divided over the stages and split over a stage's
// shards, and what a node's memory holds, item by item. The planning reckons it (planning/budget.h) from the model's
// data (model/costs/layer_costs.h). A plan whose heaviest node does not fit its memory is refused before anything
// starts (model-info --budget, experiments/run).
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
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "runtime/run_plan.h"

namespace runtime {

struct ModelBudget : planning::Budget {
	model::Splits splits;        // what of a layer is split over a stage's shards
	protocol::ModelShape shape;  // the model's shape on the layout, as the protocol goes by it
	int n_vocab = 0;             // how many tokens the model has
	// What a shard is made by: the stages' layers, and what of them is split.
	model::Stages stages() const { return model::Stages{ first, splits }; }
	// The planning's lines, and then what of a layer is split.
	void print(FILE *file) const;
};

// The budget of a layout of this model. graph_cap: how many bytes of its steps' graphs a node keeps (below 0:
// default_graph_cap; INT64_MAX: no cap). given: the division of the layers. Without it the planning divides them.
ModelBudget layout_budget(const model::GgufModel &gguf, const protocol::Layout &layout,
	const device::NetworkSpec &network, const protocol::Settings &settings, int64_t graph_cap,
	const device::Devices &devices, const model::Stages *given = nullptr);
// The budget of a plan, by its own division if it says one. The first opens the plan's model, of which it reads the
// metadata alone.
ModelBudget plan_budget(const RunPlan &plan);
ModelBudget plan_budget(const model::GgufModel &gguf, const RunPlan &plan);

// The lines of a plan that say what its budget settles: the stages whose layers read a table, how many tokens the model
// has, and the model's shape. Every process runs by these as the plan says them, since a requester has no model to
// reckon a budget by, and they are a part of the group's identity. Whoever makes the plan adds them to it (model-info
// --budget prints them).
std::vector<std::string> budget_lines(const ModelBudget &budget);
// How the plan says other than its budget settles, or nothing. Such a plan is refused.
std::optional<std::string> difference_from_plan(const RunPlan &plan, const ModelBudget &budget);

}  // namespace runtime
