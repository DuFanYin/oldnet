// A plan's budget on its model: the planning's (planning/budget.h: the layers' division, the steps in flight and kept
// that fit, a node's memory item by item) of the model's data (model/costs/layer_costs.h), with what of a layer the model
// splits on the plan's network (model/costs/splits.h). A plan whose heaviest node does not fit its memory is refused
// before anything starts (model-info --budget, experiments/run).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "model/gguf_model.h"
#include "model/shard.h"
#include "planning/budget.h"
#include "protocol/base/layout.h"
#include "runtime/run_plan.h"

namespace runtime {

struct ModelBudget : planning::Budget {
	model::Splits splits;		// what of a layer split over a stage's shards is split
	// the model's shape on the layout, as the protocol goes by it: by stage, its step's all-reduces but the head's and
	// its handoff's, their partial sums' bytes a token, as its plan has them (model/step/stage_plan.h); how many tokens
	// before a step's its PLE rows are of (its n-grams', on a stage that reads the PLE table); a shard's weights (the
	// most of its ranks)
	protocol::ModelShape shape;
	// the stages' layers (the budget's division) and what of them is split, as a shard is made of them
	model::Stages stages() const { return model::Stages{ first, splits }; }
	// the planning's lines (planning::Budget::print), then what of a layer is split
	void print(FILE *f) const;
};

// The budget of the layout, network net and settings set (n_ctx among them) on model g, with the graph cache's cap
// graph_cap (bytes; below 0: default_graph_cap; INT64_MAX: none), nodes of device dev; the layers split (choose_splits)
// and divided by the planning, or as given (its layers alone).
ModelBudget layout_budget(const model::GgufModel &g, const protocol::Layout &layout, const device::NetworkSpec &net,
			  const protocol::Settings &set, int64_t graph_cap, const device::DeviceSpec &dev, const model::Stages *given = nullptr);
ModelBudget plan_budget(const RunPlan &p);		// the plan's (its model opened, metadata only)
ModelBudget plan_budget(const model::GgufModel &g, const RunPlan &p);	// ... on its model g: the plan's division, if it says one
// What a plan's budget b decides, as the plan's lines say it: the steps in flight and kept that fit and the checkpoint
// interval with them (planning::Budget::settings), the stages whose layers read a table (their nodes hold those
// tables, or ask for their rows: Layout::table_stages), and the model's shape on the layout, a line a stage (the
// group's identity is of it: protocol::ModelShape). Every process runs by its plan as it reads it, and a requester
// has no model to reckon a budget by: so a plan says these itself (who makes it adds the lines, model-info --budget
// prints them), and a node whose budget takes other than its plan says refuses the plan (plan_differs: how, or empty)
std::vector<std::string> budget_lines(const RunPlan &p, const ModelBudget &b);
std::string plan_differs(const RunPlan &p, const ModelBudget &b);

}	// namespace runtime
