// Tests of what a plan is to say of its budget (runtime/node/budget.h).
#include "runtime/node/budget.h"

#include <string>
#include <vector>

#include "model/gguf_model.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"
#include "tests/runtime/harness.h"

// A plan's stages are those of its division, where it says one. The model has three layers, so one of the two divisions
// is not the one that the budget would choose itself.
TEST(plan_stages_are_those_of_the_plans_division)
{
	const TinyModel tiny;
	model::GgufModel gguf;
	gguf.open(tiny.path);
	RunPlan plan = plan_of({ 9000, 9001 });
	plan.layout = protocol::make_block_layout(2, 1, 2, 1);
	for (const int first : { 1, 2 }) {
		plan.division = { first };
		const model::Stages stages = plan_stages(gguf, plan);
		CHECK(stages.G() == 2 && stages.begin(1) == first);
	}
}

// The lines that a budget gives for a plan make it a plan that says what its budget settles. One that says other
// tables' stages, other tokens, another shape or another failure timeout differs from it.
TEST(budget_lines_in_a_plan_leave_no_difference)
{
	ModelBudget model_budget;
	model_budget.n_vocab = 1000;
	model_budget.budget.settings.failure_timeout_ms = 5250.5;
	model_budget.shape = ModelShape(1);
	model_budget.shape.stages[0] = ModelShape::StageShape{ .allreduces = { { 4096, 0 }, { 2048, 2048 } },
		.handoff = { 0, 4096 },
		.output_bytes_per_token = 10240,
		.row_history_tokens = 2,
		.weights_bytes = 5000000,
		.tables_bytes = 7000000 };
	CHECK(difference_from_plan(take_plan(plan_with("")), model_budget));
	const std::vector<std::string> lines = budget_lines(model_budget);
	CHECK(lines ==
		std::vector<std::string>({ "tables none", "vocab 1000",
			"stage 0 weights 5000000 tables 7000000 history 2 handoff 0 4096 handed 10240 allreduces 4096 0 2048 2048",
			"set failure_timeout_ms 5250.5" }));
	std::string text;
	for (const std::string &line : lines)
		text += line + "\n";
	const RunPlan plan = take_plan(plan_with(text));
	CHECK(plan.layout.table_stages.empty() && plan.shape == model_budget.shape && plan.n_vocab == 1000);
	CHECK(plan.settings.failure_timeout_ms == 5250.5 && plan.is_timeout_set);
	CHECK(!take_plan(plan_with("set tick_ms 20\n")).is_timeout_set);
	CHECK(!difference_from_plan(plan, model_budget));

	ModelBudget other_tables = model_budget, other_tokens = model_budget, other_shape = model_budget,
		    other_timeout = model_budget;
	other_tables.budget.table_stages = { 0 };
	other_tokens.n_vocab++;
	other_shape.shape.stages[0].allreduces.pop_back();
	other_timeout.budget.settings.failure_timeout_ms = 4000;
	CHECK(difference_from_plan(plan, other_tables) && difference_from_plan(plan, other_tokens) &&
		difference_from_plan(plan, other_shape) && difference_from_plan(plan, other_timeout));

	// a shape with snapshots says their bytes in the stage's line, and a plan without them differs from it
	ModelBudget with_snapshots = model_budget;
	with_snapshots.shape.stages[0].snapshot_bytes = 600;
	with_snapshots.shape.stages[0].snapshot_position_bytes = 4;
	const std::vector<std::string> snapshot_lines = budget_lines(with_snapshots);
	CHECK_EQ(snapshot_lines[2],
		"stage 0 weights 5000000 tables 7000000 history 2 handoff 0 4096 handed 10240 "
		"snapshot 600 4 allreduces 4096 0 2048 2048");
	std::string snapshot_text;
	for (const std::string &line : snapshot_lines)
		snapshot_text += line + "\n";
	CHECK(take_plan(plan_with(snapshot_text)).shape == with_snapshots.shape);
	CHECK(difference_from_plan(plan, with_snapshots));
}
