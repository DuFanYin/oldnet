// Tests of what a plan is to say of its budget (runtime/node/budget.h).
#include "runtime/node/budget.h"

#include <string>
#include <vector>

#include "protocol/base/settings.h"
#include "tests/runtime/harness.h"

// The lines that a budget gives for a plan make it a plan that says what its budget settles. One that says other
// tables' stages, other tokens or another shape differs from it.
TEST(budget_lines_in_a_plan_leave_no_difference)
{
	ModelBudget budget;
	budget.n_vocab = 1000;
	budget.shape = ModelShape(1);
	budget.shape.stages[0] = ModelShape::StageShape{ .allreduces = { { 4096, 0 }, { 2048, 2048 } },
		.handoff = { 0, 4096 },
		.output_bytes_per_token = 10240,
		.row_history_tokens = 2,
		.weights_bytes = 5000000,
		.tables_bytes = 7000000 };
	CHECK(difference_from_plan(take_plan(plan_with("")), budget));
	const std::vector<std::string> lines = budget_lines(budget);
	CHECK(lines ==
		std::vector<std::string>({ "tables none", "vocab 1000",
			"stage 0 weights 5000000 tables 7000000 history 2 handoff 0 4096 handed 10240 allreduces 4096 0 2048 2048" }));
	std::string text;
	for (const std::string &line : lines)
		text += line + "\n";
	const RunPlan plan = take_plan(plan_with(text));
	CHECK(plan.layout.table_stages.empty() && plan.shape == budget.shape && plan.n_vocab == 1000);
	CHECK(!difference_from_plan(plan, budget));

	ModelBudget other_tables = budget, other_tokens = budget, other_shape = budget;
	other_tables.table_stages = { 0 };
	other_tokens.n_vocab++;
	other_shape.shape.stages[0].allreduces.pop_back();
	CHECK(difference_from_plan(plan, other_tables) && difference_from_plan(plan, other_tokens) &&
		difference_from_plan(plan, other_shape));
}
