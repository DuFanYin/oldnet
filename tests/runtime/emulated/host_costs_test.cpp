// Tests of the host's costs that a small device's time is charged by (runtime/emulated/host_costs.h): the two tables as
// a plan carries them.
#include "runtime/emulated/host_costs.h"

#include <unistd.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ggml-cpu.h"
#include "tests/check.h"
#include "tests/runtime/emulated/harness.h"
#include "tests/runtime/harness.h"

// Number for number. Lines that are not such a table are refused.
TEST(matmul_costs_come_back_from_their_lines)
{
	ggml_init_params params = { 8 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *a = ggml_new_tensor_2d(context, GGML_TYPE_F32, 512, 256),
		    *experts = ggml_new_tensor_3d(context, GGML_TYPE_F32, 256, 64, 4);
	ggml_set_name(a, "a");
	ggml_set_name(experts, "e");
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(experts, 0.5f);
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	const MatmulCosts costs = measure_matmul_costs(backend, { a, experts }, 3, 2);
	CHECK(costs.kinds.size() == 2 && costs.max_columns == 3 && costs.max_experts == 2);
	const std::vector<std::string> lines = costs.plan_lines();
	CHECK(lines.size() == 3 && lines[0].rfind("products 3 2 ", 0) == 0);
	MatmulCosts back;
	std::string why;
	CHECK(back.parse(lines, why) && back.plan_lines() == lines && back.single_op_ns == costs.single_op_ns &&
		back.kinds.size() == 2);
	for (size_t i = 0; i < 2; i++)
		CHECK(back.kinds[i].byte_ns == costs.kinds[i].byte_ns &&
			back.kinds[i].fixed_ns == costs.kinds[i].fixed_ns && back.kinds[i].buffer_type == "plain" &&
			back.kinds[i].type == GGML_TYPE_F32);
	CHECK(back.find(a) == &back.kinds[0] && back.find(experts) == &back.kinds[1]);
	auto refused = [&](std::vector<std::string> given) {
		MatmulCosts parsed;
		std::string reason;
		return !parsed.parse(given, reason) && !reason.empty();
	};
	CHECK(refused({ lines[1], lines[0] }));                                  // a kind before the extent
	CHECK(refused({ lines[0], lines[1] + " 1" }));                           // a number too many
	CHECK(refused({ lines[0], lines[1].substr(0, lines[1].rfind(' ')) }));   // one too few
	CHECK(refused({ lines[0], lines[1], lines[1] }));                        // a kind twice
	CHECK(refused({ lines[0], "product q9_X CPU 512 dense 1 1 1 1 1 1" }));  // no such type
	CHECK(refused({ "products 0 2 100" }));
	CHECK(refused({}));
	ggml_backend_free(backend);
	ggml_free(context);
}

// Number for number. Lines that are not such a table are refused. A kind or a size that the table has not is not
// guessed at.
TEST(op_costs_come_back_from_their_lines)
{
	OpCosts costs;
	std::string why;
	CHECK(costs.parse({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25", "op UNARY.SILU:f32:f32 0.125 0.0625" }, why));
	CHECK(costs.max_tokens == 2 && costs.single_op_instructions == 120 && costs.outside_ns == 0.75 &&
		costs.kinds.size() == 2);
	CHECK(costs.instruction_ns("ADD:f32:f32", 2) == 0.25 && costs.instruction_ns("UNARY.SILU:f32:f32", 1) == 0.125);
	OpCosts back;
	CHECK(back.parse(costs.plan_lines(), why) && back.plan_lines() == costs.plan_lines() &&
		back.kinds == costs.kinds && back.outside_ns == costs.outside_ns);
	auto refused = [&](std::vector<std::string> given) {
		OpCosts parsed;
		std::string reason;
		return !parsed.parse(given, reason) && !reason.empty();
	};
	CHECK(refused({ "op ADD:f32:f32 0.5 0.25", "ops 2 120 0.75" }));    // a kind before the extent
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25 1" }));  // a number too many
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5" }));         // one too few
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25", "op ADD:f32:f32 0.5 0.25" }));  // twice
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 -1" }));                               // below 0
	CHECK(refused({ "ops 0 120 0.75" }));
	CHECK(refused({}));
	CHECK_THROWS(costs.instruction_ns("MUL:f32:f32", 1), std::runtime_error);
	CHECK_THROWS(costs.instruction_ns("ADD:f32:f32", 3), std::runtime_error);
}

// A table's first line comes before its kinds.
TEST(host_costs_may_have_the_lines_of_their_two_tables_mixed)
{
	const std::string products = "products 2 8 300\n", ops = "ops 2 120 0.75\n",
			  matmul = "product f32 plain 512 dense 0.5 0.25 1000 2000\n",
			  other_matmul = "product f32 plain 256 dense 0.75 0.5 1500 2500\n",
			  add = "op ADD:f32:f32 0.5 0.25\n", silu = "op UNARY.SILU:f32:f32 0.125 0.0625\n";
	const auto tables = [](const std::string &lines) {
		const std::string path = plan_with(lines);
		const RunPlan plan = read_plan(path);
		unlink(path.c_str());
		const HostCosts costs = HostCosts::parse(plan.cost_lines);
		CHECK(costs.matmuls.kinds.size() == 2 && costs.others.kinds.size() == 2);
		return std::pair(costs.matmuls.plan_lines(), costs.others.plan_lines());
	};
	CHECK(tables(products + matmul + other_matmul + ops + add + silu) ==
		tables(ops + add + products + matmul + silu + other_matmul));
}
