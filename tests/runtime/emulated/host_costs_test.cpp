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

// The table made once for a run goes to every node as the plan's lines and comes back the same, number for
// number; lines that are not a table are refused
TEST(matmul_costs_come_back_from_their_lines)
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 256),
		    *e = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 64, 4);
	ggml_set_name(a, "a");
	ggml_set_name(e, "e");
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(e, 0.5f);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	const MatmulCosts m = measure_matmul_costs(be, { a, e }, 3, 2);
	CHECK(m.kinds.size() == 2 && m.cols == 3 && m.n_used == 2);
	const std::vector<std::string> ls = m.lines();
	CHECK(ls.size() == 3 && ls[0].rfind("products 3 2 ", 0) == 0);
	MatmulCosts back;
	std::string why;
	CHECK(back.parse(ls, why) && back.lines() == ls && back.over == m.over && back.kinds.size() == 2);
	for (size_t i = 0; i < 2; i++)
		CHECK(back.kinds[i].by_cols == m.kinds[i].by_cols && back.kinds[i].fixed == m.kinds[i].fixed &&
			back.kinds[i].buft == "plain" && back.kinds[i].type == GGML_TYPE_F32);
	CHECK(back.find(a) == &back.kinds[0] && back.find(e) == &back.kinds[1]);
	auto refused = [&](std::vector<std::string> v) {
		MatmulCosts c;
		std::string w;
		return !c.parse(v, w) && !w.empty();
	};
	CHECK(refused({ ls[1], ls[0] }));                                     // a kind before the extent
	CHECK(refused({ ls[0], ls[1] + " 1" }));                              // a number too many
	CHECK(refused({ ls[0], ls[1].substr(0, ls[1].rfind(' ')) }));         // one too few
	CHECK(refused({ ls[0], ls[1], ls[1] }));                              // a kind twice
	CHECK(refused({ ls[0], "product q9_X CPU 512 dense 1 1 1 1 1 1" }));  // no such type
	CHECK(refused({ "products 0 2 100" }));
	CHECK(refused({}));
	ggml_backend_free(be);
	ggml_free(ctx);
}

// The other ops' table goes to every node as the plan's lines and comes back the same, number for number; lines that
// are not a table are refused; a kind not in it, or a step of more tokens than it was made for, is not guessed at
TEST(op_costs_come_back_from_their_lines)
{
	OpCosts t;
	std::string why;
	CHECK(t.parse({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25", "op UNARY.SILU:f32:f32 0.125 0.0625" }, why));
	CHECK(t.cols == 2 && t.over == 120 && t.sw == 0.75 && t.kinds.size() == 2);
	CHECK(t.at("ADD:f32:f32", 2) == 0.25 && t.at("UNARY.SILU:f32:f32", 1) == 0.125);
	OpCosts back;
	CHECK(back.parse(t.lines(), why) && back.lines() == t.lines() && back.kinds == t.kinds && back.sw == t.sw);
	auto refused = [&](std::vector<std::string> v) {
		OpCosts c;
		std::string w;
		return !c.parse(v, w) && !w.empty();
	};
	CHECK(refused({ "op ADD:f32:f32 0.5 0.25", "ops 2 120 0.75" }));    // a kind before the extent
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25 1" }));  // a number too many
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5" }));         // one too few
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25", "op ADD:f32:f32 0.5 0.25" }));  // twice
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 -1" }));                               // below 0
	CHECK(refused({ "ops 0 120 0.75" }));
	CHECK(refused({}));
	CHECK_THROWS(t.at("MUL:f32:f32", 1), std::runtime_error);
	CHECK_THROWS(t.at("ADD:f32:f32", 3), std::runtime_error);
}

// The lines of the two tables of the host's costs may come in any order that says a table's extent before its kinds.
// They are the same tables as those of a plan with one table after the other.
TEST(plan_cost_lines_may_be_mixed)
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
		return std::pair(costs.matmuls.lines(), costs.others.lines());
	};
	CHECK(tables(products + matmul + other_matmul + ops + add + silu) ==
		tables(ops + add + products + matmul + silu + other_matmul));
}
