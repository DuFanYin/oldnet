// Tests of measuring the host's costs (runtime/emulated/measure_costs.h).
#include "runtime/emulated/measure_costs.h"

#include <string>
#include <vector>

#include "ggml-cpu.h"
#include "tests/check.h"
#include "tests/runtime/emulated/harness.h"

// Weights of one type but two row lengths are two kinds (a product's cost beyond its weights' bytes, making
// its columns ready, follows the row length), each found for its own weights
TEST(costs_are_measured_by_row_length)
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 128),
		    *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 512);
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(b, 0.5f);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["a"] = a;
	w.index["b"] = b;
	const MatmulCosts costs = measured(w, be, 2, 1);
	CHECK(costs.kinds.size() == 2);
	const MatmulCosts::Kind *ka = costs.find(a), *kb = costs.find(b);
	CHECK(ka && kb && ka != kb && ka->k == 2048 && kb->k == 512);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Measuring the ops: nothing charged, nothing slept; each kind's ops at the step's tokens summed (the
// products apart), the least instructions of an op that does nothing, and the work outside graphs
TEST(sampler_charges_nothing_and_notes_each_op)
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *c = nullptr;
	ggml_cgraph *gf = four_ops(ctx, &c);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 16);
	ggml_set_f32(wt, 0.5f);
	ggml_build_forward_expand(gf, ggml_mul_mat(ctx, wt, c));  // a product: not an op of the table
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	OpSampler sampler(w);
	OpSamples s;
	sampler.sample_into(s);
	sampler.begin_step();
	sampler.compute(be, gf, 8);
	retire(100000);
	CHECK(sampler.wait_until_done().slept_ns == 0);
	CHECK(s.ops.size() == 3 && s.ops.count({ "ADD:f32:f32", 8 }) && s.ops.count({ "UNARY.SILU:f32:f32", 8 }) &&
		s.ops.count({ "SCALE:f32:f32", 8 }));
	for (const auto &[k, x] : s.ops)
		CHECK(x.n == 1 && x.instr > 0 && x.cpu > 0);
	CHECK(s.over > 0 && s.over < 100000);        // the reshape's
	CHECK(s.sw.n == 2 && s.sw.instr >= 100000);  // before the graph and after
	ggml_backend_free(be);
	ggml_free(ctx);
}

// The table of several runs: each kind at each T its least ns an instruction over the runs, beyond running an op
// alone (the products' CPU of it, the runs' least instructions of it); a T not seen takes the nearest T's, the lower
// on a tie; the work outside graphs its least
TEST(op_costs_are_the_least_of_the_runs)
{
	OpSamples a, b;
	a.over = 50;
	b.over = 40;
	a.ops[{ "ADD:f32:f32", 1 }] = { 2, 2 * 100 + 1000, 2 * 40 + 1000 };  // 1 ns an instruction
	b.ops[{ "ADD:f32:f32", 1 }] = { 1, 100 + 500, 40 + 1000 };           // 0.5: the least
	a.ops[{ "ADD:f32:f32", 3 }] = { 1, 100 + 3000, 40 + 1000 };          // 3
	a.sw = { 3, 900, 1000 };
	b.sw = { 1, 800, 1000 };
	const OpCosts t = OpSamples::least({ a, b }, 5, 100);
	CHECK(t.cols == 5 && t.over == 40 && t.sw == 0.8 && t.kinds.size() == 1);
	CHECK(t.kinds.at("ADD:f32:f32") == std::vector<double>({ 0.5, 0.5, 3, 3, 3 }));
}
