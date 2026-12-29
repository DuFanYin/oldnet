// Tests of measuring the host's costs (runtime/emulated/measure_costs.h).
#include "runtime/emulated/measure_costs.h"

#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "ggml-cpu.h"
#include "tests/check.h"
#include "tests/runtime/emulated/harness.h"

// Making a product's columns ready takes as long as they are, whatever the weights' type.
TEST(matmul_costs_are_measured_by_row_length)
{
	ggml_init_params params = { 8 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *a = ggml_new_tensor_2d(context, GGML_TYPE_F32, 2048, 128),
		    *b = ggml_new_tensor_2d(context, GGML_TYPE_F32, 512, 512);
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(b, 0.5f);
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	Weights weights;
	weights.index["a"] = a;
	weights.index["b"] = b;
	const MatmulCosts costs = measured(weights, backend, 2, 1);
	CHECK(costs.kinds.size() == 2);
	const MatmulCosts::Kind *kind_a = costs.find(a), *kind_b = costs.find(b);
	CHECK(kind_a && kind_b && kind_a != kind_b && kind_a->row_length == 2048 && kind_b->row_length == 512);
	ggml_backend_free(backend);
	ggml_free(context);
}

// The products are left out.
TEST(op_sampler_charges_nothing_and_notes_each_op)
{
	ggml_init_params params = { 16 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *sum = nullptr;
	ggml_cgraph *graph = four_ops(context, &sum);
	ggml_tensor *matrix = ggml_new_tensor_2d(context, GGML_TYPE_F32, 4096, 16);
	ggml_set_f32(matrix, 0.5f);
	ggml_build_forward_expand(graph, ggml_mul_mat(context, matrix, sum));
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	Weights weights;
	weights.index["w"] = matrix;
	OpSampler sampler(weights);
	OpSamples samples;
	sampler.sample_into(samples);
	sampler.begin_step();
	sampler.compute(backend, graph, 8);
	retire(100000);
	CHECK(sampler.wait_until_done().slept_ns == 0);
	CHECK(samples.ops.size() == 3 && samples.ops.count({ "ADD:f32:f32", 8 }) &&
		samples.ops.count({ "UNARY.SILU:f32:f32", 8 }) && samples.ops.count({ "SCALE:f32:f32", 8 }));
	for (const auto &[kind, sample] : samples.ops)
		CHECK(sample.count == 1 && sample.instructions > 0 && sample.cpu_ns > 0);
	CHECK(samples.single_op_instructions > 0 && samples.single_op_instructions < 100000);  // the reshape's
	CHECK(samples.outside.count == 2 && samples.outside.instructions >= 100000);  // before the graph and after
	ggml_backend_free(backend);
	ggml_free(context);
}

// Beyond what running an op alone takes. A size that no run had takes the nearest one's, the smaller of two as near.
TEST(op_costs_are_the_least_of_the_runs)
{
	OpSamples a, b;
	a.single_op_instructions = 50;
	b.single_op_instructions = 40;
	a.ops[{ "ADD:f32:f32", 1 }] = { 2, 2 * 100 + 1000, 2 * 40 + 1000 };  // 1 ns an instruction
	b.ops[{ "ADD:f32:f32", 1 }] = { 1, 100 + 500, 40 + 1000 };           // 0.5: the least
	a.ops[{ "ADD:f32:f32", 3 }] = { 1, 100 + 3000, 40 + 1000 };          // 3
	a.outside = { 3, 900, 1000 };
	b.outside = { 1, 800, 1000 };
	const OpCosts costs = OpSamples::make_min_costs({ a, b }, 5, 100);
	CHECK(costs.max_tokens == 5 && costs.single_op_instructions == 40 && costs.outside_ns == 0.8 &&
		costs.kinds.size() == 1);
	CHECK(costs.kinds.at("ADD:f32:f32") == common::IndexedVector<double>({ 0.5, 0.5, 3, 3, 3 }));
}
