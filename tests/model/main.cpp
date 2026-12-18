// model-tests: the unit tests of the model's parts that need no model file (which graphs a Runner keeps, the rows a
// step reads, a stage's plan, the PLE layer's convolution against llama.cpp's ops), the device's time charged, and what
// a layout's layers cost, on made-up numbers; what needs the model's weights is model-check's. This is their table,
// run in order; their files are under tests/, a file for each unit they test (tests/CMakeLists.txt). Exits 1 on the
// first failure.
#include "tests/model/harness.h"

// tests/model/run/graph_cache_test.cpp
void test_cache_room();
void test_cache_latest_shape();
void test_cache_over_alone();
void test_cache_cap_held();
void test_cache_state_goes();
void test_cache_again();
// tests/model/step/inputs_test.cpp
void test_ple_rows();
void test_step_rows();
// tests/model/step/graph_test.cpp
void test_ple_conv();
// tests/model/step/stage_plan_test.cpp
void test_stage_plan();
// tests/layout/model_shard_test.cpp
void test_embd_share();
// tests/layout/layer_costs_test.cpp
void test_divide_layers();
void test_graphs_kept();
// tests/device/pad_test.cpp
void test_instructions_counted();
void test_pad_storage();
void test_pad_storage_ahead();
void test_pad_roofline();
void test_pad_work();
void test_pad_cache_ranges();
void test_pad_cache_reuse();
void test_pad_mapped();
// tests/device/pad_costs_test.cpp
void test_pad_product();
void test_pad_product_experts();
void test_pad_costs_by_row_length();
void test_pad_costs_lines();
void test_pad_uses_table();
void test_op_costs_lines();
void test_pad_ops_by_instructions();
void test_pad_samples();
void test_op_samples_least();

int main()
{
	test_embd_share();
	test_stage_plan();
	test_cache_room();
	test_cache_latest_shape();
	test_cache_over_alone();
	test_cache_cap_held();
	test_cache_state_goes();
	test_cache_again();
	test_ple_rows();
	test_step_rows();
	test_instructions_counted();
	test_pad_storage();
	test_pad_storage_ahead();
	test_pad_roofline();
	test_pad_work();
	test_pad_cache_ranges();
	test_pad_cache_reuse();
	test_pad_product();
	test_pad_product_experts();
	test_pad_costs_by_row_length();
	test_pad_costs_lines();
	test_pad_uses_table();
	test_op_costs_lines();
	test_pad_ops_by_instructions();
	test_pad_samples();
	test_op_samples_least();
	test_pad_mapped();
	test_divide_layers();
	test_graphs_kept();
	test_ple_conv();	// last: its threads (OpenMP's) would hang a child forked after it
	printf("model-tests: %d checks passed\n", checks);
	return 0;
}
