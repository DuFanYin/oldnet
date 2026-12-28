// Tests of how a small device's time is charged (runtime/emulated/compute_device.h): the reads of its storage, products
// by their measured costs, other ops by their instructions, work outside a graph, its cache, weights in a file mapping.
#include "runtime/emulated/compute_device.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/clock.h"
#include "ggml-cpu.h"
#include "tests/check.h"
#include "tests/runtime/emulated/harness.h"
#include "tests/waiting.h"

// This thread's CPU is busy for so long.
static void busy(uint64_t ns)
{
	const uint64_t end = thread_cpu_ns() + ns;
	while (thread_cpu_ns() < end) {
	}
}

// Reads that take the host no time.
static std::function<StorageReads()> reads(uint64_t count, uint64_t bytes)
{
	return [=] { return StorageReads{ count, bytes }; };
}

// The storage is the duo's, and the CPU is the host's own.
static DeviceSpec duo_storage()
{
	DeviceSpec spec;
	spec.storage = duo().storage;
	return spec;
}

// The host's CPU in a read stands for the storage, so it is not charged.
TEST(compute_device_takes_the_storages_time_for_a_read)
{
	const DeviceSpec spec = duo();
	SmallDevice small(Weights(), spec, { {}, made_up_ops({}) });
	EmulatedComputeDevice &device = small.device;
	const PadCounts &counts = device.counts();
	const uint64_t want = spec.storage.duration_ns(17, 3328);  // a decode step's rows on shard 0 of 14 x 16
	CHECK(tests::is_once_undisturbed([&] {
		const uint64_t began_at = device_ns();
		device.begin_step();
		retire(1000000);
		uint64_t padded = 0;
		device.read_storage([&] {
			padded = counts.pad_ns;
			busy(1000000);  // the read's CPU
			return StorageReads{ 17, 3328 };
		});
		CHECK(padded >= 21400000 && padded < 30000000);  // 1 ms of work and more, at 21.4
		device.wait_until_done();
		CHECK(counts.pad_ns - padded < 2140000);  // not the read's 21.4 ms
		CHECK(counts.storage_ops == 17 && counts.storage_bytes == 3328 && counts.storage_ns == want);
		CHECK(counts.storage_cpu_ns >= 1000000);
		const uint64_t took = device_ns() - began_at;
		CHECK(took >= padded + 1000000 + want);  // the work, what is charged beyond it, and the storage
		return took < padded + 1000000 + want + 15000000;  // and not the read's CPU
	}));
}

// What the host took to read is part of it.
TEST(compute_device_takes_the_storages_time_for_a_read_on_the_hosts_own_cpu)
{
	const DeviceSpec spec = duo_storage();
	SmallDevice small(Weights(), spec, {});
	const uint64_t want = spec.storage.duration_ns(17, 3328);
	small.device.begin_step();
	uint64_t t = device_ns();
	small.device.read_storage(reads(17, 3328));
	CHECK(device_ns() - t >= want);
	CHECK(tests::is_once_undisturbed([&] {
		t = device_ns();
		uint64_t host_ns = 0;
		small.device.read_storage([&] {
			sleep_ns(want);
			host_ns = device_ns() - t;
			return StorageReads{ 17, 3328 };
		});
		return device_ns() - t - host_ns < want / 2;
	}));
}

// The device computes on meanwhile, and waits only for what is left of the read. A read after it waits for it too: the
// storage does one at a time.
TEST(compute_device_waits_for_a_read_ahead_where_it_is_used)
{
	const DeviceSpec spec = duo();
	SmallDevice small(Weights(), spec, { {}, made_up_ops({}) });
	EmulatedComputeDevice &device = small.device;
	const PadCounts &counts = device.counts();
	const uint64_t few = spec.storage.duration_ns(17, 3328),
		       many = spec.storage.duration_ns(136, 26624);  // 14 x 16's
	CHECK(few < 15000000 && many > 60000000);
	const uint64_t began_at = device_ns();
	device.begin_step();
	device.read_storage_ahead(reads(17, 3328));
	CHECK(counts.storage_ns == few && counts.ahead_ops == 17 && counts.storage_ops == 17);
	retire(1000000);  // 21.4 ms and more on the device: the read is done
	CHECK(device.wait_for_read_ahead() == 0 && counts.storage_wait_ns == 0);
	device.read_storage_ahead(reads(136, 26624));
	const uint64_t waited = device.wait_for_read_ahead();  // used at once: all of it waited for
	CHECK(waited <= many && waited + 2000000 >= many, std::format("waited {} ns of a read of {}", waited, many));
	CHECK(counts.storage_wait_ns == waited);
	device.read_storage_ahead(reads(136, 26624));
	device.read_storage(reads(17, 3328));      // after the read ahead, which it waits for
	CHECK(device.wait_for_read_ahead() == 0);  // done before the read after it
	device.wait_until_done();
	CHECK(device_ns() - began_at >= 21400000 + 2 * many + few);
}

TEST(compute_device_waits_for_a_read_ahead_on_the_hosts_own_cpu)
{
	const DeviceSpec spec = duo_storage();
	SmallDevice small(Weights(), spec, {});
	const uint64_t want = spec.storage.duration_ns(17, 3328);
	CHECK(tests::is_once_undisturbed([&] {
		small.device.begin_step();
		const uint64_t t = device_ns();
		small.device.read_storage_ahead(reads(17, 3328));
		const uint64_t asking_ns = device_ns() - t;
		const uint64_t waited_ns = small.device.wait_for_read_ahead();
		CHECK(device_ns() - t >= want);
		return asking_ns < want / 2 && waited_ns > 0;
	}));
}

// Such as a KV cache saved: its instructions, or its bytes at the memory's bandwidth if they take longer. All its bytes
// come from the memory. The device has done it when the call returns.
TEST(compute_device_charges_work_outside_a_step_as_an_op)
{
	const DeviceSpec spec = duo();
	SmallDevice small(Weights(), spec, { {}, made_up_ops({}) });
	EmulatedComputeDevice &device = small.device;
	const PadCounts &counts = device.counts();
	const auto work = [&](uint64_t bytes) {  // of 1 ms of the host's and more; what it took
		device.begin_step();
		const uint64_t t = device_ns();
		device.work_outside_step([bytes] {
			retire(1000000);
			return bytes;
		});
		return device_ns() - t;
	};
	const double memory_gbs = spec.memory_gbs;  // bytes a ns
	CHECK(work(8000000) >= 22400000);           // 8 MB at 0.5 GB/s: 16 ms, under 22.4 x 1 ms
	CHECK(counts.cold_ops == 1 && counts.cold_bytes == 8000000 &&
		counts.mem_ns == (uint64_t)(8000000 / memory_gbs));
	CHECK(counts.pad_ns >= 21400000 && counts.bound_ns == 0);
	const uint64_t memory_ns = (uint64_t)(80000000 / memory_gbs);
	CHECK(work(80000000) >= memory_ns);  // 80 MB: 160 ms, the memory the longer
	CHECK(counts.cold_ops == 1 && counts.mem_ns == memory_ns);
	CHECK(counts.bound_ns + counts.pad_ns > memory_ns - 10000000 && counts.bound_ns + counts.pad_ns < memory_ns);
	work(100000);  // less than the cache: from memory all the same
	CHECK(counts.cold_ops == 1 && counts.mem_ns == (uint64_t)(100000 / memory_gbs) && counts.pad_ns >= 21400000 &&
		counts.bound_ns == 0);
}

// What an op reads and writes comes from the memory unless the cache holds it, weights like the rest. The cache is
// empty as a step begins.
TEST(compute_device_finds_weights_used_again_in_its_cache)
{
	ggml_init_params params = { 16 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *matrix = ggml_new_tensor_2d(context, GGML_TYPE_F32, 256, 64);  // 64 KiB
	ggml_tensor *input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 256, 4);    // 4 KiB
	ggml_set_f32(matrix, 0.5f);
	ggml_set_f32(input, 2);
	ggml_tensor *product = ggml_mul_mat(context, matrix, input);  // 64 x 4: 1 KiB
	ggml_tensor *sum = ggml_add(context, product, product);
	ggml_tensor *scaled_input = ggml_scale(context, input, 2);
	ggml_tensor *second_product = ggml_mul_mat(context, matrix, scaled_input);  // the weights again
	ggml_cgraph *graph = ggml_new_graph(context);
	ggml_build_forward_expand(graph, sum);
	ggml_build_forward_expand(graph, second_product);
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	Weights weights;
	weights.index["w"] = matrix;
	SmallDevice small(weights, duo(),
		{ measured(weights, backend, 4, 1),
			made_up_ops({ op_line("ADD:f32:f32", 1), op_line("SCALE:f32:f32", 1) }) });
	small.device.check_costs(4, 1);
	const PadCounts &counts = small.device.counts();
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	for (int step = 0; step < 2; step++) {
		trace.clear();
		small.device.begin_step();
		small.device.compute(backend, graph, 4);
		CHECK(trace.size() == 4);
		CHECK(trace[0].is_product && trace[0].bytes == ggml_nbytes(matrix));
		CHECK(trace[0].cold_bytes ==
			ggml_nbytes(matrix) + ggml_nbytes(input) + ggml_nbytes(product));  // all of it, cold
		CHECK(trace[1].cold_bytes == ggml_nbytes(sum));                            // y in the cache
		CHECK(trace[2].cold_bytes == ggml_nbytes(scaled_input));                   // x in the cache
		CHECK(trace[3].is_product &&
			trace[3].cold_bytes == ggml_nbytes(second_product));  // weights in the cache
		CHECK(counts.cold_ops == 4 &&
			counts.cold_bytes ==
				trace[0].cold_bytes + trace[1].cold_bytes + trace[2].cold_bytes + trace[3].cold_bytes);
	}
	CHECK(ggml_get_f32_1d(sum, 0) == 512 && ggml_get_f32_1d(second_product, 0) == 512);
	ggml_backend_free(backend);
	ggml_free(context);
}

// A step's keys and values are written into the KV cache, however long that is.
TEST(compute_device_charges_a_write_of_rows_by_the_rows_written)
{
	for (int cells : { 64, 4096 }) {
		ggml_init_params params = { 4 << 20, nullptr, false };
		ggml_context *context = ggml_init(params);
		ggml_tensor *into = ggml_new_tensor_2d(context, GGML_TYPE_F16, 64, cells);
		ggml_tensor *rows = ggml_new_tensor_2d(context, GGML_TYPE_F32, 64, 2);
		ggml_tensor *at = ggml_new_tensor_1d(context, GGML_TYPE_I64, 2);
		ggml_set_zero(into);
		ggml_set_f32(rows, 1);
		((int64_t *)at->data)[0] = 3;
		((int64_t *)at->data)[1] = 40;
		ggml_cgraph *graph = ggml_new_graph(context);
		ggml_build_forward_expand(graph, ggml_set_rows(context, into, rows, at));
		ggml_backend_t backend = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(backend, 1);
		Weights weights;
		SmallDevice small(weights, duo(), { {}, made_up_ops({ op_line("SET_ROWS:f16:f32", 1) }) });
		std::vector<OpTrace> trace;
		small.device.trace = &trace;
		small.device.begin_step();
		small.device.compute(backend, graph, 2);
		const uint64_t bytes = ggml_nbytes(rows) + ggml_nbytes(at) + 2 * ggml_row_size(into->type, 64);
		const bool written = ggml_get_f32_nd(into, 5, 3, 0, 0) == 1 &&
			ggml_get_f32_nd(into, 5, 40, 0, 0) == 1 && ggml_get_f32_nd(into, 5, 0, 0, 0) == 0;
		ggml_backend_free(backend);
		ggml_free(context);
		CHECK(written && trace.size() == 1);
		CHECK(trace[0].bytes == bytes && trace[0].cold_bytes == bytes &&
			small.device.counts().cold_bytes == bytes);
	}
}

// Their page faults would be charged as compute.
TEST(compute_device_refuses_weights_in_a_file_mapping)
{
	for (int mapped = 0; mapped < 2; mapped++) {
		ggml_init_params params = { 1 << 20, nullptr, false };
		ggml_context *context = ggml_init(params);
		ggml_tensor *a = ggml_new_tensor_1d(context, GGML_TYPE_F32, 4),
			    *b = ggml_new_tensor_1d(context, GGML_TYPE_F32, 4);
		ggml_set_f32(a, 1);
		ggml_set_f32(b, 2);
		ggml_tensor *sum_tensor = ggml_add(context, a, b);
		ggml_cgraph *graph = ggml_new_graph(context);
		ggml_build_forward_expand(graph, sum_tensor);
		ggml_backend_t backend = ggml_backend_cpu_init();
		Weights weights;
		weights.mapped = mapped;
		SmallDevice small(weights, duo(), { {}, made_up_ops({ op_line("ADD:f32:f32", 1) }) });
		small.device.begin_step();
		bool threw = false;
		try {
			small.device.compute(backend, graph, 1);
		} catch (const std::runtime_error &) {
			threw = true;
		}
		const float sum = ggml_get_f32_1d(sum_tensor, 3);
		ggml_backend_free(backend);
		ggml_free(context);
		CHECK(threw == (mapped == 1) && (mapped || sum == 3));
	}
}

// So it is charged the same each time, whatever the host does meanwhile.
TEST(compute_device_charges_a_product_by_its_measured_cost)
{
	ggml_init_params params = { 32 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *matrix = ggml_new_tensor_2d(context, GGML_TYPE_F32, 2048, 256);  // 2 MiB
	ggml_tensor *input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 2048, 8);
	ggml_set_f32(matrix, 0.5f);
	ggml_set_f32(input, 2);
	ggml_tensor *product = ggml_mul_mat(context, matrix, input);
	ggml_cgraph *graph = ggml_new_graph(context);
	ggml_build_forward_expand(graph, product);
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	Weights weights;
	weights.index["w"] = matrix;
	const MatmulCosts costs = measured(weights, backend, 8, 1);
	CHECK(costs.kinds.size() == 1 && costs.kinds[0].byte_ns.size() == 8 && costs.single_op_ns > 0);
	const MatmulCosts::Kind &kind = costs.kinds[0];
	CHECK(kind.type == GGML_TYPE_F32 && kind.row_length == 2048 && kind.fixed_ns.size() == 8);
	for (double c : kind.byte_ns)
		CHECK(c > 0 && c < 1);  // ns a byte: in a core's cache, far under 1
	// fixed_ns is not checked: F32 weights multiply an F32 input as it is, so it is about nothing.
	DeviceSpec spec = duo();
	spec.memory_gbs = 400;  // a memory fast enough that the product is compute-bound
	SmallDevice small(weights, spec, { costs, made_up_ops({}) });
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	const uint64_t want = (uint64_t)((1 + spec.extra_ns_per_op_ns) *
		costs.dense_product_ns(kind, (double)ggml_nbytes(matrix), 8));
	std::vector<uint64_t> device_times;
	std::vector<char> junk(64 << 20);
	for (int i = 0; i < 6; i++) {
		trace.clear();
		if (i % 2)
			memset(junk.data(), i, junk.size());  // the host's caches taken: its CPU for it grows
		small.device.begin_step();
		small.device.compute(backend, graph, 8);
		CHECK(trace.size() == 1 && trace[0].is_product && trace[0].compute_ns == want);
		CHECK(trace[0].single_op_ns == costs.single_op_ns && trace[0].device_ns == costs.single_op_ns + want);
		CHECK(small.device.counts().mm_bytes == ggml_nbytes(matrix));
		device_times.push_back(trace[0].device_ns);
	}
	CHECK(ggml_get_f32_1d(product, 0) == 2048.0f);
	CHECK(std::count(device_times.begin(), device_times.end(), device_times[0]) == 6);  // the same each time
	ggml_backend_free(backend);
	ggml_free(context);
}

// Each chosen expert's bytes count at as many columns as tokens chose it, and what is beyond them by the product's
// shape.
TEST(compute_device_charges_a_product_of_experts_by_its_shape)
{
	ggml_init_params params = { 16 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *experts = ggml_new_tensor_3d(context, GGML_TYPE_F32, 256, 1024, 4);  // 4 experts of 1 MiB
	ggml_tensor *input = ggml_new_tensor_3d(context, GGML_TYPE_F32, 256, 1, 3);       // 3 tokens
	ggml_tensor *chosen_experts = ggml_new_tensor_2d(context, GGML_TYPE_I32, 2, 3);   // 2 experts a token
	ggml_set_f32(experts, 0.5f);
	ggml_set_f32(input, 2);
	const int32_t chosen[6] = { 0, 1, 0, 2, 0, 1 };  // expert 0 3 tokens, 1 2, 2 1, 3 none
	memcpy(chosen_experts->data, chosen, sizeof(chosen));
	ggml_tensor *product = ggml_mul_mat_id(context, experts, input, chosen_experts);
	ggml_cgraph *graph = ggml_new_graph(context);
	ggml_build_forward_expand(graph, product);
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	Weights weights;
	weights.index["e"] = experts;
	const MatmulCosts costs = measured(weights, backend, 4, 2);
	CHECK(costs.kinds.size() == 1);
	const MatmulCosts::Kind &kind = costs.kinds[0];
	CHECK(kind.is_experts && kind.row_length == 256 && kind.byte_ns.size() == 4 &&
		kind.fixed_ns.size() == 2 * 2 * 4 && costs.find(experts) == &kind);
	const DeviceSpec spec = duo();
	SmallDevice small(weights, spec, { costs, made_up_ops({}) });
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	small.device.begin_step();
	small.device.compute(backend, graph, 3);
	const double expert_bytes = (double)(ggml_nbytes(experts) / 4);
	const uint64_t want = (uint64_t)((1 + spec.extra_ns_per_op_ns) *
		(expert_bytes * (costs.byte_ns_of(kind, 3) + costs.byte_ns_of(kind, 2) + costs.byte_ns_of(kind, 1)) +
			costs.fixed_ns_of_experts(kind, false, 2, 3)));  // a row a token
	CHECK(trace.size() == 1 && trace[0].is_product && trace[0].bytes == 3 * expert_bytes &&
		trace[0].compute_ns == want);
	CHECK(ggml_get_f32_1d(product, 0) == 256.0f);
	ggml_backend_free(backend);
	ggml_free(context);
}

// A table without the kind of one of the weights, or for smaller steps than the node's, is refused. A product of more
// columns than the table has is not guessed at.
TEST(compute_device_charges_a_product_by_the_table_given)
{
	ggml_init_params params = { 8 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *matrix = ggml_new_tensor_2d(context, GGML_TYPE_F32, 512, 64);  // 128 KiB
	ggml_tensor *input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 512, 3);
	ggml_set_name(matrix, "w");
	ggml_set_f32(matrix, 0.5f);
	ggml_set_f32(input, 2);
	ggml_tensor *product = ggml_mul_mat(context, matrix, input);
	ggml_cgraph *graph = ggml_new_graph(context);
	ggml_build_forward_expand(graph, product);
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	Weights weights;
	weights.index["w"] = matrix;
	DeviceSpec spec = duo();
	spec.memory_gbs = 400;  // compute-bound
	const auto table = [](const std::vector<std::string> &lines) {
		MatmulCosts costs;
		std::string why;
		CHECK(costs.parse(lines, why), why);
		return HostCosts{ costs, made_up_ops({}) };
	};
	const HostCosts costs =
		table({ "products 4 8 300", "product f32 plain 512 dense 0.5 0.25 0.125 0.0625 1000 2000 3000 4000" });
	SmallDevice small(weights, spec, costs);
	small.device.check_costs(4, 8);
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	small.device.begin_step();
	small.device.compute(backend, graph, 3);
	const uint64_t want =
		(uint64_t)((1 + spec.extra_ns_per_op_ns) * ((double)ggml_nbytes(matrix) * 0.125 + 3000));  // 3 columns
	CHECK(trace.size() == 1 && trace[0].is_product && trace[0].compute_ns == want &&
		trace[0].device_ns == 300 + want);
	CHECK_THROWS(small.device.check_costs(8, 8), std::runtime_error);  // steps of 8 tokens, a table of 4
	CHECK_THROWS(small.device.check_costs(4, 9), std::runtime_error);
	SmallDevice other(weights, spec,
		table({ "products 4 8 300", "product f32 plain 256 dense 0.5 0.25 0.125 0.0625 1 2 3 4" }));
	std::string refused;
	try {
		other.device.check_costs(4, 8);  // rows of 256 only
	} catch (const std::runtime_error &e) {
		refused = e.what();
	}
	CHECK(refused.find("w, f32 plain (rows of 512)") != std::string::npos, refused);
	SmallDevice narrow(
		weights, spec, table({ "products 2 8 300", "product f32 plain 512 dense 0.5 0.25 1000 2000" }));
	narrow.device.begin_step();
	CHECK_THROWS(narrow.device.compute(backend, graph, 3), std::runtime_error);  // 3 columns are past it
	ggml_backend_free(backend);
	ggml_free(context);
}

// By the table's ns an instruction of its kind, at the step's tokens. An op that does nothing costs what running one
// alone does.
TEST(compute_device_charges_another_op_by_its_instructions)
{
	ggml_init_params params = { 16 << 20, nullptr, false };
	ggml_context *context = ggml_init(params);
	ggml_tensor *sum = nullptr;
	ggml_cgraph *graph = four_ops(context, &sum);
	ggml_backend_t backend = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(backend, 1);
	Weights weights;
	DeviceSpec spec = duo();
	spec.memory_gbs = 400;  // compute-bound
	HostCosts costs;
	std::string why;
	CHECK(costs.matmuls.parse({ "products 9 8 300" }, why), why);
	costs.others = made_up_ops({ "op ADD:f32:f32 1 1 1 1 1 1 1 0.5", op_line("UNARY.SILU:f32:f32", 2),
					   op_line("SCALE:f32:f32", 0.25) },
		40);
	SmallDevice small(weights, spec, costs);
	small.device.check_costs(8, 8);
	CHECK_THROWS(small.device.check_costs(9, 8), std::runtime_error);
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	std::vector<char> junk(64 << 20);
	// Returns the instructions of each op, in an array: ggml allocates memory for every op, and how many
	// instructions that takes depends on how the heap was used before. So every run uses it in the same way. The
	// host's caches may hold something else before it.
	const auto run = [&](bool takes_the_caches) {
		trace.clear();
		if (takes_the_caches)
			memset(junk.data(), 1, junk.size());
		small.device.begin_step();
		small.device.compute(backend, graph, 8);
		CHECK(trace.size() == 4);
		std::array<uint64_t, 4> instructions;
		for (size_t i = 0; i < 4; i++) {
			const OpTrace &op = trace[i];
			instructions[i] = op.instructions;
			if (op.op == GGML_OP_RESHAPE) {
				CHECK(op.device_ns == 300);
				continue;
			}
			const double instruction_ns = op.op == GGML_OP_ADD ? 0.5 : op.op == GGML_OP_UNARY ? 2 : 0.25;
			const double host_ns = instruction_ns * (double)(op.instructions - 40);
			CHECK(op.instructions > 40 &&
				op.compute_ns == (uint64_t)(host_ns + spec.extra_ns_per_op_ns * host_ns) &&
				op.device_ns == 300 + op.compute_ns);
		}
		return instructions;
	};
	run(false);  // ggml does some work once
	CHECK(ggml_get_f32_1d(sum, 0) == 3);
	// An op retires as many instructions whether the caches were taken or not. Now and then more are counted: one
	// for an interrupt, and some when the kernel sets the clock while it is read beside the op.
	CHECK(tests::is_once_undisturbed([&] { return run(false) == run(true); }));
	ggml_backend_free(backend);
	ggml_free(context);
}
