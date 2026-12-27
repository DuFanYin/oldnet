// Tests of how a small device's time is charged (runtime/emulated/compute_device.h): the reads of its storage, products
// by their measured costs, other ops by their instructions, work outside a graph, its cache, weights in a file mapping.
#include "runtime/emulated/compute_device.h"

#include <algorithm>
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

// this thread's CPU busy for ns
static void busy(uint64_t ns)
{
	const uint64_t end = thread_cpu_ns() + ns;
	while (thread_cpu_ns() < end) {
	}
}

// reads of the storage that take the host no time
static std::function<StorageReads()> reads(uint64_t count, uint64_t bytes)
{
	return [=] { return StorageReads{ count, bytes }; };
}

// the duo's storage alone: the CPU is the host's own
static DeviceSpec duo_storage()
{
	DeviceSpec spec;
	spec.storage = duo().storage;
	return spec;
}

// A read of the device's storage: the host's CPU in it (the kernel standing for the storage) is not charged, and the
// device waits the storage's time for it
TEST(read_of_the_storage_takes_the_storages_time)
{
	const DeviceSpec spec = duo();
	SmallDevice small(Weights(), spec, { {}, made_up_ops({}) });
	EmulatedComputeDevice &device = small.device;
	const PadCounts &counts = device.counts();
	const uint64_t want = spec.storage.ns(17, 3328);  // a decode step's rows on shard 0 of 14 x 16
	const uint64_t t0 = device_ns();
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
	const uint64_t took = device_ns() - t0;
	CHECK(took >= padded + 1000000 + want);            // the work, its padding and the storage
	CHECK(took < padded + 1000000 + want + 15000000);  // and not the read's CPU padded too
}

// With the host's own CPU a read still takes the storage's time, and what the host took to read counts as part of it
TEST(read_of_the_storage_takes_its_time_on_the_hosts_own_cpu)
{
	const DeviceSpec spec = duo_storage();
	SmallDevice small(Weights(), spec, {});
	const uint64_t want = spec.storage.ns(17, 3328);
	small.device.begin_step();
	uint64_t t = device_ns();
	small.device.read_storage(reads(17, 3328));
	CHECK(device_ns() - t >= want);
	uint64_t least = want;  // beyond the host's read (the least of five: a busy machine only adds)
	for (int i = 0; i < 5; i++) {
		t = device_ns();
		uint64_t host = 0;
		small.device.read_storage([&] {
			sleep_ns(want);
			host = device_ns() - t;
			return StorageReads{ 17, 3328 };
		});
		least = std::min(least, device_ns() - t - host);
	}
	CHECK(least < want / 2);
}

// A read ahead of the work that wants it (a prompt's next chunk's rows): the device's compute goes on meanwhile and
// waits only where the rows are used, for what is left of the read. The storage does one read at a time, first asked
// first within a tier, so a read after it waits for it too.
TEST(read_ahead_is_waited_for_where_it_is_used)
{
	const DeviceSpec spec = duo();
	SmallDevice small(Weights(), spec, { {}, made_up_ops({}) });
	EmulatedComputeDevice &device = small.device;
	const PadCounts &counts = device.counts();
	const uint64_t few = spec.storage.ns(17, 3328), many = spec.storage.ns(136, 26624);  // 14 x 16's
	CHECK(few < 15000000 && many > 60000000);
	const uint64_t t0 = device_ns();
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
	CHECK(device_ns() - t0 >= 21400000 + 2 * many + few);
}

// With the host's own CPU a read ahead is slept for where it is used
TEST(read_ahead_is_waited_for_on_the_hosts_own_cpu)
{
	const DeviceSpec spec = duo_storage();
	SmallDevice small(Weights(), spec, {});
	const uint64_t want = spec.storage.ns(17, 3328);
	small.device.begin_step();
	const uint64_t t = device_ns();
	small.device.read_storage_ahead(reads(17, 3328));
	CHECK(device_ns() - t < want / 2);
	CHECK(small.device.wait_for_read_ahead() > 0);
	CHECK(device_ns() - t >= want);
}

// Work outside a graph on bytes of memory (a KV cache saved or loaded) is charged by the same rule: what its
// instructions cost the host, padded, and its bytes, all read from the device's memory, at its bandwidth if they
// take longer. The device has done it when the call returns
TEST(work_outside_a_step_is_charged_as_an_op_is)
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
	const double gbs = spec.gbs;       // bytes a ns
	CHECK(work(8000000) >= 22400000);  // 8 MB at 0.5 GB/s: 16 ms, under 22.4 x 1 ms
	CHECK(counts.cold_ops == 1 && counts.cold_bytes == 8000000 && counts.mem_ns == (uint64_t)(8000000 / gbs));
	CHECK(counts.pad_ns >= 21400000 && counts.bound_ns == 0);
	const uint64_t mem = (uint64_t)(80000000 / gbs);
	CHECK(work(80000000) >= mem);  // 80 MB: 160 ms, the memory the longer
	CHECK(counts.cold_ops == 1 && counts.mem_ns == mem);
	CHECK(counts.bound_ns + counts.pad_ns > mem - 10000000 && counts.bound_ns + counts.pad_ns < mem);
	work(100000);  // less than the cache: from memory all the same
	CHECK(counts.cold_ops == 1 && counts.mem_ns == (uint64_t)(100000 / gbs) && counts.pad_ns >= 21400000 &&
		counts.bound_ns == 0);
}

// The weights' product, run as a node runs it: its weights, its activations and its output read from the
// device's memory unless the cache holds them (no rule of their own for weights: used again in the step,
// they are in it); the cache empty at each step's start
TEST(weights_used_again_in_a_step_are_in_the_cache)
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);  // 64 KiB
	ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);    // 4 KiB
	ggml_set_f32(wt, 0.5f);
	ggml_set_f32(x, 2);
	ggml_tensor *y = ggml_mul_mat(ctx, wt, x);  // 64 x 4: 1 KiB
	ggml_tensor *z = ggml_add(ctx, y, y);
	ggml_tensor *x2 = ggml_scale(ctx, x, 2);
	ggml_tensor *y2 = ggml_mul_mat(ctx, wt, x2);  // the weights again
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, z);
	ggml_build_forward_expand(gf, y2);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	SmallDevice small(w, duo(),
		{ measured(w, be, 4, 1), made_up_ops({ op_line("ADD:f32:f32", 1), op_line("SCALE:f32:f32", 1) }) });
	small.device.check_costs(4, 1);
	const PadCounts &counts = small.device.counts();
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	for (int step = 0; step < 2; step++) {
		trace.clear();
		small.device.begin_step();
		small.device.compute(be, gf, 4);
		CHECK(trace.size() == 4);
		CHECK(trace[0].product && trace[0].bytes == ggml_nbytes(wt));
		CHECK(trace[0].cold == ggml_nbytes(wt) + ggml_nbytes(x) + ggml_nbytes(y));  // all of it, cold
		CHECK(trace[1].cold == ggml_nbytes(z));                                     // y in the cache
		CHECK(trace[2].cold == ggml_nbytes(x2));                                    // x in the cache
		CHECK(trace[3].product && trace[3].cold == ggml_nbytes(y2));                // weights in the cache
		CHECK(counts.cold_ops == 4 &&
			counts.cold_bytes == trace[0].cold + trace[1].cold + trace[2].cold + trace[3].cold);
	}
	CHECK(ggml_get_f32_1d(z, 0) == 512 && ggml_get_f32_1d(y2, 0) == 512);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Rows written into a cache (a step's keys and values): charged for the rows given, their places and the rows written,
// however long the cache is
TEST(rows_written_are_charged_alone)
{
	for (int cells : { 64, 4096 }) {
		ggml_init_params ip = { 4 << 20, nullptr, false };
		ggml_context *ctx = ggml_init(ip);
		ggml_tensor *into = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, cells);
		ggml_tensor *rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
		ggml_tensor *at = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 2);
		ggml_set_zero(into);
		ggml_set_f32(rows, 1);
		((int64_t *)at->data)[0] = 3;
		((int64_t *)at->data)[1] = 40;
		ggml_cgraph *gf = ggml_new_graph(ctx);
		ggml_build_forward_expand(gf, ggml_set_rows(ctx, into, rows, at));
		ggml_backend_t be = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(be, 1);
		Weights w;
		SmallDevice small(w, duo(), { {}, made_up_ops({ op_line("SET_ROWS:f16:f32", 1) }) });
		std::vector<OpTrace> trace;
		small.device.trace = &trace;
		small.device.begin_step();
		small.device.compute(be, gf, 2);
		const uint64_t bytes = ggml_nbytes(rows) + ggml_nbytes(at) + 2 * ggml_row_size(into->type, 64);
		const bool written = ggml_get_f32_nd(into, 5, 3, 0, 0) == 1 &&
			ggml_get_f32_nd(into, 5, 40, 0, 0) == 1 && ggml_get_f32_nd(into, 5, 0, 0, 0) == 0;
		ggml_backend_free(be);
		ggml_free(ctx);
		CHECK(written && trace.size() == 1);
		CHECK(trace[0].bytes == bytes && trace[0].cold == bytes && small.device.counts().cold_bytes == bytes);
	}
}

// With the CPU emulated no graph may read weights in a file mapping (its page faults would be padded as
// compute): a node computing on such weights throws; the same graph on weights of its own is computed
TEST(weights_in_a_file_mapping_are_refused)
{
	for (int mapped = 0; mapped < 2; mapped++) {
		ggml_init_params ip = { 1 << 20, nullptr, false };
		ggml_context *ctx = ggml_init(ip);
		ggml_tensor *a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4),
			    *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
		ggml_set_f32(a, 1);
		ggml_set_f32(b, 2);
		ggml_tensor *c = ggml_add(ctx, a, b);
		ggml_cgraph *gf = ggml_new_graph(ctx);
		ggml_build_forward_expand(gf, c);
		ggml_backend_t be = ggml_backend_cpu_init();
		Weights w;
		w.mapped = mapped;
		SmallDevice small(w, duo(), { {}, made_up_ops({ op_line("ADD:f32:f32", 1) }) });
		small.device.begin_step();
		bool threw = false;
		try {
			small.device.compute(be, gf, 1);
		} catch (const std::runtime_error &) {
			threw = true;
		}
		const float sum = ggml_get_f32_1d(c, 3);
		ggml_backend_free(be);
		ggml_free(ctx);
		CHECK(threw == (mapped == 1) && (mapped || sum == 3));
	}
}

// A product reading weights: its compute is the device's factor times the host's cost of its weights in a
// core's cache at its columns, measured once, not its CPU this time: the same every time it
// runs, whatever the host was doing meanwhile; its memory as any op's
TEST(product_is_charged_by_its_measured_cost)
{
	ggml_init_params ip = { 32 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 256);  // 2 MiB
	ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
	ggml_set_f32(wt, 0.5f);
	ggml_set_f32(x, 2);
	ggml_tensor *y = ggml_mul_mat(ctx, wt, x);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, y);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	const MatmulCosts costs = measured(w, be, 8, 1);
	CHECK(costs.kinds.size() == 1 && costs.kinds[0].by_cols.size() == 8 && costs.over > 0);
	const MatmulCosts::Kind &k = costs.kinds[0];
	CHECK(k.type == GGML_TYPE_F32 && k.k == 2048 && k.fixed.size() == 8);
	for (double c : k.by_cols)
		CHECK(c > 0 && c < 1);  // ns a byte: in a core's cache, far under 1
	// k.fixed is not checked here: an F32 input to F32 weights is multiplied as it is (nothing made ready),
	// so its fixed cost is about nothing and its fit comes out zero or above by noise alone
	DeviceSpec spec = duo();
	spec.gbs = 400;  // a memory fast enough that the product is compute-bound
	SmallDevice small(w, spec, { costs, made_up_ops({}) });
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	const uint64_t want = (uint64_t)((1 + spec.ops) * costs.ns(k, (double)ggml_nbytes(wt), 8));
	std::vector<uint64_t> device;
	std::vector<char> junk(64 << 20);
	for (int i = 0; i < 6; i++) {
		trace.clear();
		if (i % 2)
			memset(junk.data(), i, junk.size());  // the host's caches taken: its CPU for it grows
		small.device.begin_step();
		small.device.compute(be, gf, 8);
		CHECK(trace.size() == 1 && trace[0].product && trace[0].compute == want);
		CHECK(trace[0].over == costs.over && trace[0].device == costs.over + want);
		CHECK(small.device.counts().mm_bytes == ggml_nbytes(wt));
		device.push_back(trace[0].device);
	}
	CHECK(ggml_get_f32_1d(y, 0) == 2048.0f);
	CHECK(std::count(device.begin(), device.end(), device[0]) == 6);  // the same each time
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Experts (MUL_MAT_ID) are a kind of their own, measured as MUL_MAT_ID multiplies them: a chosen expert's bytes
// at the tokens chosen for it, and the product beyond them at its shape (tokens, experts a token, the input a
// row a token)
TEST(product_of_experts_is_charged_by_its_shape)
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *we = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1024, 4);  // 4 experts of 1 MiB
	ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 3);      // 3 tokens
	ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 3);         // 2 experts a token
	ggml_set_f32(we, 0.5f);
	ggml_set_f32(x, 2);
	const int32_t chosen[6] = { 0, 1, 0, 2, 0, 1 };  // expert 0 3 tokens, 1 2, 2 1, 3 none
	memcpy(ids->data, chosen, sizeof(chosen));
	ggml_tensor *y = ggml_mul_mat_id(ctx, we, x, ids);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, y);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["e"] = we;
	const MatmulCosts c = measured(w, be, 4, 2);
	CHECK(c.kinds.size() == 1);
	const MatmulCosts::Kind &k = c.kinds[0];
	CHECK(k.experts && k.k == 256 && k.by_cols.size() == 4 && k.fixed.size() == 2 * 2 * 4 && c.find(we) == &k);
	const DeviceSpec spec = duo();
	SmallDevice small(w, spec, { c, made_up_ops({}) });
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	small.device.begin_step();
	small.device.compute(be, gf, 3);
	const double per = (double)(ggml_nbytes(we) / 4);
	const uint64_t want = (uint64_t)((1 + spec.ops) *
		(per * (c.at(k, 3) + c.at(k, 2) + c.at(k, 1)) + c.fixed_id(k, false, 2, 3)));  // a row a token
	CHECK(trace.size() == 1 && trace[0].product && trace[0].bytes == 3 * per && trace[0].compute == want);
	CHECK(ggml_get_f32_1d(y, 0) == 256.0f);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// A small device charges by the table it is given: a made-up table's numbers come out in the device's time. A table
// without the kind of one of the weights, or for smaller steps than the node's, is refused; and a product past the
// table (more columns than it was made for) is not guessed at: it throws.
TEST(product_is_charged_by_the_table_given)
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 64);  // 128 KiB
	ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 3);
	ggml_set_name(wt, "w");
	ggml_set_f32(wt, 0.5f);
	ggml_set_f32(x, 2);
	ggml_tensor *y = ggml_mul_mat(ctx, wt, x);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, y);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	DeviceSpec spec = duo();
	spec.gbs = 400;  // compute-bound
	const auto table = [](const std::vector<std::string> &lines) {
		MatmulCosts costs;
		std::string why;
		CHECK(costs.parse(lines, why), why);
		return HostCosts{ costs, made_up_ops({}) };
	};
	const HostCosts costs =
		table({ "products 4 8 300", "product f32 plain 512 dense 0.5 0.25 0.125 0.0625 1000 2000 3000 4000" });
	SmallDevice small(w, spec, costs);
	small.device.check_costs(4, 8);
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	small.device.begin_step();
	small.device.compute(be, gf, 3);
	const uint64_t want = (uint64_t)((1 + spec.ops) * ((double)ggml_nbytes(wt) * 0.125 + 3000));  // 3 columns
	CHECK(trace.size() == 1 && trace[0].product && trace[0].compute == want && trace[0].device == 300 + want);
	CHECK_THROWS(small.device.check_costs(8, 8), std::runtime_error);  // steps of 8 tokens, a table of 4
	CHECK_THROWS(small.device.check_costs(4, 9), std::runtime_error);
	SmallDevice other(
		w, spec, table({ "products 4 8 300", "product f32 plain 256 dense 0.5 0.25 0.125 0.0625 1 2 3 4" }));
	std::string refused;
	try {
		other.device.check_costs(4, 8);  // rows of 256 only
	} catch (const std::runtime_error &e) {
		refused = e.what();
	}
	CHECK(refused.find("w, f32 plain (rows of 512)") != std::string::npos, refused);
	SmallDevice narrow(w, spec, table({ "products 2 8 300", "product f32 plain 512 dense 0.5 0.25 1000 2000" }));
	narrow.device.begin_step();
	CHECK_THROWS(narrow.device.compute(be, gf, 3), std::runtime_error);  // 3 columns are past it
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Another op is charged what the instructions it retires cost the host by the table (its kind's, at the step's
// tokens; beyond those of running an op alone), times the device's factor: not its CPU, which a busy host makes
// more, so the same every time it runs. An op that does nothing costs running one alone (the products' table's).
// A table for smaller steps than the node's is refused.
TEST(other_op_is_charged_by_its_instructions)
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *c = nullptr;
	ggml_cgraph *gf = four_ops(ctx, &c);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	DeviceSpec spec = duo();
	spec.gbs = 400;  // compute-bound
	HostCosts costs;
	std::string why;
	CHECK(costs.matmuls.parse({ "products 9 8 300" }, why), why);
	costs.others = made_up_ops({ "op ADD:f32:f32 1 1 1 1 1 1 1 0.5", op_line("UNARY.SILU:f32:f32", 2),
					   op_line("SCALE:f32:f32", 0.25) },
		40);
	SmallDevice small(w, spec, costs);
	small.device.check_costs(8, 8);
	CHECK_THROWS(small.device.check_costs(9, 8), std::runtime_error);
	std::vector<OpTrace> trace;
	small.device.trace = &trace;
	std::vector<char> junk(64 << 20);
	std::vector<uint64_t> cpu;
	std::vector<std::vector<uint64_t>> instr;  // each run's, op by op
	for (int i = 0; i < 4; i++) {
		trace.clear();
		if (i % 2)
			memset(junk.data(), i, junk.size());  // the host's caches taken
		small.device.begin_step();
		small.device.compute(be, gf, 8);
		CHECK(trace.size() == 4);
		uint64_t c_sum = 0;
		instr.emplace_back();
		for (const OpTrace &o : trace) {
			instr.back().push_back(o.instr);
			c_sum += o.cpu;
			if (o.op == GGML_OP_RESHAPE) {
				CHECK(o.device == 300);
				continue;
			}
			const double k = o.op == GGML_OP_ADD ? 0.5 : o.op == GGML_OP_UNARY ? 2 : 0.25;
			const double host = k * (double)(o.instr - 40);
			CHECK(o.instr > 40 && o.compute == (uint64_t)(host + spec.ops * host) &&
				o.device == 300 + o.compute);
		}
		cpu.push_back(c_sum);
	}
	CHECK(ggml_get_f32_1d(c, 0) == 3);
	// the first run does some of ggml's work once (an op's first run, some thousands of instructions); from then on
	// each op's count the same, the host's caches taken or not, but now and then a few more (in 300 runs of this
	// test 13 had one, up to 6 an op of 1794-55883; never fewer): what the CPU's counter gives
	for (size_t k = 0; k < 4; k++) {
		uint64_t lo = UINT64_MAX, hi = 0;
		for (size_t i = 1; i < instr.size(); i++) {
			lo = std::min(lo, instr[i][k]);
			hi = std::max(hi, instr[i][k]);
		}
		CHECK(hi - lo <= 32);
	}
	ggml_backend_free(be);
	ggml_free(ctx);
}
