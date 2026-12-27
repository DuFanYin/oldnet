// Tests of how the device's time is charged (model/run/pad.h): its storage, the roofline, work outside a graph, its
// cache, weights in a file mapping.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "device/clock.h"
#include "ggml-cpu.h"
#include "model/costs/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/pad.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"
#include "tests/model/harness.h"

using namespace device;
using namespace model;

// this thread's CPU busy for ns
static void busy(uint64_t ns)
{
	const uint64_t end = thread_cpu_ns() + ns;
	while (thread_cpu_ns() < end) {
	}
}

// The device's CPU is charged by the instructions the host retires: this thread's are counted (the kernel lets a
// process count its own: kernel.perf_event_paranoid 2 or less)
TEST(instructions_counted)
{
	if (!thread_counters().counts_instructions())
		std::println(
			stderr, "this thread's instructions are not counted (kernel.perf_event_paranoid above 2?)");
	CHECK(thread_counters().counts_instructions());
	const uint64_t a = thread_instructions();
	retire(1000000);
	const uint64_t b = thread_instructions();
	CHECK(b - a >= 1000000 && b - a < 1100000);
}

// A read from the device's storage: its CPU (the kernel standing for the storage) is not padded, and the
// device waits the storage's time for it, until the step's work is due; the CPU not emulated, sleeping
TEST(pad_storage)
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	SharedDevice shared(CoreCosts{}, pad.dev.storage);  // its storage, the reads' turns
	pad.shared = &shared;
	CHECK(pad.use(made_up_ops({}), 8).empty());
	const uint64_t want = pad.dev.storage.ns(17, 3328);  // a decode step's rows on shard 0 of 14 x 16
	const uint64_t t0 = device_ns();
	pad.resume();
	retire(1000000);
	pad.point();
	const uint64_t padded = pad.n.pad_ns;
	CHECK(padded >= 21400000 && padded < 30000000);  // 1 ms of work and more, at 21.4
	busy(1000000);                                   // the read's CPU
	pad.storage(17, 3328, 1000000);
	pad.point();
	CHECK(pad.n.pad_ns - padded < 2140000);  // not the read's 21.4 ms
	CHECK(pad.n.storage_ops == 17 && pad.n.storage_bytes == 3328 && pad.n.storage_ns == want);
	CHECK(pad.n.storage_cpu_ns >= 1000000);
	pad.settle();
	const uint64_t took = device_ns() - t0;
	CHECK(took >= padded + 1000000 + want);            // the work, its padding and the storage
	CHECK(took < padded + 1000000 + want + 15000000);  // and not the read's CPU padded too

	pad.dev = DeviceSpec{};  // not emulated, the storage still waited for
	pad.dev.storage = duo().storage;
	pad.resume();
	uint64_t t = device_ns();
	pad.point();
	pad.storage(17, 3328, 0);
	CHECK(device_ns() - t >= want);
	uint64_t least = want;  // what the host took of it, not again (the least of five: a busy machine only adds)
	for (int i = 0; i < 5; i++) {
		t = device_ns();
		pad.point();
		pad.storage(17, 3328, want);
		least = std::min(least, device_ns() - t);
	}
	CHECK(least < want / 2);
}

// A read ahead of the work that wants it (a prompt's next chunk's rows): the device's compute goes on meanwhile and
// waits only where the rows are used, for what is left of the read; the storage does one read at a time, first asked
// first within a tier, so a read after it waits for it too; the CPU not emulated, the read ahead waited for where it
// is used
TEST(pad_storage_ahead)
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	SharedDevice shared(CoreCosts{}, pad.dev.storage);  // its storage, the reads' turns
	pad.shared = &shared;
	CHECK(pad.use(made_up_ops({}), 8).empty());
	const uint64_t small = pad.dev.storage.ns(17, 3328), big = pad.dev.storage.ns(136, 26624);  // 14 x 16's
	CHECK(small < 15000000 && big > 60000000);
	const uint64_t t0 = device_ns();
	pad.resume();
	const auto r1 = pad.storage_ahead(17, 3328, 0);
	CHECK(pad.n.storage_ns == small && pad.n.ahead_ops == 17 && pad.n.storage_ops == 17);
	retire(1000000);  // 21.4 ms and more on the device: the read done
	pad.point();
	pad.wait_storage(r1);
	CHECK(pad.n.storage_wait_ns == 0 && r1->end >= t0 + small &&
		r1->end < t0 + small + 10000000);  // from where the work was
	const auto r2 = pad.storage_ahead(136, 26624, 0);
	pad.point();
	pad.wait_storage(r2);  // used at once: all of it waited for
	CHECK(pad.n.storage_wait_ns <= big && pad.n.storage_wait_ns + 2000000 >= big,
		std::format("waited {} ns of a read of {}", pad.n.storage_wait_ns, big));
	const auto r3 = pad.storage_ahead(136, 26624, 0);
	pad.point();
	pad.storage(17, 3328, 0);  // after the read ahead, which it waits for
	pad.point();
	const uint64_t waited = pad.n.storage_wait_ns;
	pad.wait_storage(r3);  // done before the read after it
	CHECK(pad.n.storage_wait_ns == waited);
	pad.settle();
	CHECK(device_ns() - t0 >= 21400000 + 2 * big + small);

	pad.dev = DeviceSpec{};  // not emulated: slept where it is used
	pad.dev.storage = duo().storage;
	pad.n = {};
	pad.resume();
	const uint64_t t = device_ns();
	const auto r4 = pad.storage_ahead(17, 3328, 0);
	CHECK(device_ns() - t < small / 2);
	pad.point();
	pad.wait_storage(r4);
	CHECK(device_ns() - t >= small && pad.n.storage_wait_ns > 0);
}

// Work outside a graph on bytes of memory (a KV cache saved or loaded) is charged by the same rule: what its
// instructions cost the host, padded, and its bytes, all read from the device's memory, at its bandwidth if they
// take longer
TEST(pad_work)
{
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	CHECK(pad.use(made_up_ops({}), 8).empty());
	pad.resume();
	retire(1000000);
	const double gbs = pad.dev.gbs;  // bytes a ns
	pad.work(8000000);               // 8 MB at 0.5 GB/s: 16 ms, under 22.4 x 1 ms
	CHECK(pad.n.cold_ops == 1 && pad.n.cold_bytes == 8000000 && pad.n.mem_ns == (uint64_t)(8000000 / gbs));
	CHECK(pad.n.pad_ns >= 21400000 && pad.n.bound_ns == 0);  // 1 ms of the host's and more, padded
	pad.n = {};
	retire(1000000);
	pad.work(80000000);  // 80 MB: 160 ms, the memory the longer
	const uint64_t mem = (uint64_t)(80000000 / gbs);
	CHECK(pad.n.cold_ops == 1 && pad.n.mem_ns == mem);
	CHECK(pad.n.bound_ns + pad.n.pad_ns > mem - 10000000 && pad.n.bound_ns + pad.n.pad_ns < mem);
	pad.n = {};
	retire(1000000);
	pad.work(100000);  // less than the cache: from memory all the same
	CHECK(pad.n.cold_ops == 1 && pad.n.mem_ns == (uint64_t)(100000 / gbs) && pad.n.pad_ns >= 21400000 &&
		pad.n.bound_ns == 0);
}

// The weights' product, run as a node runs it: its weights, its activations and its output read from the
// device's memory unless the cache holds them (no rule of their own for weights: used again in the step,
// they are in it); the cache empty at each step's start
TEST(pad_cache_reuse)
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
	CpuPad pad(w);
	pad.dev = duo();
	pad.calibrate(be, 4, 1);
	CHECK(pad.use(made_up_ops({ op_line("ADD:f32:f32", 1), op_line("SCALE:f32:f32", 1) }), 4).empty());
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	for (int step = 0; step < 2; step++) {
		trace.clear();
		pad.n = {};
		pad.resume();
		pad.begin();
		pad.compute(be, gf, 4);
		CHECK(trace.size() == 4);
		CHECK(trace[0].product && trace[0].bytes == ggml_nbytes(wt));
		CHECK(trace[0].cold == ggml_nbytes(wt) + ggml_nbytes(x) + ggml_nbytes(y));  // all of it, cold
		CHECK(trace[1].cold == ggml_nbytes(z));                                     // y in the cache
		CHECK(trace[2].cold == ggml_nbytes(x2));                                    // x in the cache
		CHECK(trace[3].product && trace[3].cold == ggml_nbytes(y2));                // weights in the cache
		CHECK(pad.n.cold_ops == 4 &&
			pad.n.cold_bytes == trace[0].cold + trace[1].cold + trace[2].cold + trace[3].cold);
	}
	CHECK(ggml_get_f32_1d(z, 0) == 512 && ggml_get_f32_1d(y2, 0) == 512);
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Rows written into a cache (a step's keys and values): charged for the rows given, their places and the rows written,
// however long the cache is
TEST(pad_rows_written)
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
		CpuPad pad(w);
		pad.dev = duo();
		const bool used = pad.use(made_up_ops({ op_line("SET_ROWS:f16:f32", 1) }), 2).empty();
		std::vector<OpTrace> trace;
		pad.trace = &trace;
		pad.resume();
		pad.begin();
		pad.compute(be, gf, 2);
		pad.settle();
		const uint64_t bytes = ggml_nbytes(rows) + ggml_nbytes(at) + 2 * ggml_row_size(into->type, 64);
		const bool written = ggml_get_f32_nd(into, 5, 3, 0, 0) == 1 &&
			ggml_get_f32_nd(into, 5, 40, 0, 0) == 1 && ggml_get_f32_nd(into, 5, 0, 0, 0) == 0;
		ggml_backend_free(be);
		ggml_free(ctx);
		CHECK(used && written && trace.size() == 1);
		CHECK(trace[0].bytes == bytes && trace[0].cold == bytes && pad.n.cold_bytes == bytes);
	}
}

// With the CPU emulated no graph may read weights in a file mapping (its page faults would be padded as
// compute): a node computing on such weights throws; the same graph on weights of its own is computed
TEST(pad_mapped)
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
		CpuPad pad(w);
		pad.dev = duo();
		const bool used = pad.use(made_up_ops({ op_line("ADD:f32:f32", 1) }), 1).empty();
		pad.resume();
		bool threw = false;
		try {
			pad.compute(be, gf, 1);
		} catch (const std::runtime_error &) {
			threw = true;
		}
		const float sum = ggml_get_f32_1d(c, 3);
		ggml_backend_free(be);
		ggml_free(ctx);
		CHECK(used && threw == (mapped == 1) && (mapped || sum == 3));
	}
}
