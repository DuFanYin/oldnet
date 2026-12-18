// Tests of the costs the device's time is charged by (device/pad.h): the products' calibrated compute, the other ops' instructions, their tables as a plan carries them, measuring them.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "tests/model/harness.h"
#include "base/clock.h"
#include "device/pad.h"
#include "ggml-cpu.h"
#include "layout/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"

using namespace base;
using namespace model;

// whether f() ends the program (die), in a child
static bool dies(const std::function<void()> &f)
{
	fflush(stdout);
	const pid_t pid = fork();
	if (pid == 0) {
		if (!freopen("/dev/null", "w", stderr))
			_exit(2);
		f();
		_exit(0);
	}
	int st = 0;
	waitpid(pid, &st, 0);
	return !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

// ADD, SILU, a reshape (nothing to do) and SCALE of [4096, 8]
static ggml_cgraph *four_ops(ggml_context *ctx, ggml_tensor **c)
{
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 8), *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 8);
	ggml_set_f32(a, 1);
	ggml_set_f32(b, 2);
	*c = ggml_add(ctx, a, b);
	ggml_tensor *f = ggml_scale(ctx, ggml_reshape_2d(ctx, ggml_silu(ctx, *c), 8192, 4), 2);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, f);
	return gf;
}

// A product reading weights: its compute is the device's factor times the host's cost of its weights in a
// core's cache at its columns, measured once (calibrate()), not its CPU this time: the same every time it
// runs, whatever the host was doing meanwhile; its memory as any op's
void test_pad_product()
{
	ggml_init_params ip = { 32 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 256);	// 2 MiB: more than the cache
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
	CpuPad pad(w);
	pad.dev = duo();
	pad.dev.gbs = 400;				// a memory fast enough that the product is compute-bound
	pad.calibrate(be, 8, 1);
	CHECK(pad.costs.kinds.size() == 1 && pad.costs.kinds[0].by_cols.size() == 8 && pad.costs.over > 0);
	const MatmulCosts::Kind &k = pad.costs.kinds[0];
	CHECK(k.type == GGML_TYPE_F32 && k.k == 2048 && k.fixed.size() == 8);
	for (double c : k.by_cols)
		CHECK(c > 0 && c < 1);			// ns a byte: in a core's cache, far under 1
	// k.fixed is not checked here: an F32 input to F32 weights is multiplied as it is (nothing made ready),
	// so its fixed cost is about nothing and its fit comes out zero or above by noise alone
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * pad.costs.ns(k, (double)ggml_nbytes(wt), 8));
	std::vector<uint64_t> device;
	std::vector<char> junk(64 << 20);
	for (int i = 0; i < 6; i++) {
		trace.clear();
		pad.n = {};
		pad.resume();
		pad.begin();
		if (i % 2)
			memset(junk.data(), i, junk.size());	// the host's caches taken: its CPU for it grows
		pad.compute(be, gf, 8);
		CHECK(trace.size() == 1 && trace[0].product && trace[0].compute == want);
		CHECK(trace[0].over == pad.costs.over && trace[0].device == pad.costs.over + want);
		CHECK(pad.n.mm_bytes == ggml_nbytes(wt));
		device.push_back(trace[0].device);
	}
	CHECK(ggml_get_f32_1d(y, 0) == 2048.0f);
	CHECK(std::count(device.begin(), device.end(), device[0]) == 6);	// the same each time
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Experts (MUL_MAT_ID) are a kind of their own, measured as MUL_MAT_ID multiplies them: a chosen expert's bytes
// at the tokens chosen for it, and the product beyond them at its shape (tokens, experts a token, the input a
// row a token)
void test_pad_product_experts()
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *we = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1024, 4);	// 4 experts of 1 MiB
	ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 3);		// 3 tokens
	ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 3);		// 2 experts a token
	ggml_set_f32(we, 0.5f);
	ggml_set_f32(x, 2);
	const int32_t chosen[6] = { 0, 1, 0, 2, 0, 1 };		// expert 0 3 tokens, 1 2, 2 1, 3 none
	memcpy(ids->data, chosen, sizeof(chosen));
	ggml_tensor *y = ggml_mul_mat_id(ctx, we, x, ids);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, y);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["e"] = we;
	CpuPad pad(w);
	pad.dev = duo();
	pad.calibrate(be, 4, 2);
	CHECK(pad.costs.kinds.size() == 1);
	const MatmulCosts::Kind &k = pad.costs.kinds[0];
	CHECK(k.experts && k.k == 256 && k.by_cols.size() == 4 && k.fixed.size() == 2 * 2 * 4 && pad.costs.find(we) == &k);
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	pad.resume();
	pad.begin();
	pad.compute(be, gf, 3);
	const double per = (double)(ggml_nbytes(we) / 4);
	const MatmulCosts &c = pad.costs;
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * (per * (c.at(k, 3) + c.at(k, 2) + c.at(k, 1)) +
							      c.fixed_id(k, false, 2, 3)));	// a row a token
	CHECK(trace.size() == 1 && trace[0].product && trace[0].bytes == 3 * per && trace[0].compute == want);
	CHECK(ggml_get_f32_1d(y, 0) == 256.0f);
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// Weights of one type but two row lengths are two kinds (a product's cost beyond its weights' bytes, making
// its columns ready, follows the row length), each found for its own weights
void test_pad_costs_by_row_length()
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 128), *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 512);
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(b, 0.5f);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["a"] = a;
	w.index["b"] = b;
	CpuPad pad(w);
	pad.dev = duo();
	pad.calibrate(be, 2, 1);
	CHECK(pad.costs.kinds.size() == 2);
	const MatmulCosts::Kind *ka = pad.costs.find(a), *kb = pad.costs.find(b);
	CHECK(ka && kb && ka != kb && ka->k == 2048 && kb->k == 512);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// The table made once for a run goes to every node as the plan's lines and comes back the same, number for
// number; lines that are not a table are refused
void test_pad_costs_lines()
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 256), *e = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 64, 4);
	ggml_set_name(a, "a");
	ggml_set_name(e, "e");
	ggml_set_f32(a, 0.5f);
	ggml_set_f32(e, 0.5f);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	const MatmulCosts m = MatmulCosts::measure(be, { a, e }, 3, 2);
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
	CHECK(refused({ ls[1], ls[0] }));				// a kind before the extent
	CHECK(refused({ ls[0], ls[1] + " 1" }));			// a number too many
	CHECK(refused({ ls[0], ls[1].substr(0, ls[1].rfind(' ')) }));	// one too few
	CHECK(refused({ ls[0], ls[1], ls[1] }));			// a kind twice
	CHECK(refused({ ls[0], "product q9_X CPU 512 dense 1 1 1 1 1 1" }));	// no such type
	CHECK(refused({ "products 0 2 100" }));
	CHECK(refused({}));
	ggml_backend_free(be);
	ggml_free(ctx);
}

// A node given a table (the plan's) charges by it and measures nothing: a made-up table's numbers come out in
// the device's time. It refuses a table without the kind of one of its weights, or for smaller steps than its
// own; and a product past the table (more columns than it was made for) is not guessed at: it dies.
void test_pad_uses_table()
{
	ggml_init_params ip = { 8 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 64);	// 128 KiB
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
	CpuPad pad(w);
	pad.dev = duo();
	pad.dev.gbs = 400;				// compute-bound
	MatmulCosts t;
	std::string why;
	CHECK(t.parse({ "products 4 8 300", "product f32 plain 512 dense 0.5 0.25 0.125 0.0625 1000 2000 3000 4000" }, why));
	CHECK(pad.use(t, 4, 8).empty() && pad.costs.over == 300);
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	pad.resume();
	pad.begin();
	pad.compute(be, gf, 3);
	const uint64_t want = (uint64_t)((1 + pad.dev.ops) * ((double)ggml_nbytes(wt) * 0.125 + 3000));	// 3 columns
	CHECK(trace.size() == 1 && trace[0].product && trace[0].compute == want && trace[0].device == 300 + want);
	MatmulCosts other;
	CHECK(other.parse({ "products 4 8 300", "product f32 plain 256 dense 0.5 0.25 0.125 0.0625 1 2 3 4" }, why));
	const std::string missing = pad.use(other, 4, 8);	// rows of 256 only
	CHECK(missing.find("w, f32 plain (rows of 512)") == 0);
	CHECK(!pad.use(t, 8, 8).empty());			// steps of 8 tokens, a table of 4
	CHECK(!pad.use(t, 4, 9).empty());
	MatmulCosts small;
	CHECK(small.parse({ "products 2 8 300", "product f32 plain 512 dense 0.5 0.25 1000 2000" }, why));
	CHECK(dies([&] {
		CpuPad p(w);
		p.dev = duo();
		p.use(small, 2, 8);				// the caller's steps of 2: a step of 3 is past it
		p.resume();
		p.compute(be, gf, 3);
	}));
	pad.settle();
	ggml_backend_free(be);
	ggml_free(ctx);
}

// The other ops' table goes to every node as the plan's lines and comes back the same, number for number; lines that
// are not a table are refused; a kind not in it, or a step of more tokens than it was made for, is not guessed at
void test_op_costs_lines()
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
	CHECK(refused({ "op ADD:f32:f32 0.5 0.25", "ops 2 120 0.75" }));			// a kind before the extent
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25 1" }));		// a number too many
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5" }));			// one too few
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 0.25", "op ADD:f32:f32 0.5 0.25" }));	// twice
	CHECK(refused({ "ops 2 120 0.75", "op ADD:f32:f32 0.5 -1" }));			// below 0
	CHECK(refused({ "ops 0 120 0.75" }));
	CHECK(refused({}));
	CHECK(dies([&] { t.at("MUL:f32:f32", 1); }));
	CHECK(dies([&] { t.at("ADD:f32:f32", 3); }));
}

// Another op is charged what the instructions it retires cost the host by the table (its kind's, at the step's
// tokens; beyond those of running an op alone), times the device's factor: not its CPU, which a busy host makes
// more, so the same every time it runs. An op that does nothing costs running one alone (the products' table's).
// A table for smaller steps than the node's is refused.
void test_pad_ops_by_instructions()
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *c = nullptr;
	ggml_cgraph *gf = four_ops(ctx, &c);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	CpuPad pad(w);
	pad.dev = duo();
	pad.dev.gbs = 400;				// compute-bound
	MatmulCosts none;
	std::string why;
	CHECK(none.parse({ "products 8 8 300" }, why) && pad.use(none, 8, 8).empty());
	const OpCosts t = made_up_ops({ "op ADD:f32:f32 1 1 1 1 1 1 1 0.5", op_line("UNARY.SILU:f32:f32", 2),
					 op_line("SCALE:f32:f32", 0.25) }, 40);
	CHECK(!pad.use(t, 9).empty() && pad.use(t, 8).empty());
	std::vector<OpTrace> trace;
	pad.trace = &trace;
	std::vector<char> junk(64 << 20);
	std::vector<uint64_t> cpu;
	std::vector<std::vector<uint64_t>> instr;	// each run's, op by op
	for (int i = 0; i < 4; i++) {
		trace.clear();
		pad.resume();
		pad.begin();
		if (i % 2)
			memset(junk.data(), i, junk.size());	// the host's caches taken
		pad.compute(be, gf, 8);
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
			CHECK(o.instr > 40 && o.compute == (uint64_t)(host + pad.dev.ops * host) && o.device == 300 + o.compute);
		}
		cpu.push_back(c_sum);
		pad.settle();
	}
	CHECK(ggml_get_f32_1d(c, 0) == 3);
	// the first run does some of ggml's work once (an op's first run, some thousands of instructions); from then on
	// each op's count the same, the host's caches taken or not, but now and then a few more (in 300 runs of this test
	// 13 had one, up to 6 an op of 1794-55883; never fewer): what the CPU's counter gives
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

// Measuring the ops (samples set): nothing charged, nothing slept; each kind's ops at the step's tokens summed (the
// products apart), the least instructions of an op that does nothing, and the work outside graphs
void test_pad_samples()
{
	ggml_init_params ip = { 16 << 20, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	ggml_tensor *c = nullptr;
	ggml_cgraph *gf = four_ops(ctx, &c);
	ggml_tensor *wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 16);
	ggml_set_f32(wt, 0.5f);
	ggml_build_forward_expand(gf, ggml_mul_mat(ctx, wt, c));	// a product: not an op of the table
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	Weights w;
	w.index["w"] = wt;
	CpuPad pad(w);
	pad.dev = duo();
	OpSamples s;
	pad.samples = &s;
	pad.resume();
	pad.begin();
	pad.compute(be, gf, 8);
	retire(100000);
	pad.point();
	CHECK(pad.settle() < 1000000 && pad.n.pad_ns == 0);
	CHECK(s.ops.size() == 3 && s.ops.count({ "ADD:f32:f32", 8 }) && s.ops.count({ "UNARY.SILU:f32:f32", 8 }) &&
	      s.ops.count({ "SCALE:f32:f32", 8 }));
	for (const auto &[k, x] : s.ops)
		CHECK(x.n == 1 && x.instr > 0 && x.cpu > 0);
	CHECK(s.over > 0 && s.over < 100000);		// the reshape's
	CHECK(s.sw.n == 1 && s.sw.instr >= 100000);
	ggml_backend_free(be);
	ggml_free(ctx);
}

// The table of several runs: each kind at each T its least ns an instruction over the runs, beyond running an op
// alone (the products' CPU of it, the runs' least instructions of it); a T not seen takes the nearest T's, the lower
// on a tie; the work outside graphs its least
void test_op_samples_least()
{
	OpSamples a, b;
	a.over = 50;
	b.over = 40;
	a.ops[{ "ADD:f32:f32", 1 }] = { 2, 2 * 100 + 1000, 2 * 40 + 1000 };	// 1 ns an instruction
	b.ops[{ "ADD:f32:f32", 1 }] = { 1, 100 + 500, 40 + 1000 };		// 0.5: the least
	a.ops[{ "ADD:f32:f32", 3 }] = { 1, 100 + 3000, 40 + 1000 };		// 3
	a.sw = { 3, 900, 1000 };
	b.sw = { 1, 800, 1000 };
	const OpCosts t = OpSamples::least({ a, b }, 5, 100);
	CHECK(t.cols == 5 && t.over == 40 && t.sw == 0.8 && t.kinds.size() == 1);
	CHECK(t.kinds.at("ADD:f32:f32") == std::vector<double>({ 0.5, 0.5, 3, 3, 3 }));
}
