#include "model/pad.h"

#include <algorithm>

#include "model/util.h"

// a core's cache on the emulated machine (a Raspberry Pi 5's L2): ops on more data than this read it
// from memory
static constexpr size_t CACHE_BYTES = 512 * 1024;

CpuPad::CpuPad(const Weights &w)
{
	for (const auto &[name, t] : w.index)
		weights.insert(t);
	ggml_init_params ip = { ggml_graph_overhead_custom(1, false), nullptr, true };
	one_ctx = ggml_init(ip);
	one = ggml_new_graph_custom(one_ctx, 1, false);
}

CpuPad::~CpuPad()
{
	ggml_free(one_ctx);
}

void CpuPad::point()
{
	const uint64_t now = thread_cpu_ns();
	if (sw > 0 && mark && now > mark) {
		const uint64_t add = (uint64_t)(sw * (now - mark));
		spin_ns(add);
		pad_ns += add;
	}
	mark = thread_cpu_ns();
}

void CpuPad::compute(ggml_backend_t be, ggml_cgraph *gf)
{
	if (!on()) {
		if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS)
			die("compute failed");
		return;
	}
	// op by op, the same ops in the same order: the same numbers. Running one op alone costs some CPU
	// beyond the op (the least seen on ops that do nothing), which is not padded.
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		ggml_tensor *t = ggml_graph_node(gf, i);
		ggml_graph_clear(one);
		ggml_graph_add_node(one, t);
		const uint64_t w0 = mono_ns(), c0 = thread_cpu_ns();
		if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
			die("compute failed");
		const uint64_t cpu = thread_cpu_ns() - c0;
		const bool empty = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
				   t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;	// no work, only metadata
		if (empty) {
			op_overhead = std::min(op_overhead, cpu);
			continue;
		}
		const uint64_t wall = mono_ns() - w0;
		if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && weights.count(t->src[0])) {
			mem_ns += wall;		// memory bound: the bandwidth cap stands for the slower machine's
			continue;
		}
		// other ops: the time their data takes from memory, if it does not stay in a core's cache (a
		// DeltaNet state on a node with all its heads), is the cap's; only the rest is the CPU's
		size_t bytes = ggml_nbytes(t);
		for (int k = 0; k < GGML_MAX_SRC && t->src[k]; k++)
			bytes += ggml_nbytes(t->src[k]);
		const uint64_t dram = bytes > CACHE_BYTES && bw > 0 ? (uint64_t)(bytes / bw) : 0;
		if (dram)
			mem_ns += std::min(wall, dram);
		const uint64_t over = op_overhead == UINT64_MAX ? 0 : op_overhead;
		const uint64_t work = cpu > over + dram ? cpu - over - dram : 0;
		const uint64_t add = (uint64_t)(ops * work);
		spin_ns(add);
		pad_ns += add;
	}
	mark = thread_cpu_ns();
}
