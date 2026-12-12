#include "model/pad.h"

#include <algorithm>
#include <sys/prctl.h>
#include <time.h>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "ggml-cpu.h"

// a core's cache on the emulated machine: ops on more data than this read it from memory. A Raspberry
// Pi 5's L2; the Duo 256M's Cortex-A53 is not documented here
static constexpr size_t CACHE_BYTES = 512 * 1024;
// a node alone on one of the host's threads reads about 40 GB/s (docs/emulator.md): slept, an op's host
// CPU less this much memory time is its work
static constexpr double HOST_BW = 40.0;		// bytes per ns

// Emulating a slower CPU: keep this CPU busy for ns, as the slower one
// would be with the same work
static void spin_ns(uint64_t ns)
{
	const uint64_t end = mono_ns() + ns;
	while (mono_ns() < end) {
	}
}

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

void CpuPad::add(uint64_t ns)
{
	if (sleep)
		due += ns;
	else
		spin_ns(ns);
	n.pad_ns += ns;
}

void CpuPad::resume()
{
	if (sleep)
		due = mono_ns();
	mark = thread_cpu_ns();
}

void CpuPad::point()
{
	const uint64_t now = thread_cpu_ns();
	if (sw > 0 && mark && now > mark) {
		if (sleep)
			due += now - mark;	// the work itself, which slept is not on the wall clock
		add((uint64_t)(sw * (now - mark)));
	}
	mark = thread_cpu_ns();
}

uint64_t CpuPad::settle()
{
	if (!sleep || !on())
		return 0;
	static thread_local bool slack = false;
	if (!slack) {			// wake when asked, not up to 50 us later
		prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
		slack = true;
	}
	const uint64_t now = mono_ns();
	if (due > now && settle_spin) {
		spin_ns(due - now);
		n.slept_ns += due - now;
	} else if (due > now) {
		timespec ts = { (time_t)(due / 1000000000ull), (long)(due % 1000000000ull) };
		while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
		}
		n.slept_ns += due - now;
	}
	const uint64_t woke = mono_ns();
	if (woke > due)
		n.late_ns += woke - due;
	due = woke;
	mark = thread_cpu_ns();
	return woke - now;
}

size_t CpuPad::touched(const ggml_tensor *t)
{
	size_t bytes = ggml_nbytes(t);
	if (t->op == GGML_OP_GET_ROWS)		// the rows asked for, not the table (the n-gram table: 11 GiB)
		return bytes + ggml_nbytes(t->src[1]) + (size_t)ggml_nelements(t->src[1]) * t->src[0]->nb[1];
	if (t->op == GGML_OP_SET_ROWS)		// the rows written, not the whole destination (a cache)
		return ggml_nbytes(t->src[1]) + ggml_nbytes(t->src[2]) +
		       (size_t)(ggml_nrows(t->src[1])) * t->src[0]->nb[1] * 2;
	for (int k = 0; k < GGML_MAX_SRC && t->src[k]; k++)
		bytes += ggml_nbytes(t->src[k]);
	return bytes;
}

uint64_t CpuPad::weight_bytes(const ggml_tensor *t)
{
	const ggml_tensor *w = t->src[0];
	if (t->op != GGML_OP_MUL_MAT_ID)
		return ggml_nbytes(w);
	// the experts chosen for any of the step's tokens, each read once
	const ggml_tensor *ids = t->src[2];
	std::vector<bool> used(w->ne[2], false);
	for (int64_t j = 0; j < ids->ne[1]; j++)
		for (int64_t i = 0; i < ids->ne[0]; i++) {
			const int32_t e = *(const int32_t *)((const char *)ids->data + j * ids->nb[1] + i * ids->nb[0]);
			if (e >= 0 && e < w->ne[2])
				used[e] = true;
		}
	const uint64_t n = std::count(used.begin(), used.end(), true);
	return n * (ggml_nbytes(w) / w->ne[2]);
}

void CpuPad::compute(ggml_backend_t be, ggml_cgraph *gf, Between *between)
{
	if (!on()) {
		if (between)
			ggml_backend_cpu_set_abort_callback(be, [](void *b) {
				if (((Between *)b)->wanted())
					((Between *)b)->give();
				return false;
			}, between);
		const ggml_status st = ggml_backend_graph_compute(be, gf);
		if (between)
			ggml_backend_cpu_set_abort_callback(be, nullptr, nullptr);
		if (st != GGML_STATUS_SUCCESS)
			die("compute failed");
		return;
	}
	// op by op, the same ops in the same order: the same numbers. Running one op alone costs some CPU
	// beyond the op (the least seen on ops that do nothing), which is not padded.
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		if (between && i > 0 && between->wanted())
			between->give();
		ggml_tensor *t = ggml_graph_node(gf, i);
		ggml_graph_clear(one);
		ggml_graph_add_node(one, t);
		const uint64_t w0 = mono_ns(), c0 = thread_cpu_ns();
		if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
			die("compute failed");
		const uint64_t cpu = thread_cpu_ns() - c0;
		const uint64_t wall = mono_ns() - w0;
		const bool empty = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
				   t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;	// no work, only metadata
		if (empty) {
			op_overhead = std::min(op_overhead, cpu);
			if (sleep)
				due += cpu;
			continue;
		}
		if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && weights.count(t->src[0])) {
			// memory bound: spun, the bandwidth cap stands for the slower machine's; slept, the
			// bytes read at its bandwidth
			if (sleep) {
				const uint64_t bytes = weight_bytes(t);
				const uint64_t dev = bw > 0 ? (uint64_t)(bytes / bw) : 0;
				const uint64_t took = std::max(cpu, dev);
				n.mm_bytes += bytes;
				n.mem_ns += took;
				due += took;
			} else
				n.mem_ns += wall;
			continue;
		}
		// other ops. Spun: the time their data takes from memory, if it does not stay in a core's cache (a
		// DeltaNet state on a node with all its heads), is the cap's and in their CPU; the rest is padded.
		// Slept: their CPU less the overhead and the host's own memory time is their work; on the device
		// they take that work, padded, and the device's memory time
		const size_t bytes = touched(t);
		const bool big = bytes > CACHE_BYTES && bw > 0;
		const uint64_t dram = big ? (uint64_t)(bytes / bw) : 0;
		const uint64_t over = std::min(cpu, op_overhead == UINT64_MAX ? 0 : op_overhead);
		const uint64_t host = sleep ? (big ? (uint64_t)(bytes / HOST_BW) : 0) : dram;
		const uint64_t work = cpu > over + host ? cpu - over - host : 0;
		if (big) {
			n.mem_ns += sleep ? dram : std::min(wall, dram);
			n.big_ops++;
			n.big_cpu_ns += cpu;
		}
		if (sleep)
			due += over + dram + work;
		add((uint64_t)(ops * work));
		n.pad_ops_ns += (uint64_t)(ops * work);
	}
	mark = thread_cpu_ns();
}
