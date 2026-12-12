#include "model/pad.h"

#include <algorithm>
#include <sys/prctl.h>
#include <time.h>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "ggml-cpu.h"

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
	mapped = w.mapped > 0;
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
	if (dev.sleep)
		due += ns;
	else
		spin_ns(ns);
	n.pad_ns += ns;
}

void CpuPad::resume()
{
	if (dev.sleep)
		due = mono_ns();
	mark = thread_cpu_ns();
}

void CpuPad::point()
{
	const uint64_t now = thread_cpu_ns();
	if (dev.sw > 0 && mark && now > mark) {
		if (dev.sleep)
			due += now - mark;	// the work itself, which slept is not on the wall clock
		add((uint64_t)(dev.sw * (now - mark)));
	}
	mark = thread_cpu_ns();
}

void CpuPad::storage(uint64_t ops, uint64_t bytes, uint64_t host_ns)
{
	const uint64_t now = thread_cpu_ns();
	if (mark && now > mark)
		n.storage_cpu_ns += now - mark;
	mark = now;
	const uint64_t ns = dev.storage.ns(ops, bytes);
	n.storage_ops += ops;
	n.storage_bytes += bytes;
	n.storage_ns += ns;
	if (dev.sleep && on())
		due += ns;			// the device's time; the host's own went by meanwhile
	else if (ns > host_ns && on())
		spin_ns(ns - host_ns);
	else if (ns > host_ns)
		sleep_ns(ns - host_ns);
	if (!dev.sleep || !on())
		mark = thread_cpu_ns();		// not the spinning's
}

void CpuPad::work(uint64_t bytes)
{
	const uint64_t now = thread_cpu_ns();
	if (on() && mark && now > mark) {
		const uint64_t cpu = now - mark;
		const bool big = bytes > dev.cache && dev.gbs > 0;
		if (big) {
			n.big_ops++;
			n.big_cpu_ns += cpu;
		}
		if (dev.sleep)
			slept(cpu, 0, big ? bytes : 0, dev.sw);
		else
			spun(cpu, cpu, 0, bytes, dev.sw);
	}
	mark = thread_cpu_ns();
}

uint64_t CpuPad::settle()
{
	if (!dev.sleep || !on())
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

// One rule for every op and every piece of work outside a graph: on the device it takes as long as its slowest
// resource. The host overlaps an op's compute and its memory reads as the device does, so its CPU time is
// already the longer of the two on the host; the host's own memory time is no more than the bytes at its
// bandwidth, which times the factor is under the device's time for them whenever the host gives a thread more
// than factor x the device's bandwidth (9 GB/s for duo256m; about 40 measured), so it is not taken off.
uint64_t CpuPad::roofline(uint64_t cpu, uint64_t over, uint64_t cold, double factor, double gbs)
{
	const uint64_t work = cpu > over ? cpu - over : 0;
	const uint64_t compute = work + (uint64_t)(factor * work);
	const uint64_t mem = gbs > 0 ? (uint64_t)(cold / gbs) : 0;
	return over + std::max(compute, mem);
}

uint64_t CpuPad::slept(uint64_t cpu, uint64_t over, uint64_t cold, double factor)
{
	const uint64_t work = cpu > over ? cpu - over : 0;
	const uint64_t pad = (uint64_t)(factor * work);
	const uint64_t mem = dev.gbs > 0 ? (uint64_t)(cold / dev.gbs) : 0;
	const uint64_t device = roofline(cpu, over, cold, factor, dev.gbs);
	due += device;
	n.pad_ns += pad;
	n.mem_ns += mem;
	if (mem > work + pad)
		n.bound_ns += mem - work - pad;
	return pad;
}

// Spun: an op's data beyond a core's cache (a DeltaNet state on a node with all its heads) takes the cap's time,
// in its CPU; the rest of its CPU is padded
uint64_t CpuPad::spun(uint64_t cpu, uint64_t wall, uint64_t over, uint64_t bytes, double factor)
{
	const bool big = bytes > dev.cache && dev.gbs > 0;
	const uint64_t dram = big ? (uint64_t)(bytes / dev.gbs) : 0;
	const uint64_t work = cpu > over + dram ? cpu - over - dram : 0;
	if (big)
		n.mem_ns += std::min(wall, dram);
	const uint64_t pad = (uint64_t)(factor * work);
	add(pad);
	return pad;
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
	if (mapped)
		die("a graph reads weights in a file mapping: its page faults, the kernel reading the file, would be "
		    "padded as compute (the CPU is emulated: the weights in the node's own memory)");
	// op by op, the same ops in the same order: the same numbers. Running one op alone costs some CPU
	// beyond the op (the least seen on ops that do nothing), which is not padded.
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		if (between && i > 0 && between->wanted())
			between->give();
		ggml_tensor *t = ggml_graph_node(gf, i);
		ggml_graph_clear(one);
		ggml_graph_add_node(one, t);
		const uint64_t m0 = trace && meter ? meter() : 0, due0 = due, pad0 = n.pad_ns;
		const uint64_t w0 = mono_ns(), c0 = thread_cpu_ns();
		if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
			die("compute failed");
		const uint64_t cpu = thread_cpu_ns() - c0;
		const uint64_t wall = mono_ns() - w0;
		OpTrace *op = nullptr;
		if (trace) {
			trace->push_back({ t->op, t->name, false, false, 0, cpu, wall, 0, 0, meter ? meter() - m0 : 0 });
			op = &trace->back();
		}
		// the device's time charged for the op, once charged: slept, how much later its work is due;
		// spun, its wall clock and the padding spun
		auto charged = [&] { return dev.sleep ? due - due0 : wall + (n.pad_ns - pad0); };
		const bool empty = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
				   t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;	// no work, only metadata
		if (empty) {
			op_overhead = std::min(op_overhead, cpu);
			if (dev.sleep)
				due += cpu;
			if (op)
				op->device = charged();
			continue;
		}
		const uint64_t over = std::min(cpu, op_overhead == UINT64_MAX ? 0 : op_overhead);
		if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && weights.count(t->src[0])) {
			// its weights, read from memory every step: slept, as every op (the roofline); spun, the
			// bandwidth cap stands for the device's, its CPU not padded
			const uint64_t bytes = weight_bytes(t);
			if (dev.sleep) {
				n.mm_bytes += bytes;
				n.pad_ops_ns += slept(cpu, over, bytes, dev.ops);
			} else
				n.mem_ns += wall;
			if (op) {
				op->product = true;
				op->bytes = bytes;
				op->big = true;
				op->over = dev.sleep ? over : 0;
				op->device = charged();
			}
			continue;
		}
		const size_t bytes = touched(t);
		const bool big = bytes > dev.cache && dev.gbs > 0;
		if (big) {
			n.big_ops++;
			n.big_cpu_ns += cpu;
		}
		n.pad_ops_ns += dev.sleep ? slept(cpu, over, big ? bytes : 0, dev.ops) : spun(cpu, wall, over, bytes, dev.ops);
		if (op) {
			op->bytes = bytes;
			op->big = big;
			op->over = over;
			op->device = charged();
		}
	}
	mark = thread_cpu_ns();
}
