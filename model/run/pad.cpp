#include "model/run/pad.h"

#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/prctl.h>
#include <time.h>
#include <vector>

#include "device/clock.h"
#include "ggml-cpu.h"
#include "model/step/graph.h"

using namespace device;

namespace model {

CpuPad::CpuPad(const Weights &w)
{
	for (const auto &[name, t] : w.index)
		weights.insert(t);
	mapped = w.mapped > 0;
	ggml_init_params ip = { ggml_graph_overhead_custom(1, false), nullptr, true };
	one_ctx = ggml_init(ip);
	one = ggml_new_graph_custom(one_ctx, 1, false);
}

CpuPad::~CpuPad() { ggml_free(one_ctx); }

void CpuPad::add(uint64_t ns)
{
	due += ns;
	n.pad_ns += ns;
}

void CpuPad::marks()
{
	mark = thread_instructions();
	cpu_mark = thread_cpu_ns();
	marked = true;
}

void CpuPad::resume()
{
	due = start = device_ns();
	waits = 0;
	if (core())
		core()->low_from(start);
	marks();
}

void CpuPad::begin() { cache.clear(); }

void CpuPad::point()
{
	const uint64_t i = thread_instructions(), c = thread_cpu_ns();
	if (on() && marked && i > mark) {
		if (samples) {
			samples->sw.n++;
			samples->sw.cpu += c > cpu_mark ? c - cpu_mark : 0;
			samples->sw.instr += i - mark;
		} else {
			const uint64_t host = (uint64_t)(op_costs.sw * (double)(i - mark));
			due += host;  // the work itself, at what its instructions cost the host
			add((uint64_t)(dev.sw * (double)host));
		}
	}
	marks();
}

void CpuPad::storage(uint64_t ops, uint64_t bytes, uint64_t host_ns)
{
	const uint64_t now = thread_cpu_ns();
	if (marked && now > cpu_mark)
		n.storage_cpu_ns += now - cpu_mark;
	marks();
	const uint64_t ns = dev.storage.ns(ops, bytes);
	n.storage_ops += ops;
	n.storage_bytes += bytes;
	n.storage_ns += ns;
	if (!dev.storage.on())
		return;
	if (!shared)
		throw std::logic_error("CpuPad: the device's storage is emulated, and no device given to read it on");
	if (on()) {  // the device's time, in the storage's turn; the host's own went by meanwhile
		const uint64_t before = due;
		due = std::max(due, shared->storage_wait(protocol::StorageTier::step, due, ns));
		waits += due - before;
	} else {
		shared->storage_wait(protocol::StorageTier::step, device_ns(), ns > host_ns ? ns - host_ns : 0);
		marks();
	}
}

std::shared_ptr<device::SharedDevice::StorageEnd> CpuPad::storage_ahead(uint64_t ops, uint64_t bytes, uint64_t host_ns)
{
	const uint64_t now = thread_cpu_ns();
	if (marked && now > cpu_mark)
		n.storage_cpu_ns += now - cpu_mark;
	marks();
	const uint64_t ns = dev.storage.ns(ops, bytes);
	n.storage_ops += ops;
	n.storage_bytes += bytes;
	n.storage_ns += ns;
	n.ahead_ops += ops;
	if (!dev.storage.on())
		return nullptr;
	if (!shared)
		throw std::logic_error("CpuPad: the device's storage is emulated, and no device given to read it on");
	// from where the device's work is, its compute going on; or from when the host began reading it, host_ns ago
	return shared->storage_ahead(protocol::StorageTier::step, on() ? due : device_ns() - host_ns, ns);
}

void CpuPad::wait_storage(const std::shared_ptr<device::SharedDevice::StorageEnd> &read)
{
	const uint64_t asked = device_ns();
	const uint64_t ready = read ? shared->storage_end(*read) : 0;
	if (on()) {
		if (ready > due) {
			n.storage_wait_ns += ready - due;
			waits += ready - due;
			due = ready;
		}
		return;
	}
	n.storage_wait_ns += ready > asked ? ready - asked : 0;
	marks();
}

void CpuPad::work(uint64_t bytes)
{
	const uint64_t i = thread_instructions(), c = thread_cpu_ns();
	if (on() && marked && i > mark) {
		const uint64_t cpu = c > cpu_mark ? c - cpu_mark : 0;
		if (samples) {
			samples->sw.n++;
			samples->sw.cpu += cpu;
			samples->sw.instr += i - mark;
		} else {
			const uint64_t host = (uint64_t)(op_costs.sw * (double)(i - mark));
			cache.cap = dev.cache;
			cache.fill(bytes);
			if (bytes) {
				n.cold_ops++;
				n.cold_bytes += bytes;
			}
			charge(cpu, host + (uint64_t)(dev.sw * (double)host), 0, bytes);
		}
	}
	marks();
}

uint64_t CpuPad::settle()
{
	if (!on())
		return 0;
	static thread_local bool slack = false;
	if (!slack) {  // wake when asked, not up to 50 us later
		prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
		slack = true;
	}
	// when the work is done: with the core, its compute since start (the storage's waits put after it) pushed back
	// by the high work charged meanwhile; looked at again once woken, as more may have been charged since
	auto done = [&] { return core() && start ? core()->low_end(start, due - start - waits) + waits : due; };
	const uint64_t now = device_ns();
	uint64_t until = done();
	for (;;) {
		const uint64_t t = device_ns();
		if (until > t && settle_spin) {
			while (device_ns() < until) {
			}
		} else if (until > t) {
			const uint64_t h = host_at(until);  // the deadline on the host's clock, which the kernel keeps
			timespec ts = { (time_t)(h / 1000000000ull), (long)(h % 1000000000ull) };
			while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
			}
		}
		const uint64_t again = done();
		if (again <= until)
			break;
		until = again;
	}
	const uint64_t woke = device_ns();
	if (woke > now)
		n.slept_ns += std::min(woke, std::max(until, now)) - now;
	if (woke > until)
		n.late_ns += woke - until;
	due = start = woke;
	waits = 0;
	if (core())
		core()->low_none();
	marks();
	return woke - now;
}

std::vector<const ggml_tensor *> CpuPad::products() const
{
	std::vector<const ggml_tensor *> v;
	for (const ggml_tensor *w : weights)
		if (w->data && !ggml_is_transposed(w))
			v.push_back(w);
	std::sort(v.begin(), v.end(),
		[](const ggml_tensor *a, const ggml_tensor *b) { return strcmp(a->name, b->name) < 0; });
	return v;
}

std::string CpuPad::calibrate(ggml_backend_t be, int cols, int n_used, const std::function<bool()> &stop)
{
	costs = {};
	if (!on())
		return "";
	SiblingLoad sib;
	sib.start();
	costs = MatmulCosts::measure(be, products(), cols, n_used, stop);
	marks();
	return sib.line();
}

std::string CpuPad::use(const OpCosts &table, int cols)
{
	op_costs = table;
	marks();
	if (!on())
		return "";
	if (!thread_counters().counts_instructions())
		return "the host counts no instructions of this thread (kernel.perf_event_paranoid above 2), by which the ops "
		       "are charged";
	if (table.cols < cols)
		return "steps of up to " + std::to_string(cols) + " tokens, the ops' costs up to " +
			std::to_string(table.cols);
	return "";
}

std::string CpuPad::use(const MatmulCosts &table, int cols, int n_used)
{
	costs = table;
	marks();
	if (!on())
		return "";
	if (table.cols < cols || table.n_used < n_used)
		return "steps of up to " + std::to_string(cols) + " tokens choosing " + std::to_string(n_used) +
			" experts each, the table up to " + std::to_string(table.cols) + " and " +
			std::to_string(table.n_used);
	for (const ggml_tensor *w : products())
		if (!costs.find(w))
			return std::string(w->name) + ", " + ggml_type_name(w->type) + " " + buft_of(w) + " (rows of " +
				std::to_string(w->ne[0]) + ")" + (w->ne[2] > 1 ? " experts" : "");
	return "";
}

// A product reading weights: the device's factor times what the host's calibrated costs say it takes, its
// weights' bytes and a product beyond them, at the columns multiplied (of experts, each chosen expert's
// bytes at the tokens chosen for it, and the product beyond them at its shape: the tokens, the experts each
// chooses, the input a row a token or a row a chosen expert); bytes: the weights read
uint64_t CpuPad::product_compute(const ggml_tensor *t, uint64_t *bytes) const
{
	const ggml_tensor *w = t->src[0], *x = t->src[1];
	const MatmulCosts::Kind *k = costs.find(w);
	if (!k)
		throw std::runtime_error(std::format(
			"a product with weights {} of a kind not calibrated ({})", w->name, ggml_type_name(w->type)));
	const double f = 1 + dev.ops;
	if (t->op == GGML_OP_MUL_MAT_ID) {
		const ggml_tensor *ids = t->src[2];
		std::vector<int64_t> cols(w->ne[2], 0);
		for (int64_t j = 0; j < ids->ne[1]; j++)
			for (int64_t i = 0; i < ids->ne[0]; i++) {
				const int32_t e =
					*(const int32_t *)((const char *)ids->data + j * ids->nb[1] + i * ids->nb[0]);
				if (e >= 0 && e < w->ne[2])
					cols[e]++;
			}
		const uint64_t per = ggml_nbytes(w) / w->ne[2];
		double ns = 0;
		*bytes = 0;
		for (int64_t c : cols)
			if (c) {
				ns += per * costs.at(*k, c);
				*bytes += per;
			}
		if (x->ne[1] != 1 && x->ne[1] != ids->ne[0])
			throw std::runtime_error(std::format(
				"a product of experts {} with an input of {} rows a token, {} experts chosen: not a shape "
				"measured",
				w->name, x->ne[1], ids->ne[0]));
		return (uint64_t)(f * (ns + costs.fixed_id(*k, x->ne[1] != 1, ids->ne[0], ids->ne[1])));
	}
	// each of x's matrices by the weights' (one, or one for each)
	const uint64_t per = ggml_nbytes(w) / (w->ne[2] * w->ne[3]);
	*bytes = ggml_nbytes(w);
	return (uint64_t)(f * (double)(x->ne[2] * x->ne[3]) * costs.ns(*k, per, x->ne[1]));
}

static int64_t id_at(const ggml_tensor *ids, int64_t i0, int64_t i1, int64_t i2)
{
	const char *p = (const char *)ids->data + i0 * ids->nb[0] + i1 * ids->nb[1] + i2 * ids->nb[2];
	return ids->type == GGML_TYPE_I64 ? *(const int64_t *)p : *(const int32_t *)p;
}

// What an op reads and then writes, by address, each range touched in the cache in turn: bytes, all of them;
// returns those not in the cache. Of a table (GET_ROWS) it reads the rows asked for, of a cache (SET_ROWS) it
// writes the rows given, of experts (MUL_MAT_ID with weights) it reads the experts chosen.
uint64_t CpuPad::cold_of(const ggml_tensor *t, uint64_t *bytes)
{
	uint64_t cold = 0;
	*bytes = 0;
	auto touch = [&](const void *p, size_t nb) {
		cold += cache.touch((uintptr_t)p, (uintptr_t)p + nb);
		*bytes += nb;
	};
	auto whole = [&](const ggml_tensor *x) { touch(x->data, ggml_nbytes(x)); };
	const ggml_tensor *a = t->src[0];
	if (t->op == GGML_OP_GET_ROWS) {
		const ggml_tensor *ids = t->src[1];
		for (int64_t i2 = 0; i2 < ids->ne[2]; i2++)
			for (int64_t i1 = 0; i1 < ids->ne[1]; i1++)
				for (int64_t i0 = 0; i0 < ids->ne[0]; i0++)
					touch((const char *)a->data + id_at(ids, i0, i1, i2) * a->nb[1] +
							i1 * a->nb[2] + i2 * a->nb[3],
						ggml_row_size(a->type, a->ne[0]));
		whole(ids);
		whole(t);
		return cold;
	}
	if (t->op == GGML_OP_SET_ROWS) {  // the rows, their places, the tensor they are written into
		const ggml_tensor *ids = t->src[1], *into = t->src[2];
		whole(a);
		whole(ids);
		for (int64_t i3 = 0; i3 < a->ne[3]; i3++)
			for (int64_t i2 = 0; i2 < a->ne[2]; i2++)
				for (int64_t i1 = 0; i1 < a->ne[1]; i1++)
					touch((const char *)into->data +
							id_at(ids, i1, i2 % ids->ne[1], i3 % ids->ne[2]) * into->nb[1] +
							i2 * into->nb[2] + i3 * into->nb[3],
						ggml_row_size(into->type, into->ne[0]));
		return cold;
	}
	for (int k = 0; k < GGML_MAX_SRC && t->src[k]; k++) {
		const ggml_tensor *s = t->src[k];
		if (k == 0 && t->op == GGML_OP_MUL_MAT_ID && weights.count(s)) {
			const ggml_tensor *ids = t->src[2];
			std::vector<bool> used(s->ne[2], false);
			for (int64_t j = 0; j < ids->ne[1]; j++)
				for (int64_t i = 0; i < ids->ne[0]; i++) {
					const int64_t e = id_at(ids, i, j, 0);
					if (e >= 0 && e < s->ne[2] && !used[e]) {
						used[e] = true;
						touch((const char *)s->data + e * s->nb[2], s->nb[2]);
					}
				}
		} else
			whole(s);
	}
	whole(t);
	return cold;
}

uint64_t CpuPad::charge(uint64_t host, uint64_t compute, uint64_t over, uint64_t cold)
{
	const uint64_t mem = dev.gbs > 0 ? (uint64_t)(cold / dev.gbs) : 0;
	due += roofline(compute, over, cold, dev.gbs);
	const uint64_t pad = compute > host ? compute - host : 0;
	n.pad_ns += pad;
	n.mem_ns += mem;
	if (mem > compute)
		n.bound_ns += mem - compute;
	return pad;
}

void CpuPad::compute(ggml_backend_t be, ggml_cgraph *gf, int T, const std::function<void()> &between)
{
	if (!on()) {
		if (between)
			ggml_backend_cpu_set_abort_callback(be, [](void *b) {
				(*(const std::function<void()> *)b)();
				return false;
			}, (void *)&between);
		const ggml_status st = ggml_backend_graph_compute(be, gf);
		if (between)
			ggml_backend_cpu_set_abort_callback(be, nullptr, nullptr);
		if (st != GGML_STATUS_SUCCESS)
			throw std::runtime_error("compute failed");
		return;
	}
	if (mapped)
		throw std::runtime_error(
			"a graph reads weights in a file mapping: its page faults, the kernel reading the file, would be "
			"padded as compute (the CPU is emulated: the weights in the node's own memory)");
	cache.cap = dev.cache;
	// op by op, the same ops in the same order: the same numbers. Running one op alone costs some CPU
	// beyond the op (the table's, the least seen on ops that do nothing), which is not padded.
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		if (between && i > 0)
			between();
		ggml_tensor *t = ggml_graph_node(gf, i);
		ggml_graph_clear(one);
		ggml_graph_add_node(one, t);
		const uint64_t m0 = trace && meter ? meter() : 0, due0 = due;
		const uint64_t i0 = thread_instructions();
		const uint64_t w0 = device_ns(), c0 = thread_cpu_ns();
		if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
			throw std::runtime_error("compute failed");
		const uint64_t cpu = thread_cpu_ns() - c0;
		const uint64_t wall = device_ns() - w0;
		const uint64_t instr = thread_instructions() - i0;
		OpTrace *op = nullptr;
		if (trace) {
			trace->push_back(
				{ t->op, t->name, false, 0, 0, cpu, wall, 0, 0, 0, meter ? meter() - m0 : 0, instr });
			op = &trace->back();
		}
		const bool empty = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
			t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;  // no work, only metadata
		const bool product =
			(t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && weights.count(t->src[0]);
		if (samples) {  // measured, not charged
			if (empty)
				samples->over = std::min(samples->over, instr);
			else if (!product) {
				OpSamples::Sum &s = samples->ops[{ OpCosts::kind_of(t), T }];
				s.n++;
				s.cpu += cpu;
				s.instr += instr;
			}
			continue;
		}
		if (empty) {
			due += costs.over;
			if (op)
				op->device = due - due0;
			continue;
		}
		uint64_t bytes = 0;
		const uint64_t cold = cold_of(t, &bytes);
		if (cold) {
			n.cold_ops++;
			n.cold_bytes += cold;
		}
		const uint64_t over = costs.over;
		uint64_t compute;
		if (product) {
			// calibrated: its host CPU, which carries how fast the host's memory gave it its weights, is
			// not used
			compute = product_compute(t, &bytes);
			n.mm_bytes += bytes;
		} else {
			// by its instructions: its host CPU, more when the host is busy, is not used either
			const double host = op_costs.at(OpCosts::kind_of(t), T) *
				(double)(instr > op_costs.over ? instr - op_costs.over : 0);
			compute = (uint64_t)(host + dev.ops * host);
		}
		n.pad_ops_ns += charge(cpu > over ? cpu - over : 0, compute, over, cold);
		if (op) {
			op->product = product;
			op->bytes = bytes;
			op->cold = cold;
			op->over = over;
			op->compute = compute;
			op->device = due - due0;
		}
	}
	marks();
}

}  // namespace model
