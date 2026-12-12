#include "model/pad.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sys/prctl.h>
#include <time.h>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "ggml-cpu.h"

uint64_t Cache::touch(uintptr_t lo, uintptr_t hi)
{
	if (hi <= lo)
		return 0;
	// the ranges held that overlap [lo, hi): what of it is in the cache; they and it become one range
	uint64_t held = 0;
	uintptr_t a = lo, b = hi;
	auto it = at.upper_bound(lo);
	if (it != at.begin())
		--it;
	while (it != at.end() && it->first < hi) {
		const Range r = *it->second;
		if (r.hi <= lo) {
			++it;
			continue;
		}
		held += std::min(r.hi, hi) - std::max(r.lo, lo);
		a = std::min(a, r.lo);
		b = std::max(b, r.hi);
		size -= r.hi - r.lo;
		lru.erase(it->second);
		it = at.erase(it);
	}
	const uint64_t cold = (hi - lo) - held;
	if (b - a > cap) {		// it streams through the cache
		clear();
		return cold;
	}
	lru.push_front({ a, b });
	at[a] = lru.begin();
	size += b - a;
	evict(cap);
	return cold;
}

void Cache::fill(uint64_t bytes)
{
	evict(bytes >= cap ? 0 : cap - bytes);
}

void Cache::evict(size_t keep)
{
	while (size > keep) {
		const Range r = lru.back();
		at.erase(r.lo);
		size -= r.hi - r.lo;
		lru.pop_back();
	}
}

void Cache::clear()
{
	lru.clear();
	at.clear();
	size = 0;
}

const ProductCosts::Kind *ProductCosts::find(const ggml_tensor *w) const
{
	const ggml_backend_buffer_type_t buft = w->buffer ? ggml_backend_buffer_get_type(w->buffer) : nullptr;
	for (const Kind &k : kinds)
		if (k.type == (int)w->type && k.buft == buft && k.k == w->ne[0] && k.experts == (w->ne[2] > 1))
			return &k;
	return nullptr;
}

// v[n - 1] for n columns; past v, its last step carried on (one entry: as many times as columns)
static double carried(const std::vector<double> &v, int64_t n)
{
	const int64_t m = (int64_t)v.size();
	if (m == 0)
		return 0;
	if (n <= m)
		return v[std::max<int64_t>(n, 1) - 1];
	if (m == 1)
		return v[0] * n;
	return v[m - 1] + std::max(0.0, v[m - 1] - v[m - 2]) * (n - m);
}

double ProductCosts::at(const Kind &k, int64_t n)
{
	return carried(k.by_cols, n);
}

double ProductCosts::fixed_at(const Kind &k, int64_t n)
{
	return carried(k.fixed, n);
}

std::string ProductCosts::str() const
{
	std::string s;
	char buf[64];
	for (const Kind &k : kinds) {
		snprintf(buf, sizeof(buf), "%s%s %s (rows of %lld):", s.empty() ? "" : "; ", ggml_type_name((ggml_type)k.type),
			 k.buft ? ggml_backend_buft_name(k.buft) : "plain", (long long)k.k);
		s += buf;
		if (k.experts)
			s += " experts";
		for (double c : k.by_cols) {
			snprintf(buf, sizeof(buf), " %.1f", c * 1000);
			s += buf;
		}
		s += " |";
		for (double f : k.fixed) {
			snprintf(buf, sizeof(buf), " %.2f", f / 1e3);
			s += buf;
		}
	}
	snprintf(buf, sizeof(buf), "; an op alone %.2f us", over / 1e3);
	return "ps a byte of weights | us a product beyond them, by columns from 1: " + s + buf;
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
	due += ns;
	n.pad_ns += ns;
}

void CpuPad::resume()
{
	due = mono_ns();
	mark = thread_cpu_ns();
}

void CpuPad::begin()
{
	cache.clear();
}

void CpuPad::point()
{
	const uint64_t now = thread_cpu_ns();
	if (on() && mark && now > mark) {
		due += now - mark;	// the work itself, which is not on the wall clock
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
	if (on())
		due += ns;			// the device's time; the host's own went by meanwhile
	else {
		if (ns > host_ns)
			sleep_ns(ns - host_ns);
		mark = thread_cpu_ns();
	}
}

void CpuPad::work(uint64_t bytes)
{
	const uint64_t now = thread_cpu_ns();
	if (on() && mark && now > mark) {
		const uint64_t cpu = now - mark;
		cache.cap = dev.cache;
		cache.fill(bytes);
		if (bytes) {
			n.cold_ops++;
			n.cold_bytes += bytes;
		}
		charge(cpu, cpu + (uint64_t)(dev.sw * cpu), 0, bytes);
	}
	mark = thread_cpu_ns();
}

uint64_t CpuPad::settle()
{
	if (!on())
		return 0;
	static thread_local bool slack = false;
	if (!slack) {			// wake when asked, not up to 50 us later
		prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
		slack = true;
	}
	const uint64_t now = mono_ns();
	if (due > now && settle_spin) {
		while (mono_ns() < due) {
		}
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

uint64_t CpuPad::run_one(ggml_backend_t be, ggml_tensor *t)
{
	ggml_graph_clear(one);
	ggml_graph_add_node(one, t);
	t->flags |= GGML_TENSOR_FLAG_COMPUTE;	// as building a graph marks its nodes
	const uint64_t c0 = thread_cpu_ns();
	if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
		die("compute failed");
	return thread_cpu_ns() - c0;
}

// A product's compute is measured with its weights in a core's cache, so that it is what the host computes and
// not how fast the host's memory gives it the weights: that is the device's memory's to say (the roofline),
// and on the host it changes with what else runs (nodes streaming weights at once, a sibling thread, the
// clock). Two slices of the weights, multiplied by each number of columns, the least CPU of eight runs each:
// a byte costs the difference over the difference in bytes, and a product what the smaller slice took
// beyond its bytes and running an op alone (making its columns ready to multiply, which depends on the row
// length: a kind's weights are of one). Experts are measured as MUL_MAT_ID multiplies them: the columns all
// of the first expert, which reads only its own rows.
void CpuPad::calibrate(ggml_backend_t be, int cols)
{
	costs = {};
	if (!on())
		return;
	cols = std::max(1, cols);
	// a kind's weights measured: its largest matrix (by name, of equals), its first rows
	std::vector<const ggml_tensor *> rep;
	auto bigger = [](const ggml_tensor *a, const ggml_tensor *b) {
		const size_t x = ggml_nbytes(a) / (a->ne[2] * a->ne[3]), y = ggml_nbytes(b) / (b->ne[2] * b->ne[3]);
		return x != y ? x > y : strcmp(a->name, b->name) < 0;
	};
	for (const ggml_tensor *w : weights) {
		if (ggml_n_dims(w) < 2 || !w->data || ggml_is_transposed(w))
			continue;
		const ggml_backend_buffer_type_t buft = w->buffer ? ggml_backend_buffer_get_type(w->buffer) : nullptr;
		const bool experts = w->ne[2] > 1;
		auto k = std::find_if(costs.kinds.begin(), costs.kinds.end(), [&](const ProductCosts::Kind &k) {
			return k.type == (int)w->type && k.buft == buft && k.k == w->ne[0] && k.experts == experts;
		});
		if (k == costs.kinds.end()) {
			costs.kinds.push_back({ (int)w->type, buft, w->ne[0], experts, {}, {} });
			rep.push_back(w);
		} else if (bigger(w, rep[k - costs.kinds.begin()]))
			rep[k - costs.kinds.begin()] = w;
	}
	ggml_init_params ip = { ggml_tensor_overhead() * (8 + 4 * (size_t)cols), nullptr, true };
	for (size_t i = 0; i < costs.kinds.size(); i++) {
		ProductCosts::Kind &k = costs.kinds[i];
		ggml_tensor *w = const_cast<ggml_tensor *>(rep[i]);
		const int64_t K = w->ne[0];
		auto rows = [&](size_t bytes) {		// whole groups of 8 (repacking interleaves 8 rows)
			const int64_t r = std::max<int64_t>(8, (int64_t)(bytes / w->nb[1]) / 8 * 8);
			return std::min(r, w->ne[1] / 8 * 8 > 0 ? w->ne[1] / 8 * 8 : w->ne[1]);
		};
		int64_t r1 = rows(128 << 10);
		const int64_t r2 = rows(512 << 10);
		if (r1 >= r2)
			r1 = 0;			// too few rows for two slices: the one, less an op alone
		ggml_context *cv = ggml_init(ip), *ca = ggml_init(ip);	// views; what is allocated
		auto slice = [&](int64_t r) {		// the first r rows (of every expert)
			return k.experts ? ggml_view_3d(cv, w, K, r, w->ne[2], w->nb[1], w->nb[2], 0)
					 : ggml_view_2d(cv, w, K, r, w->nb[1], 0);
		};
		ggml_tensor *v1 = r1 ? slice(r1) : nullptr;
		ggml_tensor *v2 = slice(r2);
		ggml_tensor *x = ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, cols);
		ggml_tensor *ids = ggml_new_tensor_2d(ca, GGML_TYPE_I32, 1, cols);	// every column the first expert's
		ggml_tensor *none = ggml_reshape_1d(cv, x, K * cols);	// an op that does nothing
		std::vector<ggml_tensor *> y1(cols, nullptr), y2(cols);
		for (int c = 1; c <= cols; c++) {
			auto product = [&](ggml_tensor *v) {
				if (!k.experts)
					return ggml_mul_mat(ca, v, ggml_view_2d(cv, x, K, c, x->nb[1], 0));
				return ggml_mul_mat_id(ca, v, ggml_view_3d(cv, x, K, 1, c, x->nb[1], x->nb[1], 0),
						       ggml_view_2d(cv, ids, 1, c, ids->nb[1], 0));
			};
			if (v1)
				y1[c - 1] = product(v1);
			y2[c - 1] = product(v2);
		}
		ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ca, be);
		if (!buf)
			die("calibrating the products: no memory");
		for (ggml_tensor *t = ggml_get_first_tensor(cv); t; t = ggml_get_next_tensor(cv, t))
			if (!t->buffer && t->view_src->buffer && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS)
				die("calibrating the products: a view of %s", w->name);
		std::vector<float> xs((size_t)K * cols);
		uint32_t s = 1;
		for (float &v : xs) {
			s = s * 1664525u + 1013904223u;
			v = ((s >> 8) / 16777216.0f - 0.5f) * 0.2f;
		}
		ggml_backend_tensor_set(x, xs.data(), 0, ggml_nbytes(x));
		const std::vector<int32_t> first(cols, 0);
		ggml_backend_tensor_set(ids, first.data(), 0, ggml_nbytes(ids));
		if (i == 0) {
			costs.over = UINT64_MAX;
			for (int j = 0; j < 64; j++)
				costs.over = std::min(costs.over, run_one(be, none));
		}
		const double b1 = v1 ? (double)r1 * w->nb[1] : 0, b2 = (double)r2 * w->nb[1];	// what it reads
		for (int c = 1; c <= cols; c++) {
			uint64_t m1 = UINT64_MAX, m2 = UINT64_MAX;
			for (int j = 0; j < 8; j++) {
				if (v1)
					m1 = std::min(m1, run_one(be, y1[c - 1]));
				m2 = std::min(m2, run_one(be, y2[c - 1]));
			}
			if (!v1)
				m1 = costs.over;
			const double a = m2 > m1 ? (m2 - m1) / (b2 - b1) : 0;
			k.by_cols.push_back(a);
			k.fixed.push_back(v1 ? std::max(0.0, (double)m1 - (double)costs.over - a * b1) : 0);
		}
		ggml_backend_buffer_free(buf);
		ggml_free(cv);
		ggml_free(ca);
	}
	mark = thread_cpu_ns();
}

// A product reading weights: the device's factor times what the host's calibrated costs say it takes, its
// weights' bytes and a product beyond them, at the columns multiplied (of experts, each chosen expert's
// bytes at the tokens chosen for it, and the product beyond them at as many columns as its input has rows,
// each made ready once); bytes: the weights read
uint64_t CpuPad::product_compute(const ggml_tensor *t, uint64_t *bytes) const
{
	const ggml_tensor *w = t->src[0], *x = t->src[1];
	const ProductCosts::Kind *k = costs.find(w);
	if (!k)
		die("a product with weights %s of a kind not calibrated (%s)", w->name, ggml_type_name(w->type));
	const double f = 1 + dev.ops;
	if (t->op == GGML_OP_MUL_MAT_ID) {
		const ggml_tensor *ids = t->src[2];
		std::vector<int64_t> cols(w->ne[2], 0);
		for (int64_t j = 0; j < ids->ne[1]; j++)
			for (int64_t i = 0; i < ids->ne[0]; i++) {
				const int32_t e = *(const int32_t *)((const char *)ids->data + j * ids->nb[1] + i * ids->nb[0]);
				if (e >= 0 && e < w->ne[2])
					cols[e]++;
			}
		const uint64_t per = ggml_nbytes(w) / w->ne[2];
		double ns = 0;
		*bytes = 0;
		for (int64_t c : cols)
			if (c) {
				ns += per * ProductCosts::at(*k, c);
				*bytes += per;
			}
		return (uint64_t)(f * (ns + ProductCosts::fixed_at(*k, x->ne[1] * x->ne[2])));
	}
	// each of x's matrices by the weights' (one, or one for each)
	const uint64_t per = ggml_nbytes(w) / (w->ne[2] * w->ne[3]);
	*bytes = ggml_nbytes(w);
	return (uint64_t)(f * (double)(x->ne[2] * x->ne[3]) * ProductCosts::ns(*k, per, x->ne[1]));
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
					touch((const char *)a->data + id_at(ids, i0, i1, i2) * a->nb[1] + i1 * a->nb[2] +
						      i2 * a->nb[3], ggml_row_size(a->type, a->ne[0]));
		whole(ids);
		whole(t);
		return cold;
	}
	if (t->op == GGML_OP_SET_ROWS) {
		const ggml_tensor *src = t->src[1], *ids = t->src[2];
		whole(src);
		whole(ids);
		for (int64_t i3 = 0; i3 < src->ne[3]; i3++)
			for (int64_t i2 = 0; i2 < src->ne[2]; i2++)
				for (int64_t i1 = 0; i1 < src->ne[1]; i1++)
					touch((const char *)a->data + id_at(ids, i1, i2 % ids->ne[1], i3 % ids->ne[2]) * a->nb[1] +
						      i2 * a->nb[2] + i3 * a->nb[3], ggml_row_size(a->type, a->ne[0]));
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

// One rule for every op and every piece of work outside a graph: on the device it takes as long as its slowest
// resource
uint64_t CpuPad::roofline(uint64_t compute, uint64_t over, uint64_t cold, double gbs)
{
	const uint64_t mem = gbs > 0 ? (uint64_t)(cold / gbs) : 0;
	return over + std::max(compute, mem);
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
	cache.cap = dev.cache;
	// op by op, the same ops in the same order: the same numbers. Running one op alone costs some CPU
	// beyond the op (the least seen on ops that do nothing), which is not padded.
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		if (between && i > 0 && between->wanted())
			between->give();
		ggml_tensor *t = ggml_graph_node(gf, i);
		ggml_graph_clear(one);
		ggml_graph_add_node(one, t);
		const uint64_t m0 = trace && meter ? meter() : 0, due0 = due;
		const uint64_t w0 = mono_ns(), c0 = thread_cpu_ns();
		if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
			die("compute failed");
		const uint64_t cpu = thread_cpu_ns() - c0;
		const uint64_t wall = mono_ns() - w0;
		OpTrace *op = nullptr;
		if (trace) {
			trace->push_back({ t->op, t->name, false, 0, 0, cpu, wall, 0, 0, 0, meter ? meter() - m0 : 0 });
			op = &trace->back();
		}
		const bool empty = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
				   t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;	// no work, only metadata
		if (empty) {
			op_overhead = std::min(op_overhead, cpu);
			due += cpu;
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
		const bool product = (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && weights.count(t->src[0]);
		uint64_t over, compute;
		if (product) {
			// calibrated: its host CPU, which carries how fast the host's memory gave it its weights, is
			// not used
			over = costs.over;
			compute = product_compute(t, &bytes);
			n.mm_bytes += bytes;
			n.pad_ops_ns += charge(cpu > over ? cpu - over : 0, compute, over, cold);
		} else {
			over = std::min(cpu, op_overhead == UINT64_MAX ? 0 : op_overhead);
			const uint64_t work = cpu - over;
			compute = work + (uint64_t)(dev.ops * work);
			n.pad_ops_ns += charge(work, compute, over, cold);
		}
		if (op) {
			op->product = product;
			op->bytes = bytes;
			op->cold = cold;
			op->over = over;
			op->compute = compute;
			op->device = due - due0;
		}
	}
	mark = thread_cpu_ns();
}
