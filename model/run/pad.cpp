#include "model/run/pad.h"

#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/prctl.h>
#include <time.h>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "ggml-cpu.h"
#include "model/graph/graph.h"

using namespace base;

namespace model {

uint64_t DeviceCache::touch(uintptr_t lo, uintptr_t hi)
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

void DeviceCache::fill(uint64_t bytes)
{
	evict(bytes >= cap ? 0 : cap - bytes);
}

void DeviceCache::evict(size_t keep)
{
	while (size > keep) {
		const Range r = lru.back();
		at.erase(r.lo);
		size -= r.hi - r.lo;
		lru.pop_back();
	}
}

void DeviceCache::clear()
{
	lru.clear();
	at.clear();
	size = 0;
}

static std::string buft_of(const ggml_tensor *w)
{
	return w->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)) : "plain";
}

const MatmulCosts::Kind *MatmulCosts::find(const ggml_tensor *w) const
{
	const std::string buft = buft_of(w);
	for (const Kind &k : kinds)
		if (k.type == (int)w->type && k.buft == buft && k.k == w->ne[0] && k.experts == (w->ne[2] > 1))
			return &k;
	return nullptr;
}

static const char *kind_name(const MatmulCosts::Kind &k)
{
	static thread_local char buf[96];
	snprintf(buf, sizeof(buf), "%s %s (rows of %lld)%s", ggml_type_name((ggml_type)k.type), k.buft.c_str(),
		 (long long)k.k, k.experts ? " experts" : "");
	return buf;
}

double MatmulCosts::at(const Kind &k, int64_t n) const
{
	if (n < 1 || n > (int64_t)k.by_cols.size())
		die("a product of %lld columns of %s: its costs were measured for 1 to %zu", (long long)n, kind_name(k),
		    k.by_cols.size());
	return k.by_cols[n - 1];
}

double MatmulCosts::fixed_at(const Kind &k, int64_t n) const
{
	if (k.experts || n < 1 || n > (int64_t)k.fixed.size())
		die("a product of %lld columns of %s: its costs were measured for 1 to %zu", (long long)n, kind_name(k),
		    k.experts ? 0 : k.fixed.size());
	return k.fixed[n - 1];
}

double MatmulCosts::fixed_id(const Kind &k, bool each, int64_t m, int64_t T) const
{
	if (!k.experts || m < 1 || m > n_used || T < 1 || T > cols || k.fixed.size() != (size_t)(2 * n_used * cols))
		die("a product of %s, %lld tokens choosing %lld each: its costs were measured for 1 to %d tokens "
		    "choosing 1 to %d", kind_name(k), (long long)T, (long long)m, cols, n_used);
	return k.fixed[((each ? n_used : 0) + m - 1) * cols + T - 1];
}

std::string MatmulCosts::str() const
{
	std::string s;
	char buf[128];
	for (const Kind &k : kinds) {
		snprintf(buf, sizeof(buf), "%s%s:", s.empty() ? "" : "; ", kind_name(k));
		s += buf;
		for (double c : k.by_cols) {
			snprintf(buf, sizeof(buf), " %.1f", c * 1000);
			s += buf;
		}
		// of experts, at n_used chosen a token: the input a row a token, then a row a chosen expert
		for (int each = 0; each < (k.experts ? 2 : 1); each++) {
			s += " |";
			for (int c = 0; c < cols && (size_t)c < k.fixed.size(); c++) {
				const double f = k.experts ? k.fixed[((each ? n_used : 0) + n_used - 1) * cols + c] : k.fixed[c];
				snprintf(buf, sizeof(buf), " %.2f", f / 1e3);
				s += buf;
			}
		}
	}
	snprintf(buf, sizeof(buf), "; an op alone %.2f us", over / 1e3);
	return "ps a byte of weights | us a product beyond them (of experts, " + std::to_string(n_used) +
	       " chosen a token: the input a row a token | a row a chosen expert), by columns from 1: " + s + buf;
}

std::vector<std::string> MatmulCosts::lines() const
{
	std::vector<std::string> out;
	char buf[64];
	snprintf(buf, sizeof(buf), "products %d %d %llu", cols, n_used, (unsigned long long)over);
	out.push_back(buf);
	for (const Kind &k : kinds) {
		std::string l = std::string("product ") + ggml_type_name((ggml_type)k.type) + " " + k.buft + " " +
				std::to_string(k.k) + (k.experts ? " experts" : " dense");
		for (const auto *v : { &k.by_cols, &k.fixed })
			for (double x : *v) {
				snprintf(buf, sizeof(buf), " %.17g", x);
				l += buf;
			}
		out.push_back(l);
	}
	return out;
}

bool MatmulCosts::parse(const std::vector<std::string> &ls, std::string &why)
{
	*this = {};
	for (size_t i = 0; i < ls.size(); i++) {
		std::istringstream in(ls[i]);
		std::string what;
		in >> what;
		if (what == "products") {
			unsigned long long o = 0;
			std::string more;
			if (i != 0 || !(in >> cols >> n_used >> o) || in >> more || cols < 1 || n_used < 1) {
				why = "products <columns> <experts a token> <ns of an op alone>, first: " + ls[i];
				return false;
			}
			over = o;
			continue;
		}
		Kind k;
		std::string type, form, more;
		if (i == 0 || what != "product" || !(in >> type >> k.buft >> k.k >> form) || (form != "dense" && form != "experts")) {
			why = "after products, product <type> <buffer type> <row length> dense|experts <numbers>: " + ls[i];
			return false;
		}
		k.type = -1;
		for (int t = 0; t < GGML_TYPE_COUNT; t++)
			if (ggml_get_type_traits((ggml_type)t)->type_name && type == ggml_type_name((ggml_type)t))
				k.type = t;
		k.experts = form == "experts";
		const size_t n_fixed = k.experts ? (size_t)(2 * n_used * cols) : (size_t)cols;
		k.by_cols.resize(cols);
		k.fixed.resize(n_fixed);
		bool ok = k.type >= 0 && k.k > 0;
		for (auto *v : { &k.by_cols, &k.fixed })
			for (double &x : *v)
				ok = ok && (in >> x) && x >= 0;
		if (!ok || in >> more) {
			why = "a product line with no type of that name, or not " + std::to_string(cols) + " + " +
			      std::to_string(n_fixed) + " numbers of 0 or more: " + ls[i];
			return false;
		}
		if (find_kind(k)) {
			why = "a kind given twice: " + ls[i];
			return false;
		}
		kinds.push_back(std::move(k));
	}
	if (cols < 1) {
		why = "no products line";
		return false;
	}
	return true;
}

const MatmulCosts::Kind *MatmulCosts::find_kind(const Kind &o) const
{
	for (const Kind &k : kinds)
		if (k.type == o.type && k.buft == o.buft && k.k == o.k && k.experts == o.experts)
			return &k;
	return nullptr;
}

std::string OpCosts::kind_of(const ggml_tensor *t)
{
	std::string k = ggml_op_name(t->op);
	if (t->op == GGML_OP_UNARY)
		k += std::string(".") + ggml_unary_op_name(ggml_get_unary_op(t));
	else if (t->op == GGML_OP_GLU)
		k += std::string(".") + ggml_glu_op_name(ggml_get_glu_op(t));
	else if (const char *c = custom_op_name(t))
		k += std::string(".") + c;
	k += std::string(":") + ggml_type_name(t->type);
	if (t->src[0])
		k += std::string(":") + ggml_type_name(t->src[0]->type);
	return k;
}

double OpCosts::at(const std::string &kind, int T) const
{
	const auto it = kinds.find(kind);
	if (it == kinds.end())
		die("an op %s: the ops' costs have no such kind (measured on the steps of a shard of each stage)", kind.c_str());
	if (T < 1 || T > (int)it->second.size())
		die("an op %s in a step of %d tokens: its costs were measured for 1 to %zu", kind.c_str(), T, it->second.size());
	return it->second[T - 1];
}

std::string OpCosts::str() const
{
	std::string s;
	char buf[64];
	for (const auto &[kind, v] : kinds) {
		s += (s.empty() ? "" : "; ") + kind + ":";
		for (double x : v) {
			snprintf(buf, sizeof(buf), " %.3f", x);
			s += buf;
		}
	}
	snprintf(buf, sizeof(buf), "; outside graphs %.3f; an op alone %llu instructions", sw, (unsigned long long)over);
	return "ns an instruction, by tokens from 1: " + s + buf;
}

std::vector<std::string> OpCosts::lines() const
{
	std::vector<std::string> out;
	char buf[64];
	snprintf(buf, sizeof(buf), "ops %d %llu %.17g", cols, (unsigned long long)over, sw);
	out.push_back(buf);
	for (const auto &[kind, v] : kinds) {
		std::string l = "op " + kind;
		for (double x : v) {
			snprintf(buf, sizeof(buf), " %.17g", x);
			l += buf;
		}
		out.push_back(l);
	}
	return out;
}

bool OpCosts::parse(const std::vector<std::string> &ls, std::string &why)
{
	*this = {};
	for (size_t i = 0; i < ls.size(); i++) {
		std::istringstream in(ls[i]);
		std::string what, more;
		in >> what;
		if (what == "ops") {
			unsigned long long o = 0;
			if (i != 0 || !(in >> cols >> o >> sw) || in >> more || cols < 1 || sw < 0) {
				why = "ops <tokens> <instructions of an op alone> <ns an instruction outside graphs>, first: " + ls[i];
				return false;
			}
			over = o;
			continue;
		}
		std::string kind;
		if (i == 0 || what != "op" || !(in >> kind)) {
			why = "after ops, op <kind> <numbers>: " + ls[i];
			return false;
		}
		std::vector<double> v(cols);
		bool ok = true;
		for (double &x : v)
			ok = ok && (in >> x) && x >= 0;
		if (!ok || in >> more) {
			why = "an op line without " + std::to_string(cols) + " numbers of 0 or more: " + ls[i];
			return false;
		}
		if (!kinds.emplace(kind, std::move(v)).second) {
			why = "a kind given twice: " + ls[i];
			return false;
		}
	}
	if (cols < 1) {
		why = "no ops line";
		return false;
	}
	return true;
}

OpCosts OpSamples::least(const std::vector<OpSamples> &runs, int cols, uint64_t over_cpu)
{
	OpCosts t;
	t.cols = cols;
	uint64_t over = UINT64_MAX;
	for (const OpSamples &r : runs)
		over = std::min(over, r.over);
	t.over = over == UINT64_MAX ? 0 : over;
	// ns an instruction of a sum, beyond running each op alone; < 0: no instruction beyond
	auto ns = [](const Sum &s, uint64_t o_cpu, uint64_t o_instr) {
		const uint64_t c = s.cpu > s.n * o_cpu ? s.cpu - s.n * o_cpu : 0;
		const uint64_t i = s.instr > s.n * o_instr ? s.instr - s.n * o_instr : 0;
		return i ? (double)c / (double)i : -1.0;
	};
	std::map<std::string, std::map<int, double>> best;
	double sw = -1;
	for (const OpSamples &r : runs) {
		for (const auto &[key, s] : r.ops)
			if (const double x = ns(s, over_cpu, t.over); x >= 0) {
				auto [it, fresh] = best[key.first].emplace(key.second, x);
				if (!fresh)
					it->second = std::min(it->second, x);
			}
		if (const double x = ns(r.sw, 0, 0); x >= 0 && (sw < 0 || x < sw))
			sw = x;
	}
	t.sw = std::max(sw, 0.0);
	for (const auto &[kind, by_T] : best) {
		std::vector<double> v(cols);
		for (int T = 1; T <= cols; T++) {
			int d = INT32_MAX;
			for (const auto &[u, x] : by_T)	// the nearest T measured, the lower on a tie
				if (std::abs(u - T) < d) {
					d = std::abs(u - T);
					v[T - 1] = x;
				}
		}
		t.kinds[kind] = std::move(v);
	}
	return t;
}

// CPU of computing t alone, in the graph one (of one node)
static uint64_t run_alone(ggml_backend_t be, ggml_cgraph *one, ggml_tensor *t)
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
// clock). The first rows of the weights in two sizes, multiplied by each number of columns, the least CPU of eight runs each:
// a byte costs the difference over the difference in bytes, and a product what the fewer rows took
// beyond its bytes and running an op alone (making its columns ready to multiply, which depends on the row
// length: a kind's weights are of one). Experts are measured as MUL_MAT_ID multiplies them: a byte with the
// columns all of the first expert, which reads only its own rows; then the product beyond the bytes at every
// shape a step has, T tokens each choosing m experts (the first m), the input a row a token or a row a chosen
// expert, on 8 rows of each expert (little to read: what it took is nearly all beyond the bytes), the bytes
// of those rows at T columns of each expert taken from it.
MatmulCosts MatmulCosts::measure(ggml_backend_t be, const std::vector<const ggml_tensor *> &weights, int cols,
				   int n_used, const std::function<bool()> &stop)
{
	MatmulCosts costs;
	costs.cols = cols = std::max(1, cols);
	costs.n_used = n_used = std::max(1, n_used);
	ggml_init_params op = { ggml_graph_overhead_custom(1, false), nullptr, true };
	ggml_context *one_ctx = ggml_init(op);
	ggml_cgraph *one = ggml_new_graph_custom(one_ctx, 1, false);
	// a kind's weights measured: its largest matrix (by name, of equals), its first rows
	std::vector<const ggml_tensor *> rep;
	auto bigger = [](const ggml_tensor *a, const ggml_tensor *b) {
		const size_t x = ggml_nbytes(a) / (a->ne[2] * a->ne[3]), y = ggml_nbytes(b) / (b->ne[2] * b->ne[3]);
		return x != y ? x > y : strcmp(a->name, b->name) < 0;
	};
	for (const ggml_tensor *w : weights) {
		if (!w->data || ggml_is_transposed(w))
			continue;
		Kind kind{ (int)w->type, buft_of(w), w->ne[0], w->ne[2] > 1, {}, {} };
		const Kind *k = costs.find_kind(kind);
		if (!k) {
			costs.kinds.push_back(std::move(kind));
			rep.push_back(w);
		} else if (bigger(w, rep[k - costs.kinds.data()]))
			rep[k - costs.kinds.data()] = w;
	}
	const int U = n_used;
	const size_t n_tensors = 16 + 4 * (size_t)cols + 4 * (size_t)U * cols;
	ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, true };
	for (size_t i = 0; i < costs.kinds.size() && !(stop && stop()); i++) {
		Kind &k = costs.kinds[i];
		ggml_tensor *w = const_cast<ggml_tensor *>(rep[i]);
		const int64_t K = w->ne[0], E = w->ne[2];
		auto rows = [&](size_t bytes) {		// whole groups of 8 (repacking interleaves 8 rows)
			const int64_t r = std::max<int64_t>(8, (int64_t)(bytes / w->nb[1]) / 8 * 8);
			return std::min(r, w->ne[1] / 8 * 8 > 0 ? w->ne[1] / 8 * 8 : w->ne[1]);
		};
		int64_t r1 = rows(128 << 10);
		const int64_t r2 = rows(512 << 10), r0 = rows(0);
		if (r1 >= r2)
			r1 = 0;			// too few rows for two sizes: the one, less an op alone
		ggml_context *cv = ggml_init(ip), *ca = ggml_init(ip);	// views; what is allocated
		auto first_rows = [&](int64_t r) {		// the first r rows (of every expert)
			return k.experts ? ggml_view_3d(cv, w, K, r, E, w->nb[1], w->nb[2], 0)
					 : ggml_view_2d(cv, w, K, r, w->nb[1], 0);
		};
		ggml_tensor *v1 = r1 ? first_rows(r1) : nullptr;
		ggml_tensor *v2 = first_rows(r2);
		ggml_tensor *v0 = k.experts ? first_rows(r0) : nullptr;
		const int64_t xr = k.experts ? (int64_t)U * cols : cols;	// the input's rows, at most
		ggml_tensor *x = ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, xr);
		ggml_tensor *ids = ggml_new_tensor_2d(ca, GGML_TYPE_I32, U, cols);	// [j, t]: expert j (of the first)
		ggml_tensor *none = ggml_reshape_1d(cv, x, K * xr);	// an op that does nothing
		std::vector<ggml_tensor *> y1(cols, nullptr), y2(cols);
		for (int c = 1; c <= cols; c++) {
			auto product = [&](ggml_tensor *v) {
				if (!k.experts)
					return ggml_mul_mat(ca, v, ggml_view_2d(cv, x, K, c, x->nb[1], 0));
				return ggml_mul_mat_id(ca, v, ggml_view_3d(cv, x, K, 1, c, x->nb[1], x->nb[1], 0),
						       ggml_view_2d(cv, ids, 1, c, ids->nb[1], 0));	// every column the first's
			};
			if (v1)
				y1[c - 1] = product(v1);
			y2[c - 1] = product(v2);
		}
		std::vector<ggml_tensor *> y0;		// experts: [(s U + m - 1) cols + T - 1]
		if (k.experts)
			for (int each = 0; each < 2; each++)
				for (int m = 1; m <= U; m++)
					for (int T = 1; T <= cols; T++) {
						const int64_t per = each ? m : 1;	// the input's rows a token
						ggml_tensor *xs = ggml_view_3d(cv, x, K, per, T, x->nb[1], per * x->nb[1], 0);
						y0.push_back(ggml_mul_mat_id(ca, v0, xs, ggml_view_2d(cv, ids, m, T, ids->nb[1], 0)));
					}
		ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ca, be);
		if (!buf)
			die("calibrating the products: no memory");
		for (ggml_tensor *t = ggml_get_first_tensor(cv); t; t = ggml_get_next_tensor(cv, t))
			if (!t->buffer && t->view_src->buffer && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS)
				die("calibrating the products: a view of %s", w->name);
		std::vector<float> xs((size_t)K * xr);
		uint32_t s = 1;
		for (float &v : xs) {
			s = s * 1664525u + 1013904223u;
			v = ((s >> 8) / 16777216.0f - 0.5f) * 0.2f;
		}
		ggml_backend_tensor_set(x, xs.data(), 0, ggml_nbytes(x));
		std::vector<int32_t> chosen((size_t)U * cols);
		for (size_t j = 0; j < chosen.size(); j++)
			chosen[j] = (int32_t)((j % U) % E);	// a token's experts differ while there are enough
		ggml_backend_tensor_set(ids, chosen.data(), 0, ggml_nbytes(ids));
		if (i == 0) {
			costs.over = UINT64_MAX;
			for (int j = 0; j < 64; j++)
				costs.over = std::min(costs.over, run_alone(be, one, none));
		}
		auto least = [&](ggml_tensor *y) {
			uint64_t m = UINT64_MAX;
			for (int j = 0; j < 8; j++)
				m = std::min(m, run_alone(be, one, y));
			return m;
		};
		const double b1 = v1 ? (double)r1 * w->nb[1] : 0, b2 = (double)r2 * w->nb[1];	// what it reads
		for (int c = 1; c <= cols; c++) {
			const uint64_t m2 = least(y2[c - 1]), m1 = v1 ? least(y1[c - 1]) : costs.over;
			const double a = m2 > m1 ? (m2 - m1) / (b2 - b1) : 0;
			k.by_cols.push_back(a);
			if (!k.experts)
				k.fixed.push_back(v1 ? std::max(0.0, (double)m1 - (double)costs.over - a * b1) : 0);
		}
		const double b0 = (double)r0 * w->nb[1];	// of an expert
		for (size_t j = 0; j < y0.size(); j++) {
			const int T = (int)(j % cols) + 1, m = (int)(j / cols) % U + 1;
			// the experts chosen, each by every token (fewer when there are not m)
			const double bytes = std::min<int64_t>(m, E) * b0 * k.by_cols[T - 1];
			k.fixed.push_back(std::max(0.0, (double)least(y0[j]) - (double)costs.over - bytes));
		}
		ggml_backend_buffer_free(buf);
		ggml_free(cv);
		ggml_free(ca);
	}
	ggml_free(one_ctx);
	return costs;
}

void SiblingLoad::start()
{
	cpu = sched_getcpu();
	sibling = -1;
	std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
	std::string list;
	f >> list;
	for (size_t at = 0; at < list.size();) {	// "8,40" or "8-9"
		size_t end = list.find_first_of(",-", at);
		const int c = atoi(list.substr(at, end - at).c_str());
		if (c != cpu) {
			sibling = c;
			break;
		}
		at = end == std::string::npos ? end : end + 1;
	}
	busy = total = 0;
	ticks(sibling, busy, total);
	t0 = host_ns();		// the host's CPU's ticks, over the host's time
}

// a CPU's ticks busy and in all so far (/proc/stat's line of it: user nice system idle iowait irq softirq steal)
void SiblingLoad::ticks(int c, uint64_t &b, uint64_t &t)
{
	b = t = 0;
	if (c < 0)
		return;
	std::ifstream f("/proc/stat");
	const std::string want = "cpu" + std::to_string(c);
	std::string line;
	while (std::getline(f, line))
		if (line.compare(0, want.size() + 1, want + " ") == 0) {
			std::istringstream in(line.substr(want.size()));
			uint64_t v[8] = {};
			for (uint64_t &x : v)
				in >> x;
			for (int i = 0; i < 8; i++)
				t += v[i];
			b = t - v[3] - v[4];
			return;
		}
}

std::string SiblingLoad::line() const
{
	char buf[200];
	if (sibling < 0) {
		snprintf(buf, sizeof(buf), "CPU %d, its core's other thread not known", cpu);
		return buf;
	}
	uint64_t b = 0, t = 0;
	ticks(sibling, b, t);
	b = b > busy ? b - busy : 0;
	t = t > total ? t - total : 0;
	snprintf(buf, sizeof(buf), "CPU %d, its core's other thread CPU %d %.0f%% busy (%llu of %llu ticks) over %.2f s",
		 cpu, sibling, t ? 100.0 * b / t : 0.0, (unsigned long long)b, (unsigned long long)t, (host_ns() - t0) / 1e9);
	return buf;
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
	if (core)
		core->low_from(start);
	marks();
}

void CpuPad::begin()
{
	cache.clear();
}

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
			due += host;	// the work itself, at what its instructions cost the host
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
	if (on()) {
		const uint64_t before = due;
		due = std::max(due, storage_free) + ns;	// the device's time; the host's own went by meanwhile
		storage_free = due;
		waits += due - before;
	} else {
		const uint64_t now_w = device_ns();
		const uint64_t until = std::max(now_w, storage_free) + (ns > host_ns ? ns - host_ns : 0);
		if (until > now_w)
			sleep_ns(until - now_w);
		storage_free = until;
		marks();
	}
}

uint64_t CpuPad::storage_ahead(uint64_t ops, uint64_t bytes, uint64_t host_ns)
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
	if (on())	// from where the device's work is, its compute going on
		storage_free = std::max(due, storage_free) + ns;
	else		// the host read it in host_ns, just now
		storage_free = std::max(device_ns() - host_ns, storage_free) + ns;
	return storage_free;
}

void CpuPad::wait_storage(uint64_t ready)
{
	if (on()) {
		if (ready > due) {
			n.storage_wait_ns += ready - due;
			waits += ready - due;
			due = ready;
		}
		return;
	}
	const uint64_t now = device_ns();
	if (ready > now) {
		n.storage_wait_ns += ready - now;
		sleep_ns(ready - now);
	}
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
	if (!slack) {			// wake when asked, not up to 50 us later
		prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
		slack = true;
	}
	// when the work is done: with the core, its compute since start (the storage's waits put after it) pushed back by
	// the high work charged meanwhile; looked at again once woken, as more may have been charged since
	auto done = [&] { return core && start ? core->low_end(start, due - start - waits) + waits : due; };
	const uint64_t now = device_ns();
	uint64_t until = done();
	for (;;) {
		const uint64_t t = device_ns();
		if (until > t && settle_spin) {
			while (device_ns() < until) {
			}
		} else if (until > t) {
			const uint64_t h = host_at(until);	// the deadline on the host's clock, which the kernel keeps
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
	if (core)
		core->low_none();
	marks();
	return woke - now;
}

std::vector<const ggml_tensor *> CpuPad::products() const
{
	std::vector<const ggml_tensor *> v;
	for (const ggml_tensor *w : weights)
		if (w->data && !ggml_is_transposed(w))
			v.push_back(w);
	std::sort(v.begin(), v.end(), [](const ggml_tensor *a, const ggml_tensor *b) { return strcmp(a->name, b->name) < 0; });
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
	if (thread_instructions_fd() < 0)
		return "the host counts no instructions of this thread (kernel.perf_event_paranoid above 2), by which the ops "
		       "are charged";
	if (table.cols < cols)
		return "steps of up to " + std::to_string(cols) + " tokens, the ops' costs up to " + std::to_string(table.cols);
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
		       " experts each, the table up to " + std::to_string(table.cols) + " and " + std::to_string(table.n_used);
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
				ns += per * costs.at(*k, c);
				*bytes += per;
			}
		if (x->ne[1] != 1 && x->ne[1] != ids->ne[0])
			die("a product of experts %s with an input of %lld rows a token, %lld experts chosen: not a shape "
			    "measured", w->name, (long long)x->ne[1], (long long)ids->ne[0]);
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

// One rule for every op and all work outside a graph: on the device it takes as long as its slowest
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

void CpuPad::compute(ggml_backend_t be, ggml_cgraph *gf, int T, YieldPoint *between)
{
	if (!on()) {
		if (between)
			ggml_backend_cpu_set_abort_callback(be, [](void *b) {
				if (((YieldPoint *)b)->wanted())
					((YieldPoint *)b)->give();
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
	// beyond the op (the table's, the least seen on ops that do nothing), which is not padded.
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		if (between && i > 0 && between->wanted())
			between->give();
		ggml_tensor *t = ggml_graph_node(gf, i);
		ggml_graph_clear(one);
		ggml_graph_add_node(one, t);
		const uint64_t m0 = trace && meter ? meter() : 0, due0 = due;
		const uint64_t i0 = thread_instructions();
		const uint64_t w0 = device_ns(), c0 = thread_cpu_ns();
		if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
			die("compute failed");
		const uint64_t cpu = thread_cpu_ns() - c0;
		const uint64_t wall = device_ns() - w0;
		const uint64_t instr = thread_instructions() - i0;
		OpTrace *op = nullptr;
		if (trace) {
			trace->push_back({ t->op, t->name, false, 0, 0, cpu, wall, 0, 0, 0, meter ? meter() - m0 : 0, instr });
			op = &trace->back();
		}
		const bool empty = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
				   t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;	// no work, only metadata
		const bool product = (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && weights.count(t->src[0]);
		if (samples) {	// measured, not charged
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
			const double host = op_costs.at(OpCosts::kind_of(t), T) * (double)(instr > op_costs.over ? instr - op_costs.over : 0);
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

}	// namespace model
