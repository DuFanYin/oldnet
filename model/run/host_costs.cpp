#include "model/run/host_costs.h"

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

std::string buft_of(const ggml_tensor *w)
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

static std::string kind_name(const MatmulCosts::Kind &k)
{
	return std::format(
		"{} {} (rows of {}){}", ggml_type_name((ggml_type)k.type), k.buft, k.k, k.experts ? " experts" : "");
}

double MatmulCosts::at(const Kind &k, int64_t n) const
{
	if (n < 1 || n > (int64_t)k.by_cols.size())
		throw std::runtime_error(
			std::format("a product of {} columns of {}: its costs were measured for 1 to {}", n,
				kind_name(k), k.by_cols.size()));
	return k.by_cols[n - 1];
}

double MatmulCosts::fixed_at(const Kind &k, int64_t n) const
{
	if (k.experts || n < 1 || n > (int64_t)k.fixed.size())
		throw std::runtime_error(
			std::format("a product of {} columns of {}: its costs were measured for 1 to {}", n,
				kind_name(k), k.experts ? 0 : k.fixed.size()));
	return k.fixed[n - 1];
}

double MatmulCosts::fixed_id(const Kind &k, bool each, int64_t m, int64_t T) const
{
	if (!k.experts || m < 1 || m > n_used || T < 1 || T > cols || k.fixed.size() != (size_t)(2 * n_used * cols))
		throw std::runtime_error(std::format(
			"a product of {}, {} tokens choosing {} each: its costs were measured for 1 to {} tokens "
			"choosing 1 to {}",
			kind_name(k), T, m, cols, n_used));
	return k.fixed[((each ? n_used : 0) + m - 1) * cols + T - 1];
}

std::string MatmulCosts::str() const
{
	std::string s;
	for (const Kind &k : kinds) {
		s += std::format("{}{}:", s.empty() ? "" : "; ", kind_name(k));
		for (double c : k.by_cols) {
			s += std::format(" {:.1f}", c * 1000);
		}
		// of experts, at n_used chosen a token: the input a row a token, then a row a chosen expert
		for (int each = 0; each < (k.experts ? 2 : 1); each++) {
			s += " |";
			for (int c = 0; c < cols && (size_t)c < k.fixed.size(); c++) {
				const double f =
					k.experts ? k.fixed[((each ? n_used : 0) + n_used - 1) * cols + c] : k.fixed[c];
				s += std::format(" {:.2f}", f / 1e3);
			}
		}
	}
	return "ps a byte of weights | us a product beyond them (of experts, " + std::to_string(n_used) +
		" chosen a token: the input a row a token | a row a chosen expert), by columns from 1: " + s +
		std::format("; an op alone {:.2f} us", over / 1e3);
}

std::vector<std::string> MatmulCosts::lines() const
{
	std::vector<std::string> out;
	out.push_back(std::format("products {} {} {}", cols, n_used, over));
	for (const Kind &k : kinds) {
		std::string l = std::string("product ") + ggml_type_name((ggml_type)k.type) + " " + k.buft + " " +
			std::to_string(k.k) + (k.experts ? " experts" : " dense");
		for (const auto *v : { &k.by_cols, &k.fixed })
			for (double x : *v) {
				l += std::format(" {:.17g}", x);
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
		if (i == 0 || what != "product" || !(in >> type >> k.buft >> k.k >> form) ||
			(form != "dense" && form != "experts")) {
			why = "after products, product <type> <buffer type> <row length> dense|experts <numbers>: " +
				ls[i];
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
		throw std::runtime_error(std::format(
			"an op {}: the ops' costs have no such kind (measured on the steps of a shard of each stage)",
			kind));
	if (T < 1 || T > (int)it->second.size())
		throw std::runtime_error(
			std::format("an op {} in a step of {} tokens: its costs were measured for 1 to {}", kind, T,
				it->second.size()));
	return it->second[T - 1];
}

std::string OpCosts::str() const
{
	std::string s;
	for (const auto &[kind, v] : kinds) {
		s += (s.empty() ? "" : "; ") + kind + ":";
		for (double x : v) {
			s += std::format(" {:.3f}", x);
		}
	}
	return "ns an instruction, by tokens from 1: " + s +
		std::format("; outside graphs {:.3f}; an op alone {} instructions", sw, over);
}

std::vector<std::string> OpCosts::lines() const
{
	std::vector<std::string> out;
	out.push_back(std::format("ops {} {} {:.17g}", cols, over, sw));
	for (const auto &[kind, v] : kinds) {
		std::string l = "op " + kind;
		for (double x : v) {
			l += std::format(" {:.17g}", x);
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
				why = "ops <tokens> <instructions of an op alone> <ns an instruction outside graphs>, first: " +
					ls[i];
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
			for (const auto &[u, x] : by_T)  // the nearest T measured, the lower on a tie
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
	t->flags |= GGML_TENSOR_FLAG_COMPUTE;  // as building a graph marks its nodes
	const uint64_t c0 = thread_cpu_ns();
	if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
		throw std::runtime_error("compute failed");
	return thread_cpu_ns() - c0;
}

// A product's compute is measured with its weights in a core's cache: the first rows of the weights in two sizes,
// multiplied by each number of columns, the least CPU of eight runs each. A byte costs the difference over the
// difference in bytes, a product what the fewer rows took beyond its bytes and running an op alone. Experts: a byte
// with the columns all of the first expert; then the product beyond the bytes at every shape a step has (T tokens
// each choosing the first m experts), on 8 rows of each expert, less those rows' bytes.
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
		auto rows = [&](size_t bytes) {  // whole groups of 8 (repacking interleaves 8 rows)
			const int64_t r = std::max<int64_t>(8, (int64_t)(bytes / w->nb[1]) / 8 * 8);
			return std::min(r, w->ne[1] / 8 * 8 > 0 ? w->ne[1] / 8 * 8 : w->ne[1]);
		};
		int64_t r1 = rows(128 << 10);
		const int64_t r2 = rows(512 << 10), r0 = rows(0);
		if (r1 >= r2)
			r1 = 0;  // too few rows for two sizes: the one, less an op alone
		ggml_context *cv = ggml_init(ip), *ca = ggml_init(ip);  // views; what is allocated
		auto first_rows = [&](int64_t r) {                      // the first r rows (of every expert)
			return k.experts ? ggml_view_3d(cv, w, K, r, E, w->nb[1], w->nb[2], 0)
					 : ggml_view_2d(cv, w, K, r, w->nb[1], 0);
		};
		ggml_tensor *v1 = r1 ? first_rows(r1) : nullptr;
		ggml_tensor *v2 = first_rows(r2);
		ggml_tensor *v0 = k.experts ? first_rows(r0) : nullptr;
		const int64_t xr = k.experts ? (int64_t)U * cols : cols;  // the input's rows, at most
		ggml_tensor *x = ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, xr);
		ggml_tensor *ids = ggml_new_tensor_2d(ca, GGML_TYPE_I32, U, cols);  // [j, t]: expert j (of the first)
		ggml_tensor *none = ggml_reshape_1d(cv, x, K * xr);                 // an op that does nothing
		std::vector<ggml_tensor *> y1(cols, nullptr), y2(cols);
		for (int c = 1; c <= cols; c++) {
			auto product = [&](ggml_tensor *v) {
				if (!k.experts)
					return ggml_mul_mat(ca, v, ggml_view_2d(cv, x, K, c, x->nb[1], 0));
				return ggml_mul_mat_id(ca, v, ggml_view_3d(cv, x, K, 1, c, x->nb[1], x->nb[1], 0),
					ggml_view_2d(cv, ids, 1, c, ids->nb[1], 0));  // every column the first's
			};
			if (v1)
				y1[c - 1] = product(v1);
			y2[c - 1] = product(v2);
		}
		std::vector<ggml_tensor *> y0;  // experts: [(s U + m - 1) cols + T - 1]
		if (k.experts)
			for (int each = 0; each < 2; each++)
				for (int m = 1; m <= U; m++)
					for (int T = 1; T <= cols; T++) {
						const int64_t per = each ? m : 1;  // the input's rows a token
						ggml_tensor *xs =
							ggml_view_3d(cv, x, K, per, T, x->nb[1], per * x->nb[1], 0);
						y0.push_back(ggml_mul_mat_id(
							ca, v0, xs, ggml_view_2d(cv, ids, m, T, ids->nb[1], 0)));
					}
		ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ca, be);
		if (!buf)
			throw std::runtime_error("calibrating the products: no memory");
		for (ggml_tensor *t = ggml_get_first_tensor(cv); t; t = ggml_get_next_tensor(cv, t))
			if (!t->buffer && t->view_src->buffer && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS)
				throw std::runtime_error(
					std::format("calibrating the products: a view of {}", w->name));
		std::vector<float> xs((size_t)K * xr);
		uint32_t s = 1;
		for (float &v : xs) {
			s = s * 1664525u + 1013904223u;
			v = ((s >> 8) / 16777216.0f - 0.5f) * 0.2f;
		}
		ggml_backend_tensor_set(x, xs.data(), 0, ggml_nbytes(x));
		std::vector<int32_t> chosen((size_t)U * cols);
		for (size_t j = 0; j < chosen.size(); j++)
			chosen[j] = (int32_t)((j % U) % E);  // a token's experts differ while there are enough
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
		const double b1 = v1 ? (double)r1 * w->nb[1] : 0, b2 = (double)r2 * w->nb[1];  // what it reads
		for (int c = 1; c <= cols; c++) {
			const uint64_t m2 = least(y2[c - 1]), m1 = v1 ? least(y1[c - 1]) : costs.over;
			const double a = m2 > m1 ? (m2 - m1) / (b2 - b1) : 0;
			k.by_cols.push_back(a);
			if (!k.experts)
				k.fixed.push_back(v1 ? std::max(0.0, (double)m1 - (double)costs.over - a * b1) : 0);
		}
		const double b0 = (double)r0 * w->nb[1];  // of an expert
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
	for (size_t at = 0; at < list.size();) {  // "8,40" or "8-9"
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
	t0 = host_ns();  // the host's CPU's ticks, over the host's time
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
	if (sibling < 0)
		return std::format("CPU {}, its core's other thread not known", cpu);
	uint64_t b = 0, t = 0;
	ticks(sibling, b, t);
	b = b > busy ? b - busy : 0;
	t = t > total ? t - total : 0;
	return std::format("CPU {}, its core's other thread CPU {} {:.0f}% busy ({} of {} ticks) over {:.2f} s", cpu,
		sibling, t ? 100.0 * b / t : 0.0, b, t, (host_ns() - t0) / 1e9);
}

}  // namespace model
