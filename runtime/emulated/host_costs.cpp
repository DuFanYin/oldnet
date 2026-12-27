#include "runtime/emulated/host_costs.h"

#include <format>
#include <sstream>
#include <stdexcept>

#include "ggml-backend.h"
#include "model/step/graph.h"

namespace runtime {

std::string buft_of(const ggml_tensor *w)
{
	return w->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)) : "plain";
}

std::unordered_set<const ggml_tensor *> tensors_of(const model::Weights &weights)
{
	std::unordered_set<const ggml_tensor *> tensors;
	for (const auto &[name, tensor] : weights.index)
		tensors.insert(tensor);
	return tensors;
}

bool is_product_of(const ggml_tensor *op, const std::unordered_set<const ggml_tensor *> &weights)
{
	return (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && weights.contains(op->src[0]);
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
	else if (const char *c = model::custom_op_name(t))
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

static std::string first_word(const std::string &line) { return line.substr(0, line.find(' ')); }

bool HostCosts::is_line(const std::string &line)
{
	const std::string word = first_word(line);
	return word == "products" || word == "product" || word == "ops" || word == "op";
}

HostCosts HostCosts::parse(const std::vector<std::string> &lines)
{
	std::vector<std::string> matmul_lines, other_lines;
	for (const std::string &line : lines)
		if (is_line(line))
			(first_word(line).starts_with("product") ? matmul_lines : other_lines).push_back(line);
	HostCosts costs;
	std::string why;
	if (!costs.matmuls.parse(matmul_lines, why))
		throw std::runtime_error(std::format("the products' costs: {}", why));
	if (!costs.others.parse(other_lines, why))
		throw std::runtime_error(std::format("the other ops' costs: {}", why));
	return costs;
}

}  // namespace runtime
