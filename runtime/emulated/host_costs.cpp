#include "runtime/emulated/host_costs.h"

#include <algorithm>
#include <expected>
#include <format>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "common/find_in.h"
#include "common/numbers.h"
#include "ggml-backend.h"
#include "model/step/graph.h"

namespace runtime {

size_t matrix_bytes(const ggml_tensor *tensor)
{
	return ggml_nbytes(tensor) / common::narrow<size_t>(tensor->ne[2] * tensor->ne[3]);
}

std::string buffer_type_of(const ggml_tensor *tensor)
{
	return tensor->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->buffer)) : "plain";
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

bool MatmulCosts::Kind::is_of(const ggml_tensor *weights) const
{
	return type == weights->type && row_length == weights->ne[0] && is_experts == (weights->ne[2] > 1) &&
		buffer_type == buffer_type_of(weights);
}

const MatmulCosts::Kind *MatmulCosts::find(const ggml_tensor *weights) const
{
	for (const Kind &kind : kinds)
		if (kind.is_of(weights))
			return &kind;
	return nullptr;
}

static std::string kind_name(const MatmulCosts::Kind &kind)
{
	return std::format("{} {} (rows of {}){}", ggml_type_name(kind.type), kind.buffer_type, kind.row_length,
		kind.is_experts ? " experts" : "");
}

double MatmulCosts::byte_ns_of(const Kind &kind, int columns) const
{
	if (!kind.byte_ns.has(columns - 1))
		throw std::runtime_error(
			std::format("a product of {} columns of {}: its costs were measured for 1 to {}", columns,
				kind_name(kind), kind.byte_ns.size()));
	return kind.byte_ns[columns - 1];
}

double MatmulCosts::fixed_ns_of(const Kind &kind, int columns) const
{
	if (kind.is_experts || !kind.fixed_ns.has(columns - 1))
		throw std::runtime_error(
			std::format("a product of {} columns of {}: its costs were measured for 1 to {}", columns,
				kind_name(kind), kind.is_experts ? 0 : kind.fixed_ns.size()));
	return kind.fixed_ns[columns - 1];
}

double MatmulCosts::fixed_ns_of_experts(const Kind &kind, ExpertsInput input, int experts, int tokens) const
{
	if (!kind.is_experts || experts < 1 || experts > max_experts || tokens < 1 || tokens > max_columns ||
		kind.fixed_ns.size() != 2 * max_experts * max_columns)
		throw std::runtime_error(std::format(
			"a product of {}, {} tokens choosing {} each: its costs were measured for 1 to {} tokens "
			"choosing 1 to {}",
			kind_name(kind), tokens, experts, max_columns, max_experts));
	return kind.fixed_ns[fixed_index(input, experts, tokens)];
}

std::string MatmulCosts::summary() const
{
	std::string text;
	for (const Kind &kind : kinds) {
		text += std::format("{}{}:", text.empty() ? "" : "; ", kind_name(kind));
		for (double ns : kind.byte_ns) {
			text += std::format(" {:.1f}", ns * 1000);
		}
		// of experts, with the most of them chosen
		for (const ExpertsInput input : experts_inputs) {
			if (!kind.is_experts && input == ExpertsInput::row_an_expert)
				continue;
			text += " |";
			for (int columns = 1; columns <= max_columns; columns++)
				text += std::format(" {:.2f}",
					kind.fixed_ns[kind.is_experts ? fixed_index(input, max_experts, columns)
								      : columns - 1] /
						1e3);
		}
	}
	return "ps a byte of weights | us a product beyond them (of experts, " + std::to_string(max_experts) +
		" chosen a token: the input a row a token | a row a chosen expert), by columns from 1: " + text +
		std::format("; an op alone {:.2f} us", common::ratio(single_op_ns, 1000));
}

std::vector<std::string> MatmulCosts::plan_lines() const
{
	std::vector<std::string> lines;
	lines.push_back(std::format("products {} {} {}", max_columns, max_experts, single_op_ns));
	for (const Kind &kind : kinds) {
		std::string line = std::string("product ") + ggml_type_name(kind.type) + " " + kind.buffer_type + " " +
			std::to_string(kind.row_length) + (kind.is_experts ? " experts" : " dense");
		for (const auto *numbers : { &kind.byte_ns, &kind.fixed_ns })
			for (double number : *numbers) {
				line += std::format(" {:.17g}", number);
			}
		lines.push_back(line);
	}
	return lines;
}

// Nothing if ggml has no type of that name.
static std::optional<ggml_type> type_named(std::string_view name)
{
	for (int number = 0; number < GGML_TYPE_COUNT; number++) {
		const ggml_type type = static_cast<ggml_type>(number);
		if (const char *known = ggml_get_type_traits(type)->type_name; known && name == known)
			return type;
	}
	return std::nullopt;
}

std::expected<MatmulCosts, std::string> MatmulCosts::parse(const std::vector<std::string> &lines)
{
	MatmulCosts costs;
	for (size_t i = 0; i < lines.size(); i++) {
		std::istringstream words(lines[i]);
		std::string word;
		words >> word;
		if (word == "products") {
			std::string more;
			if (i != 0 || !(words >> costs.max_columns >> costs.max_experts >> costs.single_op_ns) ||
				words >> more || costs.max_columns < 1 || costs.max_experts < 1)
				return std::unexpected(
					"products <columns> <experts a token> <ns of an op alone>, first: " + lines[i]);
			continue;
		}
		Kind kind;
		std::string type, form, more;
		if (i == 0 || word != "product" || !(words >> type >> kind.buffer_type >> kind.row_length >> form) ||
			(form != "dense" && form != "experts"))
			return std::unexpected(
				"after products, product <type> <buffer type> <row length> dense|experts <numbers>: " +
				lines[i]);
		const std::optional<ggml_type> named = type_named(type);
		kind.type = named.value_or(GGML_TYPE_COUNT);
		kind.is_experts = form == "experts";
		const int fixed_count = (kind.is_experts ? 2 * costs.max_experts : 1) * costs.max_columns;
		kind.byte_ns.resize(costs.max_columns);
		kind.fixed_ns.resize(fixed_count);
		bool is_whole = named && kind.row_length > 0;
		for (auto *numbers : { &kind.byte_ns, &kind.fixed_ns })
			for (double &number : *numbers)
				is_whole = is_whole && (words >> number) && number >= 0;
		if (!is_whole || words >> more)
			return std::unexpected("a product line with no type of that name, or not " +
				std::to_string(costs.max_columns) + " + " + std::to_string(fixed_count) +
				" numbers of 0 or more: " + lines[i]);
		if (std::any_of(costs.kinds.begin(), costs.kinds.end(), [&](const Kind &other) {
			return kind.type == other.type && kind.buffer_type == other.buffer_type &&
				kind.row_length == other.row_length && kind.is_experts == other.is_experts;
		}))
			return std::unexpected("a kind given twice: " + lines[i]);
		costs.kinds.push_back(std::move(kind));
	}
	if (costs.max_columns < 1)
		return std::unexpected("no products line");
	return costs;
}

std::string OpCosts::kind_of(const ggml_tensor *op)
{
	std::string kind = ggml_op_name(op->op);
	if (op->op == GGML_OP_UNARY)
		kind += std::string(".") + ggml_unary_op_name(ggml_get_unary_op(op));
	else if (op->op == GGML_OP_GLU)
		kind += std::string(".") + ggml_glu_op_name(ggml_get_glu_op(op));
	else if (const char *custom = model::custom_op_name(op))
		kind += std::string(".") + custom;
	kind += std::string(":") + ggml_type_name(op->type);
	if (op->src[0])
		kind += std::string(":") + ggml_type_name(op->src[0]->type);
	return kind;
}

double OpCosts::instruction_ns(const std::string &kind, int tokens) const
{
	const common::IndexedVector<double> *by_tokens = common::find_in(kinds, kind);
	if (!by_tokens)
		throw std::runtime_error(std::format(
			"an op {}: the ops' costs have no such kind (measured on the steps of a shard of each stage)",
			kind));
	if (!by_tokens->has(tokens - 1))
		throw std::runtime_error(
			std::format("an op {} in a step of {} tokens: its costs were measured for 1 to {}", kind,
				tokens, by_tokens->size()));
	return (*by_tokens)[tokens - 1];
}

std::string OpCosts::summary() const
{
	std::string text;
	for (const auto &[kind, by_tokens] : kinds) {
		text += (text.empty() ? "" : "; ") + kind + ":";
		for (double ns : by_tokens) {
			text += std::format(" {:.3f}", ns);
		}
	}
	return "ns an instruction, by tokens from 1: " + text +
		std::format("; outside graphs {:.3f}; an op alone {} instructions", outside_ns, single_op_instructions);
}

std::vector<std::string> OpCosts::plan_lines() const
{
	std::vector<std::string> lines;
	lines.push_back(std::format("ops {} {} {:.17g}", max_tokens, single_op_instructions, outside_ns));
	for (const auto &[kind, by_tokens] : kinds) {
		std::string line = "op " + kind;
		for (double ns : by_tokens) {
			line += std::format(" {:.17g}", ns);
		}
		lines.push_back(line);
	}
	return lines;
}

std::expected<OpCosts, std::string> OpCosts::parse(const std::vector<std::string> &lines)
{
	OpCosts costs;
	for (size_t i = 0; i < lines.size(); i++) {
		std::istringstream words(lines[i]);
		std::string word, more;
		words >> word;
		if (word == "ops") {
			if (i != 0 ||
				!(words >> costs.max_tokens >> costs.single_op_instructions >> costs.outside_ns) ||
				words >> more || costs.max_tokens < 1 || costs.outside_ns < 0)
				return std::unexpected(
					"ops <tokens> <instructions of an op alone> <ns an instruction outside graphs>, first: " +
					lines[i]);
			continue;
		}
		std::string kind;
		if (i == 0 || word != "op" || !(words >> kind))
			return std::unexpected("after ops, op <kind> <numbers>: " + lines[i]);
		common::IndexedVector<double> by_tokens(costs.max_tokens);
		bool is_whole = true;
		for (double &ns : by_tokens)
			is_whole = is_whole && (words >> ns) && ns >= 0;
		if (!is_whole || words >> more)
			return std::unexpected("an op line without " + std::to_string(costs.max_tokens) +
				" numbers of 0 or more: " + lines[i]);
		if (!costs.kinds.emplace(kind, std::move(by_tokens)).second)
			return std::unexpected("a kind given twice: " + lines[i]);
	}
	if (costs.max_tokens < 1)
		return std::unexpected("no ops line");
	return costs;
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
	std::expected<MatmulCosts, std::string> matmuls = MatmulCosts::parse(matmul_lines);
	if (!matmuls)
		throw std::runtime_error(std::format("the products' costs: {}", matmuls.error()));
	std::expected<OpCosts, std::string> others = OpCosts::parse(other_lines);
	if (!others)
		throw std::runtime_error(std::format("the other ops' costs: {}", others.error()));
	return { .matmuls = std::move(*matmuls), .others = std::move(*others) };
}

}  // namespace runtime
