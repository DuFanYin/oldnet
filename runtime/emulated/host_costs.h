// What work costs the host's CPU, with its data in a core's cache: a small device's time is charged by it
// (compute_device.h). It is measured once for a run, before the nodes start (measure_costs.h), and every node has it
// from the plan's lines (runtime/run_plan.h).
#pragma once
#include <cstdint>
#include <expected>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "ggml.h"
#include "model/weights.h"

namespace runtime {

// The name of its buffer type. "plain": it is in no buffer.
std::string buffer_type_of(const ggml_tensor *tensor);

// A product that reads a tensor of the weights is charged by MatmulCosts, any other op by OpCosts. A vector counts as
// weights too: the shared expert's gate is one row.
std::unordered_set<const ggml_tensor *> tensors_of(const model::Weights &weights);
bool is_product_of(const ggml_tensor *op, const std::unordered_set<const ggml_tensor *> &weights);

// The products that read weights: ns a byte of the weights, and ns a product beyond its bytes (its setup), by the kind
// of the weights and by how many columns they are multiplied with.
struct MatmulCosts {
	struct Kind {
		int type = 0;  // ggml_type
		std::string buffer_type;
		int64_t row_length = 0;
		bool is_experts = false;      // several matrices, multiplied by MUL_MAT_ID
		std::vector<double> byte_ns;  // [columns - 1]; of experts, with the columns of one expert
		// A product beyond its bytes: [columns - 1], or, of experts, by fixed_index.
		std::vector<double> fixed_ns;
		bool is_of(const ggml_tensor *weights) const;
	};
	int max_columns = 0, max_experts = 0;  // measured: columns of a product, experts a token
	std::vector<Kind> kinds;
	uint64_t single_op_ns = 0;                           // of the CPU, to run one op alone
	const Kind *find(const ggml_tensor *weights) const;  // null: no such kind was measured
	// Each throws if no product of so many columns was measured. Of experts: `tokens` tokens choose `experts` each,
	// and the input has a row for each expert that a token chooses, or one row a token.
	double byte_ns_of(const Kind &kind, int64_t columns) const;
	double fixed_ns_of(const Kind &kind, int64_t columns) const;
	double fixed_ns_of_experts(const Kind &kind, bool has_row_an_expert, int64_t experts, int64_t tokens) const;
	size_t fixed_index(bool has_row_an_expert, int64_t experts, int64_t tokens) const
	{
		return (size_t)(((has_row_an_expert ? max_experts : 0) + experts - 1) * max_columns + tokens - 1);
	}
	double dense_product_ns(const Kind &kind, double bytes, int64_t columns) const
	{
		return bytes * byte_ns_of(kind, columns) + fixed_ns_of(kind, columns);
	}
	std::string summary() const;  // for a log
	// "products <columns> <experts a token> <ns of an op alone>", then a line a kind: "product <type> <buffer type>
	// <row length> dense|experts", byte_ns, fixed_ns.
	std::vector<std::string> plan_lines() const;
	// The table that such lines say, or what is wrong with them.
	[[nodiscard]] static std::expected<MatmulCosts, std::string> parse(const std::vector<std::string> &lines);
};

// The other ops, and the work outside graphs: ns an instruction that they retire in user mode
// (device::thread_instructions). By the kind of op, and by how many tokens its step has.
struct OpCosts {
	int max_tokens = 0;                                 // measured: tokens of a step (0: nothing was)
	uint64_t single_op_instructions = 0;                // to run one op alone
	double outside_ns = 0;                              // an instruction of the work outside graphs
	std::map<std::string, std::vector<double>> kinds;   // [tokens - 1]: ns an instruction
	static std::string kind_of(const ggml_tensor *op);  // e.g. "UNARY.SILU:f32:f32"
	double instruction_ns(const std::string &kind, int tokens) const;  // throws if it was not measured
	std::string summary() const;                                       // for a log
	// "ops <tokens> <instructions of an op alone> <ns an instruction outside graphs>", then a line a kind:
	// "op <kind>" and its ns an instruction, by tokens from 1.
	std::vector<std::string> plan_lines() const;
	// The table that such lines say, or what is wrong with them.
	[[nodiscard]] static std::expected<OpCosts, std::string> parse(const std::vector<std::string> &lines);
};

struct HostCosts {
	MatmulCosts matmuls;
	OpCosts others;
	// The two tables may be mixed, and lines of anything else are passed over. Throws std::runtime_error if one of
	// them is missing or is not whole.
	static HostCosts parse(const std::vector<std::string> &lines);
	static bool is_line(const std::string &line);  // of one of the two tables
};

}  // namespace runtime
