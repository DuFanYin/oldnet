// What work costs the host's CPU, with its data in a core's cache: a small device's time is charged by it
// (compute_device.h). It is measured once for a run, before the nodes start (measure_costs.h), and every node has it
// from the plan's lines (runtime/run_plan.h).
#pragma once
#include <array>
#include <cstdint>
#include <expected>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "common/indexed_vector.h"
#include "ggml.h"
#include "model/weights.h"

namespace runtime {

// Bytes of one of the matrices that a tensor is made of.
size_t matrix_bytes(const ggml_tensor *tensor);

// The name of its buffer type. "plain": it is in no buffer.
std::string buffer_type_of(const ggml_tensor *tensor);

// A product that reads a tensor of the weights is charged by MatmulCosts, any other op by OpCosts. A vector counts as
// weights too: the shared expert's gate is one row.
std::unordered_set<const ggml_tensor *> tensors_of(const model::Weights &weights);
bool is_product_of(const ggml_tensor *op, const std::unordered_set<const ggml_tensor *> &weights);

// What a product of experts takes: the same row for each expert that a token chooses, or a row for each.
enum class ExpertsInput : uint8_t { row_a_token, row_an_expert };
inline constexpr std::array experts_inputs = { ExpertsInput::row_a_token, ExpertsInput::row_an_expert };

// The products that read weights: ns a byte of the weights, and ns a product beyond its bytes (its setup), by the kind
// of the weights and by how many columns they are multiplied with.
struct MatmulCosts {
	struct Kind {
		ggml_type type = GGML_TYPE_F32;
		std::string buffer_type;
		int64_t row_length = 0;
		bool is_experts = false;  // several matrices, multiplied by MUL_MAT_ID
		common::IndexedVector<double>
			byte_ns = {};  // [columns - 1]; of experts, with the columns of one expert
		// A product beyond its bytes: [columns - 1], or, of experts, by fixed_index.
		common::IndexedVector<double> fixed_ns = {};
		bool is_of(const ggml_tensor *weights) const;
	};
	int max_columns = 0, max_experts = 0;  // measured: columns of a product, experts a token
	std::vector<Kind> kinds;
	uint64_t single_op_ns = 0;                           // of the CPU, to run one op alone
	const Kind *find(const ggml_tensor *weights) const;  // null: no such kind was measured
	// Each throws if no product of so many columns was measured. Of experts: `tokens` tokens choose `experts` each.
	double byte_ns_of(const Kind &kind, int columns) const;
	double fixed_ns_of(const Kind &kind, int columns) const;
	double fixed_ns_of_experts(const Kind &kind, ExpertsInput input, int experts, int tokens) const;
	int fixed_index(ExpertsInput input, int experts, int tokens) const
	{
		const int before = input == ExpertsInput::row_an_expert ? max_experts : 0;
		return (before + experts - 1) * max_columns + tokens - 1;
	}
	double dense_product_ns(const Kind &kind, uint64_t bytes, int columns) const
	{
		return static_cast<double>(bytes) * byte_ns_of(kind, columns) + fixed_ns_of(kind, columns);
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
	int max_tokens = 0;                                          // measured: tokens of a step (0: nothing was)
	uint64_t single_op_instructions = 0;                         // to run one op alone
	double outside_ns = 0;                                       // an instruction of the work outside graphs
	std::map<std::string, common::IndexedVector<double>> kinds;  // [tokens - 1]: ns an instruction
	static std::string kind_of(const ggml_tensor *op);           // e.g. "UNARY.SILU:f32:f32"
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
