// The host's costs that a small device's time is charged by (compute_device.h): what a product reading weights costs
// the host with them in a core's cache (MatmulCosts), and what the other ops' and the work's instructions cost it
// (OpCosts); the plan's lines of both. measure_costs.h measures them.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "ggml.h"
#include "model/weights.h"

namespace runtime {

// the name of the buffer type of w's ("plain": none)
std::string buft_of(const ggml_tensor *w);

// The tensors that weights hold, and whether an op is a product that reads one of them. Such an op's compute is charged
// by MatmulCosts, any other's by OpCosts. Any weights count, a vector too: the shared expert's gate is one row, and
// once the router is cut no matrix of the node's has its kind (f32, rows of n_embd).
std::unordered_set<const ggml_tensor *> tensors_of(const model::Weights &weights);
bool is_product_of(const ggml_tensor *op, const std::unordered_set<const ggml_tensor *> &weights);

// The host's cost of a product reading weights with them in a core's cache: ns a byte of weights, and ns a
// product beyond its weights' bytes (its setup), by the weights' type, buffer type (CPU_REPACK: interleaved), row
// length and product (experts: MUL_MAT_ID), and the columns multiplied. Made once for a run, before its nodes start
// (the plan's products lines, runtime/run_plan.h).
struct MatmulCosts {
	struct Kind {
		int type = 0;                 // ggml_type
		std::string buft;             // the name of its buffer type ("plain": none)
		int64_t k = 0;                // the weights' row length
		bool experts = false;         // multiplied by MUL_MAT_ID (more than one matrix)
		std::vector<double> by_cols;  // [n - 1]: ns a byte at n columns (of experts, of an expert)
		// ns a product beyond its bytes: dense, [n - 1] at n columns; experts, [(s n_used + m - 1) cols + T -
		// 1] for T tokens choosing m experts each, with the input one row a token (s 0: up and gate) or one row
		// a chosen expert (s 1: down)
		std::vector<double> fixed;
	};
	int cols = 0, n_used = 0;  // the products measured: columns, experts a token
	std::vector<Kind> kinds;
	uint64_t over = 0;                             // CPU of running an op alone (the least of many empty ops)
	const Kind *find(const ggml_tensor *w) const;  // the kind of weights w, or none
	const Kind *find_kind(const Kind &k) const;    // the kind of k's type, buffer type, row length and product
	// ns a byte of a kind's weights at n columns; ns a dense product beyond its bytes at n columns; ns a product
	// of experts beyond its bytes, T tokens choosing m each, the input a row a chosen expert (each) or a token.
	// Past the table: none was measured, it dies.
	double at(const Kind &k, int64_t n) const;
	double fixed_at(const Kind &k, int64_t n) const;
	double fixed_id(const Kind &k, bool each, int64_t m, int64_t T) const;
	double ns(const Kind &k, double bytes, int64_t n) const { return bytes * at(k, n) + fixed_at(k, n); }
	std::string str() const;  // for a log
	// The plan's lines (runtime/run_plan.h): "products <cols> <n_used> <over ns>", then a line a kind, "product
	// <type> <buffer type> <row length> dense|experts" and its by_cols and fixed, in order
	std::vector<std::string> lines() const;
	// a table from such lines; false, and why, if they are not one
	bool parse(const std::vector<std::string> &lines, std::string &why);
};

// The host's cost of the ops that are not products reading weights, and of the work outside graphs, by the
// instructions they retire in user mode (device::thread_instructions): ns an instruction on a core whose other thread
// is idle, the op's data in its cache. By kind (kind_of) and by the step's tokens, 1 to cols. Made once for a run with
// the products' (the plan's ops and op lines, runtime/run_plan.h), from steps of a shard of each stage (OpSamples).
struct OpCosts {
	int cols = 0;       // steps of 1 to cols tokens (0: no table)
	uint64_t over = 0;  // instructions of running an op alone (the least on ops that do nothing)
	double sw = 0;      // ns an instruction of the work outside graphs
	std::map<std::string, std::vector<double>> kinds;  // [T - 1]: ns an instruction in a step of T tokens
	static std::string kind_of(const ggml_tensor *t);  // e.g. "UNARY.SILU:f32:f32"
	double at(const std::string &kind, int T) const;   // not in the table: it dies (nothing is guessed)
	std::string str() const;                           // for a log
	// "ops <cols> <instructions of an op alone> <ns an instruction outside graphs>", then a line a kind, "op <kind>
	// <ns an instruction at 1 token> ... <at cols>"
	std::vector<std::string> lines() const;
	bool parse(const std::vector<std::string> &lines, std::string &why);  // false, and why, if not one
};

// Both tables, as a plan of a small device carries them.
struct HostCosts {
	MatmulCosts matmuls;
	OpCosts others;
	// From lines of a plan, or of what calibrate printed. The two tables' lines may be mixed, and lines of anything
	// else are passed over. Throws std::runtime_error if a table is not there or not one.
	static HostCosts parse(const std::vector<std::string> &lines);
	static bool is_line(const std::string &line);  // of one of the tables
};

}  // namespace runtime
