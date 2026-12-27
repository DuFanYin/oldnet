// The host's costs a device's time is charged by (model/run/pad.h): what a product reading weights costs the host with
// them in a core's cache (MatmulCosts), and what the other ops' and the work's instructions cost it (OpCosts); the
// plan's lines of both; measuring them (MatmulCosts::measure, OpSamples), and how busy the core's other thread was
// meanwhile (SiblingLoad).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

namespace model {

// the name of the buffer type of w's ("plain": none)
std::string buft_of(const ggml_tensor *w);

// The host's cost of a product reading weights with them in a core's cache: ns a byte of weights, and ns a
// product beyond its weights' bytes (its setup), by the weights' type, buffer type (CPU_REPACK: interleaved), row
// length and product (experts: MUL_MAT_ID), and the columns multiplied. Made once for a run, before its nodes start
// (the plan's products lines, runtime/run_plan.h); a node whose plan has none measures its own.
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
	// Measures them for these weights (each kind's largest matrix, its first rows) on be, 1 to cols columns and of
	// experts 1 to n_used a token. stop, if set, is asked between kinds: true, it returns what it has.
	static MatmulCosts measure(ggml_backend_t be, const std::vector<const ggml_tensor *> &weights, int cols,
		int n_used, const std::function<bool()> &stop = {});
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

// What CpuPad saw while it measured (samples set, nothing charged): of each kind of op at each step's tokens, its
// ops, their CPU and their instructions, summed; of the work outside graphs, its CPU and instructions; the
// least instructions of an op that does nothing. least() makes the table of several runs of the same steps.
struct OpSamples {
	struct Sum {
		uint64_t n = 0, cpu = 0, instr = 0;
	};
	std::map<std::pair<std::string, int>, Sum> ops;
	Sum sw;
	uint64_t over = UINT64_MAX;
	// Each kind at each T its least ns an instruction over the runs, beyond running an op alone (over_cpu ns of
	// CPU: MatmulCosts::over; the runs' least instructions): steps of 1 to cols tokens; a T a kind was not seen at
	// takes the nearest T's. Of the work outside graphs, the least too.
	static OpCosts least(const std::vector<OpSamples> &runs, int cols, uint64_t over_cpu);
};

// How busy the other hardware thread of the core this thread runs on was between start() and line()
// (/proc/stat, in the kernel's ticks of 10 ms)
struct SiblingLoad {
	int cpu = -1, sibling = -1;
	uint64_t busy = 0, total = 0, t0 = 0;
	void start();
	std::string line() const;  // "CPU 8, its core's other thread CPU 40 0% busy (0 of 2 ticks) over 0.02 s"
	static void ticks(int cpu, uint64_t &busy, uint64_t &total);  // so far (/proc/stat)
};

}  // namespace model
