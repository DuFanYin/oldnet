// Measuring the host's costs (host_costs.h), once for a run: the products' on weights alone (measure_matmul_costs), the
// other ops' on a shard's steps, computed op by op on a device that notes each op's cost (OpSampler, OpSamples). And
// how busy the core's other thread was meanwhile (SiblingLoad).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/run/compute_device.h"
#include "model/weights.h"
#include "runtime/emulated/host_costs.h"
#include "runtime/emulated/host_meter.h"

namespace runtime {

// The costs of products with these weights (each kind's largest matrix, its first rows) on the backend, of 1 to cols
// columns and of experts 1 to n_used a token.
MatmulCosts measure_matmul_costs(
	ggml_backend_t be, const std::vector<const ggml_tensor *> &weights, int cols, int n_used);

// What was seen while a shard's steps were measured (OpSampler): of each kind of op at each step's tokens, its ops,
// their CPU and their instructions, summed; of the work outside graphs, its CPU and instructions; the least
// instructions of an op that does nothing. least() makes the table of several runs of the same steps.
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

// The host at its own speed, op by op as a small device's compute is charged (EmulatedComputeDevice), so that what it
// notes is what is charged there. It notes each op but the products of weights, and the work between the graphs.
class OpSampler final : public model::ComputeDevice {
public:
	explicit OpSampler(const model::Weights &weights)
		: weights_(tensors_of(weights))
	{
	}
	void sample_into(OpSamples &samples) { samples_ = &samples; }  // before the first step

	void begin_step() override { resume(); }
	void resume() override;
	// The step keeps the CPU to the graph's end: between_ops is not called.
	void compute(ggml_backend_t backend, ggml_cgraph *graph, int token_count,
		const std::function<void()> &between_ops = {}) override;
	void read_storage(const std::function<model::StorageReads()> &read) override;
	void read_storage_ahead(const std::function<model::StorageReads()> &read) override { read_storage(read); }
	uint64_t wait_for_read_ahead() override;
	void work_outside_step(const std::function<uint64_t()> &work) override;
	Wait wait_until_done() override;

private:
	void note_work();  // since the last graph, or since resume

	const std::unordered_set<const ggml_tensor *> weights_;
	OpSamples *samples_ = nullptr;
	HostMeter meter_;
	SingleOp single_op_;
};

}  // namespace runtime
