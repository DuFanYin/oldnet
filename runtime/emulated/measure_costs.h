// Measures what work costs the host's CPU (host_costs.h): the products on weights alone, the other ops on a shard's
// steps.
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

// Of products with 1 to max_columns columns, and of experts with 1 to max_experts a token. Each kind of weights is
// measured on the first rows of its largest matrix.
MatmulCosts measure_matmul_costs(
	ggml_backend_t backend, const std::vector<const ggml_tensor *> &weights, int max_columns, int max_experts);

// What a run of steps cost, noted op by op: the sum over the ops of one kind in the steps of one size, and over the
// work outside graphs. single_op_instructions: the fewest that an op took which computes nothing.
struct OpSamples {
	struct Sum {
		uint64_t count = 0, cpu_ns = 0, instructions = 0;
	};
	std::map<std::pair<std::string, int>, Sum> ops;
	Sum outside;
	uint64_t single_op_instructions = UINT64_MAX;
	// The least of several runs of the same steps, beyond what running an op alone takes (single_op_ns: of the
	// CPU). A kind that no step of some size had takes the cost of the nearest size.
	static OpCosts make_least_costs(const std::vector<OpSamples> &runs, int max_tokens, uint64_t single_op_ns);
};

// How busy the other hardware thread of this thread's core was since start: for the log beside what was measured.
class SiblingLoad {
public:
	void start();
	std::string summary() const;  // "CPU 8, its core's other thread CPU 40 0% busy (0 of 2 ticks) over 0.02 s"

private:
	struct Ticks {
		uint64_t busy = 0, total = 0;
	};
	static Ticks ticks_of(int cpu);  // since the host started

	int cpu_ = -1, sibling_ = -1;
	Ticks before_;
	uint64_t started_at_ = 0;
};

// The host at its own speed. It takes a step op by op, just as a small device's compute is charged
// (EmulatedComputeDevice), so what it notes is what is charged there. The products that read weights are left out.
class OpSampler final : public model::ComputeDevice {
public:
	explicit OpSampler(const model::Weights &weights)
		: weights_(tensors_of(weights))
	{
	}
	void sample_into(OpSamples &samples) { samples_ = &samples; }  // called before the first step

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
