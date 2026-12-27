// A small device that a shard's steps are computed on, emulated: the host computes at its own speed, and what the steps
// made leaves once the small device would have made it.
//
// Each of the device's resources is charged by its own numbers (device/spec.h, from the plan), and an op takes as long
// as its slowest one (device_cache.h, roofline).
// - Compute: what the work costs the host with its data in a core's cache (host_costs.h), times the device's factor.
// - Memory: the bytes an op moves that are not in the device's cache, at its bandwidth.
// - Storage: a read waits its turn in the storage's queue, and takes the storage's latency and its bytes at its rate.
// The charges add up to when the device would be done. wait_until_done sleeps until then. The high work that is charged
// to the device's core meanwhile (device/core.h) pushes it back.
//
// A spec may give the storage alone. Then the CPU is the host's own, and only the reads of the storage are waited for.
#pragma once
#include <cstdint>
#include <functional>
#include <future>
#include <string>
#include <unordered_set>
#include <vector>

#include "device/spec.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model/run/compute_device.h"
#include "model/weights.h"
#include "runtime/emulated/device_cache.h"
#include "runtime/emulated/host_costs.h"
#include "runtime/emulated/host_meter.h"
#include "runtime/emulated/shared_core.h"
#include "runtime/node/storage_thread.h"

namespace runtime {

// What a step was charged, since it began.
struct PadCounts {
	uint64_t mem_ns = 0;           // the ops' memory time: their bytes not in the cache, at the bandwidth
	uint64_t bound_ns = 0;         // ... of it, beyond the ops' compute: the device waiting on its memory
	uint64_t pad_ns = 0;           // the device's compute beyond the host's
	uint64_t pad_ops_ns = 0;       // ... of it, the graph ops'
	uint64_t mm_bytes = 0;         // the bytes of weights that products read
	uint64_t cold_ops = 0;         // the ops (and work outside graphs) with bytes not in the cache
	uint64_t cold_bytes = 0;       // ... and those bytes
	uint64_t slept_ns = 0;         // in wait_until_done
	uint64_t late_ns = 0;          // woken after the work was done
	uint64_t storage_ops = 0;      // the reads of the storage
	uint64_t storage_bytes = 0;    // ... their bytes
	uint64_t storage_ns = 0;       // ... the device's time for them
	uint64_t storage_cpu_ns = 0;   // ... this thread's CPU in them, which is not charged
	uint64_t ahead_ops = 0;        // ... of them, those ahead of the step that wants them
	uint64_t storage_wait_ns = 0;  // the device waiting for a read ahead
};

// One op as it was charged (pad-bench --ops).
struct OpTrace {
	int op = 0;                            // ggml_op
	std::string name;                      // the tensor's
	bool product = false;                  // a product reading weights
	uint64_t bytes = 0;                    // a product: its weights read; another op: what it reads and writes
	uint64_t cold = 0;                     // of what it reads and writes, the bytes not in the cache
	uint64_t cpu = 0, wall = 0, over = 0;  // on the host; over: of cpu, running an op alone
	uint64_t compute = 0;                  // the device's compute for it
	uint64_t device = 0;                   // the device's time charged for it
	uint64_t moved = 0;                    // the meter's bytes over the op (0 without a meter)
	uint64_t instr = 0;                    // the instructions it retired on the host (device::thread_instructions)
};

class EmulatedComputeDevice final : public model::ComputeDevice {
public:
	// weights: of the model that is computed. costs: needed if the spec's CPU is emulated. core: the device's,
	// which the steps' compute waits behind (one of no costs, if nothing else uses it). storage_thread: the node's.
	EmulatedComputeDevice(const model::Weights &weights, const device::DeviceSpec &spec, const HostCosts &costs,
		SharedCore &core, StorageThread &storage_thread);

	// Throws if the costs do not say what steps of so many tokens, choosing so many experts each, take with these
	// weights, or if the host does not count this thread's instructions.
	void check_costs(int token_count, int experts_a_token) const;

	void begin_step() override;
	void resume() override;
	void compute(ggml_backend_t backend, ggml_cgraph *graph, int token_count,
		const std::function<void()> &between_ops = {}) override;
	void read_storage(const std::function<model::StorageReads()> &read) override;
	void read_storage_ahead(const std::function<model::StorageReads()> &read) override;
	uint64_t wait_for_read_ahead() override;
	void work_outside_step(const std::function<uint64_t()> &work) override;
	Wait wait_until_done() override;

	// ---- for pad-bench
	const PadCounts &counts() const { return counts_; }
	std::vector<OpTrace> *trace = nullptr;  // each op computed is appended, if set
	std::function<uint64_t()> meter;  // a count of bytes moved to and from memory, read around each op for the
					  // trace, if set (resctrl's mbm_total_bytes)
	bool spins = false;               // waits by spinning, to tell the thread being idle from the rest

private:
	bool is_cpu_emulated() const { return spec_.padded(); }
	void charge_work();  // this thread's work between the graphs, since it was last charged
	void compute_op(ggml_backend_t backend, ggml_tensor *op, int token_count);
	// Charges work that took host_ns of CPU here and takes compute_ns there, over_ns besides (running an op alone),
	// and cold_bytes from the device's memory. Returns the device's compute beyond the host's.
	uint64_t charge(uint64_t host_ns, uint64_t compute_ns, uint64_t over_ns, uint64_t cold_bytes);
	uint64_t product_compute(const ggml_tensor *t, uint64_t *bytes) const;  // ns on the device
	uint64_t cold_of(const ggml_tensor *t, uint64_t *bytes);                // what an op reads and writes
	model::StorageReads read_on_host(const std::function<model::StorageReads()> &read);
	Wait sleep_until_done();

	const device::DeviceSpec spec_;
	const HostCosts costs_;
	SharedCore &core_;
	StorageThread &storage_thread_;
	const std::unordered_set<const ggml_tensor *> weights_;
	const bool mapped_;  // some of the weights are in a file mapping
	DeviceCache cache_;
	HostMeter meter_;
	SingleOp single_op_;
	PadCounts counts_;

	uint64_t done_at_ = 0;              // when the device would have done the work so far
	uint64_t counted_from_ = 0;         // ... the work since then
	uint64_t storage_waits_ns_ = 0;     // ... of that time, waiting for the storage: not on the core
	bool in_graph_ = false;             // compute is between two ops: each op is charged, and nothing between them
	std::future<uint64_t> read_ahead_;  // when the last read ahead ended
};

}  // namespace runtime
