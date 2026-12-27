// Emulating a slower device: each resource charged by its own model with the
// device's numbers (device/spec.h, from the plan), an op taking as long as its slowest resource (roofline()).
// Compute: the device's factor times what the work costs the host with its data in a core's cache (MatmulCosts,
// OpCosts). Memory: the bytes an op moves that are not in the device's cache, at its bandwidth. Storage: a read waits
// the storage's latency and its bytes at its rate. The node computes at the host's speed and adds up when the work
// would be done on the device; settle() sleeps until then, pushed back by the high work charged meanwhile to the
// device's one core (device/core.h).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "device/memory.h"
#include "device/shared_device.h"
#include "device/spec.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model/run/host_costs.h"
#include "model/weights.h"

namespace model {

struct PadCounts {
	uint64_t mem_ns = 0, pad_ns = 0;              // the ops' memory time (their cold bytes at the device's
						      // bandwidth); padding added (the device's compute beyond the
						      // host's CPU)
	uint64_t bound_ns = 0;                        // of mem_ns, what is beyond the ops' compute (the device
						      // waiting on its memory)
	uint64_t mm_bytes = 0;                        // bytes of weights the products read
	uint64_t slept_ns = 0, late_ns = 0;           // ns slept; ns woken after the work was due
	uint64_t cold_ops = 0, cold_bytes = 0;        // ops (and work outside graphs) with bytes not in the cache,
						      // and those bytes
	uint64_t pad_ops_ns = 0;                      // of pad_ns, the graph ops'
	uint64_t storage_ops = 0, storage_bytes = 0;  // reads from the device's storage
	uint64_t storage_ns = 0;                      // the device's time for them
	uint64_t storage_cpu_ns = 0;                  // this thread's CPU in them (not padded)
	uint64_t ahead_ops = 0;        // of the reads, those ahead of the step wanting them (storage_ahead)
	uint64_t storage_wait_ns = 0;  // the device waiting for a read ahead (wait_storage)
};

// One op of a graph run op by op, as it was charged (pad-bench --ops)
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

struct CpuPad {
	device::DeviceSpec dev;                 // the device: the plan's (none: the host's own speed, no storage time)
	bool settle_spin = false;               // settle() spins until the work is due (pad-bench: to tell the thread
						// being idle from the rest)
	PadCounts n;                            // since the caller last cleared them
	std::vector<OpTrace> *trace = nullptr;  // each op computed with the CPU emulated appended, if set
	std::function<uint64_t()> meter;        // a count of bytes moved to and from memory, read around each op
						// for the trace, if set (resctrl's mbm_total_bytes)
	MatmulCosts costs;                      // calibrate()'s, or use()'s
	OpCosts op_costs;                       // use()'s
	// set: the ops' and the work's CPU and instructions summed into it, nothing charged (OpCosts measured)
	OpSamples *samples = nullptr;
	// the device (none: the compute has it to itself, and no storage): its one core, where its work from resume()
	// to settle() is low work (CpuPad's device time but the storage's waits) when the core is charged, which
	// settle() waits the end of; and its storage, where its reads wait their turns
	device::SharedDevice *shared = nullptr;

	explicit CpuPad(const Weights &w);
	~CpuPad();
	CpuPad(const CpuPad &) = delete;
	CpuPad &operator=(const CpuPad &) = delete;

	bool on() const { return dev.padded(); }
	// With the CPU emulated, once, before the first step: costs measured for these weights (MatmulCosts::measure),
	// for steps of up to cols tokens choosing n_used experts each; what the other thread of its core did
	// meanwhile (SiblingLoad). Or use() a table made for every node (the plan's): what it has no kind of, of
	// these weights, or of the steps (cols, n_used), "" if nothing. Either way a product's compute is then the
	// same every time it runs.
	std::string calibrate(ggml_backend_t be, int cols, int n_used, const std::function<bool()> &stop = {});
	std::string use(const MatmulCosts &table, int cols, int n_used);
	// ... and the other ops' and the work's (the plan's, or measured: OpSamples): what is wrong, "" if nothing
	// (steps of up to cols tokens; the host counting this thread's instructions)
	std::string use(const OpCosts &table, int cols);
	// whole, or op by op with padding, in a step of T tokens; between ops, between (if any: the step may let the
	// CPU go to another state's step there, model/run/runner.h's CpuTurn). Whole, between is called from ggml's
	// abort callback on be, which is set for the compute (a CPU backend of one thread: ggml calls it after each op
	// and the other threads would wait in a barrier meanwhile), and never aborts. An op that reads a file mapping
	// (weights mapped, model-check's mmap mode) would pad its page faults, the kernel reading the file, as compute:
	// with the CPU emulated, none may (it dies)
	void compute(ggml_backend_t be, ggml_cgraph *gf, int T, const std::function<void()> &between = {});
	void begin();  // a step begins: the cache is empty (what ran between steps took it)
	void point();  // pads this thread's work since the last point or graph (sw), by its instructions
	// Reads of the device's storage, ops of them, bytes in all, done on this thread since the last point, in
	// host_ns of wall clock: its CPU is not padded, and the device waits dev.storage for it, a step's read in the
	// storage's queue (device/storage.h; added to when the work is due; the CPU not emulated, waited for now, less
	// host_ns). Call point() before the read.
	void storage(uint64_t ops, uint64_t bytes, uint64_t host_ns);
	// ... a read ahead of the work that wants it (a prompt's next chunk's table rows): the device's compute goes on
	// meanwhile, the storage doing the read in its turn. For wait_storage before it is used (none: no storage
	// time).
	std::shared_ptr<device::SharedDevice::StorageEnd> storage_ahead(uint64_t ops, uint64_t bytes, uint64_t host_ns);
	// the device waits until the storage has it (the CPU not emulated, waited for now). Call point() before.
	void wait_storage(const std::shared_ptr<device::SharedDevice::StorageEnd> &read);
	// The work since the last point was on bytes of memory outside a graph (a state saved or loaded: what
	// it reads and writes): padded as an op on them (sw), all of them read from the device's memory
	void work(uint64_t bytes);
	void resume();      // another thread ran meanwhile (a step that waited at an all-reduce goes
			    // on; the Runner, and so this, is shared by its requests' threads):
			    // this thread's work counts from now, and the work is due from now
	uint64_t settle();  // waits until the work so far is due (before its result goes out); the
			    // ns it waited. Until the next resume() it does no work (on the core: none)

private:
	std::unordered_set<const ggml_tensor *> weights;  // products reading them are calibrated
	bool mapped = false;                              // some of them are in a file mapping
	device::DeviceCache cache;
	bool marked = false;              // since resume() (or a table taken): what this thread does counts
	uint64_t mark = 0, cpu_mark = 0;  // its instructions and its CPU time at the last point
	void marks();                     // ... now
	uint64_t due = 0;                 // when the work so far would be done on the device
	uint64_t start = 0;               // ... from when (resume, settle)
	uint64_t waits = 0;               // ... of it, waiting for the device's storage (not on its core)
	ggml_context *one_ctx = nullptr;  // a graph of one op
	ggml_cgraph *one = nullptr;
	// of the weights, those a product may read: any, a vector too (the shared expert's gate is one row, and once
	// the router is cut no matrix of the node's has its kind: f32 rows of n_embd)
	std::vector<const ggml_tensor *> products() const;
	void add(uint64_t ns);  // padding, added to when the work is due
	device::SharedDevice *core() const { return shared && shared->costs.on() ? shared : nullptr; }  // charged
	// work of host ns of CPU, compute ns on the device, over (running an op alone), cold bytes read from
	// the device's memory: the roofline added to when the work is due; returns the padding
	uint64_t charge(uint64_t host, uint64_t compute, uint64_t over, uint64_t cold);
	uint64_t product_compute(const ggml_tensor *t, uint64_t *bytes) const;  // ns on the device
	uint64_t cold_of(const ggml_tensor *t, uint64_t *bytes);                // what an op reads and writes
};

}  // namespace model
