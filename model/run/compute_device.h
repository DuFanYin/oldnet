// What a shard's steps are computed on.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>

#include "ggml-backend.h"
#include "ggml.h"

namespace model {

struct Model;

// Reads of the storage that are done: how many, and of how many bytes.
struct StorageReads {
	uint64_t count = 0, bytes = 0;
};

// This one is the host itself, at its own speed: only compute, and what the caller gives to be done, do anything. One
// that stands for a slower device makes each call last as long as it would there (runtime/emulated/).
//
// A Runner calls it on the thread that holds the node's CPU. Several requests' steps take turns on it, each on a
// thread of its own: a step that goes on after another says so (resume).
class ComputeDevice {
public:
	ComputeDevice() = default;
	virtual ~ComputeDevice() = default;
	ComputeDevice(const ComputeDevice &) = delete;
	ComputeDevice &operator=(const ComputeDevice &) = delete;

	virtual void begin_step() {}
	// This thread goes on after another used the device, or after it waited: its work counts from now.
	virtual void resume() {}
	// Computes the graph of a step of so many tokens. between_ops, if given, is called between two of its ops: the
	// step may yield the CPU there. The backend is a CPU backend of one thread then.
	virtual void compute(ggml_backend_t backend, ggml_cgraph *graph, int token_count,
		const std::function<void()> &between_ops = {});

	// The storage is read by `read`, for the step that goes on once it is done, ...
	virtual void read_storage(const std::function<StorageReads()> &read) { read(); }
	// ... or for a later one: the compute goes on meanwhile. The device has one such read at a time.
	virtual void read_storage_ahead(const std::function<StorageReads()> &read) { read(); }
	// Until the last read ahead is done. Returns the ns that the device waited for it.
	virtual uint64_t wait_for_read_ahead() { return 0; }

	// Work outside a step, done when this returns. `work` returns the bytes of memory that it went over.
	virtual void work_outside_step(const std::function<uint64_t()> &work) { work(); }

	struct Wait {
		uint64_t slept_ns = 0;
		uint64_t late_ns = 0;  // how long after the work was done it returned
	};
	// Until the device has done the work so far. Called before anything that it produced leaves this thread.
	[[nodiscard]] virtual Wait wait_until_done() { return {}; }
};

// Makes the device that a loaded model is computed on.
using MakeComputeDevice = std::function<std::unique_ptr<ComputeDevice>(const Model &model)>;

}  // namespace model
