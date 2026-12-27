// What work costs the host: this thread's CPU time and the instructions it retires.
#pragma once
#include <cstdint>

#include "ggml-backend.h"
#include "ggml.h"

namespace runtime {

// What this thread did since a moment.
class HostMeter {
public:
	struct Spent {
		uint64_t cpu_ns = 0, instructions = 0;
	};
	void restart();  // from now
	Spent spent() const;

private:
	uint64_t cpu_ns_ = 0, instructions_ = 0;
};

// Computes ops one at a time, each in a graph of its own.
class SingleOp {
public:
	SingleOp();
	~SingleOp();
	SingleOp(const SingleOp &) = delete;
	SingleOp &operator=(const SingleOp &) = delete;

	struct Cost {
		uint64_t cpu_ns = 0, wall_ns = 0, instructions = 0;
	};
	Cost compute(ggml_backend_t backend, ggml_tensor *op);

private:
	ggml_context *context_;
	ggml_cgraph *graph_;
};

// Whether an op only says how data is laid out, and computes nothing.
bool computes_nothing(const ggml_tensor *op);

}  // namespace runtime
