#include "runtime/emulated/host_meter.h"

#include <stdexcept>

#include "device/clock.h"

using namespace device;

namespace runtime {

void HostMeter::restart()
{
	instructions_ = thread_instructions();
	cpu_ns_ = thread_cpu_ns();
}

HostMeter::Spent HostMeter::spent() const
{
	const uint64_t instructions = thread_instructions(), cpu_ns = thread_cpu_ns();
	return { cpu_ns > cpu_ns_ ? cpu_ns - cpu_ns_ : 0,
		instructions > instructions_ ? instructions - instructions_ : 0 };
}

SingleOp::SingleOp()
	: context_(ggml_init({ ggml_graph_overhead_custom(1, false), nullptr, true })),
	  graph_(ggml_new_graph_custom(context_, 1, false))
{
}

SingleOp::~SingleOp() { ggml_free(context_); }

SingleOp::Cost SingleOp::compute(ggml_backend_t backend, ggml_tensor *op)
{
	ggml_graph_clear(graph_);
	ggml_graph_add_node(graph_, op);
	const uint64_t instructions = thread_instructions();
	const uint64_t began = device_ns(), cpu_ns = thread_cpu_ns();
	if (ggml_backend_graph_compute(backend, graph_) != GGML_STATUS_SUCCESS)
		throw std::runtime_error("compute failed");
	Cost cost;
	cost.cpu_ns = thread_cpu_ns() - cpu_ns;
	cost.wall_ns = device_ns() - began;
	cost.instructions = thread_instructions() - instructions;
	return cost;
}

bool computes_nothing(const ggml_tensor *op)
{
	return op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW ||
		op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE;
}

}  // namespace runtime
