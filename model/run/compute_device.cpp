#include "model/run/compute_device.h"

#include <stdexcept>

#include "ggml-cpu.h"

namespace model {

// between_ops is called from ggml's abort callback, which never aborts. ggml calls it after each op, on a backend of
// one thread. (On more threads the others would wait in a barrier meanwhile.)
void ComputeDevice::compute(
	ggml_backend_t backend, ggml_cgraph *graph, int /*token_count*/, const std::function<void()> &between_ops)
{
	if (between_ops)
		ggml_backend_cpu_set_abort_callback(backend, [](void *callback) {
			(*static_cast<const std::function<void()> *>(callback))();
			return false;
			// NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): ggml's callback data is a void *
		}, const_cast<std::function<void()> *>(&between_ops));
	const ggml_status status = ggml_backend_graph_compute(backend, graph);
	if (between_ops)
		ggml_backend_cpu_set_abort_callback(backend, nullptr, nullptr);
	if (status != GGML_STATUS_SUCCESS)
		throw std::runtime_error("compute failed");
}

}  // namespace model
