#include "model/placing.h"

#include <cstring>

#include "ggml-cpp.h"
#include "ggml-cpu.h"

namespace model {

static ggml_backend_buffer_type_t cpu_repack_buft(ggml_backend_dev_t dev)
{
	ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
	// (a backend's function is found by its name, as a pointer to no type)
	auto fn = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
		ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
	if (!fn)
		return nullptr;
	for (ggml_backend_buffer_type_t *p = fn(dev); p && *p; p++)
		if (!strcmp(ggml_backend_buft_name(*p), "CPU_REPACK"))
			return *p;
	return nullptr;
}

// does the CPU device run a matrix product with a weight of this type and shape in buft? (asked the way llama.cpp asks)
static bool repack_supported(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, ggml_type type,
	const TensorPart &part, bool id, int n_used)
{
	ggml_init_params ip = { .mem_size = ggml_tensor_overhead() * 8, .mem_buffer = nullptr, .no_alloc = true };
	const ggml_context_ptr context(ggml_init(ip));
	ggml_context *c = context.get();
	ggml_tensor *w = ggml_new_tensor(c, type, part.n_dims, part.ne);
	ggml_tensor *op;
	if (id) {
		ggml_tensor *b = ggml_new_tensor_3d(c, GGML_TYPE_F32, w->ne[0], n_used, 512);
		op = ggml_mul_mat_id(c, w, b, ggml_new_tensor_2d(c, GGML_TYPE_I32, n_used, 512));
	} else
		op = ggml_mul_mat(c, w, ggml_new_tensor_2d(c, GGML_TYPE_F32, w->ne[0], 512));
	const ggml_backend_buffer_ptr dummy(ggml_backend_buft_alloc_buffer(buft, 0));
	w->buffer = dummy.get();
	const bool ok = ggml_backend_dev_supports_op(dev, op);
	w->buffer = nullptr;
	return ok;
}

Placing::Placing()
	: device_(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)),
	  repack_(device_ ? cpu_repack_buft(device_) : nullptr)
{
}

Place Placing::place_of(ggml_type type, const TensorPart &part, const HeldTensor &held, int n_used) const
{
	return repack_ && held.is_repackable && may_repack(part) &&
			repack_supported(device_, repack_, type, part, held.is_routed, n_used)
		? Place::repacked
		: Place::own_memory;
}

ggml_backend_buffer_type_t Placing::buffer_type(Place place) const
{
	return place == Place::repacked ? repack_ : ggml_backend_cpu_buffer_type();
}

}  // namespace model
