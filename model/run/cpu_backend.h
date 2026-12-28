// The host's CPU as ggml's backend, with a pool of threads of its own: ggml would make a pool for each graph. The
// threads sleep between two graphs. A backend computes one graph at a time.
#pragma once
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

namespace model {

struct CpuBackend {
	ggml_threadpool_t pool = nullptr;
	ggml_backend_t backend = nullptr;

	explicit CpuBackend(int threads)
	{
		ggml_threadpool_params p = ggml_threadpool_params_default(threads);
		p.poll = 0;
		pool = ggml_threadpool_new(&p);
		backend = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(backend, threads);
		ggml_backend_cpu_set_threadpool(backend, pool);
	}
	~CpuBackend()
	{
		ggml_backend_free(backend);
		ggml_threadpool_free(pool);
	}
	CpuBackend(const CpuBackend &) = delete;
	CpuBackend &operator=(const CpuBackend &) = delete;
};

}  // namespace model
