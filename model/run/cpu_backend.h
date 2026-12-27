// The host's CPU as ggml's backend, with a pool of threads that is made once and kept. Without one ggml makes a pool
// for every graph, and a step that is computed op by op (runtime/emulated/compute_device.h) computes a graph an op. One
// graph at a time is computed on a backend. Between graphs the pool's threads sleep.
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
