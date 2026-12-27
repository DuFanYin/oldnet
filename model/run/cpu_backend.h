// The host's CPU as ggml's backend, with a threadpool of its own made with it and kept (CpuBackend). Given none, ggml
// makes a threadpool for every graph it computes and frees it after (its KV cache, its workers' states, and the threads
// beyond the first made and joined): with the CPU emulated a step is computed op by op, a graph of one node each
// (runtime/emulated/compute_device.h), so that was two allocations an op, some 460 a prompt's step, on the heap pages
// the step's other passing allocations touch. One graph at a time is computed on a backend, as before (its work buffer
// is one too: a node's steps take the CPU in turns), so one pool serves them all. With more than one thread its workers
// sleep between graphs, not poll.
#pragma once
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

namespace model {

struct CpuBackend {
	ggml_threadpool_t pool = nullptr;
	ggml_backend_t be = nullptr;

	explicit CpuBackend(int threads)
	{
		ggml_threadpool_params p = ggml_threadpool_params_default(threads);
		p.poll = 0;
		pool = ggml_threadpool_new(&p);
		be = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(be, threads);
		ggml_backend_cpu_set_threadpool(be, pool);
	}
	~CpuBackend()
	{
		ggml_backend_free(be);
		ggml_threadpool_free(pool);
	}
	CpuBackend(const CpuBackend &) = delete;
	CpuBackend &operator=(const CpuBackend &) = delete;
};

}  // namespace model
