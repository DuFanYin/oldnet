// What the tests of the emulated device share.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "device/clock.h"
#include "device/spec.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "model/weights.h"
#include "protocol/io/network.h"
#include "runtime/emulated/compute_device.h"
#include "runtime/emulated/host_costs.h"
#include "runtime/emulated/measure_costs.h"
#include "runtime/emulated/shared_core.h"
#include "runtime/node/storage_thread.h"
#include "tests/check.h"

using namespace device;
using namespace model;
using namespace runtime;

// The compute node (device/spec.h) with its CPU emulated: 21.4 ns more for each ns of the host's, both kinds of work.
inline DeviceSpec duo()
{
	DeviceSpec d = make_duo256m();
	d.extra_ns_per_op_ns = d.extra_ns_per_other_ns = 21.4;
	return d;
}

// A small device for the graphs of a test: its core and its storage are its own.
struct SmallDevice {
	SharedCore core;
	StorageThread storage_thread;
	EmulatedComputeDevice device;

	SmallDevice(const Weights &weights, const DeviceSpec &spec, const HostCosts &costs)
		: storage_thread(spec.storage),
		  device(weights, spec, costs, core, storage_thread)
	{
	}
};

// The products' costs measured for these weights, for steps of up to cols tokens choosing n_used experts each.
inline MatmulCosts measured(const Weights &weights, ggml_backend_t backend, int cols, int n_used)
{
	std::vector<ggml_tensor *> tensors;
	for (const auto &[name, tensor] : weights.index)
		if (tensor->data && !ggml_is_transposed(tensor))
			tensors.push_back(tensor);
	return measure_matmul_costs(backend, tensors, cols, n_used);
}

// This thread retires n instructions in user mode, and up to some thousands more. It counts them, so a host that does
// not let the thread count its instructions fails the test here.
inline void retire(uint64_t n)
{
	CHECK(thread_counters().can_count_instructions());
	volatile uint64_t x = 0;
	const uint64_t end = thread_instructions() + n;
	while (thread_instructions() < end)
		for (uint64_t i = 0; i < 1000; i++)
			x = x + i;
}

// "op <kind>" and x for each of 8 tokens.
inline std::string op_line(const std::string &kind, double x)
{
	std::string l = "op " + kind;
	for (int T = 1; T <= 8; T++)
		l += " " + std::to_string(x);
	return l;
}

// The costs that these lines say (MatmulCosts, OpCosts). Throws what is wrong with them: the test fails (tests::run).
template <class Costs> Costs costs_of(const std::vector<std::string> &lines)
{
	auto costs = Costs::parse(lines);
	if (!costs)
		throw std::runtime_error(costs.error());
	return std::move(*costs);
}

// A made-up table of the other ops' costs, for steps of up to 8 tokens: 1 ns an instruction outside graphs (a million
// instructions take 1 ms of the host's), `over` instructions of an op alone, and the op lines given.
inline OpCosts made_up_ops(const std::vector<std::string> &ops, uint64_t over = 0)
{
	std::vector<std::string> ls = { "ops 8 " + std::to_string(over) + " 1" };
	ls.insert(ls.end(), ops.begin(), ops.end());
	return costs_of<OpCosts>(ls);
}

// A network that notes what it is given, and when.
struct NotedNetwork final : protocol::NodeNetwork {
	struct Sent {
		uint64_t at;
		int to;
		std::vector<char> bytes;
	};
	std::vector<Sent> sent;
	void send(int to, std::vector<char> &&bytes) override { sent.push_back({ device_ns(), to, std::move(bytes) }); }
};

// ADD, SILU, a reshape (nothing to do) and SCALE of [4096, 8].
inline ggml_cgraph *four_ops(ggml_context *ctx, ggml_tensor **c)
{
	ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 8),
		    *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 8);
	ggml_set_f32(a, 1);
	ggml_set_f32(b, 2);
	*c = ggml_add(ctx, a, b);
	ggml_tensor *f = ggml_scale(ctx, ggml_reshape_2d(ctx, ggml_silu(ctx, *c), 8192, 4), 2);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, f);
	return gf;
}
