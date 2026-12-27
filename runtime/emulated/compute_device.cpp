#include "runtime/emulated/compute_device.h"

#include <sys/prctl.h>
#include <time.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "device/clock.h"
#include "protocol/io/storage.h"

using namespace device;
using namespace model;

namespace runtime {

EmulatedComputeDevice::EmulatedComputeDevice(const Weights &weights, const DeviceSpec &spec, const HostCosts &costs,
	SharedCore &core, StorageThread &storage_thread)
	: spec_(spec),
	  costs_(costs),
	  core_(core),
	  storage_thread_(storage_thread),
	  weights_(tensors_of(weights)),
	  mapped_(weights.mapped > 0)
{
	cache_.cap = spec.cache;
}

void EmulatedComputeDevice::check_costs(int token_count, int experts_a_token) const
{
	const MatmulCosts &matmuls = costs_.matmuls;
	if (matmuls.cols < token_count || matmuls.n_used < experts_a_token || costs_.others.cols < token_count)
		throw std::runtime_error(std::format(
			"steps of up to {} tokens choosing {} experts each: the products' costs were measured up to {} and {}, "
			"the other ops' up to {} tokens",
			token_count, experts_a_token, matmuls.cols, matmuls.n_used, costs_.others.cols));
	const ggml_tensor *w = nullptr;  // without a kind, the first by name
	for (const ggml_tensor *x : weights_)
		if (x->data && !ggml_is_transposed(x) && !matmuls.find(x) && (!w || strcmp(x->name, w->name) < 0))
			w = x;
	if (w)
		throw std::runtime_error(std::format("the products' costs have no kind of {}, {} {} (rows of {}){}",
			w->name, ggml_type_name(w->type), buft_of(w), w->ne[0], w->ne[2] > 1 ? " experts" : ""));
	if (!thread_counters().counts_instructions())
		throw std::runtime_error(
			"the host counts no instructions of this thread (kernel.perf_event_paranoid above "
			"2), by which the ops are charged");
}

void EmulatedComputeDevice::begin_step()
{
	counts_ = {};
	resume();
	cache_.clear();  // what ran between the steps took it
}

void EmulatedComputeDevice::resume()
{
	in_graph_ = false;
	done_at_ = counted_from_ = device_ns();
	storage_waits_ns_ = 0;
	core_.low_from(counted_from_);
	meter_.restart();
}

void EmulatedComputeDevice::charge_work()
{
	if (is_cpu_emulated()) {
		// the work itself, at what its instructions cost the host, and the device's more
		const uint64_t host_ns = (uint64_t)(costs_.others.sw * (double)meter_.spent().instructions);
		const uint64_t more_ns = (uint64_t)(spec_.sw * (double)host_ns);
		done_at_ += host_ns + more_ns;
		counts_.pad_ns += more_ns;
	}
	meter_.restart();
}

StorageReads EmulatedComputeDevice::read_on_host(const std::function<StorageReads()> &read)
{
	charge_work();
	const StorageReads reads = read();
	counts_.storage_cpu_ns += meter_.spent().cpu_ns;
	counts_.storage_ops += reads.count;
	counts_.storage_bytes += reads.bytes;
	counts_.storage_ns += spec_.storage.ns(reads.count, reads.bytes);
	meter_.restart();
	return reads;
}

void EmulatedComputeDevice::read_storage(const std::function<StorageReads()> &read)
{
	const uint64_t began = device_ns();
	const StorageReads reads = read_on_host(read);
	if (is_cpu_emulated()) {
		// on the device's time, which is ahead of the clock: the host's own time in it goes by meanwhile
		const uint64_t before = done_at_;
		const std::optional<uint64_t> ended =
			storage_thread_.wait(protocol::StorageTier::step, done_at_, { reads.count, reads.bytes });
		done_at_ = std::max(done_at_, ended.value_or(0));
		storage_waits_ns_ += done_at_ - before;
	} else {
		const uint64_t now = device_ns();
		storage_thread_.wait(protocol::StorageTier::step, now, { reads.count, reads.bytes, now - began });
		meter_.restart();
	}
}

void EmulatedComputeDevice::read_storage_ahead(const std::function<StorageReads()> &read)
{
	const uint64_t began = device_ns();
	const StorageReads reads = read_on_host(read);
	counts_.ahead_ops += reads.count;
	read_ahead_ = {};
	if (!storage_thread_.takes_time())
		return;
	// from where the device's work is, its compute going on; or from when the host began to read
	const auto end = std::make_shared<std::promise<uint64_t>>();
	read_ahead_ = end->get_future();
	storage_thread_.ask(protocol::StorageTier::step, is_cpu_emulated() ? done_at_ : began, [reads] {
		return StorageWork{ reads.count, reads.bytes };
	}, [end](uint64_t ended_at) { end->set_value(ended_at); });
}

uint64_t EmulatedComputeDevice::wait_for_read_ahead()
{
	charge_work();
	const uint64_t now = device_ns(), wanted_at = is_cpu_emulated() ? done_at_ : now;
	const uint64_t ended_at = read_ahead_.valid() ? read_ahead_.get() : 0;
	const uint64_t waited_ns = ended_at > wanted_at ? ended_at - wanted_at : 0;
	counts_.storage_wait_ns += waited_ns;
	if (is_cpu_emulated()) {
		done_at_ += waited_ns;
		storage_waits_ns_ += waited_ns;
	} else
		meter_.restart();
	return waited_ns;
}

void EmulatedComputeDevice::work_outside_step(const std::function<uint64_t()> &work)
{
	resume();
	const uint64_t bytes = work();
	if (is_cpu_emulated()) {
		const HostMeter::Spent spent = meter_.spent();
		const uint64_t host_ns = (uint64_t)(costs_.others.sw * (double)spent.instructions);
		cache_.fill(bytes);
		if (bytes) {
			counts_.cold_ops++;
			counts_.cold_bytes += bytes;
		}
		charge(spent.cpu_ns, host_ns + (uint64_t)(spec_.sw * (double)host_ns), 0, bytes);
	}
	sleep_until_done();
}

ComputeDevice::Wait EmulatedComputeDevice::wait_until_done()
{
	if (!in_graph_)
		charge_work();
	return sleep_until_done();
}

ComputeDevice::Wait EmulatedComputeDevice::sleep_until_done()
{
	if (!is_cpu_emulated())
		return {};
	static thread_local bool wakes_in_time = false;
	if (!wakes_in_time) {  // when asked, and not up to 50 us later
		prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
		wakes_in_time = true;
	}
	// The compute is the core's low work, which its high work pushes back; the waits for the storage are put after
	// it. More high work may be charged during the sleep, so it is looked at again after.
	const auto done_at = [&] {
		const uint64_t compute_ns = done_at_ - counted_from_ - storage_waits_ns_;
		return core_.low_end(counted_from_, compute_ns) + storage_waits_ns_;
	};
	const uint64_t now = device_ns();
	uint64_t until = done_at();
	for (;;) {
		const uint64_t t = device_ns();
		if (until > t && spins) {
			while (device_ns() < until) {
			}
		} else if (until > t) {
			const uint64_t h = host_at(until);  // the deadline on the host's clock, which the kernel keeps
			const timespec deadline = { (time_t)(h / 1000000000ull), (long)(h % 1000000000ull) };
			while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, nullptr) == EINTR) {
			}
		}
		const uint64_t again = done_at();
		if (again <= until)
			break;
		until = again;
	}
	const uint64_t woke = device_ns();
	const Wait wait{ .slept_ns = woke - now, .late_ns = woke > until ? woke - until : 0 };
	if (woke > now)
		counts_.slept_ns += std::min(woke, std::max(until, now)) - now;
	counts_.late_ns += wait.late_ns;
	done_at_ = counted_from_ = woke;
	storage_waits_ns_ = 0;
	core_.low_none();  // it does no work until the next resume
	meter_.restart();
	return wait;
}

// A product reading weights: the device's factor times what the host's calibrated costs say it takes, its
// weights' bytes and a product beyond them, at the columns multiplied (of experts, each chosen expert's
// bytes at the tokens chosen for it, and the product beyond them at its shape: the tokens, the experts each
// chooses, the input a row a token or a row a chosen expert); bytes: the weights read
uint64_t EmulatedComputeDevice::product_compute(const ggml_tensor *t, uint64_t *bytes) const
{
	const ggml_tensor *w = t->src[0], *x = t->src[1];
	const MatmulCosts &costs = costs_.matmuls;
	const MatmulCosts::Kind *k = costs.find(w);
	if (!k)
		throw std::runtime_error(std::format(
			"a product with weights {} of a kind not calibrated ({})", w->name, ggml_type_name(w->type)));
	const double f = 1 + spec_.ops;
	if (t->op == GGML_OP_MUL_MAT_ID) {
		const ggml_tensor *ids = t->src[2];
		std::vector<int64_t> cols(w->ne[2], 0);
		for (int64_t j = 0; j < ids->ne[1]; j++)
			for (int64_t i = 0; i < ids->ne[0]; i++) {
				const int32_t e =
					*(const int32_t *)((const char *)ids->data + j * ids->nb[1] + i * ids->nb[0]);
				if (e >= 0 && e < w->ne[2])
					cols[e]++;
			}
		const uint64_t per = ggml_nbytes(w) / w->ne[2];
		double ns = 0;
		*bytes = 0;
		for (int64_t c : cols)
			if (c) {
				ns += per * costs.at(*k, c);
				*bytes += per;
			}
		if (x->ne[1] != 1 && x->ne[1] != ids->ne[0])
			throw std::runtime_error(std::format(
				"a product of experts {} with an input of {} rows a token, {} experts chosen: not a shape "
				"measured",
				w->name, x->ne[1], ids->ne[0]));
		return (uint64_t)(f * (ns + costs.fixed_id(*k, x->ne[1] != 1, ids->ne[0], ids->ne[1])));
	}
	// each of x's matrices by the weights' (one, or one for each)
	const uint64_t per = ggml_nbytes(w) / (w->ne[2] * w->ne[3]);
	*bytes = ggml_nbytes(w);
	return (uint64_t)(f * (double)(x->ne[2] * x->ne[3]) * costs.ns(*k, per, x->ne[1]));
}

static int64_t id_at(const ggml_tensor *ids, int64_t i0, int64_t i1, int64_t i2)
{
	const char *p = (const char *)ids->data + i0 * ids->nb[0] + i1 * ids->nb[1] + i2 * ids->nb[2];
	return ids->type == GGML_TYPE_I64 ? *(const int64_t *)p : *(const int32_t *)p;
}

// What an op reads and then writes, by address, each range touched in the cache in turn: bytes, all of them;
// returns those not in the cache. Of a table (GET_ROWS) it reads the rows asked for, of a cache (SET_ROWS) it
// writes the rows given, of experts (MUL_MAT_ID with weights) it reads the experts chosen.
uint64_t EmulatedComputeDevice::cold_of(const ggml_tensor *t, uint64_t *bytes)
{
	uint64_t cold = 0;
	*bytes = 0;
	auto touch = [&](const void *p, size_t nb) {
		cold += cache_.touch((uintptr_t)p, (uintptr_t)p + nb);
		*bytes += nb;
	};
	auto whole = [&](const ggml_tensor *x) { touch(x->data, ggml_nbytes(x)); };
	const ggml_tensor *a = t->src[0];
	if (t->op == GGML_OP_GET_ROWS) {
		const ggml_tensor *ids = t->src[1];
		for (int64_t i2 = 0; i2 < ids->ne[2]; i2++)
			for (int64_t i1 = 0; i1 < ids->ne[1]; i1++)
				for (int64_t i0 = 0; i0 < ids->ne[0]; i0++)
					touch((const char *)a->data + id_at(ids, i0, i1, i2) * a->nb[1] +
							i1 * a->nb[2] + i2 * a->nb[3],
						ggml_row_size(a->type, a->ne[0]));
		whole(ids);
		whole(t);
		return cold;
	}
	if (t->op == GGML_OP_SET_ROWS) {  // the rows, their places, the tensor they are written into
		const ggml_tensor *ids = t->src[1], *into = t->src[2];
		whole(a);
		whole(ids);
		for (int64_t i3 = 0; i3 < a->ne[3]; i3++)
			for (int64_t i2 = 0; i2 < a->ne[2]; i2++)
				for (int64_t i1 = 0; i1 < a->ne[1]; i1++)
					touch((const char *)into->data +
							id_at(ids, i1, i2 % ids->ne[1], i3 % ids->ne[2]) * into->nb[1] +
							i2 * into->nb[2] + i3 * into->nb[3],
						ggml_row_size(into->type, into->ne[0]));
		return cold;
	}
	for (int k = 0; k < GGML_MAX_SRC && t->src[k]; k++) {
		const ggml_tensor *s = t->src[k];
		if (k == 0 && t->op == GGML_OP_MUL_MAT_ID && weights_.contains(s)) {
			const ggml_tensor *ids = t->src[2];
			std::vector<bool> used(s->ne[2], false);
			for (int64_t j = 0; j < ids->ne[1]; j++)
				for (int64_t i = 0; i < ids->ne[0]; i++) {
					const int64_t e = id_at(ids, i, j, 0);
					if (e >= 0 && e < s->ne[2] && !used[e]) {
						used[e] = true;
						touch((const char *)s->data + e * s->nb[2], s->nb[2]);
					}
				}
		} else
			whole(s);
	}
	whole(t);
	return cold;
}

uint64_t EmulatedComputeDevice::charge(uint64_t host_ns, uint64_t compute_ns, uint64_t over_ns, uint64_t cold_bytes)
{
	const uint64_t memory_ns = spec_.gbs > 0 ? (uint64_t)(cold_bytes / spec_.gbs) : 0;
	done_at_ += roofline(compute_ns, over_ns, cold_bytes, spec_.gbs);
	const uint64_t more_ns = compute_ns > host_ns ? compute_ns - host_ns : 0;
	counts_.pad_ns += more_ns;
	counts_.mem_ns += memory_ns;
	if (memory_ns > compute_ns)
		counts_.bound_ns += memory_ns - compute_ns;
	return more_ns;
}

void EmulatedComputeDevice::compute(
	ggml_backend_t backend, ggml_cgraph *graph, int token_count, const std::function<void()> &between_ops)
{
	charge_work();
	if (!is_cpu_emulated()) {
		ComputeDevice::compute(backend, graph, token_count, between_ops);
		return;
	}
	if (mapped_)
		throw std::runtime_error(
			"a graph reads weights in a file mapping: its page faults, the kernel reading the file, would be "
			"charged as compute (the CPU is emulated: the weights in the node's own memory)");
	// Op by op, the same ops in the same order: the same numbers.
	in_graph_ = true;
	for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
		if (between_ops && i > 0) {
			between_ops();
			in_graph_ = true;  // (another step may have used the device meanwhile: resume)
		}
		compute_op(backend, ggml_graph_node(graph, i), token_count);
	}
	in_graph_ = false;
	meter_.restart();
}

void EmulatedComputeDevice::compute_op(ggml_backend_t backend, ggml_tensor *op, int token_count)
{
	const uint64_t moved_before = trace && meter ? meter() : 0, charged_before = done_at_;
	const SingleOp::Cost cost = single_op_.compute(backend, op);
	const uint64_t moved = trace && meter ? meter() - moved_before : 0;
	// Running one op alone costs some CPU beyond the op: the least seen on ops that compute nothing.
	const uint64_t over_ns = costs_.matmuls.over;
	const bool product = is_product_of(op, weights_);
	uint64_t bytes = 0, cold = 0, compute_ns = 0;
	if (computes_nothing(op))
		done_at_ += over_ns;
	else {
		cold = cold_of(op, &bytes);
		if (cold) {
			counts_.cold_ops++;
			counts_.cold_bytes += cold;
		}
		// Neither is charged by the CPU it took now: that carries how fast the host's memory was, and how busy
		// the host. A product is charged by its calibrated cost, another op by its instructions.
		if (product) {
			compute_ns = product_compute(op, &bytes);
			counts_.mm_bytes += bytes;
		} else {
			const uint64_t alone = costs_.others.over;
			const double host_ns = costs_.others.at(OpCosts::kind_of(op), token_count) *
				(double)(cost.instructions > alone ? cost.instructions - alone : 0);
			compute_ns = (uint64_t)(host_ns + spec_.ops * host_ns);
		}
		counts_.pad_ops_ns +=
			charge(cost.cpu_ns > over_ns ? cost.cpu_ns - over_ns : 0, compute_ns, over_ns, cold);
	}
	if (trace)
		trace->push_back({ .op = op->op,
			.name = op->name,
			.product = product,
			.bytes = bytes,
			.cold = cold,
			.cpu = cost.cpu_ns,
			.wall = cost.wall_ns,
			.over = computes_nothing(op) ? 0 : over_ns,
			.compute = compute_ns,
			.device = done_at_ - charged_before,
			.moved = moved,
			.instr = cost.instructions });
}

}  // namespace runtime
