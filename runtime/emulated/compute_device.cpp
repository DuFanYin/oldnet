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

#include "common/indexed_vector.h"
#include "common/numbers.h"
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
	  weights_(tensors_of(weights))
{
	cache_.max_bytes = spec.cache_bytes;
}

void EmulatedComputeDevice::check_costs(int token_count, int experts_per_token) const
{
	const MatmulCosts &matmuls = costs_.matmuls;
	if (matmuls.max_columns < token_count || matmuls.max_experts < experts_per_token ||
		costs_.others.max_tokens < token_count)
		throw std::runtime_error(std::format(
			"steps of up to {} tokens choosing {} experts each: the products' costs were measured up to {} and {}, "
			"the other ops' up to {} tokens",
			token_count, experts_per_token, matmuls.max_columns, matmuls.max_experts,
			costs_.others.max_tokens));
	const ggml_tensor *unknown = nullptr;  // the first by name
	for (const ggml_tensor *tensor : weights_)
		if (tensor->data && !ggml_is_transposed(tensor) && !matmuls.find(tensor) &&
			(!unknown || strcmp(tensor->name, unknown->name) < 0))
			unknown = tensor;
	if (unknown)
		throw std::runtime_error(std::format("the products' costs have no kind of {}, {} {} (rows of {}){}",
			unknown->name, ggml_type_name(unknown->type), buffer_type_of(unknown), unknown->ne[0],
			unknown->ne[2] > 1 ? " experts" : ""));
	if (!thread_counters().can_count_instructions())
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
	core_.begin_low_work(counted_from_);
	meter_.restart();
}

void EmulatedComputeDevice::charge_work()
{
	if (is_cpu_emulated()) {
		const uint64_t host_ns = static_cast<uint64_t>(
			costs_.others.outside_ns * static_cast<double>(meter_.spent().instructions));
		const uint64_t more_ns =
			static_cast<uint64_t>(spec_.extra_ns_per_other_ns * static_cast<double>(host_ns));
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
	counts_.storage_ns += spec_.storage.duration_ns(reads.count, reads.bytes);
	meter_.restart();
	return reads;
}

void EmulatedComputeDevice::read_storage(const std::function<StorageReads()> &read)
{
	const uint64_t began = device_ns();
	const StorageReads reads = read_on_host(read);
	if (is_cpu_emulated()) {
		// On the device's time, which is ahead of the clock.
		const uint64_t before = done_at_;
		const std::optional<uint64_t> ended =
			storage_thread_.wait(protocol::Priority::step, done_at_, { reads.count, reads.bytes });
		done_at_ = std::max(done_at_, ended.value_or(0));
		storage_waits_ns_ += done_at_ - before;
	} else {
		const uint64_t now = device_ns();
		storage_thread_.wait(protocol::Priority::step, now, { reads.count, reads.bytes, now - began });
		meter_.restart();
	}
}

void EmulatedComputeDevice::read_storage_ahead(const std::function<StorageReads()> &read)
{
	const uint64_t began = device_ns();
	const StorageReads reads = read_on_host(read);
	counts_.ahead_ops += reads.count;
	read_ahead_ = {};
	if (!storage_thread_.has_duration())
		return;
	// The device computes on while it reads.
	const auto end = std::make_shared<std::promise<uint64_t>>();
	read_ahead_ = end->get_future();
	storage_thread_.add_job(StorageAccess::read, protocol::Priority::step, is_cpu_emulated() ? done_at_ : began,
		[reads] { return StorageWork{ reads.count, reads.bytes }; },
		[end](uint64_t ended_at) { end->set_value(ended_at); });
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
		const uint64_t host_ns =
			static_cast<uint64_t>(costs_.others.outside_ns * static_cast<double>(spent.instructions));
		cache_.fill(bytes);
		if (bytes) {
			counts_.cold_ops++;
			counts_.cold_bytes += bytes;
		}
		charge(spent.cpu_ns,
			host_ns + static_cast<uint64_t>(spec_.extra_ns_per_other_ns * static_cast<double>(host_ns)), 0,
			bytes);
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
	if (!wakes_in_time) {  // by default the kernel may wake a thread later than asked
		prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
		wakes_in_time = true;
	}
	// The compute is the core's low work, which its high work pushes back, and the waits for the storage come after
	// it. More high work may be charged during the sleep, so the end is looked up again.
	const auto done_at = [&] {
		const uint64_t compute_ns = done_at_ - counted_from_ - storage_waits_ns_;
		return core_.low_work_ends_at(counted_from_, compute_ns) + storage_waits_ns_;
	};
	const uint64_t now = device_ns();
	uint64_t until = done_at();
	for (;;) {
		const uint64_t at = device_ns();
		if (until > at && spins) {
			while (device_ns() < until) {
			}
		} else if (until > at) {
			const timespec deadline = to_timespec(host_at(until));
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
	core_.end_low_work();  // until the next resume
	meter_.restart();
	return wait;
}

// Where an element of a tensor is.
static const char *place_in(const ggml_tensor *tensor, int64_t i0, int64_t i1, int64_t i2, int64_t i3)
{
	const auto offset = [&](int64_t index, int dimension) {
		return common::narrow<size_t>(index) * tensor->nb[dimension];
	};
	return static_cast<const char *>(tensor->data) + offset(i0, 0) + offset(i1, 1) + offset(i2, 2) + offset(i3, 3);
}

static int64_t id_at(const ggml_tensor *ids, int64_t i0, int64_t i1, int64_t i2)
{
	const char *place = place_in(ids, i0, i1, i2, 0);
	return ids->type == GGML_TYPE_I64 ? *reinterpret_cast<const int64_t *>(place)
					  : *reinterpret_cast<const int32_t *>(place);
}

// By expert of a product of experts: how many tokens chose it.
static common::IndexedVector<int> count_chosen(const ggml_tensor *op)
{
	const ggml_tensor *experts = op->src[0], *chosen = op->src[2];
	common::IndexedVector<int> tokens_by_expert(common::narrow<int>(experts->ne[2]), 0);
	for (int64_t token = 0; token < chosen->ne[1]; token++)
		for (int64_t i = 0; i < chosen->ne[0]; i++)
			if (const int expert = common::narrow<int>(id_at(chosen, i, token, 0));
				tokens_by_expert.has(expert))
				tokens_by_expert[expert]++;
	return tokens_by_expert;
}

// Of a product that reads weights: its compute is what the calibrated costs say that it takes the host, times the
// device's factor. Of experts, each one that is chosen costs its own bytes, at as many columns as tokens chose it.
EmulatedComputeDevice::ProductCost EmulatedComputeDevice::cost_of_product(const ggml_tensor *op) const
{
	const ggml_tensor *weights = op->src[0], *input = op->src[1];
	const MatmulCosts &costs = costs_.matmuls;
	const MatmulCosts::Kind *kind = costs.find(weights);
	if (!kind)
		throw std::runtime_error(std::format("a product with weights {} of a kind not calibrated ({})",
			weights->name, ggml_type_name(weights->type)));
	const double factor = 1 + spec_.extra_ns_per_op_ns;
	if (op->op != GGML_OP_MUL_MAT_ID) {
		// each of the input's matrices by the weights' one, or by its own
		const double host_ns =
			costs.dense_product_ns(*kind, matrix_bytes(weights), common::narrow<int>(input->ne[1]));
		return { .compute_ns = static_cast<uint64_t>(
				 factor * static_cast<double>(input->ne[2] * input->ne[3]) * host_ns),
			.weight_bytes = ggml_nbytes(weights) };
	}
	const ggml_tensor *chosen = op->src[2];
	const int64_t experts_per_token = chosen->ne[0], input_rows_per_token = input->ne[1];
	if (input_rows_per_token != 1 && input_rows_per_token != experts_per_token)
		throw std::runtime_error(std::format(
			"a product of experts {} with an input of {} rows a token, {} experts chosen: not a shape "
			"measured",
			weights->name, input_rows_per_token, experts_per_token));
	const uint64_t expert_bytes = ggml_nbytes(weights) / common::narrow<size_t>(weights->ne[2]);
	ProductCost cost;
	double host_ns = 0;
	for (const int columns : count_chosen(op))
		if (columns) {
			host_ns += static_cast<double>(expert_bytes) * costs.byte_ns_of(*kind, columns);
			cost.weight_bytes += expert_bytes;
		}
	host_ns += costs.fixed_ns_of_experts(*kind,
		input_rows_per_token == 1 ? ExpertsInput::row_a_token : ExpertsInput::row_an_expert,
		common::narrow<int>(experts_per_token), common::narrow<int>(chosen->ne[1]));
	cost.compute_ns = static_cast<uint64_t>(factor * host_ns);
	return cost;
}

// What an op reads and then writes goes through the cache, range by range. Of a table (GET_ROWS) an op reads the rows
// asked for, into a KV cache (SET_ROWS) it writes the rows given, and of experts (MUL_MAT_ID) it reads those chosen.
EmulatedComputeDevice::Touched EmulatedComputeDevice::touch_operands(const ggml_tensor *op)
{
	Touched touched;
	const auto touch = [&](const void *data, size_t bytes) {
		const uintptr_t begin = reinterpret_cast<uintptr_t>(data);
		touched.cold_bytes += cache_.touch(begin, begin + bytes);
		touched.bytes += bytes;
	};
	const auto touch_whole = [&](const ggml_tensor *tensor) { touch(tensor->data, ggml_nbytes(tensor)); };
	const ggml_tensor *first = op->src[0];
	if (op->op == GGML_OP_GET_ROWS) {
		const ggml_tensor *ids = op->src[1];
		const size_t row_bytes = ggml_row_size(first->type, first->ne[0]);
		for (int64_t i2 = 0; i2 < ids->ne[2]; i2++)
			for (int64_t i1 = 0; i1 < ids->ne[1]; i1++)
				for (int64_t i0 = 0; i0 < ids->ne[0]; i0++)
					touch(place_in(first, 0, id_at(ids, i0, i1, i2), i1, i2), row_bytes);
		touch_whole(ids);
		touch_whole(op);
		return touched;
	}
	if (op->op == GGML_OP_SET_ROWS) {
		const ggml_tensor *ids = op->src[1], *into = op->src[2];
		const size_t row_bytes = ggml_row_size(into->type, into->ne[0]);
		touch_whole(first);
		touch_whole(ids);
		for (int64_t i3 = 0; i3 < first->ne[3]; i3++)
			for (int64_t i2 = 0; i2 < first->ne[2]; i2++)
				for (int64_t i1 = 0; i1 < first->ne[1]; i1++)
					touch(place_in(into, 0, id_at(ids, i1, i2 % ids->ne[1], i3 % ids->ne[2]), i2,
						      i3),
						row_bytes);
		return touched;
	}
	const bool reads_experts = op->op == GGML_OP_MUL_MAT_ID && weights_.contains(first);
	if (reads_experts) {
		const ggml_tensor *chosen = op->src[2];
		common::IndexedVector<bool> is_touched(common::narrow<int>(first->ne[2]), false);
		for (int64_t token = 0; token < chosen->ne[1]; token++)
			for (int64_t i = 0; i < chosen->ne[0]; i++) {
				const int expert = common::narrow<int>(id_at(chosen, i, token, 0));
				if (!is_touched.has(expert) || is_touched[expert])
					continue;
				is_touched[expert] = true;
				touch(place_in(first, 0, 0, expert, 0), first->nb[2]);
			}
	}
	for (int i = reads_experts ? 1 : 0; i < GGML_MAX_SRC && op->src[i]; i++)
		touch_whole(op->src[i]);
	touch_whole(op);
	return touched;
}

uint64_t EmulatedComputeDevice::charge(
	uint64_t host_ns, uint64_t compute_ns, uint64_t single_op_ns, uint64_t cold_bytes)
{
	const auto [total_ns, memory_ns] = roofline(compute_ns, single_op_ns, cold_bytes, spec_.memory_gbs);
	done_at_ += total_ns;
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
	// The same ops in the same order as the whole graph's: the same numbers.
	in_graph_ = true;
	for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
		if (between_ops && i > 0) {
			between_ops();
			in_graph_ = true;  // another step may have used the device meanwhile
		}
		compute_op(backend, ggml_graph_node(graph, i), token_count);
	}
	in_graph_ = false;
	meter_.restart();
}

void EmulatedComputeDevice::compute_op(ggml_backend_t backend, ggml_tensor *op, int token_count)
{
	const uint64_t moved_before = moved_bytes(), charged_before = done_at_;
	const SingleOp::Cost cost = single_op_.compute(backend, op);
	const uint64_t moved = moved_bytes() - moved_before;
	const OpCharge charge = charge_op(op, cost, token_count);
	if (trace)
		trace->push_back({ .op = op->op,
			.name = op->name,
			.is_product = charge.is_product,
			.bytes = charge.bytes,
			.cold_bytes = charge.cold_bytes,
			.cpu_ns = cost.cpu_ns,
			.wall_ns = cost.wall_ns,
			.single_op_ns = charge.single_op_ns,
			.compute_ns = charge.compute_ns,
			.device_ns = done_at_ - charged_before,
			.moved_bytes = moved,
			.instructions = cost.instructions });
}

// A product is charged by its calibrated cost, another op by its instructions. Neither is charged by the CPU time that
// it took now, for that depends on how busy the host is.
EmulatedComputeDevice::OpCharge EmulatedComputeDevice::charge_op(
	const ggml_tensor *op, const SingleOp::Cost &host, int token_count)
{
	const uint64_t single_op_ns = costs_.matmuls.single_op_ns;
	OpCharge charged{ .is_product = is_product_of(op, weights_) };
	if (computes_nothing(op)) {
		done_at_ += single_op_ns;
		return charged;
	}
	charged.single_op_ns = single_op_ns;
	const Touched touched = touch_operands(op);
	charged.bytes = touched.bytes;
	charged.cold_bytes = touched.cold_bytes;
	if (charged.cold_bytes) {
		counts_.cold_ops++;
		counts_.cold_bytes += charged.cold_bytes;
	}
	if (charged.is_product) {
		const ProductCost cost = cost_of_product(op);
		charged.compute_ns = cost.compute_ns;
		charged.bytes = cost.weight_bytes;
		counts_.mm_bytes += cost.weight_bytes;
	} else {
		const uint64_t alone = costs_.others.single_op_instructions;
		const double host_ns = costs_.others.instruction_ns(OpCosts::kind_of(op), token_count) *
			static_cast<double>(host.instructions > alone ? host.instructions - alone : 0);
		charged.compute_ns = static_cast<uint64_t>(host_ns + spec_.extra_ns_per_op_ns * host_ns);
	}
	counts_.pad_ops_ns += charge(host.cpu_ns > single_op_ns ? host.cpu_ns - single_op_ns : 0, charged.compute_ns,
		single_op_ns, charged.cold_bytes);
	return charged;
}

}  // namespace runtime
