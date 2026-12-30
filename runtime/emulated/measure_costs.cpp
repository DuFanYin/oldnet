#include "runtime/emulated/measure_costs.h"

#include <sched.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/parse_number.h"
#include "device/clock.h"

using namespace device;

namespace runtime {

OpCosts OpSamples::make_min_costs(const std::vector<OpSamples> &runs, int max_tokens, uint64_t single_op_ns)
{
	OpCosts costs;
	costs.max_tokens = max_tokens;
	uint64_t single_op_instructions = UINT64_MAX;
	for (const OpSamples &run : runs)
		single_op_instructions = std::min(single_op_instructions, run.single_op_instructions);
	costs.single_op_instructions = single_op_instructions == UINT64_MAX ? 0 : single_op_instructions;
	// Beyond running each op alone. Below 0: there is no instruction beyond.
	auto instruction_ns = [](const Sum &sum, uint64_t single_cpu_ns, uint64_t single_instructions) {
		const uint64_t cpu_ns =
			sum.cpu_ns > sum.count * single_cpu_ns ? sum.cpu_ns - sum.count * single_cpu_ns : 0;
		const uint64_t instructions = sum.instructions > sum.count * single_instructions
			? sum.instructions - sum.count * single_instructions
			: 0;
		return instructions ? common::ratio(cpu_ns, instructions) : -1.0;
	};
	std::map<std::string, std::map<int, double>> least_ns;
	double outside_ns = -1;
	for (const OpSamples &run : runs) {
		for (const auto &[key, sum] : run.ops)
			if (const double ns = instruction_ns(sum, single_op_ns, costs.single_op_instructions);
				ns >= 0) {
				auto [it, is_new] = least_ns[key.first].emplace(key.second, ns);
				if (!is_new)
					it->second = std::min(it->second, ns);
			}
		if (const double ns = instruction_ns(run.outside, 0, 0); ns >= 0 && (outside_ns < 0 || ns < outside_ns))
			outside_ns = ns;
	}
	costs.outside_ns = std::max(outside_ns, 0.0);
	for (const auto &[kind, measured] : least_ns) {
		common::IndexedVector<double> by_tokens(max_tokens);
		for (int tokens = 1; tokens <= max_tokens; tokens++) {
			int distance = INT32_MAX;
			for (const auto &[measured_tokens, ns] : measured)  // of two as near, the one of fewer
				if (std::abs(measured_tokens - tokens) < distance) {
					distance = std::abs(measured_tokens - tokens);
					by_tokens[tokens - 1] = ns;
				}
		}
		costs.kinds[kind] = std::move(by_tokens);
	}
	return costs;
}

namespace {

struct MeasuredKind {
	MatmulCosts::Kind kind;
	ggml_tensor *weights = nullptr;  // its largest matrix, the first by name of equals
};

// The kinds of these weights, in the order they are met.
std::vector<MeasuredKind> kinds_of(const std::vector<ggml_tensor *> &weights)
{
	std::vector<MeasuredKind> kinds;
	for (ggml_tensor *w : weights) {
		if (!w->data || ggml_is_transposed(w))
			continue;
		const auto same = std::find_if(kinds.begin(), kinds.end(),
			[&](const MeasuredKind &measured) { return measured.kind.is_of(w); });
		if (same == kinds.end()) {
			kinds.push_back({ .kind = { .type = w->type,
						  .buffer_type = buffer_type_of(w),
						  .row_length = w->ne[0],
						  .is_experts = w->ne[2] > 1 },
				.weights = w });
			continue;
		}
		const size_t bytes = matrix_bytes(w), max_bytes = matrix_bytes(same->weights);
		if (bytes > max_bytes || (bytes == max_bytes && strcmp(w->name, same->weights->name) < 0))
			same->weights = w;
	}
	return kinds;
}

// The products that a kind's costs are measured on, with the kind's weights in a core's cache: the weights' first rows,
// times inputs of every shape that a step has. Every product is made before the first is computed, and all of them lie
// in one buffer.
class KindBench {
public:
	KindBench(ggml_backend_t backend, SingleOp &single_op, const MeasuredKind &measured, int max_columns,
		int max_experts);
	~KindBench();
	KindBench(const KindBench &) = delete;
	KindBench &operator=(const KindBench &) = delete;

	// The CPU of running an op alone: the least of many runs of one that computes nothing.
	uint64_t measure_single_op();
	// A byte costs the difference of the products with more rows and with fewer over the difference in bytes. A
	// dense product costs beyond its bytes what the one with fewer rows took beyond them and beyond running an op
	// alone. Of experts, every column is the first expert's here.
	void measure_by_columns(MatmulCosts::Kind &kind, uint64_t single_op_ns);
	// Of experts, a product beyond its bytes, at every number of tokens that each choose the first of the experts:
	// on a few rows of each expert, less those rows' bytes. After measure_by_columns.
	void measure_fixed_of_experts(MatmulCosts::Kind &kind, uint64_t single_op_ns);

private:
	int64_t whole_groups(size_t bytes) const;  // of rows, in as many bytes
	ggml_tensor *first_rows(int64_t rows);     // of the weights, of every expert
	ggml_tensor *times_columns(ggml_tensor *rows, int columns);
	double bytes_of(int64_t rows) const  // of a matrix
	{
		return static_cast<double>(common::narrow<size_t>(rows) * weights_->nb[1]);
	}
	void fill_inputs();
	uint64_t min_cpu_ns(ggml_tensor *product, int runs = 8);

	ggml_backend_t backend_;
	SingleOp &single_op_;
	ggml_tensor *weights_;
	const bool experts_;
	const int max_columns_, max_experts_;
	// The weights' first rows in two sizes (fewer_rows_ 0: too few rows for two, and the one is measured less
	// running an op alone), and of experts a few.
	int64_t fewer_rows_, more_rows_, few_rows_;

	ggml_context *views_, *owners_;  // tensors that view others, and those with data of their own
	ggml_tensor *input_, *chosen_;   // the input's rows; the experts chosen, [choice, token]
	ggml_tensor *nothing_;           // an op that computes nothing
	common::IndexedVector<ggml_tensor *> fewer_, more_;  // [columns - 1]
	std::vector<ggml_tensor *> of_experts_;              // by MatmulCosts::fixed_index
	ggml_backend_buffer_t buffer_;
};

KindBench::KindBench(
	ggml_backend_t backend, SingleOp &single_op, const MeasuredKind &measured, int max_columns, int max_experts)
	: backend_(backend),
	  single_op_(single_op),
	  weights_(measured.weights),
	  experts_(measured.kind.is_experts),
	  max_columns_(max_columns),
	  max_experts_(max_experts),
	  fewer_rows_(whole_groups(128 << 10)),
	  more_rows_(whole_groups(512 << 10)),
	  few_rows_(whole_groups(0))
{
	if (fewer_rows_ >= more_rows_)
		fewer_rows_ = 0;
	const size_t tensors = common::narrow<size_t>(16 + 4 * max_columns + 4 * max_experts * max_columns);
	const ggml_init_params metadata = { ggml_tensor_overhead() * tensors, nullptr, true };
	views_ = ggml_init(metadata);
	owners_ = ggml_init(metadata);
	ggml_tensor *fewer = fewer_rows_ ? first_rows(fewer_rows_) : nullptr;
	ggml_tensor *more = first_rows(more_rows_);
	ggml_tensor *few = experts_ ? first_rows(few_rows_) : nullptr;
	const int64_t row_length = weights_->ne[0];
	const int64_t input_rows = experts_ ? int64_t{ max_experts } * max_columns : max_columns;
	input_ = ggml_new_tensor_2d(owners_, GGML_TYPE_F32, row_length, input_rows);
	chosen_ = ggml_new_tensor_2d(owners_, GGML_TYPE_I32, max_experts, max_columns);
	nothing_ = ggml_reshape_1d(views_, input_, row_length * input_rows);
	for (int columns = 1; columns <= max_columns; columns++) {
		if (fewer)
			fewer_.push_back(times_columns(fewer, columns));
		more_.push_back(times_columns(more, columns));
	}
	for (const ExpertsInput input : experts_inputs)
		for (int experts = 1; experts_ && experts <= max_experts; experts++)
			for (int tokens = 1; tokens <= max_columns; tokens++) {
				const int64_t rows_per_token = input == ExpertsInput::row_an_expert ? experts : 1;
				of_experts_.push_back(ggml_mul_mat_id(owners_, few,
					ggml_view_3d(views_, input_, row_length, rows_per_token, tokens, input_->nb[1],
						common::narrow<size_t>(rows_per_token) * input_->nb[1], 0),
					ggml_view_2d(views_, chosen_, experts, tokens, chosen_->nb[1], 0)));
			}
	buffer_ = ggml_backend_alloc_ctx_tensors(owners_, backend);
	if (!buffer_)
		throw std::runtime_error("calibrating the products: no memory");
	for (ggml_tensor *t = ggml_get_first_tensor(views_); t; t = ggml_get_next_tensor(views_, t))
		if (!t->buffer && t->view_src->buffer && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS)
			throw std::runtime_error(std::format("calibrating the products: a view of {}", weights_->name));
	fill_inputs();
}

KindBench::~KindBench()
{
	ggml_backend_buffer_free(buffer_);
	ggml_free(views_);
	ggml_free(owners_);
}

// Repacked weights interleave 8 rows: whole groups of them, one at least.
int64_t KindBench::whole_groups(size_t bytes) const
{
	const int64_t rows = std::max<int64_t>(8, common::narrow<int64_t>(bytes / weights_->nb[1]) / 8 * 8);
	const int64_t max_rows = weights_->ne[1] / 8 * 8;
	return std::min(rows, max_rows > 0 ? max_rows : weights_->ne[1]);
}

ggml_tensor *KindBench::first_rows(int64_t rows)
{
	ggml_tensor *w = weights_;
	return experts_ ? ggml_view_3d(views_, w, w->ne[0], rows, w->ne[2], w->nb[1], w->nb[2], 0)
			: ggml_view_2d(views_, w, w->ne[0], rows, w->nb[1], 0);
}

ggml_tensor *KindBench::times_columns(ggml_tensor *rows, int columns)
{
	const int64_t row_length = weights_->ne[0];
	if (!experts_)
		return ggml_mul_mat(owners_, rows, ggml_view_2d(views_, input_, row_length, columns, input_->nb[1], 0));
	return ggml_mul_mat_id(owners_, rows,
		ggml_view_3d(views_, input_, row_length, 1, columns, input_->nb[1], input_->nb[1], 0),
		ggml_view_2d(views_, chosen_, 1, columns, chosen_->nb[1], 0));
}

void KindBench::fill_inputs()
{
	std::vector<float> values(common::narrow<size_t>(ggml_nelements(input_)));
	uint32_t x = 1;
	for (float &value : values) {
		x = x * 1664525u + 1013904223u;
		value = (static_cast<float>(x >> 8) / 16777216.0f - 0.5f) * 0.2f;
	}
	ggml_backend_tensor_set(input_, values.data(), 0, ggml_nbytes(input_));
	std::vector<int32_t> experts(common::narrow<size_t>(ggml_nelements(chosen_)));
	for (size_t i = 0; i < experts.size(); i++)  // a token's experts differ while there are enough
		experts[i] = common::narrow<int32_t>(
			i % common::narrow<size_t>(max_experts_) % common::narrow<size_t>(weights_->ne[2]));
	ggml_backend_tensor_set(chosen_, experts.data(), 0, ggml_nbytes(chosen_));
}

uint64_t KindBench::min_cpu_ns(ggml_tensor *product, int runs)
{
	product->flags |= GGML_TENSOR_FLAG_COMPUTE;  // as building a graph marks its nodes
	uint64_t least = UINT64_MAX;
	for (int run = 0; run < runs; run++)
		least = std::min(least, single_op_.compute(backend_, product).cpu_ns);
	return least;
}

uint64_t KindBench::measure_single_op() { return min_cpu_ns(nothing_, 64); }

void KindBench::measure_by_columns(MatmulCosts::Kind &kind, uint64_t single_op_ns)
{
	const double fewer_bytes = bytes_of(fewer_rows_);
	const double more_bytes = bytes_of(more_rows_);
	for (int c = 0; c < max_columns_; c++) {
		const uint64_t more_ns = min_cpu_ns(more_[c]);
		const uint64_t fewer_ns = fewer_rows_ ? min_cpu_ns(fewer_[c]) : single_op_ns;
		const double byte_ns =
			more_ns > fewer_ns ? static_cast<double>(more_ns - fewer_ns) / (more_bytes - fewer_bytes) : 0;
		kind.byte_ns.push_back(byte_ns);
		if (!experts_)
			kind.fixed_ns.push_back(fewer_rows_
					? std::max(0.0,
						  static_cast<double>(fewer_ns) - static_cast<double>(single_op_ns) -
							  byte_ns * fewer_bytes)
					: 0);
	}
}

void KindBench::measure_fixed_of_experts(MatmulCosts::Kind &kind, uint64_t single_op_ns)
{
	const double expert_bytes = bytes_of(few_rows_);
	for (ggml_tensor *product : of_experts_) {
		const int64_t experts = product->src[2]->ne[0];
		const int tokens = common::narrow<int>(product->src[2]->ne[1]);
		// each expert chosen is so by every token; there are fewer when the kind has not so many
		const double bytes = static_cast<double>(std::min(experts, weights_->ne[2])) * expert_bytes;
		kind.fixed_ns.push_back(std::max(0.0,
			static_cast<double>(min_cpu_ns(product)) - static_cast<double>(single_op_ns) -
				bytes * kind.byte_ns[tokens - 1]));
	}
}

}  // namespace

MatmulCosts measure_matmul_costs(
	ggml_backend_t backend, const std::vector<ggml_tensor *> &weights, int max_columns, int max_experts)
{
	MatmulCosts costs;
	costs.max_columns = std::max(1, max_columns);
	costs.max_experts = std::max(1, max_experts);
	SingleOp single_op;
	for (MeasuredKind &measured : kinds_of(weights)) {
		KindBench bench(backend, single_op, measured, costs.max_columns, costs.max_experts);
		if (costs.kinds.empty())
			costs.single_op_ns = bench.measure_single_op();
		bench.measure_by_columns(measured.kind, costs.single_op_ns);
		if (measured.kind.is_experts)
			bench.measure_fixed_of_experts(measured.kind, costs.single_op_ns);
		costs.kinds.push_back(std::move(measured.kind));
	}
	return costs;
}

void SiblingLoad::start()
{
	cpu_ = sched_getcpu();
	sibling_ = -1;
	std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu_) + "/topology/thread_siblings_list");
	std::string list;
	file >> list;
	for (size_t at = 0; at < list.size();) {  // "8,40" or "8-9"
		const size_t end = list.find_first_of(",-", at);
		if (const std::optional<int> cpu = common::parse_number<int>(list.substr(at, end - at));
			cpu && cpu != cpu_) {
			sibling_ = *cpu;
			break;
		}
		at = end == std::string::npos ? end : end + 1;
	}
	before_ = ticks_of(sibling_);
	started_at_ = host_ns();  // on the clock that the kernel counts its ticks by
}

SiblingLoad::Ticks SiblingLoad::ticks_of(int cpu)
{
	if (cpu < 0)
		return {};
	std::ifstream file("/proc/stat");
	const std::string name = "cpu" + std::to_string(cpu);
	for (std::string line; std::getline(file, line);) {
		std::istringstream words(line);
		std::string word;
		words >> word;
		if (word != name)
			continue;
		uint64_t user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
		words >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal;
		const uint64_t busy = user + nice + system + irq + softirq + steal;
		return { .busy = busy, .total = busy + idle + iowait };
	}
	return {};
}

std::string SiblingLoad::summary() const
{
	if (sibling_ < 0)
		return std::format("CPU {}, its core's other thread not known", cpu_);
	const Ticks now = ticks_of(sibling_);
	const uint64_t busy = now.busy > before_.busy ? now.busy - before_.busy : 0;
	const uint64_t total = now.total > before_.total ? now.total - before_.total : 0;
	return std::format("CPU {}, its core's other thread CPU {} {:.0f}% busy ({} of {} ticks) over {:.2f} s", cpu_,
		sibling_, total ? 100.0 * static_cast<double>(busy) / static_cast<double>(total) : 0.0, busy, total,
		common::ns_to_s(host_ns() - started_at_));
}

void OpSampler::resume() { meter_.restart(); }

void OpSampler::compute(
	ggml_backend_t backend, ggml_cgraph *graph, int token_count, const std::function<void()> & /*between_ops*/)
{
	note_work();
	for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
		ggml_tensor *op = ggml_graph_node(graph, i);
		const SingleOp::Cost cost = single_op_.compute(backend, op);
		if (computes_nothing(op))
			samples_->single_op_instructions =
				std::min(samples_->single_op_instructions, cost.instructions);
		else if (!is_product_of(op, weights_)) {
			OpSamples::Sum &sum = samples_->ops[{ OpCosts::kind_of(op), token_count }];
			sum.count++;
			sum.cpu_ns += cost.cpu_ns;
			sum.instructions += cost.instructions;
		}
	}
	meter_.restart();
}

void OpSampler::read_storage(const std::function<model::StorageReads()> &read)
{
	note_work();
	read();
	meter_.restart();
}

uint64_t OpSampler::wait_for_read_ahead()
{
	note_work();
	return 0;
}

void OpSampler::work_outside_step(const std::function<uint64_t()> &work)
{
	resume();
	work();
	note_work();
}

model::ComputeDevice::Wait OpSampler::wait_until_done()
{
	note_work();
	return {};
}

void OpSampler::note_work()
{
	const HostMeter::Spent spent = meter_.spent();
	samples_->outside.count++;
	samples_->outside.cpu_ns += spent.cpu_ns;
	samples_->outside.instructions += spent.instructions;
	meter_.restart();
}

}  // namespace runtime
