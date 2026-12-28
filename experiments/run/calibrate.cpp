// calibrate: what work costs the host's CPU, once for a run, before its nodes start and for every node alike. A small
// device's time is charged by it (runtime/emulated/host_costs.h).
//
//   calibrate --plan F
//
// It prints the plan's lines (runtime/run_plan.h) for steps of up to the plan's chunk of tokens: the products' costs,
// of every kind of weights that the layout's shards hold, then the other ops', measured on the steps of a shard of each
// stage. The costs are ns at the frequency that the core ran at meanwhile, and the last line says it: "clock <GHz>". It
// is no line of the plan. What was measured, where and in how long goes to stderr.
#include <malloc.h>
#include <sys/resource.h>

#include <cstdio>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <print>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "device/clock.h"
#include "experiments/stand_ins.h"
#include "model/gguf_model.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"
#include "runtime/emulated/measure_costs.h"
#include "runtime/node/budget.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace experiments {

namespace {

// The frequency of the core while this thread worked: its cycles in user mode over its time there. (Of its time in the
// kernel no cycles are counted: device::ThreadCounters.)
class CoreFrequency {
public:
	void measure(const std::function<void()> &work)
	{
		const uint64_t cycles = thread_counters().read().cycles, ns = user_ns();
		work();
		cycles_ += thread_counters().read().cycles - cycles;
		ns_ += user_ns() - ns;
	}
	double ghz() const
	{
		if (!cycles_ || !ns_)
			throw std::runtime_error(
				"the host counts no cycles of this thread (kernel.perf_event_paranoid above 2): the clock the costs are measured at is not known");
		return (double)cycles_ / (double)ns_;
	}

private:
	static uint64_t user_ns()
	{
		rusage usage;
		getrusage(RUSAGE_THREAD, &usage);
		return (uint64_t)usage.ru_utime.tv_sec * 1000000000ull + (uint64_t)usage.ru_utime.tv_usec * 1000;
	}
	uint64_t cycles_ = 0, ns_ = 0;
};

// The layout's shards, as the nodes divide the layers.
struct Shards {
	Hparams hparams;
	Stages stages;
	int P = 1;
	int count() const { return stages.G() * P; }
	ShardSpec spec_of(int shard) const { return shard_spec(stages, P, shard / P, shard % P, hparams.n_vocab); }
	HeldTensors tensors_of(int shard, const TensorIndex &index) const
	{
		return shard_tensors(hparams, model_shard(hparams, spec_of(shard)), index);
	}
};

Shards shards_of(const GgufModel &gguf, const RunPlan &plan)
{
	Shards shards;
	shards.hparams.load(gguf);
	shards.P = plan.layout.P;
	// The division only says which shard of a stage is measured: a short context and no memory do for it, and a
	// longer context takes long to size. So whether this budget fits says nothing of the run: each node asks that
	// of the plan's own budget as it starts.
	Settings settings = plan.settings;
	settings.n_ctx = 49;
	DeviceSpec device = plan.devices.kinds[0].spec;
	device.memory_bytes = 0;
	shards.stages = layout_budget(gguf,
		{ .layout = plan.layout,
			.network = plan.network,
			.devices = Devices(device),
			.settings = settings,
			.is_timeout_set = plan.is_timeout_set,
			.graph_cap = compute_node.graph_cap_bytes() })
				.stages();
	return shards;
}

// ---------------------------------------------------------------- the products

// By shard, the names of the weights to measure: of each kind that a shard loads, the largest matrix, the first by name
// of equals. Also how many kinds there are.
struct WeightsToMeasure {
	std::map<int, std::set<std::string>> names_by_shard;
	size_t kind_count = 0;
};

WeightsToMeasure choose_weights(const TensorIndex &index, const Shards &shards)
{
	struct Largest {
		int shard = -1;
		std::string name;
		size_t matrix_bytes = 0;
	};
	using Kind = std::tuple<int, std::string, int64_t, bool>;  // type, buffer type, row length, of experts
	std::map<Kind, Largest> kinds;
	for (int shard = 0; shard < shards.count(); shard++)
		for (const PlacedTensor &w :
			Weights::placed(index, shards.tensors_of(shard, index), shards.hparams.n_used)) {
			Largest &largest = kinds[{ (int)w.type, w.buft, w.ne[0], w.ne[2] > 1 }];
			const size_t bytes = ggml_row_size(w.type, w.ne[0]) * w.ne[1];
			if (largest.shard < 0 || bytes > largest.matrix_bytes ||
				(bytes == largest.matrix_bytes && w.name < largest.name))
				largest = { shard, w.name, bytes };
		}
	WeightsToMeasure chosen;
	chosen.kind_count = kinds.size();
	for (const auto &[kind, largest] : kinds)
		chosen.names_by_shard[largest.shard].insert(largest.name);
	return chosen;
}

// Only the weights that are measured are read.
MatmulCosts measure_products(
	const TensorIndex &index, const Shards &shards, int max_columns, CoreFrequency &core_frequency)
{
	const uint64_t began_at = device_ns();
	const WeightsToMeasure chosen = choose_weights(index, shards);
	std::vector<std::unique_ptr<Weights>> loaded;
	std::vector<const ggml_tensor *> tensors;
	size_t bytes = 0;
	for (const auto &[shard, names] : chosen.names_by_shard) {
		HeldTensors chosen_tensors = shards.tensors_of(shard, index);
		std::erase_if(chosen_tensors, [&names](const auto &tensor) { return !names.contains(tensor.first); });
		loaded.push_back(std::make_unique<Weights>());
		loaded.back()->load(index, chosen_tensors, shards.hparams.n_used);
		for (const auto &[name, tensor] : loaded.back()->index)
			tensors.push_back(tensor);
		bytes += loaded.back()->bytes;
	}
	const uint64_t loaded_at = device_ns();
	const CpuBackend backend(1);
	SiblingLoad sibling;
	sibling.start();
	MatmulCosts costs;
	core_frequency.measure(
		[&] { costs = measure_matmul_costs(backend.backend, tensors, max_columns, shards.hparams.n_used); });
	const std::string where = sibling.summary();
	if (costs.kinds.size() != chosen.kind_count)
		throw std::runtime_error(std::format("{} kinds of weights in the layout's shards, {} measured",
			chosen.kind_count, costs.kinds.size()));
	std::println(stderr,
		"products of the {} shards of {} x {}: {} kinds, {:.1f} MiB of weights read in {:.2f} s, measured in "
		"{:.2f} s on {}: {}",
		shards.count(), shards.stages.G(), shards.P, costs.kinds.size(), bytes / 1048576.0,
		(loaded_at - began_at) / 1e9, (device_ns() - loaded_at) / 1e9, where, costs.summary());
	return costs;
}

// ---------------------------------------------------------------- the other ops

// Notes what each op costs in steps of the model, as a node computes them: from position 0, steps of 1, 2, ...
// max_token_count tokens in turn. Every count is run, and two of the index's blocks are completed: the step that
// completes one pools it, by ops of their own. After a step of one token come the shard's rows of the head, as in
// decoding. Every run starts from an empty KV cache and has the same inputs.
void sample_ops(Model &model, ggml_backend_t backend, int max_token_count, std::vector<OpSamples> &runs)
{
	std::vector<int> step_token_counts;
	int token_count = 0;
	while ((int)step_token_counts.size() < max_token_count || token_count < 2 * model.hp.kpool) {
		step_token_counts.push_back((int)step_token_counts.size() % max_token_count + 1);
		token_count += step_token_counts.back();
	}
	const std::vector<int32_t> tokens = stand_in_tokens((size_t)token_count, model.hp.n_vocab);
	const std::vector<float> hidden_state = stand_in_hidden_state(
		(size_t)stage_output_floats(model.shard().shard_hparams, model.shard().P) * (size_t)max_token_count);
	KvCache kv_cache;
	kv_cache.init(model, backend, token_count);
	OpSampler sampler(model.w);
	Runner runner(model, backend, { .device = &sampler });
	StandInCommunicator others(model.shard().P);
	StepOutput output;
	std::vector<float> logits;
	for (OpSamples &run : runs) {
		kv_cache.clear();
		sampler.sample_into(run);
		const int32_t *next = tokens.data();
		for (const int count : step_token_counts) {
			StepInput input;
			input.tokens = next;
			input.hidden_state = model.shard().has_embd ? nullptr : hidden_state.data();
			input.token_count = count;
			input.next_has_same_size = true;  // the next run has a step of the same size
			runner.run_step(kv_cache, input, output, model.shard().P > 1 ? &others : nullptr);
			if (count == 1)
				runner.compute_head(
					output.head_input.empty() ? hidden_state.data() : output.head_input.data(), 1,
					logits);
			next += count;
		}
	}
}

// On the first shard of each stage, loaded as its node loads it: every rank's ops are of the same kinds. single_op_ns:
// what running one op alone takes.
OpCosts measure_ops(const std::string &model_path, const Shards &shards, int max_token_count, uint64_t single_op_ns,
	CoreFrequency &core_frequency)
{
	constexpr int run_count = 3;  // the least of them counts
	const uint64_t began_at = device_ns();
	const CpuBackend backend(1);
	SiblingLoad sibling;
	sibling.start();
	std::vector<OpSamples> runs(run_count);
	for (int stage = 0; stage < shards.stages.G(); stage++) {
		Model model;
		if (!model.load(model_path, shards.spec_of(stage * shards.P)))
			throw std::runtime_error(std::format("stage {}'s first shard not loaded", stage));
		core_frequency.measure([&] { sample_ops(model, backend.backend, max_token_count, runs); });
	}
	const std::string where = sibling.summary();
	const OpCosts costs = OpSamples::make_min_costs(runs, max_token_count, single_op_ns);
	std::println(stderr, "ops of a shard of each of the {} stages: {} kinds, measured in {:.2f} s on {}: {}",
		shards.stages.G(), costs.kinds.size(), (device_ns() - began_at) / 1e9, where, costs.summary());
	return costs;
}

// ----------------------------------------------------------------

void print_lines(const std::vector<std::string> &lines)
{
	for (const std::string &line : lines)
		std::println("{}", line);
}

void calibrate(const RunPlan &plan)
{
	const int max_token_count = plan.settings.chunk_len;
	CoreFrequency core_frequency;
	Shards shards;
	uint64_t single_op_ns = 0;
	{  // the files' keys go before a weight is read, and the index of their tensors before the shards load
		TensorIndex index;
		{
			GgufModel gguf;
			gguf.open(plan.model);
			shards = shards_of(gguf, plan);
			index = std::move(gguf.index);
		}
		const MatmulCosts products = measure_products(index, shards, max_token_count, core_frequency);
		print_lines(products.plan_lines());
		single_op_ns = products.single_op_ns;
	}
	malloc_trim(0);
	print_lines(measure_ops(plan.model, shards, max_token_count, single_op_ns, core_frequency).plan_lines());
	std::println("clock {:.4f}", core_frequency.ghz());
}

}  // namespace

}  // namespace experiments

int main(int argc, char **argv)
try {
	if (argc != 3 || std::string(argv[1]) != "--plan")
		throw std::invalid_argument("usage: calibrate --plan F");
	experiments::calibrate(runtime::read_plan(argv[2]));
	return 0;
} catch (const std::exception &error) {
	std::println(stderr, "{}", error.what());
	return 1;
}
