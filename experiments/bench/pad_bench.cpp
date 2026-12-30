// pad-bench: what the time of one shard's steps is made of. The steps are computed as a node computes them, and its
// device's time is charged (runtime/emulated/compute_device.h). The all-reduces return at once, or after --ar-us.
//
//   pad-bench --model M --layout G P --shard S [--prompt N] [--steps N]
//             [--pad OPS SW GBS --cache-kib KIB --costs FILE] [--storage MBS MS]
//             [--settle-spin] [--start-at NS] [--ar-us US] [--graph-cap MIB] [--n-ctx N] [--layers A-B]
//             [--ops FILE [--meter FILE]] [--graphs FILE]
//
// --pad, --cache-kib, --storage: the device, as the plan's lines (runtime/run_plan.h). --costs: the host's costs,
// calibrate's lines. --layers: the shard's layers, if not its stage's. --start-at: when the first step starts, ns of
// CLOCK_MONOTONIC, for several programs to step at once. --ops: each op as it was charged (OpTrace), with --meter the
// bytes that a counter file went up by. --graphs: each graph kept, and the budget's size of it, which must be the same.
// It prints a header, then a line a step. hash: of all that the step gives: the stage output and its partial sum
// of the handoff, or the head's input.
//
// The host's CPU must not idle while its node sleeps, for it clocks down: run a burner on it at the lowest priority.
#include <fcntl.h>
#include <malloc.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "common/arguments.h"
#include "common/find_in.h"
#include "common/hash.h"
#include "common/numbers.h"
#include "device/clock.h"
#include "experiments/arguments.h"
#include "experiments/stand_ins.h"
#include "ggml-cpu.h"
#include "model/costs/graph_sizes.h"
#include "model/gguf_model.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/built.h"
#include "runtime/emulated/compute_device.h"
#include "runtime/node/budget.h"
#include "runtime/node/storage_thread.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace experiments {

namespace {

constexpr int chunk_len = 8;  // the most tokens of a prompt's step, as the settings have it

// ---------------------------------------------------------------- what is asked for

struct Options {
	std::string model;
	int G = 14, P = 16, shard = 0;
	int prompt_tokens = 16, decode_steps = 32;
	DeviceSpec device;
	bool spins = false;
	uint64_t start_at = 0;
	uint64_t allreduce_ns = 0;
	std::optional<uint64_t> graph_cap = compute_node.graph_cap_bytes();  // none: no cap
	int n_ctx = 0;
	std::optional<std::pair<int, int>> layers;  // the first and the last
	std::string costs_path, ops_path, meter_path, graphs_path;
};

Options parse_options(int argc, char **argv)
{
	Options options;
	for (common::Arguments given(argc, argv); given.next_option();) {
		const std::string &name = given.option();
		if (name == "--model")
			options.model = given.text();
		else if (name == "--layout") {
			options.G = to_number<int>(given.text(), given.option());
			options.P = to_number<int>(given.text(), given.option());
		} else if (name == "--shard")
			options.shard = to_number<int>(given.text(), given.option());
		else if (name == "--prompt")
			options.prompt_tokens = to_number<int>(given.text(), given.option());
		else if (name == "--steps")
			options.decode_steps = to_number<int>(given.text(), given.option());
		else if (name == "--pad") {
			options.device.extra_ns_per_op_ns = to_number<double>(given.text(), given.option());
			options.device.extra_ns_per_other_ns = to_number<double>(given.text(), given.option());
			options.device.memory_gbs = to_number<double>(given.text(), given.option());
		} else if (name == "--cache-kib")
			options.device.cache_bytes =
				static_cast<size_t>(to_number<double>(given.text(), given.option()) * 1024);
		else if (name == "--costs")
			options.costs_path = given.text();
		else if (name == "--storage") {
			options.device.storage.rate_mbs = to_number<double>(given.text(), given.option());
			options.device.storage.latency_ms = to_number<double>(given.text(), given.option());
		} else if (name == "--settle-spin")
			options.spins = true;
		else if (name == "--start-at")
			options.start_at = to_number<uint64_t>(given.text(), given.option());
		else if (name == "--ar-us")
			options.allreduce_ns = to_number<uint64_t>(given.text(), given.option()) * 1000;
		else if (name == "--graph-cap")
			options.graph_cap = common::mib_to_bytes(to_number<double>(given.text(), given.option()));
		else if (name == "--n-ctx")
			options.n_ctx = to_number<int>(given.text(), given.option());
		else if (name == "--layers") {
			const std::string layers = given.text();
			const size_t dash = std::min(layers.find('-'), layers.size());
			const int first = to_number<int>(layers.substr(0, dash), name);
			options.layers = { first,
				to_number(layers.substr(std::min(dash + 1, layers.size())), name, first) };
		} else if (name == "--ops")
			options.ops_path = given.text();
		else if (name == "--meter")
			options.meter_path = given.text();
		else if (name == "--graphs")
			options.graphs_path = given.text();
		else
			throw std::invalid_argument(std::format("unknown option {}", name));
	}
	if (options.model.empty())
		throw std::invalid_argument("--model is needed");
	const DeviceSpec &device = options.device;
	if (device.is_cpu_emulated() &&
		!(device.cache_bytes > 0 && device.memory_gbs > 0 && !options.costs_path.empty()))
		throw std::invalid_argument(
			"--pad needs the device's bandwidth, --cache-kib (each above 0) and --costs");
	if (options.n_ctx <= 0)
		options.n_ctx = options.prompt_tokens + options.decode_steps + 1;
	return options;
}

// The shard as a run's plan divides the layers, or of the layers asked for: then its rows of the head stay the same.
ShardSpec shard_of(const Options &options)
{
	GgufModel gguf;
	gguf.open(options.model);
	Hparams hparams;
	hparams.load(gguf);
	Settings settings;
	settings.n_ctx = options.n_ctx;
	NetworkSpec network;
	network.core = options.device.core;
	set_from_network(settings, network);
	const Layout layout = make_block_layout(options.G, options.P, options.G * options.P, 1);
	// Whether the budget fits is not asked: it only divides the layers here, and one shard runs, without a node.
	const ModelBudget model_budget = layout_budget(gguf,
		{ .layout = layout,
			.network = network,
			.devices = Devices(options.device),
			.settings = settings,
			.graph_cap = options.graph_cap });
	ShardSpec spec = shard_spec(model_budget.stages(), options.P, options.shard / options.P,
		options.shard % options.P, hparams.n_vocab);
	if (options.layers) {
		const auto [first, last] = *options.layers;
		spec.layers = LayerSpan{ first, last };
		if (last >= hparams.n_layer)
			throw std::invalid_argument(std::format("--layers {}-{} of {}", first, last, hparams.n_layer));
	}
	return spec;
}

// ---------------------------------------------------------------- files

std::vector<std::string> read_lines(const std::string &path)
{
	std::ifstream file(path);
	if (!file)
		throw std::runtime_error(std::format("cannot read {}", path));
	std::vector<std::string> lines;
	for (std::string line; std::getline(file, line);)
		lines.push_back(line);
	return lines;
}

FILE *create_table(const std::string &path, const char *header)
{
	FILE *file = fopen(path.c_str(), "w");
	if (!file)
		throw std::runtime_error(std::format("cannot write {}", path));
	std::println(file, "{}", header);
	return file;
}

// The number that a counter file holds, read each time it is asked for.
std::function<uint64_t()> make_meter(const std::string &path)
{
	const int fd = open(path.c_str(), O_RDONLY);
	if (fd < 0)
		throw std::runtime_error(std::format("cannot read {}", path));
	return [fd, path] {
		char text[32];
		const ssize_t length = pread(fd, text, sizeof(text), 0);
		if (length <= 0)
			throw std::runtime_error("cannot read the meter");
		const std::string_view line(text, static_cast<size_t>(length));
		return to_number<uint64_t>(std::string(line.substr(0, line.find('\n'))), path);
	};
}

// --ops: a line an op, as it was charged.
class OpTable {
public:
	OpTable(const std::string &path, EmulatedComputeDevice &device)
		: file_(create_table(path,
			  "step\ti\top\tname\tproduct\tbytes\tcold\tcpu_ns\twall_ns\tover_ns\tcompute_ns\tdevice_ns\tmoved\tinstr"))
	{
		device.trace = &trace_;
	}
	void write_step(int step)
	{
		for (size_t i = 0; i < trace_.size(); i++) {
			const OpTrace &op = trace_[i];
			std::println(file_, "{}\t{}\t{}\t{}\t{:d}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", step, i,
				ggml_op_name(op.op), op.name, op.is_product, op.bytes, op.cold_bytes, op.cpu_ns,
				op.wall_ns, op.single_op_ns, op.compute_ns, op.device_ns, op.moved_bytes,
				op.instructions);
		}
		trace_.clear();
	}

private:
	FILE *file_;
	std::vector<OpTrace> trace_;
};

// --graphs: a line a graph that is kept after a step, with the size that the budget reckons for it
// (model/costs/graph_sizes.h).
class GraphTable {
public:
	explicit GraphTable(const std::string &path)
		: file_(create_table(path,
			  "step\tT\tn_kv\tn_pool\tn_new\tplace\tmx\tflags\tnodes\tmeta\tbuffer\tmeasured_meta\tmeasured_buffer"))
	{
	}
	void note_step(int step, int first_position, int token_count, const Runner &runner)
	{
		runner.each_kept([&](const GraphKey &key, const BuiltGraph &graph) {
			kept_.push_back(line_of(step, first_position, token_count, key, graph));
		});
		if (const BuiltGraph *head = runner.head_graph())  // it is built in steps of one token
			head_ = line_of(step, first_position, 1,
				GraphKey{ 0, GraphShape{ .token_count = 1, .place = head_rows_place } }, *head);
	}
	// After the run: the graphs are sized on the model's metadata alone.
	void write(const std::string &model_path, const ShardSpec &spec, int n_ctx);

private:
	struct Line {
		int step = -1, first_position = 0, token_count = 0;
		GraphKey key{};
		int nodes = 0;
		size_t metadata_bytes = 0, buffer_bytes = 0;
	};

	static Line line_of(int step, int first_position, int token_count, const GraphKey &key, const BuiltGraph &graph)
	{
		return { step, first_position, token_count, key, ggml_graph_n_nodes(graph.gf), graph.mem.size(),
			graph.bytes - graph.mem.size() };
	}

	std::map<GraphShape, SizedGraph> size_kept(Model &model, ggml_backend_t backend, int n_ctx) const;
	void write_line(const Line &line, const SizedGraph &sized) const
	{
		const GraphShape &shape = line.key.shape;
		std::println(file_, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", line.step, shape.token_count,
			shape.n_kv, shape.n_pool, shape.n_new, shape.place, shape.expert_count, shape.flags, line.nodes,
			line.metadata_bytes, line.buffer_bytes, sized.metadata_bytes, sized.buffer_bytes);
	}

	FILE *file_;
	std::vector<Line> kept_;
	std::optional<Line> head_;
};

// Each step whose graphs are not sized yet is done again from its position by a Runner that sizes graphs, for every
// number of the node's experts that a token may choose.
std::map<GraphShape, SizedGraph> GraphTable::size_kept(Model &model, ggml_backend_t backend, int n_ctx) const
{
	std::map<GraphShape, SizedGraph> sized;
	KvCache kv_cache;
	kv_cache.init(model, nullptr, n_ctx);
	Runner runner(model, backend);
	const int max_experts = std::min(model.hp.n_used, model.shard().n_exp);
	for (const Line &line : kept_) {
		if (sized.contains(line.key.shape))
			continue;
		Sizing sizing;
		for (sizing.expert_count = 0; sizing.expert_count <= max_experts; sizing.expert_count++)
			size_step_at(runner, kv_cache, sizing,
				{ .first_position = line.first_position, .token_count = line.token_count });
		for (const SizedGraph &graph : sizing.graphs)
			sized[graph.shape] = graph;
	}
	return sized;
}

void GraphTable::write(const std::string &model_path, const ShardSpec &spec, int n_ctx)
{
	GgufModel gguf;
	gguf.open(model_path);
	Model model;
	model.describe(gguf, spec);
	ggml_backend_t backend = ggml_backend_cpu_init();
	const std::map<GraphShape, SizedGraph> sized = size_kept(model, backend, n_ctx);
	for (const Line &line : kept_) {
		const SizedGraph *graph = common::find_in(sized, line.key.shape);
		if (!graph)
			throw std::logic_error(std::format(
				"--graphs: a graph kept (place {}, mx {}) the steps done again did not build",
				line.key.shape.place, line.key.shape.expert_count));
		write_line(line, *graph);
	}
	if (head_) {  // the budget sizes the head's rows alone
		Model head;
		head.describe(gguf, ShardSpec::of_head_rows(model.shard().head_lo, model.shard().head_hi));
		Sizing sizing;
		Runner(head, backend).size_head(head_->token_count, sizing);
		write_line(*head_, sizing.graphs.at(0));
	}
	ggml_backend_free(backend);
}

// ---------------------------------------------------------------- a step

// One line of the table that is printed: each column's name next to its value.
class StepLine {
public:
	template <class T> StepLine &put(std::string_view name, const T &value)
	{
		names_ += (names_.empty() ? "" : "\t") + std::string(name);
		values_ += (values_.empty() ? "" : "\t") + std::format("{}", value);
		return *this;
	}
	const std::string &names() const { return names_; }
	const std::string &values() const { return values_; }

private:
	std::string names_, values_;
};

uint64_t process_cpu_ns()
{
	rusage usage;
	getrusage(RUSAGE_SELF, &usage);
	return to_ns(usage.ru_utime) + to_ns(usage.ru_stime);
}

// What a step gives: its hash is the same for the same bits.
uint64_t hash_of(const StepOutput &output, const StandInCommunicator &others)
{
	common::Fnv1a hash;
	for (const std::vector<float> *values :
		{ output.head_input.empty() ? &output.hidden_state : &output.head_input, &others.handoff() })
		for (const float value : *values)
			hash.add_number(std::bit_cast<uint32_t>(value));
	return hash.value;
}

struct HostTimes {
	uint64_t wall_ns = 0, thread_cpu_ns = 0, process_cpu_ns = 0;
	static HostTimes now() { return { device_ns(), device::thread_cpu_ns(), experiments::process_cpu_ns() }; }
	HostTimes since(const HostTimes &before) const
	{
		return { wall_ns - before.wall_ns, thread_cpu_ns - before.thread_cpu_ns,
			process_cpu_ns - before.process_cpu_ns };
	}
};

struct DoneStep {
	int number = 0, token_count = 0;
	HostTimes host;
	uint64_t head_ns = 0;             // the head's rows, after a step of one token
	uint64_t stage_output_at_ns = 0;  // when it gave the stage output, since it began (0: it did not)
	PadCounts device;
	GraphStats graphs;
};

StepLine line_of(const DoneStep &step, const StepOutput &output, const StandInCommunicator &others)
{
	const struct mallinfo2 heap = mallinfo2();  // before the line takes any
	const PadCounts &device = step.device;
	const GraphStats &graphs = step.graphs;
	StepLine line;
	line.put("step", step.number)
		.put("T", step.token_count)
		.put("wall_ns", step.host.wall_ns)
		.put("thread_cpu_ns", step.host.thread_cpu_ns)
		.put("process_cpu_ns", step.host.process_cpu_ns)
		.put("compute_ns", output.times.compute_ns)
		.put("build_ns", output.times.build_ns)
		.put("graphs", output.times.graphs)
		.put("mem_ns", device.mem_ns)
		.put("pad_ns", device.pad_ns)
		.put("mm_bytes", device.mm_bytes)
		.put("slept_ns", device.slept_ns)
		.put("late_ns", device.late_ns)
		.put("cold_ops", device.cold_ops)
		.put("cold_bytes", device.cold_bytes)
		.put("pad_ops_ns", device.pad_ops_ns)
		.put("hash", std::format("{:016x}", hash_of(output, others)))
		.put("kept", graphs.kept)
		.put("kept_bytes", graphs.bytes)
		.put("built", graphs.built)
		.put("again", graphs.again)
		.put("evicted", graphs.evicted)
		.put("heap_bytes", heap.uordblks + heap.hblkhd)
		.put("storage_ops", device.storage_ops)
		.put("storage_bytes", device.storage_bytes)
		.put("storage_ns", device.storage_ns)
		.put("storage_cpu_ns", device.storage_cpu_ns)
		.put("bound_ns", device.bound_ns)
		.put("scratch_most", graphs.scratch_most)
		.put("refused_most", graphs.refused_most)
		.put("work_most", graphs.work_most)
		.put("head_ns", step.head_ns)
		.put("ahead_ops", device.ahead_ops)
		.put("storage_wait_ns", device.storage_wait_ns)
		.put("handed_ns", step.stage_output_at_ns);
	return line;
}

// The request's steps on one shard: its prompt in chunks, then a token a step.
class Bench {
public:
	Bench(const Options &options, const Model &model, Runner &runner, EmulatedComputeDevice &device,
		KvCache &kv_cache)
		: runner_(runner),
		  device_(device),
		  kv_cache_(kv_cache),
		  others_(model.shard().P, options.allreduce_ns),
		  has_others_(model.shard().P > 1),
		  has_stage_before_(!model.shard().has_embd),
		  prompt_tokens_(options.prompt_tokens),
		  tokens_(stand_in_tokens(options.prompt_tokens + options.decode_steps, model.hp.n_vocab)),
		  hidden_state_(stand_in_hidden_state(
			  stage_output_floats(model.shard().shard_hparams, model.shard().P) * chunk_len))
	{
	}
	bool is_done() const { return position_ == std::ssize(tokens_); }
	int position() const { return position_; }
	int token_count() const { return token_count_at(position_); }  // the next step's
	const StepOutput &output() const { return output_; }
	const StandInCommunicator &others() const { return others_; }

	DoneStep do_step()
	{
		DoneStep done;
		done.number = number_++;
		done.token_count = token_count();
		const StepInput input = next_input();
		others_.begin_step();
		const HostTimes began = HostTimes::now();
		runner_.run_step(kv_cache_, input, output_, has_others_ ? &others_ : nullptr);
		done.host = HostTimes::now().since(began);
		done.device = device_.counts();
		done.graphs = runner_.graph_stats();
		if (done.token_count == 1) {
			// on the step's own input of the head, or, before the last stage, on a stand-in of as many
			// floats
			const std::vector<float> &head_input =
				output_.head_input.empty() ? hidden_state_ : output_.head_input;
			const uint64_t head_began = device_ns();
			runner_.compute_head(head_input.data(), 1, logits_);
			done.head_ns = device_ns() - head_began;
		}
		if (const std::optional<uint64_t> given_at = others_.stage_output_at())
			done.stage_output_at_ns = *given_at - began.wall_ns;
		position_ += done.token_count;
		return done;
	}

private:
	int token_count_at(int position) const
	{
		return position < prompt_tokens_ ? std::min(chunk_len, prompt_tokens_ - position) : 1;
	}
	// As a node is given it (protocol::StepJob).
	StepInput next_input() const
	{
		const int token_count = this->token_count(), next = position_ + token_count;
		StepInput input;
		input.tokens = tokens_.data() + position_;
		input.hidden_state = has_stage_before_ ? hidden_state_.data() : nullptr;
		input.token_count = token_count;
		input.next_has_same_size = next < std::ssize(tokens_) && token_count_at(next) == token_count;
		if (next < prompt_tokens_) {
			input.next_tokens = tokens_.data() + next;
			input.next_token_count = token_count_at(next);
		}
		return input;
	}

	Runner &runner_;
	EmulatedComputeDevice &device_;
	KvCache &kv_cache_;
	StandInCommunicator others_;
	const bool has_others_, has_stage_before_;
	const int prompt_tokens_;
	const std::vector<int32_t> tokens_;
	const std::vector<float> hidden_state_;
	StepOutput output_;
	std::vector<float> logits_;
	int number_ = 0, position_ = 0;
};

void sleep_until(uint64_t start_at)
{
	const uint64_t now = device_ns();
	if (start_at > now)
		sleep_ns(start_at - now);
	else
		std::println(stderr, "started {:.3f} s late", common::ns_to_s(now - start_at));
}

void run(const Options &options)
{
	const ShardSpec spec = shard_of(options);
	malloc_trim(0);
	const uint64_t load_began = device_ns();
	Model model;
	model.load(options.model, spec);
	malloc_trim(0);

	const CpuBackend backend(1);
	KvCache kv_cache;
	kv_cache.init(model, backend.backend, options.n_ctx);
	SharedCore core;  // of the steps alone: no protocol runs here
	StorageThread storage_thread(options.device.storage);
	HostCosts costs;
	if (options.device.is_cpu_emulated())
		costs = HostCosts::parse(read_lines(options.costs_path));
	EmulatedComputeDevice device(model.w, options.device, costs, core, storage_thread);
	if (options.device.is_cpu_emulated())
		device.check_costs(chunk_len, model.hp.n_used);
	device.spins = options.spins;
	RunnerOptions runner_options{ .device = &device };
	runner_options.graph_cap = options.graph_cap.value_or(SIZE_MAX);
	Runner runner(model, backend.backend, runner_options);
	std::optional<OpTable> ops;
	if (!options.ops_path.empty())
		ops.emplace(options.ops_path, device);
	std::optional<GraphTable> graphs;
	if (!options.graphs_path.empty())
		graphs.emplace(options.graphs_path);
	if (!options.meter_path.empty())
		device.read_moved_bytes = make_meter(options.meter_path);
	std::println(stderr,
		"shard {} (layers {}-{}, rank {} of {}, head rows {}-{}): {:.3f} GiB, and {:.3f} GiB of tables read by rows, "
		"loaded in {:.1f} s",
		options.shard, model.shard().first, model.shard().last, model.shard().rank, model.shard().P,
		model.shard().head_lo, model.shard().head_hi, common::ratio(model.w.bytes, 1 << 30),
		common::ratio(model.table_bytes(), 1 << 30), common::ns_to_s(device_ns() - load_began));

	Bench bench(options, model, runner, device, kv_cache);
	if (options.start_at)
		sleep_until(options.start_at);
	while (!bench.is_done()) {
		const int first_position = bench.position();
		const DoneStep step = bench.do_step();
		const StepLine line = line_of(step, bench.output(), bench.others());
		if (step.number == 0)
			std::println("{}", line.names());
		std::println("{}", line.values());
		fflush(stdout);
		if (ops)
			ops->write_step(step.number);
		if (graphs)
			graphs->note_step(step.number, first_position, step.token_count, runner);
	}
	if (graphs)
		graphs->write(options.model, spec, options.n_ctx);
}

}  // namespace

}  // namespace experiments

int main(int argc, char **argv)
try {
	experiments::run(experiments::parse_options(argc, argv));
	return 0;
} catch (const std::exception &error) {
	std::println(stderr, "{}", error.what());
	return 1;
}
