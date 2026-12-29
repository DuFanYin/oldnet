// model-info: what a model holds, and what a node of a layout holds of it. Nothing runs.
//
//   model-info --info <model.gguf> [--layers a-b]     the model's metadata, and its tensors (those of layers a to b)
//   model-info --budget <plan>                        the budget of a run's plan, then the lines the plan is to say of
//                                                     it, each after "plan: "
//   model-info --layout <model.gguf> G P [options]    the budget of G stages of P nodes
//   model-info --sim-profile <model.gguf> G P [options]
//                                                     the model on that layout as simulate --profile takes it
//   model-info --model-data <model.gguf> G P [options]
//                                                     the planning's data of the model on that layout
//                                                     (planning/model_data.h), as simulate --model-data takes it
//   model-info --layouts <model.gguf> [--nodes N] [options]
//                                                     every layout of at most N nodes (256), and the fastest that fits
//
//   options: [--division F1,F2,..] [--n-ctx N] [--shards-per-node C] [--graph-cap MIB|none] [--memory MIB]
//            [--socket-max RMEM,WMEM] [--set NAME=VALUE]..
//
// - A layout is of the compute node the system is sized for (device::make_duo256m) on the default network, with the
//   memory and the socket limits the options give. Without them nothing is refused for its memory or its sockets.
// - --division gives the first layer of each stage after the first (planning::parse_division). Without it the budget
//   divides the layers.
// - --set gives a setting; the others are the defaults, then the times that follow from the network. The failure
//   timeout, unless set, is as long as the conditions need (planning::run_settings).
//
// Exit status: 1 if a budget is printed that refuses its layout, or on an error.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <format>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/parse_number.h"
#include "device/devices.h"
#include "ggml.h"
#include "model/costs/layer_costs.h"
#include "model/costs/splits.h"
#include "model/gguf_model.h"
#include "model/run/runner.h"
#include "planning/step_time.h"
#include "runtime/node/budget.h"
#include "runtime/run_plan.h"

using namespace model;
using namespace planning;
using namespace protocol;
using namespace runtime;

namespace {

// ---------------------------------------------------------------- the command line

struct Options {
	std::string mode, subject;              // what to print (--info ..); of which model or plan
	int first_layer = -1, last_layer = -1;  // --layers
	int G = 0, P = 0;
	int n_ctx = Settings{}.n_ctx;
	int shards_per_node = 1;
	int nodes = 256;                                                             // --layouts: the most
	std::optional<uint64_t> graph_cap = device::compute_node.graph_cap_bytes();  // bytes; none: no cap
	uint64_t memory = 0;                                                         // bytes; 0: not said
	device::SocketLimits socket_limits;
	std::string division;
	std::vector<std::string> assignments;  // --set's
};

[[noreturn]] void usage()
{
	throw std::invalid_argument(
		"usage: model-info --info <model> [--layers a-b]\n"
		"       model-info --budget <plan>\n"
		"       model-info --layout <model> G P [--division F1,F2,..] [--n-ctx N] [--shards-per-node C] [--graph-cap MIB|none] "
		"[--memory MIB] [--socket-max RMEM,WMEM] [--set NAME=VALUE]..\n"
		"       model-info --sim-profile <model> G P [--division F1,F2,..] [--n-ctx N] [--shards-per-node C]\n"
		"       model-info --model-data <model> G P [--n-ctx N] [--set chunk_len=N]\n"
		"       model-info --layouts <model> [--nodes N] [--n-ctx N] [--memory MIB]");
}

// The whole text is to be a number.
template <class Number> Number number_in(const std::string &text)
{
	const std::optional<Number> number = common::parse_number<Number>(text);
	if (!number)
		usage();
	return *number;
}

// "a<between>b"
template <class Number> std::pair<Number, Number> pair_in(const std::string &text, char between)
{
	const size_t middle = text.find(between);
	if (middle == text.npos)
		usage();
	return { number_in<Number>(text.substr(0, middle)), number_in<Number>(text.substr(middle + 1)) };
}

Options parse_options(int argc, char **argv)
{
	Options options;
	for (int index = 1; index < argc; index++) {
		const std::string option = argv[index];
		const auto next = [&]() -> std::string {
			if (index + 1 >= argc)
				usage();
			return argv[++index];
		};
		const auto next_int = [&] { return number_in<int>(next()); };
		if (option == "--info" || option == "--budget" || option == "--layouts") {
			options.mode = option;
			options.subject = next();
		} else if (option == "--layout" || option == "--sim-profile" || option == "--model-data") {
			options.mode = option;
			options.subject = next();
			options.G = next_int();
			options.P = next_int();
		} else if (option == "--layers")
			std::tie(options.first_layer, options.last_layer) = pair_in<int>(next(), '-');
		else if (option == "--division")
			options.division = next();
		else if (option == "--n-ctx")
			options.n_ctx = next_int();
		else if (option == "--shards-per-node")
			options.shards_per_node = next_int();
		else if (option == "--nodes")
			options.nodes = next_int();
		else if (option == "--graph-cap") {
			const std::string cap = next();
			options.graph_cap = cap == "none" ? std::nullopt
							  : std::optional(common::mib_to_bytes(number_in<double>(cap)));
		} else if (option == "--memory")
			options.memory = common::mib_to_bytes(number_in<double>(next()));
		else if (option == "--socket-max") {
			device::SocketLimits &limits = options.socket_limits;
			std::tie(limits.max_receive_bytes, limits.max_send_bytes) = pair_in<int64_t>(next(), ',');
			if (limits.max_receive_bytes <= 0 || limits.max_send_bytes <= 0)
				usage();
		} else if (option == "--set")
			options.assignments.push_back(next());
		else
			usage();
	}
	return options;
}

// ---------------------------------------------------------------- what the options make of a layout

// G stages of P nodes of the compute node's device, on the default network with that device's core.
Deployment deployment_of(const Options &options, int G, int P, const common::IndexedVector<int> &division)
{
	device::DeviceSpec node = device::make_duo256m();
	node.memory_bytes = options.memory;
	node.socket_limits = options.socket_limits;
	Deployment deployment{ .layout = make_block_layout(G, P, G * P, options.shards_per_node),
		.devices = device::Devices(node),
		.graph_cap = options.graph_cap,
		.division = division };
	deployment.network.core = node.core;
	Settings defaults;
	defaults.n_ctx = options.n_ctx;
	assign_settings(deployment, defaults, options.assignments);
	return deployment;
}

// A model on G stages of P nodes, as --layout, --sim-profile and --model-data give them.
struct LaidOutModel {
	GgufModel gguf;
	Hparams hparams;
	Deployment deployment;

	explicit LaidOutModel(const Options &options)
	{
		gguf.open(options.subject);
		hparams.load(gguf);
		if (options.G < 1 || options.G > hparams.n_layer || !hparams.can_split(options.P))
			throw std::invalid_argument(
				std::format("{} stages of {} nodes: 1 to {} stages, and nodes a layer splits over",
					options.G, options.P, hparams.n_layer));
		deployment = deployment_of(options, options.G, options.P,
			options.division.empty() ? common::IndexedVector<int>()
						 : read_division(options.division, hparams.n_layer));
	}
};

// ---------------------------------------------------------------- one function a mode: each returns the exit status

int print_info(const Options &options)
{
	GgufModel model;
	model.open(options.subject);
	std::println("arch {}, {} files, {} tensors", model.arch, model.index.paths.size(), model.index.tensors.size());
	model.print_keys(stdout);
	uint64_t total = 0;
	for (const auto &[name, tensor] : model.index.tensors)
		total += tensor.nbytes;
	std::println("total {:.2f} GiB", common::ratio(total, 1 << 30));
	for (const auto &[name, tensor] : model.index.tensors) {
		int layer = -1;  // -1: the tensor is of no layer
		if (sscanf(name.c_str(), "blk.%d.", &layer) != 1)
			layer = -1;
		const bool is_wanted = layer < 0 ? options.first_layer < 0
						 : layer >= options.first_layer && layer <= options.last_layer;
		if (!is_wanted)
			continue;
		const ggml_tensor *meta = tensor.meta;
		std::println("{:<40} {:<6} [{}, {}, {}, {}] {:10.2f} MiB file {}", name, ggml_type_name(meta->type),
			meta->ne[0], meta->ne[1], meta->ne[2], meta->ne[3], common::ratio(tensor.nbytes, 1 << 20),
			tensor.file);
	}
	return 0;
}

int print_plan_budget(const Options &options)
{
	const RunPlan plan = read_plan(options.subject);
	const ModelBudget model_budget = plan_budget(plan);
	std::println("layout {} x {}, n_ctx {}, chunk_len {}, graph cap {}", plan.layout.G, plan.layout.P,
		plan.settings.n_ctx, plan.settings.chunk_len,
		plan.graph_cap ? std::format("{:.1f} MiB", common::ratio(*plan.graph_cap, 1 << 20)) : "none");
	model_budget.print(stdout);
	for (const std::string &line : budget_lines(model_budget))
		std::println("plan: {}", line);
	return model_budget.budget.fits() ? 0 : 1;
}

int print_layout_budget(const Options &options)
{
	const LaidOutModel model(options);
	const ModelBudget model_budget = layout_budget(model.gguf, model.deployment);
	model_budget.print(stdout);
	return model_budget.budget.fits() ? 0 : 1;
}

// The model on a layout, for the simulator (FakeModel, simulator/model/fake_model.h, says what each line is). A step's
// time is only that of reading its weights. What its ops take beyond that is measured (pad-bench) and is not here, nor
// is the protocol's work, which the simulator counts (simulate --protocol-cost).
int print_sim_profile(const Options &options)
{
	const LaidOutModel model(options);
	const Speeds speeds = model.deployment.speeds();
	const Settings &settings = model.deployment.settings;
	const ModelBudget model_budget = layout_budget(model.gguf, model.deployment);
	const Hparams &hparams = model.hparams;
	const int G = options.G, P = options.P, n_ctx = settings.n_ctx;
	const ModelData data = model_costs(model.gguf, P, G * P, n_ctx, settings.chunk_len, model_budget.splits);
	std::println("# model-info --sim-profile: {} stages of {} nodes, n_ctx {}", G, P, n_ctx);
	std::println("stages {}", G);
	std::string stage_ms;
	double max_stage_ms = 0;
	uint64_t max_weights = 0, max_tables = 0;
	for (const NodeBudget &node : model_budget.budget.node_by_stage) {
		// every node computes its rows of the head apart from its stage's step: head_ms
		const double ms = read_ms(speeds, node.stage.read - data.head_rows.read);
		stage_ms += std::format("{}{:.3f}", stage_ms.empty() ? "" : ",", ms);
		max_stage_ms = std::max(max_stage_ms, ms);
		const StagePlan stage =
			stage_plan(hparams, P, model_budget.splits, node.first, node.last, StageEnds::handoff);
		for (const AllreduceSpec &allreduce : stage.allreduces) {
			const AllreduceBytes bytes = bytes_per_token(allreduce);
			std::println("allreduce {} {} {}", node.stage_index, bytes.own, bytes.added);
		}
		max_weights = std::max(max_weights, node.stage.weights);
		max_tables = std::max(max_tables, node.stage.tables);
	}
	std::string snapshot_fixed, snapshot_per_position;
	for (const NodeBudget &node : model_budget.budget.node_by_stage) {
		const SnapshotBytes snapshot = snapshot_bytes(node.stage);
		const char *comma = snapshot_fixed.empty() ? "" : ",";
		snapshot_fixed += std::format("{}{}", comma, snapshot.fixed);
		snapshot_per_position += std::format("{}{}", comma, snapshot.per_position);
	}
	std::println("stage_ms {}", stage_ms);
	std::println("step_ms {:.3f}", max_stage_ms);
	std::println("head_ms {:.3f}", read_ms(speeds, data.head_rows.read));
	std::println("hidden_bytes {}\nhanded_bytes {}\npartial_bytes {}\nhead_in_bytes {}\nvocab {}",
		data.stage_output_bytes_per_token, data.stage_output_bytes_per_token, data.handoff_bytes_per_token,
		data.embd_bytes_per_token, hparams.n_vocab);
	std::println("shard_mb {:.3f}\ntables_mb {:.3f}", common::ratio(max_weights, 1'000'000),
		common::ratio(max_tables, 1'000'000));
	// a token reads one row of the embedding table, and one of the PLE table for each of its ple_heads
	const uint64_t ple_heads = data.rows_raw_ple ? common::narrow<uint64_t>(hparams.ple_heads) : 0;
	std::println("rows_embd 1\nrow_embd_bytes {}\nrows_ple {}\nrow_ple_bytes {}\nrows_history {}",
		data.rows_raw_embd, ple_heads, ple_heads ? data.rows_raw_ple / ple_heads : 0, hparams.ple_ngram - 1);
	std::println(
		"# A snapshot of a shard's KV cache, by stage, in bytes: what it has at any position, and what each "
		"position adds\n# (planning/stage.h). Only a run that takes snapshots goes by them.");
	std::println("snapshot_bytes {}\nsnapshot_position_bytes {}", snapshot_fixed, snapshot_per_position);
	return 0;
}

int print_model_data(const Options &options)
{
	const LaidOutModel model(options);
	const Settings &settings = model.deployment.settings;
	const int G = options.G, P = options.P;
	const Splits splits = choose_splits(model.gguf, P, model.deployment.speeds());
	std::println(
		"# model-info --model-data: the planning's data (planning/model_data.h) of {} on {} stages of {} nodes, n_ctx {}, steps of "
		"{} tokens at most",
		options.subject.substr(options.subject.rfind('/') + 1), G, P, settings.n_ctx,
		std::max(settings.chunk_len, 1));
	std::println(
		"# of a layer, split over a stage's nodes: {} (planning/step_time.h: by the network's spec and the compute node's memory)",
		splits_text(splits));
	std::print(
		"{}", model_data_text(model_costs(model.gguf, P, G * P, settings.n_ctx, settings.chunk_len, splits)));
	return 0;
}

// Every layout of at most --nodes nodes: a line "layout: name value ..", then its stages' (Budget::print_stage_bytes).
// mixes, ple: 1 if that part of a layer is split. step_ms: a decode step's time. peak_bytes: its heaviest node. fits: 1
// if a node's memory holds it. The last line, "fastest: G .. P .. step_ms ..", is the fastest of those that fit.
int print_layouts(const Options &options)
{
	GgufModel model;
	model.open(options.subject);
	Hparams hparams;
	hparams.load(model);
	int fastest_G = 0, fastest_P = 0;
	double fastest_ms = 0;
	for (int P = 1; P <= options.nodes; P++)
		for (int G = 1; hparams.can_split(P) && G <= hparams.n_layer && G * P <= options.nodes; G++) {
			const Deployment deployment = deployment_of(options, G, P, {});
			const ModelBudget model_budget = layout_budget(model, deployment);
			const Budget &budget = model_budget.budget;
			common::IndexedVector<uint64_t> read_bytes;
			for (const NodeBudget &node : budget.node_by_stage)
				read_bytes.push_back(node.stage.read);
			const double ms = decode_step_ms(model_budget.shape, P, read_bytes, deployment.speeds());
			std::println("layout: G {} P {} mixes {:d} ple {:d} step_ms {:.1f} peak_bytes {} fits {:d}", G,
				P, model_budget.splits.mixes, model_budget.splits.ple, ms, budget.heaviest().peak(),
				budget.fits());
			budget.print_stage_bytes(stdout);
			if (budget.fits() && (!fastest_G || ms < fastest_ms)) {
				fastest_ms = ms;
				fastest_G = G;
				fastest_P = P;
			}
		}
	if (fastest_G)
		std::println("fastest: G {} P {} step_ms {:.1f}", fastest_G, fastest_P, fastest_ms);
	return 0;
}

}  // namespace

int main(int argc, char **argv)
try {
	const Options options = parse_options(argc, argv);
	if (options.mode == "--info")
		return print_info(options);
	if (options.mode == "--budget")
		return print_plan_budget(options);
	if (options.mode == "--layout")
		return print_layout_budget(options);
	if (options.mode == "--sim-profile")
		return print_sim_profile(options);
	if (options.mode == "--model-data")
		return print_model_data(options);
	if (options.mode == "--layouts")
		return print_layouts(options);
	usage();
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
