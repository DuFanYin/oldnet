// model-info: what a model holds, and what a node of a layout holds of it. Nothing runs.
//
//   model-info --info <model.gguf> [--layers a-b]     the model's metadata, and its tensors (those of layers a to b)
//   model-info --device <name> [--host-ghz G] [--no-core]
//                                                     a device's lines of a run's plan (runtime::device_lines)
//   model-info --kinds <N> [<kind>]..                 the kinds of device said of a run of N nodes (device/kinds.h),
//                                                     checked, a line each: name, nodes, what differs from the nominal
//   model-info --budget <plan>                        the budget of a run's plan, then the lines the plan is to say of
//                                                     it, each after "plan: "
//   model-info --layout <model.gguf> G P [options]    the budget of G stages of P nodes
//   model-info --data-layout <data> [options]         the same of the planning's data alone, no model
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
// - A layout is of the compute node the system is sized for (device::duo256m) on the default network, with the memory
//   and the socket limits the options give. Without them nothing is refused for its memory or its sockets.
// - --division gives each stage's first layer but the first stage's. Without it the budget divides the layers.
// - --set gives a setting; the others are the defaults, then the times that follow from the network.
// - --host-ghz is the clock the run's host cores hold (default: the one the core's costs were measured at). --no-core
//   leaves the core uncharged.
//
// Exit status: 1 if a budget is printed that refuses its layout, or on an error.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/kinds.h"
#include "ggml.h"
#include "model/costs/layer_costs.h"
#include "model/costs/splits.h"
#include "model/gguf_model.h"
#include "model/run/runner.h"
#include "runtime/node/budget.h"
#include "runtime/run_plan.h"

using namespace model;
using namespace planning;
using namespace protocol;
using namespace runtime;

namespace {

// ---------------------------------------------------------------- the command line

struct Options {
	std::string mode, subject;              // what to print (--info ..); of which model, plan, data or device
	int first_layer = -1, last_layer = -1;  // --layers
	int G = 0, P = 0;
	int n_ctx = Settings{}.n_ctx;
	int shards_per_node = 1;
	int nodes = 256;         // --kinds: the run's; --layouts: the most
	int64_t graph_cap = -1;  // bytes; below 0: default_graph_cap; INT64_MAX: none
	uint64_t memory = 0;     // bytes; 0: not said
	double host_ghz = 0;
	bool is_core_charged = true;
	device::SocketLimits socket_limits;
	std::string division;
	std::vector<std::string> assignments, kinds;  // --set's; --kinds's
};

[[noreturn]] void usage()
{
	throw std::invalid_argument(
		"usage: model-info --info <model> [--layers a-b]\n"
		"       model-info --device <name> [--host-ghz G] [--no-core]\n"
		"       model-info --kinds <N> [NAME:NODES:WHAT=VALUE,..]..\n"
		"       model-info --budget <plan>\n"
		"       model-info --layout <model> G P [--division F1,F2,..] [--n-ctx N] [--shards-per-node C] [--graph-cap MIB|none] "
		"[--memory MIB] [--socket-max RMEM,WMEM] [--set NAME=VALUE]..\n"
		"       model-info --sim-profile <model> G P [--division F1,F2,..] [--n-ctx N] [--shards-per-node C]\n"
		"       model-info --model-data <model> G P [--n-ctx N] [--set chunk_len=N]\n"
		"       model-info --data-layout <data> [--division F1,F2,..] [--shards-per-node C] [--graph-cap MIB|none] [--memory MIB] "
		"[--socket-max RMEM,WMEM] [--set NAME=VALUE]..\n"
		"       model-info --layouts <model> [--nodes N] [--n-ctx N] [--memory MIB]");
}

Options parse_options(int argc, char **argv)
{
	Options options;
	for (int index = 1; index < argc; index++) {
		const std::string option = argv[index];
		const auto next = [&]() -> const char * {
			if (index + 1 >= argc)
				usage();
			return argv[++index];
		};
		if (option == "--info" || option == "--budget" || option == "--layouts" || option == "--device" ||
			option == "--data-layout") {
			options.mode = option;
			options.subject = next();
		} else if (option == "--kinds") {
			options.mode = option;
			options.nodes = atoi(next());
			options.kinds.assign(argv + index + 1, argv + argc);
			index = argc;
		} else if (option == "--layout" || option == "--sim-profile" || option == "--model-data") {
			options.mode = option;
			options.subject = next();
			options.G = atoi(next());
			options.P = atoi(next());
		} else if (option == "--layers") {
			if (sscanf(next(), "%d-%d", &options.first_layer, &options.last_layer) != 2)
				usage();
		} else if (option == "--division")
			options.division = next();
		else if (option == "--n-ctx")
			options.n_ctx = atoi(next());
		else if (option == "--shards-per-node")
			options.shards_per_node = atoi(next());
		else if (option == "--nodes")
			options.nodes = atoi(next());
		else if (option == "--graph-cap") {
			const std::string cap = next();
			options.graph_cap = cap == "none" ? INT64_MAX : (int64_t)(atof(cap.c_str()) * 1048576);
		} else if (option == "--memory")
			options.memory = (uint64_t)(atof(next()) * 1048576);
		else if (option == "--socket-max") {
			device::SocketLimits &limits = options.socket_limits;
			if (sscanf(next(), "%lld,%lld", (long long *)&limits.rmem, (long long *)&limits.wmem) != 2 ||
				limits.rmem <= 0 || limits.wmem <= 0)
				usage();
		} else if (option == "--set")
			options.assignments.push_back(next());
		else if (option == "--host-ghz") {
			options.host_ghz = atof(next());
			if (!(options.host_ghz > 0))
				usage();
		} else if (option == "--no-core")
			options.is_core_charged = false;
		else
			usage();
	}
	return options;
}

// ---------------------------------------------------------------- what the options make of a layout

// What a layout's budget is reckoned for: every node's device, and the network with that device's core.
struct Hardware {
	device::DeviceSpec node = device::duo256m();
	device::NetworkSpec network;

	explicit Hardware(const Options &options)
	{
		node.memory = options.memory;
		node.sock = options.socket_limits;
		network.core = node.core;
	}
	Speeds speeds() const { return { network, node.gbs }; }
};

Layout make_layout(const Options &options, int G, int P)
{
	return make_block_layout(G, P, G * P, options.shards_per_node);
}

// `settings`, then the times that follow from the network, then what --set gives: the order in which a run's plan sets
// them (runtime/run_plan.cpp).
Settings make_settings(const Options &options, int n_ctx, const device::NetworkSpec &network, Settings settings = {})
{
	settings.n_ctx = n_ctx;
	set_from_network(settings, network);
	for (const std::string &assignment : options.assignments) {
		const size_t equals = assignment.find('=');
		if (equals == std::string::npos ||
			!set_setting(settings, assignment.substr(0, equals), assignment.substr(equals + 1)))
			throw std::invalid_argument(
				std::format("--set {}: no such setting, or not a value of it", assignment));
	}
	return settings;
}

// --division's: each stage's first layer, then the number of layers. Empty without --division.
std::vector<int> first_layers(const Options &options, int G, int layer_count)
{
	const std::string &division = options.division;
	if (division.empty())
		return {};
	std::vector<int> first = { 0 };
	for (size_t start = 0; start < division.size();) {
		const size_t comma = std::min(division.find(',', start), division.size());
		first.push_back(atoi(division.substr(start, comma - start).c_str()));
		start = comma + 1;
	}
	first.push_back(layer_count);
	for (size_t i = 1; i < first.size(); i++)
		if ((int)first.size() != G + 1 || first[i] <= first[i - 1])
			throw std::invalid_argument(
				std::format("--division: {} first layers, rising, of 1 to {}", G - 1, layer_count - 1));
	return first;
}

// A model on G stages of P nodes, as --layout, --sim-profile and --model-data give them.
struct LaidOutModel {
	GgufModel gguf;
	Hparams hparams;
	Stages division;  // no first layers: the budget is to divide them
	Settings settings;

	LaidOutModel(const Options &options, const Hardware &hardware)
	{
		gguf.open(options.subject);
		hparams.load(gguf);
		if (options.G < 1 || options.G > hparams.n_layer || !hparams.splits(options.P))
			throw std::invalid_argument(
				std::format("{} stages of {} nodes: 1 to {} stages, and nodes a layer splits over",
					options.G, options.P, hparams.n_layer));
		division.first = first_layers(options, options.G, hparams.n_layer);
		settings = make_settings(options, options.n_ctx, hardware.network);
	}
	ModelBudget budget(const Options &options, const Hardware &hardware) const
	{
		return layout_budget(gguf, make_layout(options, options.G, options.P), hardware.network, settings,
			options.graph_cap, device::Devices(hardware.node),
			division.first.empty() ? nullptr : &division);
	}
};

// ---------------------------------------------------------------- one function a mode: each returns the exit status

int print_info(const Options &options)
{
	GgufModel model;
	model.open(options.subject);
	std::println("arch {}, {} files, {} tensors", model.arch, model.paths.size(), model.tensors.size());
	model.print_keys(stdout);
	uint64_t total = 0;
	for (const auto &[name, tensor] : model.tensors)
		total += tensor.nbytes;
	std::println("total {:.2f} GiB", total / 1073741824.0);
	for (const auto &[name, tensor] : model.tensors) {
		int layer = -1;  // -1: the tensor is of no layer
		if (sscanf(name.c_str(), "blk.%d.", &layer) != 1)
			layer = -1;
		const bool is_wanted = layer < 0 ? options.first_layer < 0
						 : layer >= options.first_layer && layer <= options.last_layer;
		if (!is_wanted)
			continue;
		const ggml_tensor *meta = tensor.meta;
		std::println("{:<40} {:<6} [{}, {}, {}, {}] {:10.2f} MiB file {}", name, ggml_type_name(meta->type),
			meta->ne[0], meta->ne[1], meta->ne[2], meta->ne[3], tensor.nbytes / 1048576.0, tensor.file);
	}
	return 0;
}

int print_device(const Options &options)
{
	const device::DeviceFacts *facts = device::device_named(options.subject);
	if (!facts) {
		std::string names;
		for (const device::DeviceFacts &known : device::devices)
			names += std::format("{}{}", names.empty() ? "" : ", ", known.name);
		throw std::invalid_argument(std::format("--device {}: one of {}", options.subject, names));
	}
	for (const std::string &line : device_lines(*facts, options.host_ghz, options.is_core_charged))
		std::println("{}", line);
	return 0;
}

// A line a kind: its name, its nodes with commas between, then the name and the value of each thing it has other than
// the nominal device.
int print_kinds(const Options &options)
{
	for (const auto &kind : device::kinds_said(options.kinds, options.nodes, true)) {
		std::string line = kind.name + " ";
		for (size_t i = 0; i < kind.nodes.size(); i++)
			line += std::format("{}{}", i ? "," : "", kind.nodes[i]);
		for (const auto &[option, value] : kind.has)
			line += std::format(" {} {}", option->name, value);
		std::println("{}", line);
	}
	return 0;
}

int print_plan_budget(const Options &options)
{
	const RunPlan plan = read_plan(options.subject);
	const ModelBudget budget = plan_budget(plan);
	const uint64_t graph_cap = plan.graph_cap < 0 ? default_graph_cap : (uint64_t)plan.graph_cap;
	std::println("layout {} x {}, n_ctx {}, chunk_len {}, graph cap {}", plan.layout.G, plan.layout.P,
		plan.set.n_ctx, plan.set.chunk_len,
		plan.graph_cap == INT64_MAX ? "none" : std::format("{:.1f} MiB", graph_cap / 1048576.0));
	budget.print(stdout);
	for (const std::string &line : budget_lines(budget))
		std::println("plan: {}", line);
	return budget.fits() ? 0 : 1;
}

int print_layout_budget(const Options &options)
{
	const Hardware hardware(options);
	const ModelBudget budget = LaidOutModel(options, hardware).budget(options, hardware);
	budget.print(stdout);
	return budget.fits() ? 0 : 1;
}

// The data gives the layout, the context and the most tokens a step has. The planning refuses a --set chunk_len that is
// another.
int print_data_budget(const Options &options)
{
	const ModelData data = read_model_data(options.subject);
	if (data.P < 1 || data.S < data.P || data.S % data.P)
		throw std::invalid_argument(
			std::format("{}: {} shards of {} a stage", options.subject, data.S, data.P));
	const int G = data.S / data.P;
	const std::vector<int> division = first_layers(options, G, data.n_layer());
	const uint64_t graph_cap = options.graph_cap < 0 ? default_graph_cap
		: options.graph_cap == INT64_MAX         ? UINT64_MAX
							 : (uint64_t)options.graph_cap;
	const Hardware hardware(options);
	Settings settings;
	settings.chunk_len = data.tokens;
	settings = make_settings(options, data.n_ctx, hardware.network, settings);
	const Budget budget = planning::layout_budget(data, make_layout(options, G, data.P), hardware.network, settings,
		graph_cap, device::Devices(hardware.node), division.empty() ? nullptr : &division);
	budget.print(stdout);
	return budget.fits() ? 0 : 1;
}

// The model on a layout, for the simulator (FakeModel, simulator/model/fake_model.h, says what each line is). A step's
// time is only that of reading its weights. What its ops take beyond that is measured (pad-bench) and is not here, nor
// is the protocol's work, which the simulator counts (simulate --protocol-cost).
int print_sim_profile(const Options &options)
{
	const Hardware hardware(options);
	const Speeds speeds = hardware.speeds();
	const LaidOutModel model(options, hardware);
	const ModelBudget budget = model.budget(options, hardware);
	const Hparams &hparams = model.hparams;
	const int G = options.G, P = options.P, n_ctx = model.settings.n_ctx;
	const ModelData data = model_costs(model.gguf, P, G * P, n_ctx, model.settings.chunk_len, budget.splits);
	std::println("# model-info --sim-profile: {} stages of {} nodes, n_ctx {}", G, P, n_ctx);
	std::println("stages {}", G);
	std::string stage_ms;
	double max_stage_ms = 0;
	uint64_t max_weights = 0, max_tables = 0;
	for (const NodeBudget &node : budget.node) {
		// every node computes its rows of the head apart from its stage's step: head_ms
		const double ms = read_ms(speeds, node.stage.read - data.head_rows.read);
		stage_ms += std::format("{}{:.3f}", stage_ms.empty() ? "" : ",", ms);
		max_stage_ms = std::max(max_stage_ms, ms);
		const StagePlan stage = stage_plan(hparams, P, budget.splits, node.first, node.last, true);
		for (const AllreduceSpec &allreduce : stage.allreduces)
			std::println("allreduce {} {} {}", node.stage_index, allreduce.own * sizeof(float),
				allreduce.added * sizeof(float));
		max_weights = std::max(max_weights, node.stage.held);
		max_tables = std::max(max_tables, node.stage.tables);
	}
	std::println("stage_ms {}", stage_ms);
	std::println("step_ms {:.3f}", max_stage_ms);
	std::println("head_ms {:.3f}", read_ms(speeds, data.head_rows.read));
	std::println("hidden_bytes {}\nhanded_bytes {}\npartial_bytes {}\nhead_in_bytes {}\nvocab {}", data.hand_token,
		data.hand_token, data.handoff_token, data.embd_token, hparams.n_vocab);
	std::println("shard_mb {:.3f}\ntables_mb {:.3f}", max_weights / 1e6, max_tables / 1e6);
	// a token reads one row of the embedding table, and one of the PLE table for each of its ple_heads
	const uint64_t ple_heads = data.rows_raw_ple ? (uint64_t)hparams.ple_heads : 0;
	std::println("rows_embd 1\nrow_embd_bytes {}\nrows_ple {}\nrow_ple_bytes {}\nrows_history {}",
		data.rows_raw_embd, ple_heads, ple_heads ? data.rows_raw_ple / ple_heads : 0, hparams.ple_ngram - 1);
	return 0;
}

int print_model_data(const Options &options)
{
	const Hardware hardware(options);
	const LaidOutModel model(options, hardware);
	const Settings &settings = model.settings;
	const int G = options.G, P = options.P;
	const Splits splits = choose_splits(model.gguf, P, hardware.speeds());
	std::println(
		"# model-info --model-data: the planning's data (planning/model_data.h) of {} on {} stages of {} nodes, n_ctx {}, steps of "
		"{} tokens at most",
		options.subject.substr(options.subject.rfind('/') + 1), G, P, settings.n_ctx,
		std::max(settings.chunk_len, 1));
	std::println(
		"# of a layer, split over a stage's nodes: {} (model/costs/splits.h: by the network's spec and the compute node's memory)",
		splits.mixes ? (splits.ple ? "mixes,ple" : "mixes") : (splits.ple ? "ple" : "none"));
	std::print(
		"{}", model_data_text(model_costs(model.gguf, P, G * P, settings.n_ctx, settings.chunk_len, splits)));
	return 0;
}

// The time of a decode step on a layout, ms, by the network's cost rule (model/costs/splits.h):
// - each stage reads its weights, its rows of the head among them, and waits at its all-reduces;
// - each stage but the last puts its output on its uplink, then the output travels one way; where the handoff is an
//   all-reduce of the two stages, its partial sums follow on the same uplink, and it is waited at instead;
// - the head takes three one-way delays: its input goes to every shard, each shard's best token to the stage that takes
//   the next step, and the token to the first stage.
double decode_step_ms(const Hparams &hparams, const Budget &budget, const Splits &splits, int P, const Speeds &speeds)
{
	const double one_way_ms = speeds.net.delay_ms;
	const double output_bits = (double)handed_floats(hparams, P) * sizeof(float) * 8;
	const double output_ms = output_bits / (speeds.net.up_mbit * 1e3);
	double ms = 3 * one_way_ms;
	for (const NodeBudget &node : budget.node) {
		ms += read_ms(speeds, node.stage.read);
		const StagePlan stage = stage_plan(hparams, P, splits, node.first, node.last, true);
		if (node.last < hparams.n_layer - 1)
			ms += output_ms +
				(stage.handoff ? allreduce_ms(speeds, P, *stage.handoff, 1, true) : one_way_ms);
		for (const AllreduceSpec &allreduce : stage.allreduces)
			ms += allreduce_ms(speeds, P, allreduce, 1);
	}
	return ms;
}

// A line a stage: "stage", G, P, the stage, its first and last layer, then the bytes of BUDGET_KEYS
// (tests/experiments/test_budget.py), in that order.
void print_stage_lines(const Budget &budget, int G, int P)
{
	for (const NodeBudget &node : budget.node) {
		const uint64_t loading_pages = node.loading() - node.stage.held - node.stage.load_bytes() -
			node.network - node.tables - node.pulling - fixed_loading;
		std::print("stage {} {} {} {} {}", G, P, node.stage_index, node.first, node.last);
		for (uint64_t bytes : { node.stage.held, node.stage.experts, node.stage.kv_cache, node.values_kept,
			     node.values_in_flight, node.graphs, node.network, node.for_peers, node.tables,
			     node.pulling, node.stage.scratch, fixed_running, node.pages(), node.stage.load_bytes(),
			     fixed_loading, loading_pages, node.running(), node.loading(), node.peak(), node.stage.read,
			     node.stage.tables })
			std::print(" {}", bytes);
		std::println();
	}
}

// Every layout of at most --nodes nodes: its stages' lines, then "layout G P mixes ple ms peak fits". mixes, ple: 1 if
// that part of a layer is split. ms: a decode step's time. peak: its heaviest node, bytes. The last line, "fastest G P
// ms", is the fastest of those that fit.
int print_layouts(const Options &options)
{
	const Hardware hardware(options);
	const device::Devices devices(hardware.node);
	GgufModel model;
	model.open(options.subject);
	Hparams hparams;
	hparams.load(model);
	int fastest_G = 0, fastest_P = 0;
	double fastest_ms = 0;
	for (int P = 1; P <= options.nodes; P++)
		for (int G = 1; hparams.splits(P) && G <= hparams.n_layer && G * P <= options.nodes; G++) {
			const Settings settings = make_settings(options, options.n_ctx, hardware.network);
			const ModelBudget budget = layout_budget(model, make_layout(options, G, P), hardware.network,
				settings, options.graph_cap, devices);
			print_stage_lines(budget, G, P);
			const double ms = decode_step_ms(hparams, budget, budget.splits, P, hardware.speeds());
			std::println("layout {} {} {:d} {:d} {:.1f} {} {:d}", G, P, budget.splits.mixes,
				budget.splits.ple, ms, budget.heaviest().peak(), budget.fits());
			if (budget.fits() && (!fastest_G || ms < fastest_ms)) {
				fastest_ms = ms;
				fastest_G = G;
				fastest_P = P;
			}
		}
	if (fastest_G)
		std::println("fastest {} {} {:.1f}", fastest_G, fastest_P, fastest_ms);
	return 0;
}

}  // namespace

int main(int argc, char **argv)
try {
	const Options options = parse_options(argc, argv);
	if (options.mode == "--info")
		return print_info(options);
	if (options.mode == "--device")
		return print_device(options);
	if (options.mode == "--kinds")
		return print_kinds(options);
	if (options.mode == "--budget")
		return print_plan_budget(options);
	if (options.mode == "--layout")
		return print_layout_budget(options);
	if (options.mode == "--data-layout")
		return print_data_budget(options);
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
