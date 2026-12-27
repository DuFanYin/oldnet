// model-info: what the model holds, and what a node of a layout holds of it.
//
//   model-info --info <model.gguf> [--layers a-b]   the model's metadata and tensors (of layers a-b)
//   model-info --device <name> [--host-ghz G] [--no-core]
//                                                   a device's lines of a run's plan (device/spec.h;
//                                                   runtime/run_plan.h, device_lines), its CPU at the host's clock G
//                                                   (default: the one its core costs were measured at), its core
//                                                   charged unless --no-core; what experiments/run copies into a plan
//   model-info --kinds <N> [<kind>]..               the kinds of device said of a run of N nodes (--kind's,
//   device/kinds.h:
//                                                   NAME:NODES:WHAT=VALUE,..), checked: a line each, its name, its
//                                                   nodes with commas between, then what it has other than the nominal
//                                                   device, name and value; what experiments/run takes its --kind by
//   model-info --budget <plan>                      a node's memory in the plan's layout, stage by stage and item by
//                                                   item (planning/budget.h); exit 1 if the heaviest node does not
//                                                   fit the plan's memory (experiments/run asks before a run); then
//                                                   what the plan is to say of it, a line each ("plan: <line>")
//   model-info --layout <model.gguf> G P [--division F1,F2,..] [--n-ctx N] [--shards-per-node C] [--graph-cap MIB|none]
//              [--memory MIB] [--socket-max RMEM,WMEM] [--set NAME=VALUE]..
//                                                   the same for G stages of P nodes and the settings' defaults (or
//                                                   these), the layers divided by the budget or as --division says
//                                                   (each stage's first layer but the first's)
//   model-info --sim-profile <model.gguf> G P [--division F1,F2,..] [--n-ctx N] [--shards-per-node C]
//                                                   the model on that layout as the simulator takes it (simulate
//                                                   --profile): by stage what a step of one token reads of its
//                                                   weights and its all-reduces; what a stage hands on, the handoff,
//                                                   the head, a shard's load and its bytes, the tables' rows. Its
//                                                   profile takes what is measured too: what a step's ops take beyond
//                                                   the reading, each token more of it and what comes after what it
//                                                   hands on (stage_ops_ms, stage_token_ms, stage_tail_ms: pad-bench);
//                                                   the protocol's work an input (work_*: simulate --protocol-cost)
//   model-info --model-data <model.gguf> G P [--n-ctx N] [--set chunk_len=N]
//                                                   the planning's data of the model on that layout
//                                                   (planning/model_data.h), as a simulation reads it (simulate
//                                                   --model-data)
//   model-info --data-layout <data> [--division F1,F2,..] [--shards-per-node C] [--graph-cap MIB|none] [--memory MIB]
//              [--socket-max RMEM,WMEM] [--set NAME=VALUE]..
//                                                   what --layout gives, of such a data alone, no model: its layout's
//                                                   budget by the planning (but what of a layer is split)
//   model-info --layouts <model.gguf> [--nodes N] [--n-ctx N] [--memory MIB]
//                                                   every layout of G stages of P nodes, at most N nodes (256), as
//                                                   --layout gives it: one line a stage, then one of the layout (what
//                                                   of a layer it splits, a decode step's time, its heaviest node,
//                                                   whether that fits); last, the fastest that fits
// The layouts are of the compute node the system is sized for (device/spec.h, duo256m: its memory's bandwidth and its
// core) on the network's spec (device/network.h), which split and divide the layers (model/costs/splits.h). With the
// device's socket limits (--layout: net.core.rmem_max and wmem_max, bytes), a layout whose sockets ask more does not
// fit at all.
#include <algorithm>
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
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/runner.h"
#include "runtime/node/budget.h"
#include "runtime/run_plan.h"

using namespace model;
using namespace planning;
using namespace protocol;
using namespace runtime;

namespace experiments {

static void info(const std::string &path, int la, int lb)
{
	GgufModel m;
	m.open(path);
	std::println("arch {}, {} files, {} tensors", m.arch, m.paths.size(), m.tensors.size());
	m.print_keys(stdout);
	uint64_t total = 0;
	for (const auto &[name, t] : m.tensors)
		total += t.nbytes;
	std::println("total {:.2f} GiB", total / 1073741824.0);
	for (const auto &[name, t] : m.tensors) {
		int il = -1;
		if (sscanf(name.c_str(), "blk.%d.", &il) != 1)
			il = -1;
		bool want = il < 0 ? la < 0 : (il >= la && il <= lb);
		if (!want)
			continue;
		const ggml_tensor *tm = t.meta;
		std::println("{:<40} {:<6} [{}, {}, {}, {}] {:10.2f} MiB file {}", name, ggml_type_name(tm->type),
			tm->ne[0], tm->ne[1], tm->ne[2], tm->ne[3], t.nbytes / 1048576.0, t.file);
	}
}

// A decode step's time on a layout, ms, as the network's cost rule reckons it (model/costs/splits.h): each stage's
// memory reading what a token reads of it (its rows of the head too) and its all-reduces; the G - 1 hand-offs, each
// what a stage hands on a token over the link up and, with one node a layer, a trip, with several the handoff
// (StagePlan::handoff: an all-reduce across the two stages, its partial sums behind what is handed on besides on the
// link up, first come, first served); the head, its rows on every shard: three trips (its input to every shard, the
// best token of each to the stage that takes the next, then to the first stage)
static double token_ms(const Hparams &hp, const ModelBudget &b, int P, const Speeds &v)
{
	const double up = (double)handed_floats(hp, P) * sizeof(float) * 8 / (v.net.up_mbit * 1e3);
	double ms = 3 * v.net.delay_ms;
	for (const NodeBudget &n : b.node) {
		ms += read_ms(v, n.stage.read);
		const StagePlan sp = stage_plan(hp, P, b.splits, n.first, n.last, true);
		if (n.last < hp.n_layer - 1)
			ms += up + (sp.handoff ? allreduce_ms(v, P, *sp.handoff, 1, true) : v.net.delay_ms);
		for (const AllreduceSpec &a : sp.allreduces)
			ms += allreduce_ms(v, P, a, 1);
	}
	return ms;
}

// A layout's model for the simulator (simulate --profile, simulator/cluster/config.h's FakeModel), as the network's
// cost rule reckons it: by stage, a step of one token's time, its memory reading what a token reads of it but its rows
// of the head, which every node computes apart (head_ms), and the all-reduces it waits at (StagePlan::allreduces: their
// own bytes and those added, a token); what a stage hands on (with several nodes a layer, but the handoff's sum), a
// partial sum of the handoff, the head's input; a shard's load from the device's storage and its bytes there (what a
// node pulls of the nodes that hold it), the heaviest stage's weights; the tables a stage reads as a storage holds
// them, pulled alike, the most of a stage's; the tables' rows a token. The process's memory is not modelled: a run of
// it watches none
static void sim_profile(const GgufModel &g, const Hparams &hp, const ModelBudget &b, const Layout &l,
	const device::NetworkSpec &net, const Settings &set, const device::DeviceSpec &dev)
{
	const int n_ctx = set.n_ctx;
	const Speeds v{ net, dev.gbs };
	const ModelData c = model_costs(g, l.P, l.S, n_ctx, set.chunk_len, b.splits);
	std::println("# model-info --sim-profile: {} stages of {} nodes, n_ctx {}", l.G, l.P, n_ctx);
	std::println("stages {}", l.G);
	std::string ms;
	double most = 0;
	uint64_t held = 0, tables = 0;
	for (const NodeBudget &n : b.node) {
		const double t = read_ms(v, n.stage.read - c.head_rows.read);
		ms += std::format("{}{:.3f}", ms.empty() ? "" : ",", t);
		most = std::max(most, t);
		for (const AllreduceSpec &a : stage_plan(hp, l.P, b.splits, n.first, n.last, true).allreduces)
			std::println(
				"allreduce {} {} {}", n.stage_index, a.own * sizeof(float), a.added * sizeof(float));
		held = std::max(held, n.stage.held);
		tables = std::max(tables, n.stage.tables);
	}
	std::println("stage_ms {}", ms);
	std::println("step_ms {:.3f}", most);
	std::println("head_ms {:.3f}", read_ms(v, c.head_rows.read));
	std::println("hidden_bytes {}\nhanded_bytes {}\npartial_bytes {}\nhead_in_bytes {}\nvocab {}", c.hand_token,
		c.hand_token, c.handoff_token, c.embd_token, hp.n_vocab);
	std::println("shard_mb {:.3f}\ntables_mb {:.3f}", held / 1e6, tables / 1e6);
	// a token's rows of each table, a read a row (the PLE table's ple_heads), and the tokens before a step's its
	// PLE rows are of
	std::println("rows_embd 1\nrow_embd_bytes {}\nrows_ple {}\nrow_ple_bytes {}\nrows_history {}", c.rows_raw_embd,
		c.rows_raw_ple ? hp.ple_heads : 0, c.rows_raw_ple ? c.rows_raw_ple / (uint64_t)hp.ple_heads : 0,
		hp.ple_ngram - 1);
}

// one line a stage of a layout's budget: G P g first last, then in bytes its weights, the routed experts of them,
// KV cache, values kept, in flight, graphs, network, what it makes for others and what waits for its link
// up, the tables that grow with the nodes, what it pulls into its storage, scratch, fixed, page tables, the load's
// buffers, fixed loading, the page tables loading, running, loading, peak, what a token reads, the tables stored
static void stage_lines(const ModelBudget &b, int G, int P)
{
	for (const NodeBudget &n : b.node) {
		const uint64_t load_pages = n.loading() - n.stage.held - n.stage.load_bytes() - n.network - n.tables -
			n.pulling - fixed_loading;
		std::print("stage {} {} {} {} {}", G, P, n.stage_index, n.first, n.last);
		for (uint64_t x : { n.stage.held, n.stage.experts, n.stage.kv_cache, n.values_kept, n.values_in_flight,
			     n.graphs, n.network, n.for_peers, n.tables, n.pulling, n.stage.scratch, fixed_running,
			     n.pages(), n.stage.load_bytes(), fixed_loading, load_pages, n.running(), n.loading(),
			     n.peak(), n.stage.read, n.stage.tables })
			std::print(" {}", x);
		std::println();
	}
}

[[noreturn]] static void usage()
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

}  // namespace experiments

using namespace experiments;

int main(int argc, char **argv)
try {
	int la = -1, lb = -1, G = 0, P = 0, n_ctx = protocol::Settings{}.n_ctx, store = 1, nodes = 256;
	int64_t graph_cap = -1;
	uint64_t memory = 0;
	double host_ghz = 0;
	bool core = true;
	device::SocketLimits sock;
	std::string what, path, division;
	std::vector<std::string> sets, kinds;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		auto next = [&]() -> const char * {
			if (i + 1 >= argc)
				usage();
			return argv[++index];
		};
		if (a == "--info" || a == "--budget" || a == "--layouts" || a == "--device" || a == "--data-layout") {
			what = a;
			path = next();
		} else if (a == "--kinds") {
			what = a;
			nodes = atoi(next());
			kinds.assign(argv + i + 1, argv + argc);
			i = argc;
		} else if (a == "--layout" || a == "--sim-profile" || a == "--model-data") {
			what = a;
			path = next();
			G = atoi(next());
			P = atoi(next());
		} else if (a == "--layers") {
			if (sscanf(next(), "%d-%d", &la, &lb) != 2)
				usage();
		} else if (a == "--division")
			division = next();
		else if (a == "--n-ctx")
			n_ctx = atoi(next());
		else if (a == "--shards-per-node")
			store = atoi(next());
		else if (a == "--nodes")
			nodes = atoi(next());
		else if (a == "--graph-cap") {
			const std::string v = next();
			graph_cap = v == "none" ? INT64_MAX : (int64_t)(atof(v.c_str()) * 1048576);
		} else if (a == "--memory")
			memory = (uint64_t)(atof(next()) * 1048576);
		else if (a == "--socket-max") {
			if (sscanf(next(), "%lld,%lld", (long long *)&sock.rmem, (long long *)&sock.wmem) != 2 ||
				sock.rmem <= 0 || sock.wmem <= 0)
				usage();
		} else if (a == "--set")
			sets.push_back(next());
		else if (a == "--host-ghz") {
			host_ghz = atof(next());
			if (!(host_ghz > 0))
				usage();
		} else if (a == "--no-core")
			core = false;
		else
			usage();
	}
	if (what.empty())
		usage();
	auto layout = [&](int G_, int P_) { return make_block_layout(G_, P_, G_ * P_, store); };
	device::DeviceSpec dev = device::duo256m();  // the compute node the system is sized for
	dev.memory = memory;
	dev.sock = sock;
	const device::Devices devices(dev);  // every node's
	device::NetworkSpec
		net;  // the network's spec, the device's core (as a run's plan gives it, runtime/run_plan.h)
	net.core = dev.core;
	// a layout's settings as its run's plan has them (runtime/run_plan.cpp): the times that follow from the network
	// (set_from_network), then what --set gives
	auto settings = [&](Settings s) {
		s.n_ctx = n_ctx;
		set_from_network(s, net);
		for (const std::string &kv : sets) {
			const size_t eq = kv.find('=');
			if (eq == std::string::npos || !set_setting(s, kv.substr(0, eq), kv.substr(eq + 1)))
				throw std::invalid_argument(
					std::format("--set {}: no such setting, or not a value of it", kv));
		}
		return s;
	};
	// --division's: each stage's first layer, then the number of layers (none said: empty)
	auto first_layers = [&](int G_, int n_layer) {
		std::vector<int> first;
		if (division.empty())
			return first;
		first.push_back(0);
		for (size_t at = 0; at < division.size();) {
			const size_t comma = division.find(',', at);
			first.push_back(atoi(division.substr(at, comma - at).c_str()));
			at = comma == std::string::npos ? division.size() : comma + 1;
		}
		first.push_back(n_layer);
		for (int k = 1; k < (int)first.size(); k++)
			if ((int)first.size() != G_ + 1 || first[k] <= first[k - 1])
				throw std::invalid_argument(std::format(
					"--division: {} first layers, rising, of 1 to {}", G_ - 1, n_layer - 1));
		return first;
	};
	if (what == "--info")
		info(path, la, lb);
	else if (what == "--device") {
		const device::DeviceFacts *d = device::device_named(path);
		if (!d) {
			std::string names;
			for (const device::DeviceFacts &x : device::devices)
				names += std::format("{}{}", names.empty() ? "" : ", ", x.name);
			throw std::invalid_argument(std::format("--device {}: one of {}", path, names));
		}
		for (const std::string &line : device_lines(*d, host_ghz, core))
			std::println("{}", line);
	} else if (what == "--kinds") {
		for (const device::KindSaid &k : device::kinds_said(kinds, nodes, true)) {
			std::string line = k.name + " ";
			for (size_t i = 0; i < k.nodes.size(); i++)
				line += std::format("{}{}", i ? "," : "", k.nodes[i]);
			for (const auto &[option, x] : k.has)
				line += std::format(" {} {}", option->name, x);
			std::println("{}", line);
		}
	} else if (what == "--budget") {
		const RunPlan p = read_plan(path);
		const ModelBudget b = plan_budget(p);
		std::println("layout {} x {}, n_ctx {}, chunk_len {}, graph cap {}", p.layout.G, p.layout.P,
			p.set.n_ctx, p.set.chunk_len,
			p.graph_cap == INT64_MAX
				? "none"
				: std::format("{:.1f} MiB",
					  (p.graph_cap < 0 ? default_graph_cap : (uint64_t)p.graph_cap) / 1048576.0));
		b.print(stdout);
		// what the plan is to say of it (budget_lines): the lines of a plan its nodes take
		for (const std::string &line : budget_lines(b))
			std::println("plan: {}", line);
		return b.fits() ? 0 : 1;
	} else if (what == "--data-layout") {
		// the data's layout and its context; its steps' most tokens unless --set says a chunk (which the
		// planning then refuses, if it is another)
		const ModelData d = read_model_data(path);
		if (d.P < 1 || d.S < d.P || d.S % d.P)
			throw std::invalid_argument(std::format("{}: {} shards of {} a stage", path, d.S, d.P));
		n_ctx = d.n_ctx;
		Settings of_data;
		of_data.chunk_len = d.tokens;
		const std::vector<int> given = first_layers(d.S / d.P, d.n_layer());
		const uint64_t cap = graph_cap < 0 ? default_graph_cap
			: graph_cap == INT64_MAX   ? UINT64_MAX
						   : (uint64_t)graph_cap;
		const Budget b = planning::layout_budget(d, layout(d.S / d.P, d.P), net, settings(of_data), cap,
			devices, given.empty() ? nullptr : &given);
		b.print(stdout);
		return b.fits() ? 0 : 1;
	} else {
		GgufModel g;
		g.open(path);
		Hparams hp;
		hp.load(g);
		if (what == "--layout" || what == "--sim-profile" || what == "--model-data") {
			if (G < 1 || G > hp.n_layer || !hp.splits(P))
				throw std::invalid_argument(std::format(
					"{} stages of {} nodes: 1 to {} stages, and nodes a layer splits over", G, P,
					hp.n_layer));
			Stages given;
			given.first = first_layers(G, hp.n_layer);
			const Settings set = settings({});
			if (what == "--model-data") {
				const Splits sp = choose_splits(g, P, Speeds{ net, dev.gbs });
				std::println(
					"# model-info --model-data: the planning's data (planning/model_data.h) of {} on {} stages of {} nodes, n_ctx {}, steps of "
					"{} tokens at most",
					path.substr(path.rfind('/') + 1), G, P, set.n_ctx, std::max(set.chunk_len, 1));
				std::println(
					"# of a layer, split over a stage's nodes: {} (model/costs/splits.h: by the network's spec and the compute node's memory)",
					sp.mixes ? (sp.ple ? "mixes,ple" : "mixes") : (sp.ple ? "ple" : "none"));
				std::print(
					"{}", model_data_text(model_costs(g, P, G * P, set.n_ctx, set.chunk_len, sp)));
				return 0;
			}
			const ModelBudget b = layout_budget(
				g, layout(G, P), net, set, graph_cap, devices, division.empty() ? nullptr : &given);
			if (what == "--sim-profile") {
				sim_profile(g, hp, b, layout(G, P), net, set, dev);
				return 0;
			}
			b.print(stdout);
			return b.fits() ? 0 : 1;
		}
		// --layouts: after a layout's stages, "layout G P mixes ple ms peak fits": what of a layer it splits
		// (1: split), a decode step's time (token_ms), its heaviest node (bytes) and whether that fits (1);
		// last, "fastest G P ms" of those that fit
		int best_G = 0, best_P = 0;
		double best = 0;
		for (int P_ = 1; P_ <= nodes; P_++)
			for (int G_ = 1; hp.splits(P_) && G_ <= hp.n_layer && G_ * P_ <= nodes; G_++) {
				const Settings set = settings({});
				const ModelBudget b = layout_budget(g, layout(G_, P_), net, set, graph_cap, devices);
				stage_lines(b, G_, P_);
				const double ms = token_ms(hp, b, P_, Speeds{ net, dev.gbs });
				std::println("layout {} {} {:d} {:d} {:.1f} {} {:d}", G_, P_, b.splits.mixes,
					b.splits.ple, ms, b.heaviest().peak(), b.fits());
				if (b.fits() && (!best_G || ms < best)) {
					best = ms;
					best_G = G_;
					best_P = P_;
				}
			}
		if (best_G)
			std::println("fastest {} {} {:.1f}", best_G, best_P, best);
	}
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
