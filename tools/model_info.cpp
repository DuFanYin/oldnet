// model-info: what the model holds, for people and for src/analysis/layouts.py.
//
//   model-info --info <model.gguf> [--layers a-b]   the model's metadata and tensors (of layers a-b)
//   model-info --costs <model.gguf>                 bytes each layer reads per token and stores, and the
//                                                   model's shape (src/analysis/layouts.py lays the model out with them)
//   model-info --budget <plan>                      a node's memory in the plan's layout, stage by stage and item by
//                                                   item (runtime/node/budget.h); exit 1 if the heaviest node does not
//                                                   fit the plan's memory (src/experiments/run asks before a run)
//   model-info --layout <model.gguf> G P [--division F1,F2,..] [--n-ctx N] [--store C] [--graph-cap MIB|none]
//              [--memory MIB] [--socket-max RMEM,WMEM] [--set NAME=VALUE]..
//                                                   the same for G stages of P nodes and the settings' defaults (or
//                                                   these), the layers divided by the budget or as --division says (each
//                                                   stage's first layer but the first's)
//   model-info --layouts <model.gguf> [--nodes N] [--n-ctx N] [--memory MIB]
//                                                   every layout of G stages of P nodes, at most N nodes (256), as
//                                                   --layout gives it: one line a stage, for src/analysis/layouts.py
// With a memory, the chunks in flight, then the chunks kept, are what fits it (runtime/node/budget.h, layout_budget);
// with the device's socket limits (--layout: net.core.rmem_max and wmem_max, bytes), a layout whose sockets ask more
// does not fit at all.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "base/util.h"
#include "ggml.h"
#include "model/gguf_model.h"
#include "model/model.h"
#include "model/run/runner.h"
#include "runtime/node/budget.h"
#include "runtime/run_plan.h"

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

static void info(const std::string &path, int la, int lb)
{
	GgufModel m;
	m.open(path);
	printf("arch %s, %zu files, %zu tensors\n", m.arch.c_str(), m.paths.size(), m.tensors.size());
	m.print_keys(stdout);
	uint64_t total = 0;
	for (const auto &[name, t] : m.tensors)
		total += t.nbytes;
	printf("total %.2f GiB\n", total / 1073741824.0);
	for (const auto &[name, t] : m.tensors) {
		int il = -1;
		if (sscanf(name.c_str(), "blk.%d.", &il) != 1)
			il = -1;
		bool want = il < 0 ? la < 0 : (il >= la && il <= lb);
		if (!want)
			continue;
		const ggml_tensor *tm = t.meta;
		printf("%-40s %-6s [%lld, %lld, %lld, %lld] %10.2f MiB file %d\n", name.c_str(), ggml_type_name(tm->type),
		       (long long)tm->ne[0], (long long)tm->ne[1], (long long)tm->ne[2], (long long)tm->ne[3],
		       t.nbytes / 1048576.0, t.file);
	}
}

// bytes each layer reads per token (its weights, with n_used of the stacked experts), bytes it
// stores, bytes its cache grows by with each token of context, and for split layers the bytes
// every node of a split layer reads and stores whole and those of the K and V projections (split
// by KV head, not by node);
// for the output head: bytes, the vocabulary (rows of output.weight) and output.weight's bytes
// (a shard of the head reads the rest whole and its share of the rows). src/analysis/layouts.py splits with these
static void costs(const std::string &path)
{
	GgufModel m;
	m.open(path);
	const int L = m.key_i("qwen4exp.block_count"), E = m.key_i("qwen4exp.expert_count"),
		  U = m.key_i("qwen4exp.expert_used_count");
	// cache bytes per token of a QSA layer: K and V (f16), the raw indexer key and its share of a
	// pooled one (f16); the recurrent layers keep a fixed state
	const std::vector<int64_t> cr = m.key_arr_i("qwen4exp.attention.compress_ratios");
	const double kv = 2.0 * 2 * m.key_i("qwen4exp.attention.key_length") * m.key_i("qwen4exp.attention.head_count_kv");
	const double idx = 2.0 * m.key_i("qwen4exp.attention.indexer.key_length");
	std::vector<double> read(L, 0), stored(L, 0), rep_read(L, 0), rep_stored(L, 0), kvw(L, 0);
	Hparams hp;
	hp.load(m);
	const std::vector<int64_t> &rec = hp.recurrent;
	double head = 0, rows_bytes = 0;
	int64_t vocab = 0;
	for (const auto &[name, t] : m.tensors) {
		int il;
		if (sscanf(name.c_str(), "blk.%d.", &il) == 1) {
			stored[il] += t.nbytes;
			const double r = name.find("_exps.") != std::string::npos ? (double)t.nbytes * U / E : t.nbytes;
			read[il] += r;
			if (name.find(".attn_k.") != std::string::npos || name.find(".attn_v.") != std::string::npos)
				kvw[il] += t.nbytes;
			else if (split_ranges(hp, name, 2, 0).dim < 0) {
				rep_read[il] += r;
				rep_stored[il] += t.nbytes;
			}
		} else if (name.rfind("output", 0) == 0) {
			head += t.nbytes;
			if (name == "output.weight") {
				rows_bytes = t.nbytes;
				vocab = t.meta->ne[1];
			}
		}
	}
	for (int il = 0; il < L; il++) {
		const double cache = rec[il] ? 0 : kv + (cr[il] > 0 ? idx + idx / cr[il] : 0);
		printf("layer %d %.0f %.0f %.0f %.0f %.0f %.0f\n", il, read[il], stored[il], cache, rep_read[il], rep_stored[il],
		       kvw[il]);
	}
	printf("head %.0f %.0f %lld %.0f\n", head, head, (long long)vocab, rows_bytes);
	printf("arch %d %d %d %d %d %d\n", E, U, hp.n_embd, hp.hc, hp.ssm_vheads, hp.ssm_state);
}

// one line a stage of a layout's budget, for src/analysis/layouts.py: G P g first last, then in bytes its weights,
// the routed experts of them, state, values kept, in flight, graphs, network, checkpoints, scratch, fixed, page
// tables, the load's buffers, fixed loading, the page tables loading, running, loading, peak, what a token
// reads, the tables stored; and the chunks in flight and kept the layout's budget is for (with --memory: what fits)
static void stage_lines(const Budget &b, int G, int P)
{
	for (const NodeBudget &n : b.node) {
		const uint64_t load_pages = n.loading() - n.stage.held - n.stage.load.bytes() - n.network - n.fixed_loading;
		printf("stage %d %d %d %d %d", G, P, n.g, n.first, n.last);
		for (uint64_t x : { n.stage.held, n.stage.experts, n.stage.state, n.values_kept, n.values_in_flight, n.graphs,
				    n.network, n.checkpoints, n.stage.scratch, n.fixed, n.pages(), n.stage.load.bytes(),
				    n.fixed_loading, load_pages, n.running(), n.loading(), n.peak(), n.stage.read,
				    n.stage.tables, (uint64_t)b.chunks_in_flight, (uint64_t)b.chunks_kept })
			printf(" %llu", (unsigned long long)x);
		printf("\n");
	}
}

[[noreturn]] static void usage()
{
	die("usage: model-info --info <model> [--layers a-b]\n       model-info --costs <model>\n"
	    "       model-info --budget <plan>\n"
	    "       model-info --layout <model> G P [--division F1,F2,..] [--n-ctx N] [--store C] [--graph-cap MIB|none] "
	    "[--memory MIB] [--socket-max RMEM,WMEM] [--set NAME=VALUE]..\n"
	    "       model-info --layouts <model> [--nodes N] [--n-ctx N] [--memory MIB]");
}

int main(int argc, char **argv)
{
	int la = -1, lb = -1, G = 0, P = 0, n_ctx = 2048, store = 1, nodes = 256;
	int64_t graph_cap = -1;
	uint64_t memory = 0;
	SocketLimits sock;
	std::string what, path, division;
	std::vector<std::string> sets;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		auto next = [&]() -> const char * {
			if (i + 1 >= argc)
				usage();
			return argv[++i];
		};
		if (a == "--info" || a == "--costs" || a == "--budget" || a == "--layouts") {
			what = a;
			path = next();
		} else if (a == "--layout") {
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
		else if (a == "--store")
			store = atoi(next());
		else if (a == "--nodes")
			nodes = atoi(next());
		else if (a == "--graph-cap") {
			const std::string v = next();
			graph_cap = v == "none" ? INT64_MAX : (int64_t)(atof(v.c_str()) * 1048576);
		} else if (a == "--memory")
			memory = (uint64_t)(atof(next()) * 1048576);
		else if (a == "--socket-max") {
			if (sscanf(next(), "%lld,%lld", (long long *)&sock.rmem, (long long *)&sock.wmem) != 2 || sock.rmem <= 0 ||
			    sock.wmem <= 0)
				usage();
		} else if (a == "--set")
			sets.push_back(next());
		else
			usage();
	}
	if (what.empty())
		usage();
	if (what == "--info")
		info(path, la, lb);
	else if (what == "--costs")
		costs(path);
	else if (what == "--budget") {
		const RunPlan p = read_plan(path);
		const Budget b = plan_budget(p);
		// the chunks in flight are the budget's line "in flight" alone: what fits, and the settings' most
		printf("layout %d x %d, n_ctx %d, chunk_len %d, graph cap %s\n", p.lay.G, p.lay.P, p.set.n_ctx, p.set.chunk_len,
		       p.graph_cap == INT64_MAX ? "none" : strf("%.1f MiB", (p.graph_cap < 0 ? GRAPH_CAP : (uint64_t)p.graph_cap) / 1048576.0).c_str());
		b.print(stdout);
		return b.fits() ? 0 : 1;
	} else {
		GgufModel g;
		g.open(path);
		Hparams hp;
		hp.load(g);
		Settings set;
		set.n_ctx = n_ctx;
		for (const std::string &kv : sets) {
			const size_t eq = kv.find('=');
			if (eq == std::string::npos || !set_setting(set, kv.substr(0, eq), kv.substr(eq + 1)))
				die("--set %s: no such setting, or not a value of it", kv.c_str());
		}
		auto layout = [&](int G_, int P_) { return ring_layout(G_, P_, G_ * P_, store, 0); };
		if (what == "--layout") {
			if (G < 1 || G > hp.n_layer || !hp.splits(P))
				die("%d stages of %d nodes: 1 to %d stages, and nodes a layer splits over", G, P, hp.n_layer);
			Stages given;
			if (!division.empty()) {
				given.first.push_back(0);
				for (size_t at = 0; at < division.size();) {
					const size_t comma = division.find(',', at);
					given.first.push_back(atoi(division.substr(at, comma - at).c_str()));
					at = comma == std::string::npos ? division.size() : comma + 1;
				}
				given.first.push_back(hp.n_layer);
				for (int k = 1; k < (int)given.first.size(); k++)
					if ((int)given.first.size() != G + 1 || given.first[k] <= given.first[k - 1])
						die("--division: %d first layers, rising, of 1 to %d", G - 1, hp.n_layer - 1);
			}
			const Budget b = layout_budget(g, layout(G, P), Link{}, set, graph_cap, memory, sock, division.empty() ? nullptr : &given);
			b.print(stdout);
			return b.fits() ? 0 : 1;
		}
		for (int P_ = 1; P_ <= nodes; P_++)	// --layouts
			for (int G_ = 1; hp.splits(P_) && G_ <= hp.n_layer && G_ * P_ <= nodes; G_++)
				stage_lines(layout_budget(g, layout(G_, P_), Link{}, set, graph_cap, memory), G_, P_);
	}
	return 0;
}
