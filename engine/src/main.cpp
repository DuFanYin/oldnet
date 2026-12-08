// swarm-node: one node of a distributed Qwen4-35B-A3B.
//
//   swarm-node --info <model.gguf> [--layers a-b]       list the model's metadata and tensors
//   swarm-node --ref <dir> --model <model.gguf> [-t 16] [--private]
//       run llama.cpp's reference prompt on all layers in this process and compare with the
//       tensors and tokens dump-ref saved in <dir>; exit 0 only if all match bit for bit
//   swarm-node --layerwise <dir> --model <model.gguf> [-t 16] [--private]
//       the same, every layer alone on llama.cpp's input for it
//   --private: load the weights as a node does (private memory) instead of mapping them
//   --split P: every layer split over P nodes, as P threads of this process (with --ref, also
//       --gen-out <file>: the greedy tokens without llama.cpp's fed, for run.py --check;
//       --routes-out <file>: every step's routing, the router's experts of each token and layer)
//   swarm-node --plan <file> --id <i>   run node i of a pipeline (engine/run.py starts them)
//   swarm-node --costs <model>          bytes each layer reads per token and stores, and the model's shape, for plan.py
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "ggml.h"
#include "gguf_model.h"
#include "node.h"
#include "util.h"

static void info(const std::string &path, int la, int lb)
{
	GgufModel m;
	m.open(path);
	printf("arch %s, %zu shards, %zu tensors\n", m.arch.c_str(), m.paths.size(), m.tensors.size());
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
		printf("%-40s %-6s [%lld, %lld, %lld, %lld] %10.2f MiB shard %d\n", name.c_str(), ggml_type_name(tm->type),
		       (long long)tm->ne[0], (long long)tm->ne[1], (long long)tm->ne[2], (long long)tm->ne[3],
		       t.nbytes / 1048576.0, t.shard);
	}
}

// bytes each layer reads per token (its weights, with n_used of the stacked experts), bytes it
// stores, bytes its cache grows by with each token of context, and for split layers the bytes
// every node of a split layer reads and stores whole and those of the K and V projections (split
// by KV head, not by node);
// for the output head: bytes, the vocabulary (rows of output.weight) and output.weight's bytes
// (a shard of the head reads the rest whole and its share of the rows). plan.py splits with these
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
			else if (split_cut(hp, name, 2, 0).dim < 0) {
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

static void usage()
{
	die("usage: swarm-node --info <model> [--layers a-b]\n"
	    "       swarm-node --ref <dir> --model <model> [-t N] [--private] [--split P [--gen-out file] [--routes-out file]]\n"
	    "       swarm-node --layerwise <dir> --model <model> [-t N] [--private] [--split P]\n"
	    "       swarm-node --plan <file> --id <node>\n"
	    "       swarm-node --costs <model>");
}

int main(int argc, char **argv)
{
	std::string info_path, mode, plan, costs_path;
	int id = -1;
	CheckOpts o;
	int la = -1, lb = -1;
	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		if (a == "--private") {
			o.private_mem = true;
			continue;
		}
		if (i + 1 >= argc)
			usage();
		if (a == "--info")
			info_path = argv[++i];
		else if (a == "--ref" || a == "--layerwise") {
			mode = a;
			o.dir = argv[++i];
		} else if (a == "--plan")
			plan = argv[++i];
		else if (a == "--id")
			id = atoi(argv[++i]);
		else if (a == "--costs")
			costs_path = argv[++i];
		else if (a == "--model")
			o.model = argv[++i];
		else if (a == "-t")
			o.threads = atoi(argv[++i]);
		else if (a == "--split")
			o.split = atoi(argv[++i]);
		else if (a == "--gen-out")
			o.gen_out = argv[++i];
		else if (a == "--routes-out")
			o.routes_out = argv[++i];
		else if (a == "--layers") {
			if (sscanf(argv[++i], "%d-%d", &la, &lb) != 2)
				usage();
		} else
			usage();
	}
	if (!info_path.empty()) {
		info(info_path, la, lb);
		return 0;
	}
	if (!costs_path.empty()) {
		costs(costs_path);
		return 0;
	}
	if (!plan.empty())
		return run_node(read_plan(plan), id);
	if (mode.empty() || o.model.empty())
		usage();
	if (o.split > 0)
		return (mode == "--ref" ? check_split(o) : check_split_layerwise(o)) ? 0 : 1;
	return (mode == "--ref" ? check_ref(o) : check_layerwise(o)) ? 0 : 1;
}
