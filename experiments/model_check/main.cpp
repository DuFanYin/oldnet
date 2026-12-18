// model-check: the model on one node against llama.cpp's reference outputs (dump-ref).
//
//   model-check --ref <dir> --model <model.gguf> [-t 16] [--private]
//       llama.cpp's reference prompt on all layers in this process, compared with the tensors and
//       tokens dump-ref saved in <dir>; exit 0 only if all match bit for bit
//   model-check --layerwise <dir> --model <model.gguf> [-t 16] [--private]
//       the same, every layer alone on llama.cpp's input for it
//   --private: load the weights as a node does (private memory) instead of mapping them
//   --split P: every layer split over P nodes, as P threads of this process (with --ref, also
//       --routes-out <file>: every step's routing, the router's experts of each token and layer)
//   model-check --gen <file> --model <model.gguf> --split P --prompt <file> [--prompt <file> ...]
//               [--chunk-len C] [--n-gen n] [-t N] [--reload] [--graph-cap MIB] [--yield N] [--hashes]
//               (C: the protocol's chunk_len unless given)
//       the tokens a run of nodes must give (runtime/): each prompt (token ids) cut into steps
//       as the protocol cuts it, chunks of at most C tokens, then n generated; several
//       prompts are computed at once, their steps interleaving at every all-reduce
//       --reload: after every step each node's state is saved and taken on by a new one, which must
//       be the same byte for byte (the tokens must then be those without it)
//       --graph-cap: the nodes' cap on the graphs they keep, in MiB (model/run/graph_cache.h's GRAPH_CAP unless
//       given; 0 keeps none): the tokens must be the same
//       --yield N: every step also lets its node go mid-graph after every N ops, as a node's step does for
//       one to go first (model/run/runner.h's CpuTurn), and another request's step may run meanwhile: the
//       tokens must be the same (a node's threads 1)
//       --hashes: each generated token printed with a hash of the logits it is chosen from, whose bits follow
//       from every bit before them: two runs of a prompt cut into steps differently compare bit for bit
#include <cstdio>
#include <cstdlib>
#include <string>

#include "base/util.h"
#include "experiments/model_check/check.h"

using namespace base;
using namespace protocol;

static void usage()
{
	die("usage: model-check --ref <dir> --model <model> [-t N] [--private] [--split P [--routes-out file]]\n"
	    "       model-check --layerwise <dir> --model <model> [-t N] [--private] [--split P]\n"
	    "       model-check --gen <file> --model <model> --split P --prompt <file>... [--chunk-len C] [--n-gen n] [-t N]\n"
	    "                   [--reload] [--graph-cap MIB] [--yield N] [--hashes]");
}

int main(int argc, char **argv)
{
	std::string mode;
	CheckOptions o;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if (a == "--private") {
			o.private_mem = true;
			continue;
		}
		if (a == "--reload") {
			o.reload = true;
			continue;
		}
		if (a == "--hashes") {
			o.hashes = true;
			continue;
		}
		if (i + 1 >= argc)
			usage();
		if (a == "--gen") {
			mode = a;
			o.gen = argv[++i];
		} else if (a == "--prompt") {
			FILE *f = fopen(argv[++i], "r");
			if (!f)
				die("cannot read %s", argv[i]);
			std::vector<int32_t> p;
			int t;
			while (fscanf(f, "%d", &t) == 1)
				p.push_back(t);
			const bool all = feof(f);
			fclose(f);
			if (!all || p.empty())
				die("%s: %s", argv[i], p.empty() ? "no token ids" : "not only token ids");
			o.prompts.push_back(p);
		} else if (a == "--chunk-len")
			o.chunk_len = atoi(argv[++i]);
		else if (a == "--n-gen")
			o.n_gen = atoi(argv[++i]);
		else if (a == "--yield")
			o.yield = atoi(argv[++i]);
		else if (a == "--graph-cap")
			o.graph_cap_mib = atof(argv[++i]);
		else if (a == "--ref" || a == "--layerwise") {
			mode = a;
			o.dir = argv[++i];
		} else if (a == "--model")
			o.model = argv[++i];
		else if (a == "-t")
			o.threads = atoi(argv[++i]);
		else if (a == "--split")
			o.split = atoi(argv[++i]);
		else if (a == "--routes-out")
			o.routes_out = argv[++i];
		else
			usage();
	}
	if (mode.empty() || o.model.empty())
		usage();
	if (mode == "--gen")
		return o.split > 0 && !o.prompts.empty() && gen_split(o) ? 0 : 1;
	if (o.split > 0)
		return (mode == "--ref" ? check_split(o) : check_split_layerwise(o)) ? 0 : 1;
	return (mode == "--ref" ? check_ref(o) : check_layerwise(o)) ? 0 : 1;
}
