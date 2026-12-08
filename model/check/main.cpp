// swarm-check: the model on one node against llama.cpp's reference outputs (dump-ref).
//
//   swarm-check --ref <dir> --model <model.gguf> [-t 16] [--private]
//       llama.cpp's reference prompt on all layers in this process, compared with the tensors and
//       tokens dump-ref saved in <dir>; exit 0 only if all match bit for bit
//   swarm-check --layerwise <dir> --model <model.gguf> [-t 16] [--private]
//       the same, every layer alone on llama.cpp's input for it
//   --private: load the weights as a node does (private memory) instead of mapping them
//   --split P: every layer split over P nodes, as P threads of this process (with --ref, also
//       --gen-out <file>: the greedy tokens without llama.cpp's fed, for lab/run.py --check;
//       --routes-out <file>: every step's routing, the router's experts of each token and layer)
#include <cstdlib>
#include <string>

#include "model/check/check.h"
#include "model/util.h"

static void usage()
{
	die("usage: swarm-check --ref <dir> --model <model> [-t N] [--private] [--split P [--gen-out file] [--routes-out file]]\n"
	    "       swarm-check --layerwise <dir> --model <model> [-t N] [--private] [--split P]");
}

int main(int argc, char **argv)
{
	std::string mode;
	CheckOpts o;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if (a == "--private") {
			o.private_mem = true;
			continue;
		}
		if (i + 1 >= argc)
			usage();
		if (a == "--ref" || a == "--layerwise") {
			mode = a;
			o.dir = argv[++i];
		} else if (a == "--model")
			o.model = argv[++i];
		else if (a == "-t")
			o.threads = atoi(argv[++i]);
		else if (a == "--split")
			o.split = atoi(argv[++i]);
		else if (a == "--gen-out")
			o.gen_out = argv[++i];
		else if (a == "--routes-out")
			o.routes_out = argv[++i];
		else
			usage();
	}
	if (mode.empty() || o.model.empty())
		usage();
	if (o.split > 0)
		return (mode == "--ref" ? check_split(o) : check_split_layerwise(o)) ? 0 : 1;
	return (mode == "--ref" ? check_ref(o) : check_layerwise(o)) ? 0 : 1;
}
