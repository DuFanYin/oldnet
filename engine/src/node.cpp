// swarm-node: one node of a distributed Qwen4-35B-A3B.
//
//   swarm-node --info <model.gguf> [--layers a-b]       list the model's metadata and tensors
//   swarm-node --ref <dir> --model <model.gguf> [-t 16] [--private]
//       run llama.cpp's reference prompt on all layers in this process and compare with the
//       tensors and tokens dump-ref saved in <dir>; exit 0 only if all match bit for bit
//   swarm-node --layerwise <dir> --model <model.gguf> [-t 16] [--private]
//       the same, every layer alone on llama.cpp's input for it
//   --private: load the weights as a node does (private memory) instead of mapping them
#include <cstring>
#include <string>

#include "check.h"
#include "ggml.h"
#include "gguf_model.h"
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

static void usage()
{
	die("usage: swarm-node --info <model> [--layers a-b]\n"
	    "       swarm-node --ref <dir> --model <model> [-t N] [--private]\n"
	    "       swarm-node --layerwise <dir> --model <model> [-t N] [--private]");
}

int main(int argc, char **argv)
{
	std::string info_path, mode;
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
		} else if (a == "--model")
			o.model = argv[++i];
		else if (a == "-t")
			o.threads = atoi(argv[++i]);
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
	if (mode.empty() || o.model.empty())
		usage();
	return (mode == "--ref" ? check_ref(o) : check_layerwise(o)) ? 0 : 1;
}
