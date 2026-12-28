// model-check: the model on one node against llama.cpp's reference outputs (dump-ref). The weights are loaded as a node
// loads them, into the process's own memory.
//
//   --ref <dir>        llama.cpp's reference prompt on all layers; exit 0 only if all match bit for bit
//   --layerwise <dir>  the same, every layer alone on llama.cpp's input for it
//   --split P          every layer split over P nodes, as P threads
//   --splits S         ... and of it besides the heads and experts: none (the default), mixes, ple or mixes,ple
//                      (model/shard.h, Splits; a run's budget says its own)
//   --gen <file>       the tokens a run of nodes must give: each --prompt cut into chunks of at most
//                      --chunk-len tokens, then --n-gen generated, the prompts computed at once
//   --graph-cap MIB    the nodes' cap on the graphs they keep (0 keeps none)
//   --yield N          every step yields its node's CPU mid-graph after every N ops (a node's threads 1)
// --graph-cap and --yield must leave the tokens unchanged.
//
// The model as hashes, to compare two builds of it bit for bit (hashes.h).
//   --hash-weights     every tensor that each of the --split nodes a stage holds, as it is in memory once loaded
//   --hash-steps       what the nodes compute at each step of --prompt and of --n-gen generated tokens: every named
//                      tensor, each layer's experts, the output, the logits; then the same with the graphs kept
//   --handoff          the same steps on one stage and on two: exit 0 only if every layer's output is the same bits
//   --division F1,..   the first layers of the stages after the first (--handoff: by default the layers halved)
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <system_error>

#include "experiments/llama/model_check/compare.h"
#include "experiments/llama/model_check/generate.h"
#include "experiments/llama/model_check/hashes.h"

using namespace protocol;

namespace experiments {

[[noreturn]] static void usage()
{
	throw std::invalid_argument(
		"usage: model-check --ref <dir> --model <model> [-t N] [--split P [--splits S]]\n"
		"       model-check --layerwise <dir> --model <model> [-t N] [--split P [--splits S]]\n"
		"       model-check --gen <file> --model <model> --split P [--splits S] --prompt <file>... [--chunk-len C] [--n-gen n] [-t N]\n"
		"                   [--graph-cap MIB] [--yield N]\n"
		"       model-check --hash-weights --model <model> [--split P [--splits S]] [--division F1,..]\n"
		"       model-check --hash-steps|--handoff --model <model> --split P [--splits S] [--division F1,..] --prompt <file>\n"
		"                   [--chunk-len C] [--n-gen n] [-t N]");
}

}  // namespace experiments

using namespace experiments;

int main(int argc, char **argv)
try {
	std::string mode;
	CheckOptions o;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if (a == "--hash-weights" || a == "--hash-steps" || a == "--handoff") {
			mode = a;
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
				throw std::system_error(
					errno, std::generic_category(), std::format("cannot read {}", argv[i]));
			std::vector<int32_t> p;
			int t;
			while (fscanf(f, "%d", &t) == 1)
				p.push_back(t);
			const bool all = feof(f);
			fclose(f);
			if (!all || p.empty())
				throw std::invalid_argument(std::format(
					"{}: {}", argv[i], p.empty() ? "no token ids" : "not only token ids"));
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
		else if (a == "--division") {
			o.division.clear();
			for (const char *first = argv[++i]; first;
				first = strchr(first, ',') ? strchr(first, ',') + 1 : nullptr)
				o.division.push_back(atoi(first));
			for (size_t stage = 0; stage < o.division.size(); stage++)
				if (o.division[stage] <= (stage ? o.division[stage - 1] : 0))
					usage();
		} else if (a == "--splits") {
			const std::string v = argv[++i];
			if (v != "none" && v != "mixes" && v != "ple" && v != "mixes,ple")
				usage();
			o.splits = { .mixes = v.starts_with("mixes"), .ple = v.ends_with("ple") };
		} else
			usage();
	}
	if (mode.empty() || o.model.empty())
		usage();
	if (mode == "--gen")
		return o.split > 0 && !o.prompts.empty() && gen_split(o) ? 0 : 1;
	if (mode == "--hash-weights")
		return hash_weights(o) ? 0 : 1;
	if (mode == "--hash-steps" || mode == "--handoff") {
		if (o.split < 1 || o.prompts.size() != 1)
			usage();
		return (mode == "--hash-steps" ? hash_steps(o) : check_handoff(o)) ? 0 : 1;
	}
	if (o.split > 0)
		return (mode == "--ref" ? check_split(o) : check_split_layerwise(o)) ? 0 : 1;
	return (mode == "--ref" ? check_ref(o) : check_layerwise(o)) ? 0 : 1;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
