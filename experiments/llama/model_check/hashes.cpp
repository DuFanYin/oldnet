#include "experiments/llama/model_check/hashes.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <map>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "experiments/llama/model_check/local_nodes.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model/model.h"
#include "model/tables.h"
#include "protocol/base/request_steps.h"

using namespace model;
using namespace protocol;

namespace experiments {

namespace {

const char *splits_name(const Splits &splits)
{
	return splits.mixes ? (splits.ple ? "mixes,ple" : "mixes") : (splits.ple ? "ple" : "none");
}

std::string division_text(const std::vector<int> &division)
{
	std::string text;
	for (const int first : division)
		text += std::format("{}{}", text.empty() ? "" : ",", first);
	return text.empty() ? "none" : text;
}

// What a run of the steps gave. A line is a key and its value, as printed. A fact is what every rank of a stage must
// give alike, and what another run of the same steps must give too: its key names no node.
struct StepHashes {
	std::vector<std::string> lines;
	std::map<std::string, std::string> facts;
	std::vector<std::string> rank_differences;

	void add_line(const std::string &key, const std::string &value) { lines.push_back(key + " " + value); }
	void add_fact(const std::string &key, const std::string &value)
	{
		const auto [fact, is_new] = facts.emplace(key, value);
		if (!is_new && fact->second != value)
			rank_differences.push_back(std::format("{}: {} and {}", key, fact->second, value));
	}
};

std::string hex(uint64_t hash) { return std::format("{:016x}", hash); }

StepInput step_input(const std::vector<int32_t> &prompt, const int32_t &last_token, const RequestSteps &steps, int step)
{
	StepInput input;
	input.token_count = steps.token_count(step);
	input.tokens = step < steps.prompt_step_count() ? prompt.data() + steps.first_position(step) : &last_token;
	input.skips_head = !steps.yields_token(step);
	input.next_has_same_size = step + 1 < steps.step_count() && steps.token_count(step + 1) == input.token_count;
	if (step + 1 < steps.prompt_step_count()) {  // the next chunk's rows are read ahead, as a node of stage 0 does
		input.next_tokens = prompt.data() + steps.first_position(step + 1);
		input.next_token_count = steps.token_count(step + 1);
	}
	return input;
}

// The steps, twice: `named` hashes every named tensor, `kept` keeps the graphs.
StepHashes run_steps(const CheckOptions &options, const std::vector<int> &division)
{
	const std::vector<int32_t> &prompt = options.prompts.front();
	LocalNodes nodes(options.model,
		{ .P = options.split, .splits = options.splits, .division = division, .threads = options.threads });
	const int prompt_length = common::narrow<int>(prompt.size());
	const RequestSteps steps(prompt_length, options.chunk_len, options.n_gen);
	if (!request_fits(prompt_length, options.chunk_len, options.n_gen, 2048))
		throw std::invalid_argument(std::format(
			"a prompt of {} tokens and {} generated do not fit the context", prompt_length, options.n_gen));
	StepHashes hashes;
	for (const char *pass : { "named", "kept" }) {
		nodes.restart();
		nodes.hash_tensors(std::string(pass) == "named");
		int32_t last_token = 0;
		common::IndexedVector<StepOutput> outputs;
		for (int step = 0; step < steps.step_count(); step++) {
			const std::string step_key = std::format("{} step {}", pass, step);
			nodes.run_step(step_input(prompt, last_token, steps, step), outputs);
			std::vector<float> logits;
			if (steps.yields_token(step))
				logits = nodes.compute_head(outputs);
			for (int stage = 0; stage < nodes.G(); stage++)
				for (int rank = 0; rank < nodes.P(); rank++) {
					const NodeWatch &watch = nodes.node(stage, rank).watch;
					const std::string node = std::format("{} node {}.{}", step_key, stage, rank);
					for (const auto &[name, hash] : watch.tensor_hashes) {
						hashes.add_line(std::format("{} tensor {}", node, name), hex(hash));
						if (name.starts_with("l_last-"))  // a layer's output (is_layer_output)
							hashes.add_fact(
								std::format("{} {}", step_key, name), hex(hash));
					}
					for (const auto &[layer, experts] : watch.experts) {
						const std::string hash = hex(hash_bytes(
							experts.entries().data(), experts.entries().size_bytes()));
						hashes.add_line(std::format("{} experts {}", node, layer), hash);
						hashes.add_fact(std::format("{} experts {}", step_key, layer), hash);
					}
					hashes.add_line(node + " output", hex(watch.output_hash));
					if (stage == nodes.G() - 1)
						hashes.add_fact(step_key + " output", hex(watch.output_hash));
				}
			if (!steps.yields_token(step))
				continue;
			last_token = greedy(logits.data(), common::narrow<int>(logits.size()));
			for (const auto &[what, value] :
				{ std::pair{ "logits", hex(hash_bytes(logits.data(), logits.size() * sizeof(float))) },
					std::pair{ "token", std::to_string(last_token) } }) {
				hashes.add_line(std::format("{} {}", step_key, what), value);
				hashes.add_fact(std::format("{} {}", step_key, what), value);
			}
		}
	}
	return hashes;
}

// A layer's output is a fact of the pass that names tensors alone.
bool is_layer_output(const std::string &key) { return key.contains(" l_last-"); }

struct FactCounts {
	size_t same = 0, different = 0;
};
enum class LayerOutputs { of_both, of_theirs_alone };

// The facts of `ours` under `prefix` against those of `theirs` under `their_prefix`, both ways. Says each one that
// differs or is missing.
FactCounts compare_facts(const std::map<std::string, std::string> &ours, const std::string &prefix,
	const std::map<std::string, std::string> &theirs, const std::string &their_prefix, LayerOutputs layer_outputs)
{
	FactCounts counts;
	for (const auto &[key, value] : ours) {
		if (!key.starts_with(prefix))
			continue;
		const auto other = theirs.find(their_prefix + key.substr(prefix.size()));
		if (other != theirs.end() && other->second == value) {
			counts.same++;
			continue;
		}
		counts.different++;
		std::println("DIFFERENT {}: {} and {}", key, value, other == theirs.end() ? "none" : other->second);
	}
	for (const auto &[key, value] : theirs)
		if (key.starts_with(their_prefix) &&
			(layer_outputs == LayerOutputs::of_both || !is_layer_output(key)) &&
			!ours.contains(prefix + key.substr(their_prefix.size()))) {
			counts.different++;
			std::println("DIFFERENT {}: none and {}", key, value);
		}
	return counts;
}

// The ranks of a stage that gave different bits for what they share.
size_t print_rank_differences(const StepHashes &hashes)
{
	for (const std::string &difference : hashes.rank_differences)
		std::println("RANKS DIFFER {}", difference);
	return hashes.rank_differences.size();
}

}  // namespace

void hash_weights(const CheckOptions &options)
{
	const int P = std::max(1, options.split);
	GgufModel gguf;
	gguf.open(options.model);
	Hparams hparams;
	hparams.load(gguf);
	const Stages stages = make_stages(hparams.n_layer, options.division, options.splits);
	std::println("weights: {} nodes a stage, splits {}, division {}", P, splits_name(options.splits),
		division_text(options.division));
	for (int stage = 0; stage < stages.G(); stage++)
		for (int rank = 0; rank < P; rank++) {
			Model model;
			const std::string node = std::format("node {}.{}", stage, rank);
			model.load(options.model, shard_spec(stages, P, stage, rank, hparams.n_vocab));
			std::println("{} load {} bytes, {} repacked, {} private, read buffer {}, gather buffer {}",
				node, model.w.bytes, model.w.repacked, model.w.as_in_file, model.w.buffers.read,
				model.w.buffers.gather);
			for (const auto &[name, tensor] : model.w.index)
				std::println("{} tensor {} {} {}x{}x{}x{} {} {} {}", node, name,
					ggml_type_name(tensor->type), tensor->ne[0], tensor->ne[1], tensor->ne[2],
					tensor->ne[3], ggml_backend_buffer_name(tensor->buffer), ggml_nbytes(tensor),
					hex(hash_bytes(tensor->data, ggml_nbytes(tensor))));
			for (int id = 0; id < tab_n; id++)
				if (const TableInfo &table = model.tables[id]; table.there)
					std::println(
						"{} table {} {} {} floats a row, {} rows of {} bytes, file {} at {}",
						node, table_names[id], ggml_type_name(table.type), table.row_len,
						table.n_rows, table.row_bytes, table.file, table.offset);
			fflush(stdout);
		}
}

bool hash_steps(const CheckOptions &options)
{
	std::println(
		"steps: {} nodes a stage, splits {}, division {}, {} threads a node, prompt {} tokens in chunks of {}, "
		"{} generated",
		options.split, splits_name(options.splits), division_text(options.division),
		std::max(1, options.threads / options.split), options.prompts.front().size(), options.chunk_len,
		options.n_gen);
	const StepHashes hashes = run_steps(options, options.division);
	for (const std::string &line : hashes.lines)
		std::println("{}", line);
	const size_t rank_differences = print_rank_differences(hashes);
	const FactCounts counts =
		compare_facts(hashes.facts, "kept ", hashes.facts, "named ", LayerOutputs::of_theirs_alone);
	const size_t different_count = rank_differences + counts.different;
	std::println("{}: {} hashes, {} of the pass with kept graphs the same as with named tensors, {} different",
		different_count ? "FAIL" : "PASS", hashes.lines.size(), counts.same, different_count);
	return different_count == 0;
}

bool check_handoff(const CheckOptions &options)
{
	GgufModel gguf;
	gguf.open(options.model);
	Hparams hparams;
	hparams.load(gguf);
	const std::vector<int> division =
		options.division.empty() ? std::vector<int>{ hparams.n_layer / 2 } : options.division;
	std::println(
		"handoff: {} nodes a stage, splits {}, one stage against division {}, {} threads a node, prompt {} "
		"tokens in chunks of {}, {} generated",
		options.split, splits_name(options.splits), division_text(division),
		std::max(1, options.threads / options.split), options.prompts.front().size(), options.chunk_len,
		options.n_gen);
	const StepHashes on_one_stage = run_steps(options, {});
	const StepHashes on_stages = run_steps(options, division);
	const size_t rank_differences = print_rank_differences(on_one_stage) + print_rank_differences(on_stages);
	const FactCounts counts = compare_facts(on_stages.facts, "", on_one_stage.facts, "", LayerOutputs::of_both);
	const size_t different_count = rank_differences + counts.different;
	std::println(
		"{}: {} layer outputs, experts, outputs, logits and tokens the same on {} stages as on one, {} different",
		different_count ? "FAIL" : "PASS: bit for bit", counts.same, division.size() + 1, different_count);
	return different_count == 0;
}

}  // namespace experiments
