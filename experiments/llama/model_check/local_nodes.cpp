#include "experiments/llama/model_check/local_nodes.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <expected>
#include <format>
#include <stdexcept>
#include <thread>

#include "protocol/base/reduce.h"

using namespace model;
using namespace protocol;

namespace experiments {

// A word of eight bytes at a time, each multiplied, rotated and multiplied into the state (as xxHash and MurmurHash
// do it), and the state mixed once more at the end. The last word is filled with zeros.
uint64_t hash_bytes(const void *bytes, size_t byte_count)
{
	uint64_t hash = 0x9E3779B97F4A7C15ull ^ byte_count;
	const char *from = static_cast<const char *>(bytes);
	for (size_t at = 0; at < byte_count; at += sizeof(uint64_t)) {
		uint64_t word = 0;
		memcpy(&word, from + at, std::min(sizeof(word), byte_count - at));
		hash ^= std::rotl(word * 0xC2B2AE3D27D4EB4Full, 31) * 0x9E3779B185EBCA87ull;
		hash = std::rotl(hash, 27) * 0x9E3779B185EBCA87ull + 0x85EBCA77C2B2AE63ull;
	}
	hash ^= hash >> 33;
	hash *= 0xFF51AFD7ED558CCDull;
	hash ^= hash >> 33;
	hash *= 0xC4CEB9FE1A85EC53ull;
	hash ^= hash >> 33;
	return hash;
}

static std::vector<char> bytes_of(const std::vector<float> &values)
{
	std::vector<char> bytes(values.size() * sizeof(float));
	memcpy(bytes.data(), values.data(), bytes.size());
	return bytes;
}

static void sum_into(std::vector<float> &values, const common::IndexedVector<std::vector<char>> &partial_sums,
	size_t added_float_count)
{
	const std::expected<std::vector<char>, std::string> sum =
		sum_partial_sums(partial_sums.entries(), added_float_count * sizeof(float));
	if (!sum || sum->empty())
		throw std::logic_error(std::format("an all-reduce: {}", sum.error_or("no partial sums")));
	values.resize(sum->size() / sizeof(float));
	memcpy(values.data(), sum->data(), sum->size());
}

// The second wait keeps a partial sum from being overwritten by the next all-reduce's while another rank reads it.
void LocalAllreduce::sum(int rank, std::vector<float> &values, size_t own_floats)
{
	const size_t added_float_count = values.size() - own_floats;
	partial_sums_[rank] = bytes_of(values);
	all_.arrive_and_wait();
	sum_into(values, partial_sums_, added_float_count);
	all_.arrive_and_wait();
}

bool LocalCommunicator::exchange_sum(uint32_t, std::vector<float> &values, size_t own_floats)
{
	allreduce_.sum(rank_, values, own_floats);
	return true;
}

void LocalCommunicator::give_stage_output(const std::vector<float> &stage_output)
{
	if (!outgoing_)
		throw std::logic_error("a stage output, and no next stage");
	outgoing_->stage_outputs[rank_] = stage_output;
}

void LocalCommunicator::give_handoff(std::vector<float> &&partial_sum)
{
	if (!outgoing_)
		throw std::logic_error("a handoff, and no next stage");
	outgoing_->partial_sums[rank_] = bytes_of(partial_sum);
}

// Every rank of the next stage adds the stage before's partial sums itself, in the order of the ranks.
bool LocalCommunicator::wait_for_handoff(std::vector<float> &values)
{
	if (!incoming_)
		throw std::logic_error("a handoff to wait for, and no stage before");
	sum_into(values, incoming_->partial_sums, values.size());
	return true;
}

void NodeWatch::begin_step()
{
	tensor_hashes.clear();
	experts.clear();
	output_hash = 0;
}

void NodeWatch::on_tensor(WatchedTensor &&tensor)
{
	tensor_hashes.emplace_back(tensor.name, hash_bytes(tensor.data.data(), tensor.data.size() * sizeof(float)));
}

void NodeWatch::on_routed(int layer, const common::Grid<int32_t> &experts)
{
	this->experts.emplace_back(layer, experts);
}

void NodeWatch::on_ended(const std::vector<float> &hidden_state)
{
	output_hash = hash_bytes(hidden_state.data(), hidden_state.size() * sizeof(float));
}

Stages make_stages(int layer_count, const std::vector<int> &division, const Splits &splits)
{
	Stages stages;
	stages.first.push_back(0);
	stages.first.insert(stages.first.end(), division.begin(), division.end());
	stages.first.push_back(layer_count);
	stages.splits = splits;
	return stages;
}

LocalNodes::LocalNodes(const std::string &model_path, const LocalLayout &layout)
	: layout_(layout),
	  threads_per_node_(std::max(1, layout.threads / layout.P)),
	  allreduce_(layout.P)
{
	GgufModel gguf;
	gguf.open(model_path);
	Hparams hparams;
	hparams.load(gguf);
	const Stages stages = make_stages(hparams.n_layer, layout.division, layout.splits);
	nodes_ = common::Grid<std::unique_ptr<LocalNode>>(G(), layout.P);
	for (int stage = 0; stage < G(); stage++)
		for (int rank = 0; rank < layout.P; rank++) {
			LocalNode &node = *(nodes_[stage, rank] = std::make_unique<LocalNode>());
			if (!node.model.load(model_path, shard_spec(stages, layout.P, stage, rank, hparams.n_vocab)))
				throw std::runtime_error(std::format("node {}.{}'s shard not loaded", stage, rank));
			node.cpu = std::make_unique<CpuBackend>(threads_per_node_);
			if (layout.n_ctx > 0)
				node.kv_cache.init(node.model, node.cpu->backend, layout.n_ctx);
			node.runner = std::make_unique<Runner>(node.model, node.cpu->backend,
				RunnerOptions{ .graph_cap = layout.graph_cap,
					.watch = layout.notes_steps ? &node.watch : nullptr });
		}
}

void LocalNodes::run_step(const StepInput &input, common::IndexedVector<StepOutput> &outputs)
{
	const int P = layout_.P;
	StageHandoff incoming;
	for (int stage = 0; stage < G(); stage++) {
		const bool is_last_stage = stage == G() - 1;
		StageHandoff outgoing{ common::IndexedVector<std::vector<float>>(P),
			common::IndexedVector<std::vector<char>>(P) };
		outputs.assign(P, {});
		std::vector<std::jthread> threads;
		for (int rank = 0; rank < P; rank++)
			threads.emplace_back([&, rank] {
				LocalNode &node = this->node(stage, rank);
				node.watch.begin_step();
				StepInput stage_input = input;
				if (stage > 0)
					stage_input.hidden_state = incoming.stage_outputs[rank].data();
				LocalCommunicator communicator(allreduce_, rank, stage > 0 ? &incoming : nullptr,
					is_last_stage ? nullptr : &outgoing);
				node.runner->run_step(
					node.kv_cache, stage_input, outputs[rank], P > 1 ? &communicator : nullptr);
				if (!is_last_stage && P == 1)  // no handoff: the hidden state whole
					outgoing.stage_outputs[rank] = outputs[rank].hidden_state;
			});
		threads.clear();
		incoming = std::move(outgoing);
	}
}

std::vector<float> LocalNodes::compute_head(const common::IndexedVector<StepOutput> &outputs)
{
	std::vector<float> logits(static_cast<size_t>(hparams().n_vocab));
	for (int stage = 0; stage < G(); stage++)
		for (int rank = 0; rank < layout_.P; rank++)
			compute_head_rows(stage, rank, outputs[rank], logits);
	return logits;
}

void LocalNodes::compute_head_rows(int stage, int rank, const StepOutput &output, std::vector<float> &logits)
{
	LocalNode &node = this->node(stage, rank);
	std::vector<float> rows;
	node.runner->compute_head(output.head_input.data(), 1, rows);
	std::copy(rows.begin(), rows.end(), logits.begin() + node.model.shard().head_lo);
}

bool LocalNodes::outputs_agree()
{
	for (int rank = 1; rank < layout_.P; rank++)
		if (node(G() - 1, rank).watch.output_hash != node(G() - 1, 0).watch.output_hash)
			return false;
	return true;
}

void LocalNodes::restart(bool wants_tensor_hashes)
{
	for (const std::unique_ptr<LocalNode> &node : nodes_.entries()) {
		node->kv_cache.clear();
		node->watch.begin_step();
		node->watch.wants_tensor_hashes = wants_tensor_hashes;
	}
}

void LocalNodes::narrow_to_layers(int first, int last)
{
	for (const std::unique_ptr<LocalNode> &node : nodes_.entries()) {
		node->runner.reset();  // first: a KV cache keeps to one Runner at a time
		node->runner = std::make_unique<Runner>(node->model, node->cpu->backend,
			RunnerOptions{ .graph_cap = layout_.graph_cap,
				.watch = layout_.notes_steps ? &node->watch : nullptr,
				.layers_alone = RunnerOptions::LayersAlone{ first, last } });
	}
}

}  // namespace experiments
