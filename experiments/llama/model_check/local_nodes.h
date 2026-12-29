// The nodes of a layout in this process, a thread each: what they send each other goes through memory, and is summed as
// the nodes of a run sum it (protocol/base/reduce.h).
#pragma once
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/grid.h"
#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"
#include "model/shard.h"

namespace experiments {

// 64 bits of the bytes and of how many they are. A changed bit anywhere changes about half of them.
uint64_t hash_bytes(const void *bytes, size_t byte_count);

// What a stage gives the next one, by rank.
struct StageHandoff {
	common::IndexedVector<std::vector<float>> stage_outputs;
	common::IndexedVector<std::vector<char>> partial_sums;  // of the handoff
};

// The all-reduces of one stage's step.
class LocalAllreduce {
public:
	explicit LocalAllreduce(int P)
		: partial_sums_(P),
		  all_(P)
	{
	}
	// Called by each rank's thread. Returns once all have given theirs, with the value in `values`.
	void sum(int rank, std::vector<float> &values, size_t own_floats);

private:
	common::IndexedVector<std::vector<char>> partial_sums_;  // by rank
	std::barrier<> all_;
};

class LocalCommunicator final : public model::Communicator {
public:
	// incoming: from the stage before. outgoing: for the next stage. Null: there is none.
	LocalCommunicator(LocalAllreduce &allreduce, int rank, const StageHandoff *incoming, StageHandoff *outgoing)
		: allreduce_(allreduce),
		  rank_(rank),
		  incoming_(incoming),
		  outgoing_(outgoing)
	{
	}
	bool exchange_sum(uint32_t number, std::vector<float> &values, size_t own_floats) override;
	void give_stage_output(const std::vector<float> &stage_output) override;
	void give_handoff(std::vector<float> &&partial_sum) override;
	bool wait_for_handoff(std::vector<float> &values) override;

private:
	LocalAllreduce &allreduce_;
	const int rank_;
	const StageHandoff *const incoming_;
	StageHandoff *const outgoing_;
};

// What is noted of a node's last step, and of the head's rows after it. Of the tensors hashes alone: nothing as large
// as a step is kept.
struct NodeWatch final : model::StepWatch {
	bool wants_tensor_hashes = false;
	std::vector<std::pair<std::string, uint64_t>> tensor_hashes;  // of each named tensor, in the step's order
	std::vector<std::pair<int, common::Grid<int32_t>>> experts;  // each layer's: the router's choice, a row a token
	uint64_t output_hash = 0;

	void begin_step();
	bool wants_tensors() const override { return wants_tensor_hashes; }
	void on_tensor(model::WatchedTensor &&tensor) override;
	void on_routed(int layer, const common::Grid<int32_t> &chosen) override;
	void on_ended(const std::vector<float> &hidden_state) override;
};

struct LocalNode {
	model::Model model;
	std::unique_ptr<model::CpuBackend> cpu;
	model::KvCache kv_cache;
	NodeWatch watch;
	std::unique_ptr<model::Runner> runner;
};

struct LocalLayout {
	int P = 1;
	model::Splits splits;
	std::vector<int> division;  // the first layers of the stages after the first, rising. Empty: one stage
	int threads = 1;            // of the process: the nodes of a stage share them
	// Of each node's KV cache. 0: the nodes have none, and the caller runs their Runners on KV caches of its own.
	int n_ctx = 2048;
	size_t graph_cap = model::default_graph_cap;  // of each node's Runner
	bool notes_steps = true;  // false: no NodeWatch (the steps of several requests run on a node at once)
};

// The stages of a model of so many layers, divided so.
model::Stages make_stages(int layer_count, const std::vector<int> &division, const model::Splits &splits);

// Every node loads its shard as a node of a run does, into its own memory.
class LocalNodes {
public:
	LocalNodes(const std::string &model_path, const LocalLayout &layout);

	int G() const { return common::narrow<int>(layout_.division.size()) + 1; }
	int P() const { return layout_.P; }
	int threads_per_node() const { return threads_per_node_; }
	LocalNode &node(int stage, int rank) { return *nodes_[stage, rank]; }
	const model::Hparams &hparams() { return node(0, 0).model.hp; }

	// A step on every node's KV cache, stage by stage: each stage's ranks at once, then the next stage on what they
	// gave. outputs: the last stage's, by rank.
	void run_step(const model::StepInput &input, common::IndexedVector<model::StepOutput> &outputs);
	// The logits of every row of the head, of the last position: each node computes its rows on the head's input.
	std::vector<float> compute_head(const common::IndexedVector<model::StepOutput> &outputs);
	// One node's rows, into their place among the logits.
	void compute_head_rows(int stage, int rank, const model::StepOutput &output, std::vector<float> &logits);
	// Whether the ranks of the last stage ended the last step with the same bits.
	bool outputs_agree();
	void restart();  // the KV caches as they were before the first step
	// Whether the next steps' named tensors are hashed (NodeWatch): no graph is kept then.
	void hash_tensors(bool wanted);
	// From now on every node's Runner runs those layers alone (RunnerOptions::layers_alone): each is made again.
	void narrow_to_layers(int first, int last);

private:
	const LocalLayout layout_;
	const int threads_per_node_;
	common::Grid<std::unique_ptr<LocalNode>> nodes_;  // a row a stage, a column a rank
	LocalAllreduce allreduce_;
};

}  // namespace experiments
