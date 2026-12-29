// Runs a shard's steps on the model: one forward step of one request at a time, and the shard's rows of the output
// head.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/grid.h"
#include "ggml-backend.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/compute_device.h"
#include "model/run/graph_cache.h"
#include "model/run/row_reader.h"
#include "model/step/stage_plan.h"

namespace model {

// A named intermediate tensor of a step, for checking. The names are llama.cpp's.
struct WatchedTensor {
	std::string name;
	int64_t ne[4];
	std::vector<float> data;
};

// The node's CPU, for a step that shares it with other requests' steps on the same Runner, each on a thread of its own.
// A step yields the CPU while it waits for the other nodes (Communicator), and between two ops when another step is to
// go first: is_wanted is asked after every op, and yield returns once the step has the CPU again.
struct CpuTurn {
	virtual ~CpuTurn() = default;
	virtual bool is_wanted() = 0;
	virtual void yield() = 0;
	ggml_backend_t backend = nullptr;  // that the step computes on: its own, of one thread
};

struct StepInput {
	const int32_t *tokens = nullptr;      // token_count of them; for the shards that read a table
	const float *hidden_state = nullptr;  // the stage before's, stage_output_floats a token; null in the first
	int token_count = 0;
	bool wants_all_positions = false;      // the head's input of every position, not of the last one alone
	bool skips_head = false;               // no head's input: a chunk of the prompt before the last
	CpuTurn *cpu_turn = nullptr;           // null: the step keeps the CPU between its ops
	bool next_has_same_size = false;       // the request's next step: its graphs are kept for it
	const int32_t *next_tokens = nullptr;  // the next step's, if known: their table rows are read ahead
	int next_token_count = 0;
	const std::vector<char> *table_rows = nullptr;  // if this node does not hold the tables
};

// Where a step's wall time went, ns.
// - build: building the graphs, setting their inputs, reading their results, and the host's work between them.
// - compute: computing them, and waiting until a small device would have done all the step's work.
// - wait: waiting for the other nodes, and for the CPU.
// A node counts those of STEP_TIMES_COUNTED under the same names (runtime/node/compute.h).
#define STEP_TIMES_COUNTED(X) \
	X(late_ns)         /* woken after the device had done the work */ \
	X(gave)            /* times that the CPU was yielded between two ops */ \
	X(storage_ops)     /* reads of this node's storage */ \
	X(ahead_ops)       /* of them, those of the next step's rows */ \
	X(storage_wait_ns) /* the device's wait for rows read ahead; compute has it too */
#define STEP_TIMES(X) X(build_ns) X(compute_ns) X(wait_ns) X(graphs) STEP_TIMES_COUNTED(X)
struct StepTimes {
#define X(n) uint64_t n = 0;
	STEP_TIMES(X)
#undef X
};

struct StepOutput {
	std::vector<float> hidden_state;  // for the next stage; empty if the head's input was produced
	std::vector<float> head_input;    // [n_embd, 1 or token_count] of the last stage
	bool is_left = false;             // nothing came out, and the KV cache is half written: it is to be dropped
	StepTimes times;
};

// What a step exchanges with the other nodes. The device has produced whatever leaves this node here
// (ComputeDevice). The same holds for what the Runner's functions return.
//
// The handoff is an all-reduce across two stages. The stage before gives what the next stage needs besides the sum
// (give_stage_output) as soon as that is produced, then its partial sum (give_handoff), and waits for nothing. The next
// stage's step starts by waiting for the sum.
struct Communicator {
	virtual ~Communicator() = default;
	// An all-reduce: the number is the subgraph's in the step (Subgraph::allreduce_number). values holds this
	// node's partial sum, its own share first (own_floats), and then the value of all of them: every node's own
	// share by rank, then the rest added in the order of the ranks. The step may yield the CPU meanwhile. False:
	// the step is to be left.
	virtual bool exchange_sum(uint32_t number, std::vector<float> &values, size_t own_floats) = 0;
	// After each sum and handoff, with the CPU held again: work on what came, the sum's values. False: the step is
	// to be left.
	virtual bool finish_sum(std::vector<float> & /*values*/) { return true; }
	// stage_output: stage_output_floats a token (model/step/stage_plan.h).
	virtual void give_stage_output(const std::vector<float> &stage_output) = 0;
	virtual void give_handoff(std::vector<float> &&partial_sum) = 0;
	// The stage before's sum, in values of its size. False: the step is to be left.
	virtual bool wait_for_handoff(std::vector<float> &values) = 0;
};

// The bytes of a graph's metadata while it is built.
size_t graph_meta_bytes();

// Told of each step as it goes, for checking: the experts that the router chose for each token of a layer, and the
// step's output. If it wants tensors, it is given the named intermediate ones too, and no graph is kept.
struct StepWatch {
	virtual bool wants_tensors() const { return false; }
	virtual void on_tensor(WatchedTensor && /*tensor*/) {}
	virtual void on_routed(int /*il*/, const common::Grid<int32_t> & /*experts*/) {}  // a row a token
	virtual void on_ended(const std::vector<float> & /*hidden_state*/) {}

protected:
	~StepWatch() = default;
};

struct CarryBuffer;

// A graph that was sized and not computed: which it is (GraphShape, model/run/graph_cache.h), and what it takes. One
// that is not kept has no metadata of its own, and its buffer is the Runner's.
struct SizedGraph {
	GraphShape shape;
	bool is_kept = false;
	uint64_t metadata_bytes = 0, buffer_bytes = 0;
};

// What the steps sized so far would build (Runner::size_step). A graph of the same shape is sized once.
struct Sizing {
	bool keeps_graphs = true;  // sized as graphs that are kept
	int expert_count = 0;      // of this node a token, in every layer
	std::vector<SizedGraph> graphs;
	uint64_t carry_bytes = 0;  // of what a step without kept graphs carries from one to the next
};

struct RunnerOptions {
	// What the steps are computed on. It outlives the Runner. None: the host itself.
	ComputeDevice *device = nullptr;
	// At most so many bytes of graphs are kept to run again.
	size_t graph_cap = default_graph_cap;
	// Each step's table rows come with it (StepInput::table_rows): this node does not hold the tables.
	bool are_rows_given = false;
	// It outlives the Runner.
	StepWatch *watch = nullptr;
	// Those of the shard's layers alone, the hidden state whole in and out (no handoff) and no head's input made:
	// for a check that runs a model layer by layer. None: the shard's layers, as a node runs them.
	struct LayersAlone {
		int first = 0, last = -1;
	};
	std::optional<LayersAlone> layers_alone = std::nullopt;
};

// Several requests may have a step under way at a time, each with a KV cache of its own. The caller sees to it that one
// thread at a time is in here: who has the node's CPU. The exchanges and CpuTurn are where a step lets another in.
class Runner {
public:
	Runner(Model &model, ggml_backend_t backend, const RunnerOptions &options = {});
	~Runner();
	Runner(const Runner &) = delete;
	Runner &operator=(const Runner &) = delete;

	// Work of the node's CPU between steps, done on the device when this returns. `work` returns the bytes that it
	// went over.
	void work_outside_step(const std::function<uint64_t()> &work);

	// Computes a step of the shard's layers on the KV cache. Without a communicator there is one node a stage. A KV
	// cache keeps to one Runner, which may keep graphs on it until it goes away.
	void run_step(
		KvCache &kv_cache, const StepInput &input, StepOutput &output, Communicator *communicator = nullptr);
	// The plan of the layers that it runs, made once. A node without layers has none: it throws.
	const StagePlan &plan() const;
	bool are_rows_given() const { return row_reader_.are_rows_given(); }

	// The logits [rows, token_count] of this shard's rows of the head, on their input (StepOutput::head_input). It
	// may be called while a step waits.
	void compute_head(const float *input, int token_count, std::vector<float> &logits);

	// The graphs that such a step, or the head's rows, would build are sized into `sizing`, and nothing is
	// computed. The Model and the KvCache hold no data (Model::describe).
	void size_step(KvCache &kv_cache, const StepInput &input, Sizing &sizing);
	void size_head(int token_count, Sizing &sizing);

	GraphStats graph_stats() const;
	// Visits every graph that is kept. The head's rows have one of their own, null until it is built.
	void each_kept(const std::function<void(const GraphKey &, const BuiltGraph &)> &visit) const;
	const BuiltGraph *head_graph() const { return head_graph_.get(); }

private:
	// Where graphs are built, and those that are not kept are placed (runner.cpp).
	struct Scratch;
	class StepTimer;
	// A step's vectors. They go from one step to the next, so that they grow only once.
	struct StepVectors {
		common::Grid<int32_t> positions;
		std::vector<float> rows[tab_n];  // of the tables that the step reads
		std::vector<int64_t> cells;      // of the KV cache, where this step's keys and values go
		common::Grid<ggml_fp16_t> mask;  // causal: for attention without an indexer
		// partial_sum: an all-reduce's, then its value (SumFormat). added: what a partial sum has after this
		// node's own share. shares: the value's shares while they are put in order.
		std::vector<float> partial_sum, added, shares;
		// The experts that the router chose, and those of them on this node (local_experts): a row a token.
		common::Grid<int32_t> experts, own_experts;
		common::Grid<float> expert_weights, own_expert_weights;
		void clear();
	};
	struct StepCall {  // what run_step is asked for
		const StepInput &input;
		StepOutput &output;
		Communicator *communicator;
	};
	struct StepRun;       // a step under way
	struct StepExecutor;  // what is done with each subgraph of a step: it is computed, or it is sized
	class ComputingExecutor;
	class SizingExecutor;

	void check_step(const KvCache &kv_cache, const StepCall &call) const;
	void execute_step(KvCache &kv_cache, const StepCall &call, StepExecutor &executor);
	bool walk_subgraphs(StepRun &step, StepExecutor &executor, uint64_t began_at);  // false: the step is left
	void read_outputs(StepRun &step, StepExecutor &executor, const Subgraph &subgraph, BuiltGraph &graph);
	std::unique_ptr<CarryBuffer> make_carry(int token_count);
	std::unique_ptr<CarryBuffer> take_carry(int token_count);  // a spare one if there is
	BuiltGraph &take_graph(StepExecutor &executor, StepRun &step, const GraphKey &key,
		const std::function<void(GraphBuilder &)> &build, std::unique_ptr<BuiltGraph> &once);
	void build_graph(BuiltGraph &graph, void *metadata, size_t metadata_bytes, size_t node_count, int token_count,
		const ShardHparams &hparams, const std::function<void(GraphBuilder &)> &build);
	std::unique_ptr<BuiltGraph> make_head_graph(int token_count);  // its tensors have no buffer yet
	void ensure_scratch();                                         // made again if a step took it along
	void set_inputs(const StepRun &step, BuiltGraph &graph);
	void run_graph(StepRun &step, BuiltGraph &graph, uint64_t build_began_at);
	bool wants_tensors() const { return watch_ && watch_->wants_tensors(); }
	void give_watched_tensors(const BuiltGraph &graph);
	void give_scratch_back(StepRun &step);

	// In the order they are made in, and unmade in backwards.
	Model &model_;
	ggml_backend_t backend_;
	StepWatch *const watch_;
	RowReader row_reader_;
	std::unique_ptr<Scratch> scratch_;
	std::unique_ptr<GraphCache> graph_cache_;
	const std::optional<StagePlan> plan_;  // of the layers that it runs; none without layers
	const bool
		produces_head_input_;  // it holds the head's mix (ModelShard::has_head_mix) and runs the shard's layers
	ComputeDevice host_;           // if the caller gives none
	ComputeDevice &device_;
	std::unique_ptr<StepTimer> step_timer_;
	std::unique_ptr<BuiltGraph> head_graph_;  // for head_token_count_ tokens
	int head_token_count_ = 0;
	bool head_has_watched_tensors_ = false;
	std::vector<StepVectors> free_vectors_;  // of steps that ended
	std::vector<std::unique_ptr<CarryBuffer>> free_carries_;
};

// The token with the largest logit, the first of equal ones, as llama.cpp chooses it.
int greedy(const float *logits, int n_vocab);

}  // namespace model
