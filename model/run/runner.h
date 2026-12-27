// One forward step of one sequence through a node's layers; a node's rows of the output head on its input.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/compute_device.h"
#include "model/run/graph_cache.h"
#include "model/run/row_reader.h"
#include "model/step/stage_plan.h"

namespace model {

// A named intermediate tensor of the last step, read back for checking (names as in llama.cpp).
struct Probe {
	std::string name;
	int64_t ne[4];
	std::vector<float> data;
};

// The CPU a step holds in turn when several states' steps share a Runner, each on a thread of its own
// (runtime/node/compute.h): besides at an all-reduce, the step lets it go between two ops when another step is to
// have it first (wanted, asked after every op; give lets it go and takes it again). The step computes on be, its
// own. Only on a CPU backend of one thread.
struct CpuTurn {
	virtual ~CpuTurn() = default;
	virtual bool wanted() = 0;
	virtual void give() = 0;
	ggml_backend_t be = nullptr;
};

// One step of T <= ubatch tokens of one sequence through this node's layers.
struct StepInput {
	const int32_t *tokens = nullptr;  // the T token ids: needed with the embeddings or the PLE layer
	const float *hidden = nullptr;    // from the node before (handed_floats x T: with a handoff, what it hands
					  // on but the sum); null on the first node
	int T = 0;
	bool all_positions = false;     // the last layer's node: the head's input of every position, else
					// of the last one
	bool skip_head = false;         // ... no head's input (a prompt's chunk before the last)
	CpuTurn *turn = nullptr;        // the CPU shared with other states' steps (above)
	bool again = false;             // the KV cache's next step is of as many tokens: its graphs are kept (Runner)
	const int32_t *next = nullptr;  // the KV cache's next step's next_T tokens, if known (a prompt's next
	int next_T = 0;                 // chunk): their table rows are read ahead (Runner: ahead)
	const std::vector<char> *rows = nullptr;  // the step's rows of the tables, on a node that does not hold them
						  // (RowReader::given)
};

// Where a step's wall time went, in ns. build: building graphs, allocating them, setting their inputs, reading
// results back and the host's work between graphs; compute: computing them, and sleeping until the step's work is due
// on the device (ComputeDevice::wait_until_done), that of its building too. wait: in Communicator::sum, and for the CPU
// mid-graph (CpuTurn::give). Each named once: STEP_TIMES_COUNTED those a node counts as they are, under the same names
// (runtime/node/compute.h's counts line), STEP_TIMES all of them.
#define STEP_TIMES_COUNTED(X) \
	X(late_ns)         /* woken after the device had done the work */ \
	X(gave)            /* the CPU let go mid-graph */ \
	X(storage_ops)     /* reads from this node's storage (table rows), and of them those of the */ \
	X(ahead_ops)       /* next step's rows read ahead (StepInput::next); the device waiting for rows read */ \
	X(storage_wait_ns) /* ahead (of compute) */
#define STEP_TIMES(X) X(build) X(compute) X(wait) X(graphs) STEP_TIMES_COUNTED(X)
struct StepTimes {
#define X(n) uint64_t n = 0;
	STEP_TIMES(X)
#undef X
};

struct StepOutput {
	std::vector<float> hidden;      // for the next node (handed_floats x T, given at once with a handoff:
					// Communicator::hand_on), unless the head's input was made
	std::vector<float> head_input;  // [n_embd, 1 or T] on the last layer's node (head_input_graph),
					// which every node's rows of the head take (Runner::head)
	bool left = false;              // the exchange said to leave the step, or a table's rows
					// could not be had: the KV cache is half written and nothing
					// came out (it is to be dropped)
	StepTimes times;
};

// A split layer's all-reduce (model/step/stage_plan.h): every node of the layer gives its partial result and gets back
// the value of all of them, the same on every node: their own shares in rank order 0..P-1, then the rest added in rank
// order (protocol/base/reduce.h). number: which of the step's all-reduces (Subgraph::ar_number). sum returns false if
// the step is to be left (the KV cache it was computed on is given up). A step may yield in sum: another thread may run
// another state's step on the same Runner meanwhile (the caller's lock, given up in sum and taken again before it
// returns). finish follows sum, the step's own again: work done there is padded as the rest of the step's, and nothing
// made there may go out of the node. Nothing leaves the node before its device has made it, or it would come to the
// others sooner than from the device: the device has done what the step did so far (wait_until_done) before each of
// sum, hand_on and give is called, and before Runner::step, head and outside return. The handoff (StagePlan::handoff,
// handed_in) is an all-reduce across two stages. A stage before the last hands on what the next stage's combine takes
// besides the sum as soon as it is made (hand_on: Subgraph::gives_handed), then gives its partial sum and waits for
// nothing (give): the step ends. The next stage's step waits for its sum first, giving nothing of its own (handed_sum,
// as sum waits; then finish(handoff_number)).
struct Communicator {
	virtual ~Communicator() = default;
	// partial: the all-reduce's partial sum x T in, own of them its own share; the value out (AllreduceSpec::value
	// x T: the shares in rank order, each T x own / T, then the rest)
	virtual bool sum(uint32_t number, std::vector<float> &partial, size_t own) = 0;
	virtual bool finish(uint32_t, std::vector<float> &) { return true; }
	// handed: the residual streams [n_embd, hc, T], then the FFN's inject [hc, T] (handed_floats x T)
	virtual void hand_on(const std::vector<float> &handed) = 0;
	virtual void give(std::vector<float> &&partial) = 0;  // the handoff's partial sum x T
	// sum: the value in its size (StagePlan::handed_in, value x T), the sum out
	virtual bool handed_sum(std::vector<float> &sum) = 0;
};
// The handoff's number among a step's all-reduces (finish): above a stage's own (Subgraph::ar_number) and below the
// head's, as the protocol numbers them (protocol/base/names.h, handoff_allreduce)
constexpr uint32_t handoff_number = 254;

// The metadata of a graph as the Runner builds it (its scratch's)
size_t graph_meta_bytes();

// What a step tells as it goes, for checking with one KV cache (model-check): after its router's choice each token's
// experts [n_used, T] of layer il, after its last graph what it hands on (StepOutput::hidden)
struct StepWatch {
	virtual void routed(int /*il*/, const std::vector<int32_t> & /*experts*/) {}
	virtual void ended(const std::vector<float> & /*hidden*/) {}

protected:
	~StepWatch() = default;
};

struct CarryBuffer;

// A graph a Runner sized (Sizing): its key's shape and place (graph_cache.h, GraphKey: its KV cache's left out),
// whether it was built to be kept, and what it takes: kept, its metadata (BuiltGraph::mem) and its buffer
// (BuiltGraph::bytes is their sum); built in the Runner's scratch, the buffer its allocator needs for it (meta 0). The
// head's rows' graph (Runner::head) has place -2.
struct SizedGraph {
	int T = 0, n_kv = 0, n_pool = 0, n_new = 0, place = 0, mx = 0, flags = 0;
	bool kept = false;
	uint64_t meta = 0, buffer = 0;
};

// A Runner set to size graphs (Runner::sizing; model/costs/graph_sizes.h): on a Model and a KvCache with no data
// (Model::describe; KvCache::init with no backend) a step builds every graph a step builds and sizes each with ggml's
// allocator, computing nothing. A key built once is not built again.
struct Sizing {
	bool keep = true;                // the steps' graphs as built to be kept, or in the scratch
	int mx = 0;                      // the node's experts a token, in every layer (experts)
	std::vector<SizedGraph> graphs;  // each graph sized, as built
	uint64_t carry = 0;  // the values a step that keeps no graphs carries between them (CarryBuffer), its buffer
};

struct Runner {
	Model &m;
	ggml_backend_t be;
	bool probes = false;            // keep the named intermediate tensors for checking
	std::vector<Probe> out_probes;  // last step's
	StepWatch *watch = nullptr;     // told of each step, if set (the caller's, outliving its steps)
	// A step's table rows (row_reader.h): of the model's own files, or, on a node that does not hold the tables
	// (rows.given), with each step (StepInput::rows)
	RowReader rows;
	// Set (the caller's, outliving its steps): the Runner sizes graphs, computing none (Sizing above)
	Sizing *sizing = nullptr;

	// device: what the steps are computed on, the caller's, outliving this. None: the host itself.
	Runner(Model &m, ggml_backend_t be, ComputeDevice *device = nullptr);
	~Runner();
	Runner(const Runner &) = delete;
	Runner &operator=(const Runner &) = delete;

	// Work of the node's CPU outside a step (a KV cache saved or loaded, the best of the head's rows), on the
	// thread holding it: done on the device when this returns (ComputeDevice::work_outside_step). f returns the
	// bytes of memory it read and wrote
	void outside(const std::function<uint64_t()> &f);

	// One step: the stage's plan (model/step/stage_plan.h) walked, its all-reduces through ex (none: one node a
	// layer, a partial sum is the value). On the last layer's node it gives the head's input (unless skip_head).
	// Not for a KV cache whose step is under way. A KV cache is stepped on one Runner, which keeps graphs of its
	// tensors until it goes away, under the same lock as its steps.
	void step(KvCache &kv, const StepInput &in, StepOutput &out, Communicator *ex = nullptr);
	// The plan of the layers the model holds (made again if they changed: model-check narrows a model's layers
	// to run each alone); dies if it holds none. A snapshot: a step keeps the one it began with, a change makes
	// another
	std::shared_ptr<const StagePlan> plan();

	// This node's rows of the head (ModelShard::has_head) on its input [n_embd, T] (StepOutput::head_input of the
	// last layer's node): their logits [rows, T]. Of no KV cache: between steps, or while a step waits (at an
	// all-reduce or mid-graph, another thread holding the Runner), on the Runner's backend; done on the device
	// before it returns. The graph of the last T is kept (one: a decode step's).
	void head(const float *input, int T, std::vector<float> &logits);

	// A step followed by one of as many tokens (StepInput::again) keeps its graphs, to be run again with new inputs
	// (graph_cache.h); what is kept stays within graph_cap bytes (the plan's graph_cap line, runtime/run_plan.h).
	size_t graph_cap = default_graph_cap;
	GraphStats graph_stats() const;
	// each graph kept: its key and itself (pad-bench's --graphs); the head's, kept apart (null: none built), and
	// its tokens
	void each_kept(const std::function<void(const GraphKey &, const BuiltGraph &)> &f) const;
	const BuiltGraph *head_graph(int *T = nullptr) const
	{
		if (T)
			*T = head_T;
		return head_built.get();
	}

private:
	// the metadata of graphs as they are built and the allocator that places every graph (its buffer
	// those not kept), reused from step to step; a step that lets the CPU go mid-graph takes them along (CpuTurn)
	struct Scratch;
	std::unique_ptr<Scratch> scratch;
	std::unique_ptr<GraphCache> cache;
	std::shared_ptr<const StagePlan> plan_;
	bool handoff_ = true;    // what plan_ was made with (ModelShard::handoff)
	ComputeDevice host_;     // used if the caller gives none
	ComputeDevice &device_;  // what the steps are computed on
	// The step's time (StepTimes), and its calls of the device: a step begins, a graph is computed, the CPU is let
	// go and taken again (Suspension), the step ends; work outside steps (StepClock)
	struct StepClock;
	std::unique_ptr<StepClock> clock;
	std::unique_ptr<BuiltGraph> head_built;  // head's graph, of head_T tokens, with probes or not
	int head_T = 0;
	bool head_probes = false;

	// A step's host vectors (StepRun's), kept from one step to the next with their capacity, so they grow once
	struct StepVectors {
		std::vector<int32_t> pos;        // rope positions
		std::vector<float> rows[tab_n];  // the tables' rows the step reads, as floats
		std::vector<int64_t> cells;      // where this step's keys and values go
		std::vector<ggml_fp16_t> mask;   // causal, if a layer attends without an indexer (masked)
		// a partial sum (its own share first), then the value; what a partial sum adds after the share
		// (ffn_in's router's logits, the PLE layer's key sums); the value's shares put token by token; the
		// router's experts of each token and their weights, and this node's of them
		std::vector<float> partial, added, shares, wts, lw;
		std::vector<int32_t> sel, lid;
		void clear();
	};
	std::vector<StepVectors> vectors;  // of the steps ended, for the next to take
	std::vector<std::unique_ptr<CarryBuffer>>
		carries;  // the carry buffers of the steps ended, for the next to take

	struct StepRun;       // a step's inputs, shapes and what its graphs carry (runner.cpp)
	struct StepExecutor;  // how a step's walk is carried out: computed (ComputingExecutor) or sized
			      // (SizingExecutor)
	struct ComputingExecutor;
	struct SizingExecutor;
	bool walk(StepRun &s, StepExecutor &x, uint64_t t_start);  // false: the exchange said to leave the step
	std::unique_ptr<CarryBuffer> made_carry(int T);            // a carry buffer made for a step of T tokens
	std::unique_ptr<CarryBuffer> carry(
		int T);  // ... one a step ended gave back, its tensors of T tokens now, or made
	BuiltGraph &graph(StepExecutor &x, StepRun &s, const GraphKey &k,
		const std::function<void(GraphBuilder &)> &build, std::unique_ptr<BuiltGraph> &once);
	// b's graph of size nodes, its metadata in bytes at mem, built by build for a step of T tokens
	void make(BuiltGraph &b, void *mem, size_t bytes, size_t size, int T, const Hparams &hp,
		const std::function<void(GraphBuilder &)> &build);
	void run(StepRun &s, BuiltGraph &b, uint64_t t0);
	void keep_probes(const BuiltGraph &b);  // b's probes read back into out_probes
	void give_back(StepRun &s);             // the scratch the step took along, once its graph's outputs are read
};

// Greedy sampling: the token with the largest logit (the first of equal ones, as llama.cpp).
int greedy(const float *logits, int n_vocab);

}  // namespace model
