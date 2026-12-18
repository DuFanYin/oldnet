// One forward step of one sequence through a node's layers; a node's rows of the output head on its input.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "model/model.h"
#include "model/run/graph_cache.h"
#include "device/pad.h"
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
// (runtime/node/compute.h): besides at an all-reduce (Communicator::sum), the step lets it go mid-graph, between two ops,
// when another step is to have it first (wanted, asked after every op; give lets it go and takes it again). Meanwhile
// the other step uses the Runner: what the waiting step's graph has computed stays where it is (a kept graph's buffer
// is its own and is not dropped while its state's step is under way; a graph not kept takes the Runner's allocator and
// metadata along, and the Runner makes new ones). The step computes on be, its own: ggml keeps a graph's work buffer in
// the backend, which another step's compute may move meanwhile. Only on a CPU backend of one thread (ggml's other
// threads would wait in a barrier).
struct CpuTurn {
	virtual ~CpuTurn() = default;
	virtual bool wanted() = 0;
	virtual void give() = 0;
	ggml_backend_t be = nullptr;
};

// One step of T <= UBATCH tokens of one sequence through this node's layers.
struct StepInput {
	const int32_t *tokens = nullptr;	// the T token ids: needed with the embeddings or the PLE layer
	const float *hidden = nullptr;		// [n_embd, hc, T] from the node before; null on the first node
	int T = 0;
	bool all_positions = false;		// the last layer's node: the head's input of every position, else
						// of the last one
	bool skip_head = false;			// ... no head's input (a prompt's chunk before the last)
	CpuTurn *turn = nullptr;			// the CPU shared with other states' steps (above)
	bool again = false;			// the state's next step is of as many tokens (a generated token's
						// step but the last, a prompt's chunk followed by one of its length):
						// the graphs built for this step are kept, to be run again (Runner)
	const int32_t *next = nullptr;		// the state's next step's next_T tokens, if known (a prompt's next
	int next_T = 0;				// chunk): a node that reads table rows from its own storage reads
						// that step's once this step's are read, its device's storage then
						// not holding up its compute (Runner: ahead)
};

// Where a step's wall time went, in ns. build: building graphs, allocating them, setting their inputs, reading
// results back and the host's work between graphs; compute: computing them, and sleeping until the step's work is due
// on the device (device/pad.h), that of its building too. wait: in Communicator::sum, for table rows that come from
// elsewhere (RowSource::waits), and for the CPU mid-graph (CpuTurn::give). Each named once: STEP_TIMES_COUNTED those a node
// counts as they are, under the same names (runtime/node/compute.h's counts line), STEP_TIMES all of them.
#define STEP_TIMES_COUNTED(X) \
	X(late_ns)		/* woken from the padding after the work was due */ \
	X(gave)			/* the CPU let go mid-graph */ \
	X(storage_ops)		/* reads from this node's storage (CpuPad: table rows), and of them those of the */ \
	X(ahead_ops)		/* next step's rows read ahead (StepInput::next); the device waiting for rows read */ \
	X(storage_wait_ns)	/* ahead (of compute) */
#define STEP_TIMES(X) X(build) X(compute) X(wait) X(graphs) STEP_TIMES_COUNTED(X)
struct StepTimes {
#define X(n) uint64_t n = 0;
	STEP_TIMES(X)
#undef X
};

struct StepOutput {
	std::vector<float> hidden;		// [n_embd, hc, T] for the next node, unless the head's input was made
	std::vector<float> head_input;		// [n_embd, 1 or T] on the last layer's node (head_input_graph),
						// which every node's rows of the head take (Runner::head)
	bool left = false;			// the exchange said to leave the step, or a table's rows
						// could not be had: the state is half written and nothing
						// came out (it is to be dropped)
	StepTimes times;
};

// A split layer's all-reduce (model/step/stage_plan.h): every node of the layer gives its partial result and gets back the
// value of all of them, the same on every node: their own shares in rank order 0..P-1, then the rest added in rank
// order (protocol/reduce.h). number: which of the step's all-reduces (Subgraph::ar_number). sum returns false if the step is
// to be left (the state it was computed on is given up).
//
// A step may yield in sum (and mid-graph: CpuTurn): another thread may run another state's step on the
// same Runner meanwhile, as long as only one thread uses the Runner at a time (the caller's lock, given
// up in sum and taken again before it returns). What a step carries from one graph to the next is its
// own, and the graphs kept for a state are not dropped while that state's step is under way.
// finish follows sum, the step's own again: work done there (adding the partial results that sum
// waited for) is the step's, padded as the rest of its work.
struct Communicator {
	virtual ~Communicator() = default;
	// partial: the all-reduce's partial sum x T in, own of them its own share; the value out (AllreduceSpec::value x
	// T: the shares in rank order, each T x own / T, then the rest)
	virtual bool sum(uint32_t number, std::vector<float> &partial, size_t own) = 0;
	virtual bool finish(uint32_t, std::vector<float> &) { return true; }
};

// The metadata of a graph as the Runner builds it (its scratch's)
size_t graph_meta_bytes();

// What a step tells as it goes, for checking with one state (model-check): after its router's choice each token's
// experts [n_used, T] of layer il, after its last graph the hidden state it ended with
struct StepWatch {
	virtual void routed(int /*il*/, const std::vector<int32_t> & /*experts*/) {}
	virtual void ended(const std::vector<float> & /*hidden*/) {}

protected:
	~StepWatch() = default;
};

struct CarryBuffer;

// A graph a Runner sized (Sizing): its key's shape and place (graph_cache.h, GraphKey: its state's left out), whether
// it was built to be kept, and what it takes: kept, its metadata (BuiltGraph::mem) and its buffer (BuiltGraph::bytes is their
// sum); built in the Runner's scratch, the buffer its allocator needs for it (meta 0). The head's rows' graph
// (Runner::head) has place -2.
struct SizedGraph {
	int T = 0, n_kv = 0, n_pool = 0, n_new = 0, place = 0, mx = 0, flags = 0;
	bool kept = false;
	uint64_t meta = 0, buffer = 0;
};

// A Runner set to size graphs (Runner::sizing; layout/graph_sizes.h): on a Model and a SequenceState with no data
// (Model::describe; SequenceState::init with no backend) a step builds every graph a step builds, as it builds them, and
// sizes each with ggml's allocator as the step's would allocate it, computing nothing: no input set, no result
// read, no all-reduce (the exchange is not called), no table rows read, the state's graphs not kept. A key built
// once is not built again (the step goes on to its next graph), so a step of another count of experts builds its
// EXPERTS graphs alone.
struct Sizing {
	bool keep = true;		// the steps' graphs as built to be kept, or in the scratch
	int mx = 0;			// the node's experts a token, in every layer (EXPERTS)
	std::vector<SizedGraph> graphs;	// each graph sized, as built
	uint64_t carry = 0;		// the values a step that keeps no graphs carries between them (CarryBuffer), its buffer
};

struct Runner {
	Model &m;
	ggml_backend_t be;
	CpuPad pad;
	bool probes = false;		// keep the named intermediate tensors for checking
	std::vector<Probe> out_probes;	// last step's
	StepWatch *watch = nullptr;	// told of each step, if set (the caller's, outliving its steps)
	// A step's table rows (row_reader.h): from rows.source, the owner's if it sets one (it outlives the Runner), else
	// from the model's own files
	RowReader rows;
	// Set (the caller's, outliving its steps): the Runner sizes graphs, computing none (Sizing above)
	Sizing *sizing = nullptr;

	Runner(Model &m, ggml_backend_t be);
	~Runner();
	Runner(const Runner &) = delete;
	Runner &operator=(const Runner &) = delete;

	// Work of the node's CPU outside a step (a state saved or loaded, the best of the head's rows), on the
	// thread holding it: f's CPU padded as a step's work, with the bytes of memory it reads and writes (f's
	// return) beyond a core's cache at the device's bandwidth, and settled before what it made goes out
	void outside(const std::function<uint64_t()> &f);

	// One step: the stage's plan (model/step/stage_plan.h) walked, every layer seven graphs, its six all-reduces through ex
	// between them, and the PLE layer with P > 1 one graph and all-reduce more before them (runner.cpp). Without an
	// exchange (one node a layer, P 1) a partial sum is the value. On the last layer's node it gives the head's
	// input (unless skip_head), which its rows of the head take as every node's do (head). Not for a state whose
	// step is under way (waiting in an all-reduce or mid-graph, the caller having let another state's step use the
	// Runner). A state is stepped on one Runner, which keeps graphs of its tensors until it goes away: a state
	// goes away under the same lock as its steps, never while its step is under way.
	void step(SequenceState &st, const StepInput &in, StepOutput &out, Communicator *ex = nullptr);
	// The plan of the layers the model holds (made again if they changed: model-check narrows a model's layers
	// to run each alone); dies if it holds none
	const StagePlan &plan();

	// This node's rows of the head (Model::has_head) on its input [n_embd, T] (StepOutput::head_input of the last
	// layer's node): their logits [rows, T]. Of no state: between steps, or while a step waits (at an all-reduce or
	// mid-graph, another thread holding the Runner), on the Runner's backend; its CPU padded as a step's and
	// settled before it returns. The graph of the last T is kept (one: a decode step's).
	void head(const float *input, int T, std::vector<float> &logits);

	// A step followed by one of as many tokens (StepInput::again: decode steps, a prompt's chunks of one
	// length) keeps its graphs: the next step's graph in the same place and of the same shape is run
	// again with new inputs, not built and allocated again (graph_cache.h). So does a step whose state keeps
	// graphs of its shape (the step before it was of its length), running those; other steps build
	// theirs each time. What is kept between steps stays within graph_cap bytes (a node's: the plan's
	// graph_cap line, runtime/run_plan.h).
	size_t graph_cap = GRAPH_CAP;
	GraphStats graph_stats() const;
	// each graph kept: its key and itself (pad-bench's --graphs); the head's, kept apart (null: none built), and its
	// tokens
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
	StagePlan plan_;
	// The step's time (StepTimes) and its device's (pad): a step begins, a graph is computed, the CPU is let go
	// and taken again (Suspension), the step ends; work outside steps (StepClock)
	struct StepClock;
	std::unique_ptr<StepClock> clock;
	std::unique_ptr<BuiltGraph> head_built;	// head's graph, of head_T tokens, with probes or not
	int head_T = 0;
	bool head_probes = false;

	// A step's host vectors (StepRun's), kept from one step to the next with their capacity, emptied: a step takes a set
	// as it begins and gives it back as it ends, so that they grow once, not every step (what a step allocates as it
	// goes lies on the heap's pages, resident once touched)
	struct StepVectors {
		std::vector<int32_t> pos;		// rope positions
		std::vector<float> rows[TAB_N];		// the tables' rows the step reads, as floats
		std::vector<int64_t> cells;		// where this step's keys and values go
		std::vector<ggml_fp16_t> mask;		// causal, if a layer attends without an indexer (masked)
		// a partial sum (its own share first), then the value; what a partial sum adds after the share (FFN_IN's
		// router's logits, the PLE layer's key sums); the value's shares put token by token; the router's experts of
		// each token and their weights, and this node's of them
		std::vector<float> partial, added, shares, wts, lw;
		std::vector<int32_t> sel, lid;
		void clear();
	};
	std::vector<StepVectors> vectors;			// of the steps ended, for the next to take
	std::vector<std::unique_ptr<CarryBuffer>> carries;	// the carry buffers of the steps ended, for the next to take

	struct StepRun;			// a step's inputs, shapes and what its graphs carry (runner.cpp)
	struct StepExecutor;			// how a step's walk is carried out: computed (ComputingExecutor) or sized (SizingExecutor)
	struct ComputingExecutor;
	struct SizingExecutor;
	bool walk(StepRun &s, StepExecutor &x, uint64_t t_start);	// false: the exchange said to leave the step
	std::unique_ptr<CarryBuffer> made_carry(int T);	// a carry buffer made for a step of T tokens
	std::unique_ptr<CarryBuffer> carry(int T);	// ... one a step ended gave back, its tensors of T tokens now, or made
	BuiltGraph &graph(StepExecutor &x, StepRun &s, const GraphKey &k, const std::function<void(GraphBuilder &)> &build,
		     std::unique_ptr<BuiltGraph> &once);
	// b's graph of size nodes, its metadata in bytes at mem, built by build for a step of T tokens
	void make(BuiltGraph &b, void *mem, size_t bytes, size_t size, int T, const Hparams &hp,
		  const std::function<void(GraphBuilder &)> &build);
	void run(StepRun &s, BuiltGraph &b, uint64_t t0);
	void keep_probes(const BuiltGraph &b);	// b's probes read back into out_probes
	void give_back(StepRun &s);	// the scratch the step took along, once its graph's outputs are read
};

// Greedy sampling: the token with the largest logit (the first of equal ones, as llama.cpp).
int greedy(const float *logits, int n_vocab);

}	// namespace model
