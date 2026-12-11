// One forward step of one sequence through a node's layers (or its rows of the output head).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "model/model.h"
#include "model/pad.h"

// A named intermediate tensor of the last step, read back for checking (names as in llama.cpp).
struct Probe {
	std::string name;
	int64_t ne[4];
	std::vector<float> data;
};

// One step of T <= UBATCH tokens of one sequence through this node's layers.
struct StepIn {
	const int32_t *tokens = nullptr;	// the T token ids: needed with the embeddings or the PLE layer
	const float *hidden = nullptr;		// [n_embd, hc, T] from the node before; null on the first node
	int T = 0;
	bool all_logits = false;		// last node: logits of every position, else of the last one
	bool skip_head = false;			// a node with the head: no logits (a prompt piece before the last)
};

// Where a step's wall time went, in ns. build: building graphs, allocating them, setting
// their inputs, reading results back and the host's work between graphs (with the CPU padded, its
// padding too); compute: computing them, and with the padding slept, sleeping until the work is due;
// wait: in Exchange::sum.
struct StepTimes {
	uint64_t build = 0, compute = 0, wait = 0;
	uint64_t late = 0;		// padding slept: woken after the work was due
	int graphs = 0;
};

struct StepOut {
	std::vector<float> hidden;		// [n_embd, hc, T] for the next node, unless the head ran
	std::vector<float> logits;		// [head rows, 1 or T] if this node has the head
	bool left = false;			// the exchange said to leave the step, or a table's rows
						// could not be had: the state is half written and nothing
						// came out (it is to be dropped)
	StepTimes times;
};

// A split layer's all-reduce (the design notes, section 3): every node of the layer gives its
// partial result and gets back the sum of all of them, added in rank order 0..P-1, so that it is
// the same on every node. il: the layer; k: 0 after the mixer, 1 after the experts.
// sum returns false if the step is to be left (the state it was computed on is given up).
//
// A step may yield in sum: another thread may run another state's step on the same Runner
// meanwhile, as long as only one thread uses the Runner at a time (the caller's lock, given up in
// sum and taken again before it returns). What a step carries from one graph to the next is its
// own, and the graphs kept for a state are not dropped while that state's step is under way.
struct Exchange {
	virtual ~Exchange() = default;
	virtual bool sum(int il, int k, std::vector<float> &partial) = 0;	// [n_embd, T] in, the sum out
};

struct Built;		// a graph and what it takes and gives (runner.cpp)
struct Builder;
struct GraphKey;
struct GraphCache;
struct Carry;
struct Inputs;

struct Runner {
	Model &m;
	ggml_backend_t be;
	ggml_gallocr_t ga;
	CpuPad pad;
	bool probes = false;		// keep the named intermediate tensors for checking
	std::vector<Probe> out_probes;	// last step's
	// diag, for checking with one state: the last step with an exchange keeps a hash of the hidden
	// state it ended with, and per layer the router's experts [n_used, T]
	bool diag = false;
	uint64_t state_hash = 0;
	std::vector<std::vector<int32_t>> routes;
	// Where a step's table rows come from (tables.h): the owner's, if it sets one (it outlives the
	// Runner); else the model's own files.
	RowSource *rows = nullptr;

	Runner(Model &m, ggml_backend_t be);
	~Runner();
	Runner(const Runner &) = delete;
	Runner &operator=(const Runner &) = delete;

	// One step. Without an exchange (a node holding whole layers) the step is one graph. With one
	// (split layers: Model::P nodes per layer, any P including 1) every layer is three graphs, the
	// mixer's and the experts' partial results summed through ex (runner.cpp). The head, if this
	// node has rows of it, gives their logits. Not for a state whose step is under way (waiting in
	// an all-reduce, the caller having let another state's step use the Runner).
	void step(State &st, const StepIn &in, StepOut &out, Exchange *ex = nullptr);

	// st is going away: drop the graphs kept for it (they compute on its tensors). Not while its
	// step is under way.
	void forget(const State &st);

	std::vector<uint8_t> graph_mem;		// metadata of the graphs built for one step, reused

private:
	// Decode steps (one token) keep their graphs: the next step's graph in the same place and of
	// the same shape is run again with new inputs, not built and allocated again. Larger steps
	// build theirs each time.
	std::unique_ptr<GraphCache> cache;
	std::set<uint64_t> stepping;	// the states whose step is under way (their kept graphs stay)
	StepTimes times;		// the step being run (put aside while it waits in an all-reduce)
	std::unique_ptr<FileRows> file_rows;	// made when first wanted, if rows is not set
	RowSource &row_source();

	struct StepRun;			// a step's inputs and shapes (runner.cpp)
	void whole(StepRun &s, uint64_t t_start);
	bool layers(StepRun &s, uint64_t t_start);	// false: the exchange said to leave the step
	// The step lets the CPU go while wait() blocks (another state's step may run meanwhile): what it did
	// so far is padded and settled first (before what it made goes out), its times and padding are put
	// aside meanwhile. Returns what wait returns.
	bool away(const std::function<bool()> &wait);
	void settle_step();		// what it did since the last graph padded and settled, as a step ends
	std::unique_ptr<Carry> carry(int T);
	void drop_graphs();
	Built &graph(const GraphKey &k, bool keep, int T, const Hparams &hp, const std::function<void(Builder &)> &build,
		     std::unique_ptr<Built> &once);
	void run(Built &b, const Inputs &d, bool fresh, uint64_t t0);
};

// Greedy sampling: the token with the largest logit (the first of equal ones, as llama.cpp).
int greedy(const float *logits, int n_vocab);
