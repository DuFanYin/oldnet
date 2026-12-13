// One forward step of one sequence through a node's layers (or its rows of the output head).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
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

// The CPU a step holds in turn when several states' steps share a Runner, each on a thread of its own
// (runtime/compute.h): besides at an all-reduce (Exchange::sum), the step lets it go mid-graph, between two
// ops, when another step is to have it first (wanted, asked after every op; give lets it go and takes it
// again). Meanwhile the other step uses the Runner: what the waiting step's graph has computed stays where
// it is (a kept graph's buffer is its own and is not dropped while its state's step is under way; a graph
// not kept takes the Runner's allocator and metadata along, and the Runner makes new ones). The step
// computes on be, its own: ggml keeps a graph's work buffer in the backend, which another step's compute
// may move meanwhile. Only on a CPU backend of one thread (ggml's other threads would wait in a barrier).
struct Turn {
	virtual ~Turn() = default;
	virtual bool wanted() = 0;
	virtual void give() = 0;
	ggml_backend_t be = nullptr;
};

// One step of T <= UBATCH tokens of one sequence through this node's layers.
struct StepIn {
	const int32_t *tokens = nullptr;	// the T token ids: needed with the embeddings or the PLE layer
	const float *hidden = nullptr;		// [n_embd, hc, T] from the node before; null on the first node
	int T = 0;
	bool all_logits = false;		// last node: logits of every position, else of the last one
	bool skip_head = false;			// a node with the head: no logits (a prompt piece before the last)
	Turn *turn = nullptr;			// the CPU shared with other states' steps (above)
	bool again = false;			// the state's next step is of as many tokens (a generated token's
						// step but the last, a prompt's chunk followed by one of its length):
						// the graphs built for this step are kept, to be run again (Runner)
};

// Where a step's wall time went, in ns. build: building graphs, allocating them, setting
// their inputs, reading results back and the host's work between graphs; compute: computing them, and
// sleeping until the step's work is due on the device (model/pad.h), that of its building too. wait: in
// Exchange::sum, for table rows that come from elsewhere (RowSource::waits), and for the CPU mid-graph
// (Turn::give).
struct StepTimes {
	uint64_t build = 0, compute = 0, wait = 0;
	uint64_t late = 0;		// woken from the padding after the work was due
	int graphs = 0;
	int gave = 0;			// the CPU let go mid-graph
};

struct StepOut {
	std::vector<float> hidden;		// [n_embd, hc, T] for the next node, unless the head ran
	std::vector<float> logits;		// [head rows, 1 or T] if this node has the head
	bool left = false;			// the exchange said to leave the step, or a table's rows
						// could not be had: the state is half written and nothing
						// came out (it is to be dropped)
	StepTimes times;
};

// A split layer's all-reduce (docs/compute.md, Split layers): every node of the layer gives its
// partial result and gets back the sum of all of them, added in rank order 0..P-1, so that it is
// the same on every node. il: the layer; k: 0 after the mixer, 1 after the experts.
// sum returns false if the step is to be left (the state it was computed on is given up).
//
// A step may yield in sum (and mid-graph: Turn): another thread may run another state's step on the
// same Runner meanwhile, as long as only one thread uses the Runner at a time (the caller's lock, given
// up in sum and taken again before it returns). What a step carries from one graph to the next is its
// own, and the graphs kept for a state are not dropped while that state's step is under way.
// finish follows sum, the step's own again: work done there (adding the partial results that sum
// waited for) is the step's, padded as the rest of its work.
struct Exchange {
	virtual ~Exchange() = default;
	virtual bool sum(int il, int k, std::vector<float> &partial) = 0;	// [n_embd, T] in, the sum out
	virtual bool finish(int, int, std::vector<float> &) { return true; }
};

// The metadata of a graph as the Runner builds it (its scratch's): of a split layer's (P > 1), or of a whole
// step's
size_t graph_meta_bytes(int P);

// The graphs a Runner keeps (decode steps' and prompt chunks', graph_cache.h), and what became of them
// since it was made. bytes: the kept graphs' metadata and buffers. Each is named once, in GRAPH_STATS (X(type,
// name)); each() gives every one with its name.
#define GRAPH_STATS(X) \
	X(size_t, kept) X(size_t, bytes) \
	X(size_t, most)		/* the most bytes kept at once */ \
	X(uint64_t, built)	/* graphs built, kept or not */ \
	X(uint64_t, again)	/* kept graphs run again */ \
	X(uint64_t, evicted)	/* kept graphs dropped to stay within the cap */ \
	/* besides the kept graphs, the most at once of: the Runner's scratch (the metadata of graphs as they are \
	   built, and the allocator's buffer of those not kept, which grows to the largest of them); a graph built \
	   to be kept and not kept (run once beside the kept ones); ggml's work buffer (the CPU's, as large as the \
	   largest op's work: its inputs converted for a matrix product) */ \
	X(size_t, scratch_most) X(size_t, refused_most) X(size_t, work_most)
struct GraphStats {
#define X(t, n) t n = 0;
	GRAPH_STATS(X)
#undef X
	template <class F> void each(F &&f) const
	{
#define X(t, n) f(#n, n);
		GRAPH_STATS(X)
#undef X
	}
};

// What a Runner keeps of graphs at most, in bytes, as a step begins (graph_cache.h); 0: none. Measured with
// pad-bench (layout 14 x 16): a request's decode graphs take 1.1-1.3 MiB on shard 0 and 2.1-2.5 MiB on a
// shard with an attention layer (twice as many graphs: a step that completes a QSA block has its own), a
// prompt's chunk graphs 6-8 MiB; ggml's allocator keeps about 20 KB a graph more of its own, not counted.
// 16 MiB holds one prompt's chunk graphs beside the decode graphs of 3-7 requests, on a node of 200 MiB
// (docs/results/runtime-240-nodes.md: 167-178 MiB in use with three requests and the decode graphs kept).
// On a node of many layers one request's graphs are over it alone, and none of that kind are kept (20
// layers at P = 2: a prompt's chunk graphs 67 MiB, a request's decode graphs 23 MiB at its first step
// and 53-57 MiB after 40, as more experts per token and QSA's blocks give graphs of their own).
constexpr size_t GRAPH_CAP = 16ull << 20;

struct Built;		// a graph and what it takes and gives (built.h)
struct Builder;
struct GraphKey;	// the graphs kept and which ones (graph_cache.h)
struct GraphCache;
struct Carry;

struct Runner {
	Model &m;
	ggml_backend_t be;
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

	// Work of the node's CPU outside a step (a state saved or loaded, the best of the head's rows), on the
	// thread holding it: f's CPU padded as a step's work, with the bytes of memory it reads and writes (f's
	// return) beyond a core's cache at the device's bandwidth, and settled before what it made goes out
	void outside(const std::function<uint64_t()> &f);

	// One step. Without an exchange (a node holding whole layers) the step is one graph. With one
	// (split layers: Model::P nodes per layer, any P including 1) every layer is three graphs, the
	// mixer's and the experts' partial results summed through ex (runner.cpp). The head, if this
	// node has rows of it, gives their logits. Not for a state whose step is under way (waiting in
	// an all-reduce or mid-graph, the caller having let another state's step use the Runner). A state is
	// stepped on one Runner, which keeps graphs of its tensors until it goes away: a state goes
	// away under the same lock as its steps, never while its step is under way.
	void step(State &st, const StepIn &in, StepOut &out, Exchange *ex = nullptr);

	// A step followed by one of as many tokens (StepIn::again: decode steps, a prompt's chunks of one
	// length) keeps its graphs: the next step's graph in the same place and of the same shape is run
	// again with new inputs, not built and allocated again (graph_cache.h). So does a step whose state keeps
	// graphs of its shape (the step before it was of its length), running those; other steps build
	// theirs each time. What is kept between steps stays within graph_cap bytes (a node's: the plan's
	// graph_cap line, runtime/plan.h).
	size_t graph_cap = GRAPH_CAP;
	GraphStats graph_stats() const;
	// each graph kept: its key and itself (pad-bench's --graphs)
	void each_kept(const std::function<void(const GraphKey &, const Built &)> &f) const;

private:
	// the metadata of graphs as they are built and the allocator of those not kept, reused from step to
	// step; a step that lets the CPU go mid-graph takes them along (Turn)
	struct Scratch;
	std::unique_ptr<Scratch> scratch;
	std::unique_ptr<GraphCache> cache;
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
	Built &graph(StepRun &s, const GraphKey &k, bool keep, int T, const Hparams &hp,
		     const std::function<void(Builder &)> &build, std::unique_ptr<Built> &once);
	void run(StepRun &s, Built &b, uint64_t t0);
	void give_back(StepRun &s);	// the scratch the step took along, once its graph's outputs are read
};

// Greedy sampling: the token with the largest logit (the first of equal ones, as llama.cpp).
int greedy(const float *logits, int n_vocab);
