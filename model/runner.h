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
	bool all_positions = false;		// the last layer's node: the head's input of every position, else
						// of the last one
	bool skip_head = false;			// ... no head's input (a prompt piece before the last)
	Turn *turn = nullptr;			// the CPU shared with other states' steps (above)
	bool again = false;			// the state's next step is of as many tokens (a generated token's
						// step but the last, a prompt's chunk followed by one of its length):
						// the graphs built for this step are kept, to be run again (Runner)
	const int32_t *next = nullptr;		// the state's next step's next_T tokens, if known (a prompt's next
	int next_T = 0;				// chunk): a node that reads table rows from its own storage reads
						// that step's once this step's are read, its device's storage then
						// not holding up its compute (Runner: ahead)
};

// Where a step's wall time went, in ns. build: building graphs, allocating them, setting
// their inputs, reading results back and the host's work between graphs; compute: computing them, and
// sleeping until the step's work is due on the device (model/pad.h), that of its building too. wait: in
// Exchange::sum, for table rows that come from elsewhere (RowSource::waits), and for the CPU mid-graph
// (Turn::give).
struct StepTimes {
	uint64_t build = 0, compute = 0, wait = 0;
	uint64_t late = 0;		// woken from the padding after the work was due
	uint64_t storage_ops = 0;	// reads from this node's storage (PadCounts), and of them those of the next
	uint64_t ahead_ops = 0;		// step's rows read ahead (StepIn::next); the device waiting for rows read
	uint64_t storage_wait = 0;	// ahead (of compute)
	int graphs = 0;
	int gave = 0;			// the CPU let go mid-graph
};

struct StepOut {
	std::vector<float> hidden;		// [n_embd, hc, T] for the next node, unless the head's input was made
	std::vector<float> head_input;		// [n_embd, 1 or T] on the last layer's node (head_input_graph),
						// which every node's rows of the head take (Runner::head)
	bool left = false;			// the exchange said to leave the step, or a table's rows
						// could not be had: the state is half written and nothing
						// came out (it is to be dropped)
	StepTimes times;
};

// A split layer's all-reduces, in the order its step reaches them (docs/compute.md, Split layers): the PLE layer's, in
// its layer with P > 1 (has_allreduce): the PLE value put together of the nodes' shares (a node's own, [n_embd / P, T]),
// then per stream the key's squares and its products with the query of the node's share, added ([2 hc, T]: G::ple_part);
// the attention mix's projection down of this node's share's inputs (embd_share; [hc_lr + hc, T]: the sum is the whole
// projection); the mixer's input, put together of the nodes' shares of the mixed stream (a node's own, [n_embd / P,
// T]: an all-gather; the value [n_embd, T]); the mixer's partial sum; the FFN mix's projection down, as the
// attention's; the FFN's input, put together as the mixer's, then the router's logits of that share's inputs, added
// ([n_expert, T]); the experts' partial sum, the shared expert's rows with them. AR_KINDS: how many kinds. A step's
// are numbered in its order from 0 (allreduce_number), below the head's (protocol/msg.h: HEAD_ALLREDUCE).
enum Allreduce { AR_PLE, AR_ATTN_MIX, AR_ATTN_IN, AR_MIXER, AR_FFN_MIX, AR_FFN_IN, AR_EXPERTS, AR_KINDS };
// all-reduce k's value: its floats a token
int64_t allreduce_floats(const Hparams &hp, int k);
// ... of them, each node's own share of P (which the value takes as it is, in rank order): n_embd / P of the PLE value,
// of the mixer's input and of the FFN's, else none. A node's partial sum is its own share, then the rest of the value,
// added.
int64_t allreduce_own_floats(const Hparams &hp, int P, int k);
// ... a node's partial sum of it: its own share and the rest
int64_t allreduce_partial_floats(const Hparams &hp, int P, int k);
// whether layer il split over P nodes has all-reduce k: every layer each but the PLE layer's, which the PLE layer has
// with P > 1 (with 1 its layer is computed whole, as llama.cpp computes it)
bool has_allreduce(const Hparams &hp, int P, int il, int k);
// the number of layer il's all-reduce k in a step of the layers from first: the step's all-reduces counted in their
// order from 0. Of layer last + 1 and k 0: how many the step has
uint32_t allreduce_number(const Hparams &hp, int P, int first, int il, int k);
// A split layer's graphs, in the order its step runs them, cut at its all-reduces and at the router's choice
// (runner.cpp, Runner::layers): their keys' places (graph_cache.h) are LAYER_GRAPHS a layer, LAYER_GRAPHS * il and
// the graph's, the last graph's LAYER_GRAPHS * n_layer; a whole step's one graph's -1
// a layer's: the PLE layer's share (with its all-reduce), the attention mix's projection down, the mixer's input, the
// mixer (A), the FFN mix's projection down, the FFN's input (B), the router (R), the experts (C)
enum LayerGraph { GRAPH_PLE, GRAPH_ATTN_MIX, GRAPH_ATTN_IN, GRAPH_A, GRAPH_FFN_MIX, GRAPH_B, GRAPH_R, GRAPH_C, LAYER_GRAPHS };

// A split layer's all-reduce (above): every node of the layer gives its partial result and gets back the value of
// all of them, the same on every node: their own shares in rank order 0..P-1, then the rest added in rank order. il:
// the layer; k: which of its all-reduces (Allreduce). sum returns false if the step is to be left (the state it was
// computed on is given up).
//
// A step may yield in sum (and mid-graph: Turn): another thread may run another state's step on the
// same Runner meanwhile, as long as only one thread uses the Runner at a time (the caller's lock, given
// up in sum and taken again before it returns). What a step carries from one graph to the next is its
// own, and the graphs kept for a state are not dropped while that state's step is under way.
// finish follows sum, the step's own again: work done there (adding the partial results that sum
// waited for) is the step's, padded as the rest of its work.
struct Exchange {
	virtual ~Exchange() = default;
	// partial: allreduce_partial_floats(k) x T in, own of them its own share; the value out (allreduce_floats(k) x T:
	// the shares in rank order, each T x own / T, then the rest)
	virtual bool sum(int il, int k, std::vector<float> &partial, size_t own) = 0;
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
	   built, and its allocator's buffer, which places every graph and grows to the largest); a graph built \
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
// pad-bench (layout 14 x 16): a request's decode graphs take 1.1-1.3 MiB on shard 0 and 1.9-2.3 MiB on a
// shard with an attention layer (twice as many graphs: a step that completes a QSA block has its own), a
// prompt's chunk graphs 5-7 MiB (a kept graph keeps no allocator of its own: built.h).
// 16 MiB holds one prompt's chunk graphs beside the decode graphs of 3-7 requests, on a node of 200 MiB
// (docs/results/runtime-240-nodes.md: 167-178 MiB in use with three requests and the decode graphs kept).
// On a node of many layers one request's graphs are over it alone, and none of that kind are kept (20
// layers at P = 2: a prompt's chunk graphs 65-97 MiB, a request's decode graphs up to 54 MiB, as more
// experts per token and QSA's blocks give graphs of their own).
constexpr size_t GRAPH_CAP = 16ull << 20;

struct Built;		// a graph and what it takes and gives (built.h)
struct Builder;
struct GraphKey;	// the graphs kept and which ones (graph_cache.h)
struct GraphCache;
struct Carry;

// A graph a Runner sized (Sizing): its key's shape and place (graph_cache.h, GraphKey: its state's left out), whether
// it was built to be kept, and what it takes: kept, its metadata (Built::mem) and its buffer (Built::bytes is their
// sum); built in the Runner's scratch, the buffer its allocator needs for it (meta 0). The head's rows' graph
// (Runner::head) has place -2.
struct SizedGraph {
	int T = 0, n_kv = 0, n_pool = 0, n_new = 0, place = 0, mx = 0, flags = 0;
	bool kept = false;
	uint64_t meta = 0, buffer = 0;
};

// A Runner set to size graphs (Runner::sizing; model/graph_sizes.h): on a Model and a State with no data
// (Model::describe; State::init with no backend) a step builds every graph a step builds, as it builds them, and
// sizes each with ggml's allocator as the step's would allocate it, computing nothing: no input set, no result
// read, no all-reduce (the exchange is not called), no table rows read, the state's graphs not kept. A key built
// once is not built again (the step goes on to its next graph), so a step of another count of experts builds its
// graphs C alone.
struct Sizing {
	bool keep = true;		// the steps' graphs as built to be kept, or in the scratch
	int mx = 0;			// the node's experts a token, in every layer (graph C)
	std::vector<SizedGraph> graphs;	// each graph sized, as built
	uint64_t carry = 0;		// the values a step that keeps no graphs carries between them (Carry), its buffer
};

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

	// One step. Without an exchange (a node holding whole layers) the step is one graph. With one
	// (split layers: Model::P nodes per layer, any P including 1) every layer is seven graphs, its six
	// all-reduces (Allreduce) through ex between them, and the PLE layer with P > 1 one graph and all-reduce more
	// before them (runner.cpp). On the last layer's node it gives the head's input (unless skip_head), which
	// its rows of the head take as every node's do (head). Not for a state whose step is under way (waiting in
	// an all-reduce or mid-graph, the caller having let another state's step use the Runner). A state is
	// stepped on one Runner, which keeps graphs of its tensors until it goes away: a state goes
	// away under the same lock as its steps, never while its step is under way.
	void step(State &st, const StepIn &in, StepOut &out, Exchange *ex = nullptr);

	// This node's rows of the head (Model::has_head) on its input [n_embd, T] (StepOut::head_input of the last
	// layer's node): their logits [rows, T]. Of no state: between steps, or while a step waits (at an all-reduce or
	// mid-graph, another thread holding the Runner), on the Runner's backend; its CPU padded as a step's and
	// settled before it returns. The graph of the last T is kept (one: a decode step's).
	void head(const float *input, int T, std::vector<float> &logits);

	// A step followed by one of as many tokens (StepIn::again: decode steps, a prompt's chunks of one
	// length) keeps its graphs: the next step's graph in the same place and of the same shape is run
	// again with new inputs, not built and allocated again (graph_cache.h). So does a step whose state keeps
	// graphs of its shape (the step before it was of its length), running those; other steps build
	// theirs each time. What is kept between steps stays within graph_cap bytes (a node's: the plan's
	// graph_cap line, runtime/plan.h).
	size_t graph_cap = GRAPH_CAP;
	GraphStats graph_stats() const;
	// each graph kept: its key and itself (pad-bench's --graphs); the head's, kept apart (null: none built), and its
	// tokens
	void each_kept(const std::function<void(const GraphKey &, const Built &)> &f) const;
	const Built *head_graph(int *T = nullptr) const
	{
		if (T)
			*T = head_T;
		return head_built.get();
	}

private:
	// the metadata of graphs as they are built and the allocator that places every graph (its buffer
	// those not kept), reused from step to step; a step that lets the CPU go mid-graph takes them along (Turn)
	struct Scratch;
	std::unique_ptr<Scratch> scratch;
	std::unique_ptr<GraphCache> cache;
	StepTimes times;		// the step being run (put aside while it waits in an all-reduce)
	std::unique_ptr<Built> head_built;	// head's graph, of head_T tokens, with probes or not
	int head_T = 0;
	bool head_probes = false;
	std::unique_ptr<FileRows> file_rows;	// made when first wanted, if rows is not set
	RowSource &row_source();
	// A step's table rows read ahead, at the step before it (StepIn::next): the state whose next step they are for
	// (State::id), their ids, their bytes as stored, and when the device's storage has them (CpuPad::storage_ahead).
	// That state's next step takes them if they are its rows, waiting for the storage if it has not done yet, and
	// reads its own if not; another state's steps leave them (decode steps of other requests between a prompt's
	// chunks), but one that reads ahead itself, which takes their place. One at a time: a node has one prompt's
	// chunks under way at a time (n_pre 1), so one is all it holds (model/budget.h, scratch_bytes).
	struct Ahead {
		bool got = false;
		uint64_t state = 0;
		StepRows ids;
		std::vector<char> raw[TAB_N];
		uint64_t ready = 0;
	};
	Ahead ahead;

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
	// b's graph of size nodes, its metadata in bytes at mem, built by build for a step of T tokens
	void make(Built &b, void *mem, size_t bytes, size_t size, int T, const Hparams &hp,
		  const std::function<void(Builder &)> &build);
	// graph() while sizing: built once a key (sizing->graphs), in the scratch, and sized
	Built &sized(const GraphKey &k, bool keep, int T, const Hparams &hp, const std::function<void(Builder &)> &build,
		     std::unique_ptr<Built> &once);
	void run(StepRun &s, Built &b, uint64_t t0);
	void give_back(StepRun &s);	// the scratch the step took along, once its graph's outputs are read
};

// Greedy sampling: the token with the largest logit (the first of equal ones, as llama.cpp).
int greedy(const float *logits, int n_vocab);
