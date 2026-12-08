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

// One step of T <= UBATCH tokens of one sequence through this node's layers.
struct StepIn {
	const int32_t *tokens = nullptr;	// the T token ids: needed with the embeddings or the PLE layer
	const float *hidden = nullptr;		// [n_embd, hc, T] from the node before; null on the first node
	int T = 0;
	bool all_logits = false;		// last node: logits of every position, else of the last one
	bool skip_head = false;			// a node with the head: no logits (a prompt piece before the last)
};

struct StepOut {
	std::vector<float> hidden;		// [n_embd, hc, T] for the next node, unless the head ran
	std::vector<float> logits;		// [head rows, 1 or T] if this node has the head
	bool left = false;			// the exchange said to leave the step: the state is half
						// written and nothing came out (the sequence is dropped)
};

// A split layer's sync (the design notes, section 3): every node of the layer gives its
// partial result and gets back the sum of all of them, added in rank order 0..P-1, so that it is
// the same on every node. il: the layer; k: 0 after the mixer, 1 after the experts.
// sum returns false if the step is to be left (its sequence starts again: docs/survival.md).
struct Exchange {
	virtual ~Exchange() = default;
	virtual bool sum(int il, int k, std::vector<float> &part) = 0;	// [n_embd, T] in, the sum out
};

// Where the last step's wall time went, in ns. build: building graphs, allocating them, setting
// their inputs, reading results back and the host's work between graphs (with the CPU padded, its
// padding too); compute: computing them; wait: in Exchange::sum. mem, pad: with the CPU padded, the
// time memory bound and the padding (CpuPad), parts of compute and build.
struct StepTimes {
	uint64_t build = 0, compute = 0, wait = 0, mem = 0, pad = 0;
	int graphs = 0;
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
	StepTimes times;		// last step's
	uint64_t state_hash = 0;	// last step with an exchange: a hash of the hidden state it ended with
	std::vector<std::vector<int32_t>> routes;	// last step with an exchange, per layer: the router's experts [n_used, T]

	Runner(Model &m, ggml_backend_t be);
	~Runner();
	Runner(const Runner &) = delete;
	Runner &operator=(const Runner &) = delete;

	// One step. Without an exchange (a node holding whole layers) the step is one graph. With one
	// (split layers: Model::P nodes per layer, any P including 1) every layer is three graphs, the
	// mixer's and the experts' partial results summed through ex (runner.cpp). The head, if this
	// node has rows of it, gives their logits.
	void step(State &st, const StepIn &in, StepOut &out, Exchange *ex = nullptr);

	// A node with only rows of the head: their logits for the last of T positions of the hidden
	// state [n_embd, hc, T] (out.logits).
	void head(const float *hidden, int T, StepOut &out);

	// st is going away: drop the graphs kept for it (they compute on its tensors)
	void forget(const State &st);

	// what the graphs hold beyond the weights and the states, for the node's log
	std::string memory() const;

	// Copies standing by (docs/survival.md, Copies). record: keep what the DeltaNet layers'
	// projections gave in each step. pack: what a copy needs to follow the last step (T tokens
	// from n_past) of st: its tokens, per layer the recorded projections (DeltaNet) or the cache
	// rows the step wrote (attention), the PLE history's new columns. replay: a copy's st follows
	// it: the cache rows written, the DeltaNet recurrence run on the projections (the same ops as
	// the primary's, so the state is the same bit for bit).
	bool record = false;
	void pack(const State &st, int n_past, int T, std::vector<char> &out) const;
	void replay(State &st, const char *data, size_t n, int T);

	std::vector<uint8_t> graph_mem;		// metadata of the graphs built for one step, reused

private:
	// Decode steps (one token) keep their graphs: the next step's graph in the same place and of
	// the same shape is run again with new inputs, not built and allocated again. Larger steps
	// build theirs each time.
	std::unique_ptr<GraphCache> cache;
	// split layers: the values a step carries from one graph to the next (the residual stream and
	// the mixes' weights), in the node's memory, not the host's: for one token, and for the last
	// larger step
	std::unique_ptr<Carry> carry1, carryT;
	std::vector<std::vector<float>> rec_qkv, rec_g, rec_beta;	// record: by layer, the last step's

	Carry &carry(int T);
	Built &graph(const GraphKey &k, bool keep, int T, const Hparams &hp, const std::function<void(Builder &)> &build,
		     std::unique_ptr<Built> &once);
	void run(Built &b, const Inputs &d, bool fresh, uint64_t t0);
};

// Greedy sampling: the token with the largest logit (the first of equal ones, as llama.cpp).
int greedy(const float *logits, int n_vocab);
