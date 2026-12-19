// A stage's step as the Runner walks it (docs/compute.md, Split layers): the stage's layers cut into graphs at their
// all-reduces and at the router's choice, in the order the step runs them, each with the all-reduce after it. Made
// once from the model's hyper-parameters, the nodes a layer (P), what of a layer is split and the stage's layers
// (stage_plan).
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "model/hparams.h"
#include "model/shard.h"

namespace model {

// A layer's subgraphs: PLE, the PLE layer's share (its products split: its value of this node's share of n_embd and
// the key's sums over it); ATTN_MIX, the layer's residual streams (the PLE layer's on them), every stream normed and
// the attention mix's projection down of this node's share; ATTN_IN, the attention's mix of that share (the mixer's
// input, put together of the nodes' shares); MIXER, this node's heads of the mixer; FFN_MIX, the residual combine
// and the FFN mix's projection down, as the attention's; FFN_IN, the FFN's mix of that share (the FFN's input, put
// together as the mixer's) and the router's logits of it; ROUTER, the router's choice of the summed logits (read
// back: the experts of each token); EXPERTS, this node's experts and rows of the shared expert. After the layers,
// LAST: the FFN's combine of the last layer, and the head's input. With the mixes whole (Splits::mixes not, and
// with one node a layer) a layer has no ATTN_MIX and FFN_MIX: ATTN_IN takes the residual streams (as ATTN_MIX would)
// and mixes them whole, FFN_IN the residual combine, and mixes it and takes the router's logits whole; neither has an
// all-reduce after it.
enum class SubgraphKind : uint8_t { ple, attn_mix, attn_in, mixer, ffn_mix, ffn_in, router, experts, last };
// A layer's kinds of subgraphs: a subgraph's graphs are kept at place layer_graphs * il + its kind (graph_cache.h), the
// last subgraph's at layer_graphs * n_layer
constexpr int layer_graphs = (int)SubgraphKind::last;

// An all-reduce of split layers, floats a token: each node's own share of the value (which the value takes as it is,
// in rank order) and what is added. A node's partial sum is its own share, then what is added; the value is the P
// shares in rank order, then the sum of what is added (protocol/reduce.h). The PLE layer's: the value of n_embd put
// together of the nodes' shares, then per stream the key's squares and its products with the query, added (2 hc);
// a mix's projection down: added (hc_lr + hc); the mixer's input: put together; the mixer's and the experts' partial
// sums: added (n_embd); the FFN's input: put together, then the router's logits, added (n_expert).
struct AllreduceSpec {
	int64_t own = 0, added = 0;
	int64_t partial() const { return own + added; }
	int64_t value(int P) const { return (int64_t)P * own + added; }
};

struct Subgraph {
	SubgraphKind kind = SubgraphKind::last;
	int il = 0;				// its layer (LAST: the stage's last)
	int place = 0;				// its graphs' place (graph_cache.h)
	bool opens = false;			// it opens its layer: reads the layer's residual streams (on the stage's
						// first layer the token's embeddings or the stage before's input, else
						// the FFN's combine of the layer before)
	bool ple_inline = false;		// it opens the PLE layer, its products whole: the PLE layer whole in it (it
						// has no PLE subgraph)
	std::optional<AllreduceSpec> ar;	// the all-reduce after it
	uint32_t ar_number = 0;			// ... its number, a step's all-reduces counted in order from 0 (one with
						// none: the next's)
};

struct StagePlan {
	int first = 0, last = -1, P = 1;
	Splits splits;				// what of a layer is split (none with P = 1)
	std::vector<Subgraph> subgraphs;		// in the order a step runs them
	std::vector<AllreduceSpec> allreduces;	// by number: as many as a step waits at (but the head's)
};
// layers [first, last] split over P nodes as sp says
StagePlan stage_plan(const Hparams &hp, int P, const Splits &sp, int first, int last);

}	// namespace model
