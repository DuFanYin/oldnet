// A stage's step as the Runner walks it: the stage's layers cut into graphs at their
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

// A layer's subgraphs: ple, the PLE layer's share (its products split: its value of this node's share of n_embd and
// the key's sums over it); attn_mix, the layer's residual streams (the PLE layer's on them), every stream normed and
// the attention mix's projection down of this node's share; attn_in, the attention's mix of that share (the mixer's
// input, put together of the nodes' shares); mixer, this node's heads of the mixer; ffn_mix, the residual combine
// and the FFN mix's projection down, as the attention's; ffn_in, the FFN's mix of that share (the FFN's input, put
// together as the mixer's) and the router's logits of it; router, the router's choice of the summed logits (read
// back: the experts of each token); experts, this node's experts and rows of the shared expert. After the layers,
// `last`: the FFN's combine of the last layer, and the head's input. With the mixes whole (Splits::mixes not, and
// with one node a layer) a layer has no attn_mix and ffn_mix: attn_in takes the residual streams (as attn_mix would)
// and mixes them whole, ffn_in the residual combine, and mixes it and takes the router's logits whole; neither has an
// all-reduce after it. But the last layer of a stage with a handoff has its ffn_mix, the projection down whole, with no
// all-reduce after it either: the stage output is made there.
//
// With several nodes a layer, a stage before the last hands off its last all-reduce, the experts' of its last layer
// (StagePlan::handoff): the stage needs not its sum (its KV cache is written by then), so its partial sums go to the
// next stage, which adds them and makes the FFN's combine of that layer as its first layer opens (incoming_handoff).
// The stage gives as its output the rest of what the combine takes, the residual streams and the FFN's inject of its
// last layer, as soon as it has them (gives_stage_output): the inject is of the projection down, so from that layer's
// ffn_mix, or with the mixes split from its ffn_in, after the projection's all-reduce. The rest of the layer is
// computed while they go out; the stage has no `last`. The sum is the same bits wherever it is added (the same partial
// sums, in rank order), and so is the combine.
enum class SubgraphKind : uint8_t { ple, attn_mix, attn_in, mixer, ffn_mix, ffn_in, router, experts, last };
// A layer's kinds of subgraphs: a subgraph's graphs are kept at place layer_graphs * il + its kind (graph_cache.h), the
// last subgraph's at layer_graphs * n_layer
constexpr int layer_graphs = (int)SubgraphKind::last;

// An all-reduce of split layers, floats a token: each node's own share of the value (which the value takes as it is,
// in rank order) and what is added. A node's partial sum is its own share, then what is added; the value is the P
// shares in rank order, then the sum of what is added (protocol/base/reduce.h). The PLE layer's: the value of n_embd
// put together of the nodes' shares, then per stream the key's squares and its products with the query, added (2 hc);
// a mix's projection down: added (hc_lr + hc); the mixer's input: put together; the mixer's and the experts' partial
// sums: added (n_embd); the FFN's input: put together, then the router's logits, added (n_expert).
struct AllreduceSpec {
	int64_t own = 0, added = 0;
	int64_t partial_sum() const { return own + added; }
	int64_t sum(int P) const { return (int64_t)P * own + added; }
};

struct Subgraph {
	SubgraphKind kind = SubgraphKind::last;
	int il = 0;               // its layer (`last`: the stage's last)
	int place = 0;            // its graphs' place (graph_cache.h)
	bool opens = false;       // it opens its layer: reads the layer's residual streams (on the stage's
				  // first layer the token's embeddings or the stage before's input, else
				  // the FFN's combine of the layer before)
	bool ple_inline = false;  // it opens the PLE layer, its products whole: the PLE layer whole in it (it
				  // has no ple subgraph)
	std::optional<AllreduceSpec> allreduce;  // the all-reduce after it
	uint32_t allreduce_number = 0;  // ... its number, a step's all-reduces counted in order from 0 (one with
					// none: the next's)
	bool is_handoff = false;        // its partial sum goes to the next stage, which adds it (StagePlan::handoff):
					// not waited for, and the step ends with it
	bool gives_stage_output =
		false;           // it gives the stage output but that sum: the residual streams
				 // [n_embd, hc, T], then the FFN's inject [hc, T], its graph's last two outputs
	bool projected = false;  // attn_in, ffn_in: the mix's projection down is made before it (its layer's
				 // attn_mix, ffn_mix), and it reads it
};

struct StagePlan {
	int first = 0, last = -1, P = 1;
	Splits splits;                          // what of a layer is split (none with P = 1)
	std::vector<Subgraph> subgraphs;        // in the order a step runs them
	std::vector<AllreduceSpec> allreduces;  // by number: as many as a step waits at (but the head's, and the
						// stage before's it waits at first: incoming_handoff)
	// with several nodes a layer: the all-reduce a stage before the last hands off (the experts' of its last
	// layer), and the one a stage after the first waits at first, the stage before's
	std::optional<AllreduceSpec> handoff, incoming_handoff;
};
// A stage's output but the sum of its last all-reduce, floats a token: the residual streams, then the FFN's inject
// (Subgraph::gives_stage_output); with one node a layer, the hidden state, the combine made
inline int64_t stage_output_floats(const Hparams &hp, int P)
{
	return (int64_t)hp.n_embd * hp.hc + (P > 1 ? hp.hc : 0);
}
// layers [first, last] split over P nodes as sp says; handoff: its ends go by the handoff (with P > 1, a stage after
// the first waits for the stage before's, a stage before the last hands off its last all-reduce), else the hidden state
// whole in and out
StagePlan stage_plan(const Hparams &hp, int P, const Splits &sp, int first, int last, bool handoff);

}  // namespace model
