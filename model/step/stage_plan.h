// A stage's step as the Runner walks it: the stage's layers cut into graphs at their
// all-reduces and at the router's choice, in the order the step runs them, each with the all-reduce after it. Made
// once from the model's hyper-parameters, the nodes a layer (P), what of a layer is split and the stage's layers
// (stage_plan).
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "model/hparams.h"
#include "model/shard.h"

namespace model {

// A layer's subgraphs, in the order a step runs them. With the mixes whole (Splits::mixes false) a layer has no
// attn_mix and ffn_mix: attn_in and ffn_in take the residual streams and mix them whole, with no all-reduce after them.
// Only the last layer of a stage with a handoff keeps its ffn_mix then, for the stage output is made there.
enum class SubgraphKind : uint8_t {
	ple,       // the PLE layer's products on this node's share of n_embd (Splits::ple)
	attn_mix,  // the residual streams normed, and the attention mix's projection down of this node's share
	attn_in,   // the attention's mix of this node's share: the mixer's input
	mixer,     // this node's heads of the mixer
	ffn_mix,   // the residual combine, then as attn_mix for the FFN
	ffn_in,    // the FFN's mix of this node's share, and the router's logits of it
	router,    // the router's choice of the summed logits, read back: the experts of each token
	experts,   // this node's experts, and its rows of the shared expert
	last       // after the layers, unless the stage hands off: the last layer's FFN combine, and the head's input
};
// A layer's kinds of subgraphs: a subgraph's graphs are kept at place layer_graphs * il + its kind (graph_cache.h), the
// last subgraph's at layer_graphs * n_layer
constexpr int layer_graphs = std::to_underlying(SubgraphKind::last);

// The bytes of so many floats.
constexpr size_t float_bytes(int64_t count) { return static_cast<size_t>(count) * sizeof(float); }

// An all-reduce of split layers, floats a token. A node's partial sum is its own share of the value, then what is
// added; the value is the P shares in rank order, then the sum of what is added (protocol/base/reduce.h).
struct AllreduceSpec {
	int64_t own = 0, added = 0;
	int64_t partial_sum() const { return own + added; }
	int64_t sum(int P) const { return P * own + added; }
};

// How the floats of an all-reduce of a step of token_count tokens over P nodes lie. A partial sum: the node's own share
// of every token, then what is added of every token. The value: the P shares rank by rank, then the sum of what is
// added. The graphs read the shares token by token (put_token_by_token).
struct SumFormat {
	AllreduceSpec per_token;
	int P = 1, token_count = 1;
	int64_t own_floats() const { return per_token.own * token_count; }
	int64_t added_floats() const { return per_token.added * token_count; }
	int64_t partial_sum_floats() const { return own_floats() + added_floats(); }
	int64_t value_floats() const { return per_token.sum(P) * token_count; }
	int64_t added_begin() const { return shares_per_token() * token_count; }  // in the value
	int64_t shares_per_token() const { return P * per_token.own; }            // the P shares of one token
	// A node's own share becomes its partial sum: what is added goes after it.
	static void append_added(std::vector<float> &own_share, const std::vector<float> &added)
	{
		own_share.insert(own_share.end(), added.begin(), added.end());
	}
	// The value's shares from rank by rank to token by token, in place. shares: for the copy, kept for its
	// capacity.
	void put_token_by_token(std::vector<float> &value, std::vector<float> &shares) const;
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
	// With several nodes a layer, a stage before the last does not wait for its last all-reduce, the experts' of
	// its last layer: its partial sums go to the next stage, which adds them, the same bits, and makes that layer's
	// FFN combine as its first layer opens. handoff: the one that this stage hands off. incoming_handoff: the stage
	// before's.
	std::optional<AllreduceSpec> handoff, incoming_handoff;
	// its first layer is the model's: it opens on the tokens' embeddings, not on a stage before's output
	bool reads_embeddings() const { return first == 0; }
};
// A stage's output but the sum of its last all-reduce, floats a token: the residual streams, then with several nodes a
// layer the FFN's inject (Subgraph::gives_stage_output); with one node a layer the hidden state alone, the combine
// made. Of a step's tokens the streams of every token come first [n_embd, hc, T], then the injects [hc, T] (from
// inject_begin).
struct StageOutputFormat {
	int64_t streams = 0, inject = 0;
	int64_t floats() const { return streams + inject; }
	int64_t inject_begin(int token_count) const { return streams * token_count; }
	static void append_inject(std::vector<float> &streams, const std::vector<float> &inject)
	{
		streams.insert(streams.end(), inject.begin(), inject.end());
	}
};
inline StageOutputFormat stage_output_format(const UnsplitHparams &hp, int P)
{
	return { int64_t{ hp.n_embd } * hp.hc, P > 1 ? hp.hc : 0 };
}
inline int64_t stage_output_floats(const UnsplitHparams &hp, int P) { return stage_output_format(hp, P).floats(); }
// What a stage takes from the one before it and gives to the one after it. handoff: with P > 1, a stage after the first
// waits for the handoff of the stage before, and a stage before the last hands off its last all-reduce.
enum class StageEnds : uint8_t { handoff, whole_hidden_state };
// layers [first, last] split over P nodes as sp says
StagePlan stage_plan(const UnsplitHparams &hp, int P, const Splits &sp, int first, int last, StageEnds ends);

}  // namespace model
