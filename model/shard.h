// What a node holds of the model: what it is to hold (ShardSpec: which layers, which rows of the head, its share of
// split layers), what that comes to on a model (ModelShard, made of a ShardSpec by model_shard(), the one place it is
// worked out), the stages' layers (Stages), and the ranges of the tensors a node's part takes (split_ranges,
// node_ranges).
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "model/hparams.h"
#include "model/weights.h"

namespace model {

// Which weights of a split layer are split besides the mixer's heads and the experts, each family at the cost of
// all-reduces: the hyper-connections' mixes and the router (four all-reduces a layer
// more), the PLE layer's products (one more). Each node holds the rest whole and computes it in full. Chosen by
// model/costs/splits.h (choose_splits); none with one node a layer.
struct Splits {
	bool mixes = false, ple = false;
	bool operator==(const Splits &) const = default;
};

// What a node holds: a range of layers (layer 0 brings the embeddings) and a range of rows of the
// output head (token ids); with the last layer, the head's mix, which makes the head's input (the last
// position's residual streams mixed and normed) that every node's rows take. The defaults are the whole
// model. With P > 1 every layer of the range is split over P nodes and
// this node is the rank-th of them: it holds its share of the heads, experts and shared expert, and of the
// families splits says, and all of the rest.
struct ShardSpec {
	int first = 0, last = -1;           // layers; last -1: through the last layer; first -1: none
	int64_t head_lo = 0, head_hi = -1;  // output rows [lo, hi); hi -1: all of them if the node
					    // has the last layer, else none
	int P = 1, rank = 0;  // split layers: nodes per layer, this node's place among them
	Splits splits;        // ... and what of them is split
};

// The layers of each of G stages: stage g holds [first[g], first[g + 1]); and what of a layer split over a stage's
// shards is split. How they are divided is the planning's (planning/stage.h, divide_layers: by a node's memory and the
// network), what is split model/costs/splits.h's; the reference (experiments/llama/model_check) is one stage.
struct Stages {
	std::vector<int> first;  // G + 1: each stage's first layer, then the number of layers
	Splits splits;
	int G() const { return (int)first.size() - 1; }
	int begin(int g) const { return first[g]; }
	int end(int g) const { return first[g + 1]; }
	static Stages whole(int n_layer) { return Stages{ { 0, n_layer }, {} }; }
};

// What shard (g, k) of stages of P shards holds of a model of n_vocab rows of the head: stage g's
// layers, split over the stage's P shards as st says, rank k the k-th, and its rows of the head, every shard's
// share: of the G P shards the (g P + k)-th (head_rows; the protocol's shard number, protocol/base/layout.h)
ShardSpec shard_spec(const Stages &st, int P, int g, int k, int64_t n_vocab);
// shard q of S's rows of the head: [V q / S, V (q + 1) / S)
std::pair<int64_t, int64_t> head_rows(int S, int q, int64_t n_vocab);
// may weight `name` go to CPU_REPACK (Model::load's WeightSpec::repackable): the matrices of matrix
// products, not the conv kernels (reshaped in the graph)
bool weight_repackable(const std::string &name);

// The part of tensor `name` that rank `rank` of P nodes split so holds, the head's rows [head_lo, head_hi) of
// output.weight (Model::load's, and what model/costs/layer_costs.h counts)
TensorRanges node_ranges(const Hparams &hp, const std::string &name, int P, const Splits &sp, int rank, int64_t head_lo,
	int64_t head_hi);

// A model shard's key, as model_shard() works it out of a ShardSpec: what a state of its layers is made by
// (KvCache::init)
struct ShardKey {
	int first = 0, last = -1, P = 1, rank = 0;
	bool operator==(const ShardKey &o) const
	{
		return first == o.first && last == o.last && P == o.P && rank == o.rank;
	}
};
struct ModelShard {
	int first = 0, last = -1;          // its layers (none if first > last)
	int64_t head_lo = 0, head_hi = 0;  // its rows of the output head (none if equal)
	bool has_embd = false;             // layer 0: it reads the token embeddings' rows
	bool has_head = false;             // rows of the head
	bool has_head_mix = false;         // the head's mix (with the last layer): it makes the head's input
	int P = 1, rank = 0;               // split layers: nodes a layer, its place among them
	Splits splits;                     // ... what of them is split (none with P = 1)
	bool handoff = true;               // with P > 1, its stage's ends go by the handoff (StagePlan::handoff,
					   // handed_in); off, its layers run alone, the hidden state whole in and
					   // out (model-check's layer by layer)
	int64_t e_lo = 0, n_exp = 0;       // its routed experts: [e_lo, e_lo + n_exp)
	int64_t embd_lo = 0;               // its share of n_embd: [embd_lo, embd_lo + n_embd / P) (embd_share)
	Hparams shard_hparams;             // the hyper-parameters with its share of the heads (Hparams::share; the
					   // model's unless split): the layer graphs and the state use them; the
					   // router sees all experts
	bool has_layers() const { return first <= last; }
	ShardKey key() const { return { first, last, P, rank }; }
};
// what a node of spec holds of a model of hp (checked: dies unless it is a node's part)
ModelShard model_shard(const Hparams &hp, const ShardSpec &spec);

// The rank-th of P nodes' share of a layer tensor when layers are split so (whole: dim -1).
TensorRanges split_ranges(const Hparams &hp, const std::string &name, int P, const Splits &sp, int rank);
// The rank-th of P nodes' share of the residual stream's n_embd, [first, end): with the mixes split, of the mixer's
// and the FFN's mixed inputs, the mixes' rows up and projections' inputs and the router's inputs it holds
// (split_ranges) and computes (model/step/subgraph.cpp); with the PLE layer's products split, their rows
std::pair<int64_t, int64_t> embd_share(const Hparams &hp, int P, int rank);

// The weights a node holding shard h holds and how, as Model::load reads them (Weights::placed: where each goes)
WeightSpec shard_weight_spec(const Hparams &hp, const ModelShard &h, bool private_mem);

}  // namespace model
