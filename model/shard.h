// What a node holds of the model: what it is to hold (ShardSpec: which layers, which rows of the head, its share of
// split layers), what that comes to on a model (ModelShard, made of a ShardSpec by model_shard(), the one place it is
// worked out), the stages' layers (Stages), and the part of each tensor that a node takes (TensorRanges: split_ranges,
// node_ranges; shard_tensors lists them for a shard).
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "model/gguf_model.h"
#include "model/hparams.h"
#include "model/tensor_table.h"

namespace model {

// A part of a tensor: segments [lo, hi) along one dimension, laid one after another (rows of a
// matrix, a range of its input elements, a range of stacked experts). Along dimension 0 the
// segments must start and end on whole quantization blocks.
struct TensorRanges {
	int dim = -1;  // -1: the whole tensor
	std::vector<std::pair<int64_t, int64_t>> segs;
};

// Which weights of a split layer are split besides the mixer's heads and the experts, each at the cost of all-reduces:
// the hyper-connections' mixes and the router (four more a layer), the PLE layer's products (one more). Chosen by
// planning/step_time.h (is_split_faster); none with one node a layer.
struct Splits {
	bool mixes = false, ple = false;
	bool operator==(const Splits &) const = default;
};

// Layers [first, last].
struct LayerSpan {
	int first = 0;
	std::optional<int> last;  // nothing: the model's last layer
};
// Rows [lo, hi) of the output head, a row a token id.
struct RowSpan {
	int64_t lo = 0, hi = 0;
};
// What a node is to hold: layers (layer 0 brings the embeddings, the last layer the head's mix, which makes the head's
// input) and rows of the output head. With P > 1 each of the layers is split over P nodes, and this node holds the
// rank-th share of what is split and all of the rest.
struct ShardSpec {
	std::optional<LayerSpan> layers = LayerSpan{};  // nothing: no layer
	std::optional<RowSpan> head;  // its rows of the head. Nothing: all of them if it has the last layer, else none
	int P = 1, rank = 0;          // split layers: nodes per layer, this node's place among them
	Splits splits;                // ... and what of them is split

	// The whole model on one node.
	static ShardSpec whole() { return {}; }
	// Layers [first, last], and of the head what a node of those layers has when nothing more is said.
	static ShardSpec of_layers(int first, int last)
	{
		ShardSpec spec;
		spec.layers = LayerSpan{ first, last };
		return spec;
	}
	// Rows [lo, hi) of the head, and no layer.
	static ShardSpec of_head_rows(int64_t lo, int64_t hi)
	{
		ShardSpec spec;
		spec.layers.reset();
		spec.head = RowSpan{ lo, hi };
		return spec;
	}
	ShardSpec with_head_rows(int64_t lo, int64_t hi) const
	{
		ShardSpec spec = *this;
		spec.head = RowSpan{ lo, hi };
		return spec;
	}
	ShardSpec without_head_rows() const { return with_head_rows(0, 0); }
	// The rank-th of P nodes that its layers are split over.
	ShardSpec split_over(int nodes, int place, const Splits &what = {}) const
	{
		ShardSpec spec = *this;
		spec.P = nodes;
		spec.rank = place;
		spec.splits = what;
		return spec;
	}
};

// The layers of each of G stages, stage g's being [first[g], first[g + 1]), and what of a layer is split over a stage's
// shards. The planning chooses both (planning/stage.h, divide_layers; planning/step_time.h).
struct Stages {
	std::vector<int> first;  // G + 1: each stage's first layer, then the number of layers
	Splits splits;
	int G() const { return common::narrow<int>(first.size()) - 1; }
	int begin(int g) const { return first[static_cast<size_t>(g)]; }
	int end(int g) const { return first[static_cast<size_t>(g) + 1]; }
	static Stages whole(int n_layer) { return Stages{ { 0, n_layer }, {} }; }
};

// What shard k of stage g holds, in stages of P shards: the stage's layers, of which it is the k-th of P nodes, and the
// head's rows of shard g P + k (head_rows; protocol/base/layout.h numbers the shards so). n_vocab: the head's rows.
ShardSpec shard_spec(const Stages &st, int P, int g, int k, int64_t n_vocab);
// shard q of S's rows of the head: [V q / S, V (q + 1) / S)
std::pair<int64_t, int64_t> head_rows(int S, int q, int64_t n_vocab);

// The part of tensor `name` that the rank-th of P nodes holds: of the head's rows [head_lo, head_hi), of a layer's
// tensor its share (split_ranges), of any other all.
TensorRanges node_ranges(const Hparams &hp, const std::string &name, int P, const Splits &sp, int rank, int64_t head_lo,
	int64_t head_hi);

// What a node of a ShardSpec holds of a model, as model_shard() works it out.
struct ModelShard {
	int first = 0, last = -1;          // its layers (none if first > last)
	int64_t head_lo = 0, head_hi = 0;  // its rows of the output head (none if equal)
	bool has_embd = false;             // layer 0: it reads the token embeddings' rows
	bool has_head = false;             // rows of the head
	bool has_head_mix = false;         // the head's mix (with the last layer): it makes the head's input
	int P = 1, rank = 0;               // split layers: nodes a layer, its place among them
	Splits splits;                     // ... what of them is split (none with P = 1)
	int e_lo = 0, n_exp = 0;           // its routed experts: [e_lo, e_lo + n_exp)
	int64_t embd_lo = 0;               // its share of n_embd: [embd_lo, embd_lo + n_embd / P) (embd_share)
	ShardHparams shard_hparams;        // the hyper-parameters with its share of the heads (Hparams::share): the
					   // layers' graphs and the KV cache are made by them
	bool has_layers() const { return first <= last; }
};
// Throws unless spec is a node's part of a model of hp.
ModelShard model_shard(const Hparams &hp, const ShardSpec &spec);

// The rank-th of P nodes' share of a layer's tensor when layers are split so (whole: dim -1): as its row of the tensor
// table says (TensorSplit), the one place where a share is made into ranges. By name: a name that is no layer's
// tensor is whole.
TensorRanges split_ranges(const Hparams &hp, const LayerTensor &row, int P, const Splits &sp, int rank);
TensorRanges split_ranges(const Hparams &hp, const std::string &name, int P, const Splits &sp, int rank);
// The rank-th of P nodes' share of the residual stream's n_embd, [first, end): with the mixes split, of the mixer's
// and the FFN's mixed inputs, the mixes' rows up and projections' inputs and the router's inputs it holds
// (split_ranges) and computes (model/step/subgraph.cpp); with the PLE layer's products split, their rows
std::pair<int64_t, int64_t> embd_share(const Hparams &hp, int P, int rank);

// A tensor that a node holds: its part, and what its row of the tensor table says of placing it.
struct HeldTensor {
	TensorRanges ranges;
	bool is_repackable = false;  // ggml is asked whether its CPU repacks it
	bool is_routed = false;      // a stack that mul_mat_id takes matrices of
};
using HeldTensors = std::map<std::string, HeldTensor>;  // by name
// The tensors of the model's files that a node holding shard h holds, as a load reads them (weights.h): its layers',
// with the last layer the head's mix, and its rows of the head.
HeldTensors shard_tensors(const Hparams &hp, const ModelShard &h, const TensorIndex &index);

}  // namespace model
