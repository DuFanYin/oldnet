// Tests of the table of the model's tensors (model/tensor_table.h), and of the shares made from its rows
// (model/shard.h, split_ranges).
#include "model/tensor_table.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/gguf_model.h"
#include "model/hparams.h"
#include "model/shard.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"

using namespace model;

TEST(tensor_table_has_every_tensor_of_a_model)
{
	const TinyModel tiny;
	GgufModel gguf;
	gguf.open(tiny.path);
	for (const auto &[name, info] : gguf.index.tensors)
		CHECK(find_tensor(name).has_value());
	const std::optional<TensorRow> of_layer = find_tensor("blk.12.indexer.q_proj.weight");
	CHECK(of_layer && of_layer->scope == TensorScope::layer && of_layer->layer == 12 &&
		of_layer->of_layer->layers == TensorLayers::indexed &&
		layer_tensor_name(12, *of_layer->of_layer) == "blk.12.indexer.q_proj.weight");
	CHECK(find_tensor("output.weight")->scope == TensorScope::head_rows &&
		find_tensor("output_hc_up.weight")->scope == TensorScope::head_mix &&
		find_tensor("per_layer_token_embd.weight")->scope == TensorScope::table);
	for (const char *name : { "blk.3.attn_q", "blk.3.no_such.weight", "blk.x.attn_q.weight", "blk.3attn_q.weight",
		     "blk.-3.attn_q.weight", "blk.3", "attn_q.weight", "output_norm.weight" })
		CHECK(!find_tensor(name));
}

// It would be loaded and never used, or not loaded and missed: the model is not the one that this engine computes.
TEST(hparams_refuse_a_model_with_a_tensor_that_the_table_does_not_name)
{
	for (const char *name : { "blk.1.attn_gate.weight", "output_norm.weight" }) {
		const TinyModel tiny(name);
		GgufModel gguf;
		gguf.open(tiny.path);
		Hparams hparams;
		std::string refused;
		try {
			hparams.load(gguf);
		} catch (const std::runtime_error &error) {
			refused = error.what();
		}
		CHECK(refused.contains(name));
	}
}

// The shares of a split tensor are of one size, each of rising segments, and together they are the first indices along
// its dimension with no gap: each index once, but the rows of a KV head, which every node of its query heads holds.
// With one node a stage, or where its family is not split, a tensor is whole.
TEST(tensor_table_rows_divide_a_tensor_among_the_ranks)
{
	Hparams hp{};
	hp.n_embd = 64;
	hp.hc = 4;
	hp.ssm_state = 8;
	hp.ssm_kheads = 8;
	hp.ssm_vheads = 16;
	hp.head_dim = 4;
	hp.n_head = 8;
	hp.n_head_kv = 2;
	hp.n_expert = 16;
	hp.shexp_ff = 64;
	const Splits all{ .mixes = true, .ple = true };
	for (const LayerTensor &row : layer_tensors())
		for (int P : { 2, 4, 8 }) {
			std::vector<int> times_held;
			int64_t share = -1;
			for (int rank = 0; rank < P; rank++) {
				const TensorRanges ranges = split_ranges(hp, row, P, all, rank);
				CHECK((ranges.dim < 0) == (row.split == TensorSplit::whole));
				int64_t size = 0, end = 0;
				for (const auto &[lo, hi] : ranges.segs) {
					CHECK(lo >= end && hi > lo);
					end = hi;
					size += hi - lo;
					if (std::ssize(times_held) < hi)
						times_held.resize(static_cast<size_t>(hi), 0);
					for (int64_t at = lo; at < hi; at++)
						times_held[static_cast<size_t>(at)]++;
				}
				CHECK(share < 0 || size == share);
				share = size;
			}
			const int nodes_an_index = row.split == TensorSplit::kv_rows ? P / hp.n_head_kv : 1;
			for (const int times : times_held)
				CHECK(times == nodes_an_index);
			CHECK(split_ranges(hp, row, 1, all, 0).dim == -1);
			CHECK(row.family == SplitFamily::always || split_ranges(hp, row, P, {}, 0).dim == -1);
		}
}
