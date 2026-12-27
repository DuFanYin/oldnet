// Tests of what a node holds of the model (model/shard.h): the shares of n_embd.
#include "model/shard.h"

#include <cstdint>
#include <vector>

#include "model/hparams.h"
#include "model/weights.h"
#include "tests/check.h"

using namespace model;

// A split family's tensors (Splits) are split by shares of n_embd, which are its columns once each, in the order of the
// ranks. A node holds its share's rows and inputs in every stream. Unsplit, every node holds a family whole.
TEST(shard_splits_the_tensors_by_shares_of_the_embedding)
{
	Hparams hp{};
	hp.n_embd = 64;
	hp.hc = 4;
	hp.hc_lr = 16;
	hp.n_expert = 8;
	const Splits all{ .mixes = true, .ple = true };
	for (int P : { 1, 2, 4, 8 }) {
		int64_t next = 0;
		std::vector<int> rows((size_t)hp.hc * hp.n_embd, 0), inputs((size_t)hp.hc * hp.n_embd, 0),
			columns(hp.n_embd, 0);
		for (int rank = 0; rank < P; rank++) {
			const auto [first, end] = embd_share(hp, P, rank);
			CHECK(first == next && end - first == hp.n_embd / P);
			next = end;
			const TensorRanges ffn_up = split_ranges(hp, "blk.3.hc_ffn_up.weight", P, all, rank),
					   router_input = split_ranges(hp, "blk.3.ffn_gate_inp.weight", P, all, rank);
			const TensorRanges ffn_down = split_ranges(hp, "blk.3.hc_ffn_down_inject.weight", P, all, rank);
			const TensorRanges attention_down =
						   split_ranges(hp, "blk.3.hc_attn_down_inject.weight", P, all, rank),
					   attention_up = split_ranges(hp, "blk.3.hc_attn_up.weight", P, all, rank);
			const TensorRanges ple_key = split_ranges(hp, "blk.1.ple_key.weight", P, all, rank),
					   ple_value = split_ranges(hp, "blk.1.ple_value.weight", P, all, rank),
					   ple_convolution = split_ranges(hp, "blk.1.ple_conv1d.weight", P, all, rank);
			CHECK(ple_convolution.dim == -1);
			// One family split, the other whole.
			for (const char *name : { "blk.3.hc_ffn_up.weight", "blk.3.ffn_gate_inp.weight",
				     "blk.3.hc_attn_down_inject.weight" })
				CHECK(split_ranges(hp, name, P, { .ple = true }, rank).dim == -1 &&
					split_ranges(hp, name, P, { .mixes = true }, rank).dim ==
						(P == 1 ? -1 : split_ranges(hp, name, P, all, rank).dim));
			for (const char *name : { "blk.1.ple_key.weight", "blk.1.ple_value.weight" })
				CHECK(split_ranges(hp, name, P, { .mixes = true }, rank).dim == -1 &&
					split_ranges(hp, name, P, { .ple = true }, rank).dim == (P == 1 ? -1 : 1));
			if (P == 1) {
				CHECK(ffn_up.dim == -1 && router_input.dim == -1 && ffn_down.dim == -1 &&
					attention_down.dim == -1 && attention_up.dim == -1 && ple_key.dim == -1 &&
					ple_value.dim == -1);
				continue;
			}
			CHECK(ffn_up.dim == 1 && (int)ffn_up.segs.size() == hp.hc && router_input.dim == 0 &&
				router_input.segs.size() == 1);
			CHECK(ffn_down.dim == 0 && ffn_down.segs == ffn_up.segs && attention_down.dim == 0 &&
				attention_down.segs == ffn_up.segs);
			CHECK(attention_up.dim == 1 && attention_up.segs == ffn_up.segs);
			CHECK(ple_key.dim == 1 && ple_key.segs == ffn_up.segs && ple_value.dim == 1 &&
				ple_value.segs == router_input.segs);
			for (const auto &[a, b] : ffn_down.segs)
				for (int64_t i = a; i < b; i++)
					inputs[i]++;
			for (int64_t i = router_input.segs[0].first; i < router_input.segs[0].second; i++)
				columns[i]++;
			CHECK(router_input.segs[0].first == first && router_input.segs[0].second == end);
			for (int stream = 0; stream < hp.hc; stream++) {
				CHECK(ffn_up.segs[stream].first == stream * hp.n_embd + first &&
					ffn_up.segs[stream].second == stream * hp.n_embd + end);
				for (int64_t i = ffn_up.segs[stream].first; i < ffn_up.segs[stream].second; i++)
					rows[i]++;
			}
		}
		CHECK(next == hp.n_embd);
		for (int count : P > 1 ? rows : std::vector<int>{})
			CHECK(count == 1);
		for (int count : P > 1 ? inputs : std::vector<int>{})
			CHECK(count == 1);
		for (int count : P > 1 ? columns : std::vector<int>{})
			CHECK(count == 1);
	}
}
