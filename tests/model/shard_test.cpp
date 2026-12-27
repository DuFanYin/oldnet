// Tests of what a node holds of the model (model/shard.h): the shares of n_embd.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "device/clock.h"
#include "ggml-cpu.h"
#include "model/costs/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/pad.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"
#include "tests/model/harness.h"

using namespace model;

// The mixes, the FFN's input and the PLE layer's products, where split (Splits), are split by shares of n_embd
// (embd_share): the P shares are n_embd's columns once each, in rank order; a node holds each mix's projection down's
// inputs and its up's rows of its share in every stream, the router's inputs of it, the PLE key's rows of it in every
// stream and the PLE value's rows of it; a mix's all-reduce carries the projection (hc_lr + hc floats), the mixer's
// input all-reduce n_embd floats a token, the FFN's input all-reduce n_embd floats and the logits, the PLE layer's
// n_embd floats and two a stream; a step's all-reduces are numbered in its order. Unsplit, every node holds them whole
// and a layer waits at the mixer's and the experts' all-reduces alone
TEST(embd_share)
{
	Hparams hp{};
	hp.n_embd = 64;
	hp.hc = 4;
	hp.hc_lr = 16;
	hp.n_expert = 8;
	const Splits all{ .mixes = true, .ple = true };
	for (int P : { 1, 2, 4, 8 }) {
		int64_t next = 0;
		std::vector<int> rows((size_t)hp.hc * hp.n_embd, 0), down((size_t)hp.hc * hp.n_embd, 0),
			cols(hp.n_embd, 0);
		for (int rank = 0; rank < P; rank++) {
			const auto [lo, hi] = embd_share(hp, P, rank);
			CHECK(lo == next && hi - lo == hp.n_embd / P);
			next = hi;
			const TensorRanges up = split_ranges(hp, "blk.3.hc_ffn_up.weight", P, all, rank),
					   in = split_ranges(hp, "blk.3.ffn_gate_inp.weight", P, all, rank);
			const TensorRanges dn = split_ranges(hp, "blk.3.hc_ffn_down_inject.weight", P, all, rank);
			const TensorRanges adn = split_ranges(hp, "blk.3.hc_attn_down_inject.weight", P, all, rank),
					   aup = split_ranges(hp, "blk.3.hc_attn_up.weight", P, all, rank);
			const TensorRanges pk = split_ranges(hp, "blk.1.ple_key.weight", P, all, rank),
					   pv = split_ranges(hp, "blk.1.ple_value.weight", P, all, rank),
					   pc = split_ranges(hp, "blk.1.ple_conv1d.weight", P, all, rank);
			CHECK(pc.dim == -1);  // the convolution whole
			// unsplit, each family whole, the other split as asked
			for (const char *n : { "blk.3.hc_ffn_up.weight", "blk.3.ffn_gate_inp.weight",
				     "blk.3.hc_attn_down_inject.weight" })
				CHECK(split_ranges(hp, n, P, { .ple = true }, rank).dim == -1 &&
					split_ranges(hp, n, P, { .mixes = true }, rank).dim ==
						(P == 1 ? -1 : split_ranges(hp, n, P, all, rank).dim));
			for (const char *n : { "blk.1.ple_key.weight", "blk.1.ple_value.weight" })
				CHECK(split_ranges(hp, n, P, { .mixes = true }, rank).dim == -1 &&
					split_ranges(hp, n, P, { .ple = true }, rank).dim == (P == 1 ? -1 : 1));
			if (P == 1) {  // whole
				CHECK(up.dim == -1 && in.dim == -1 && dn.dim == -1 && adn.dim == -1 && aup.dim == -1 &&
					pk.dim == -1 && pv.dim == -1);
				continue;
			}
			CHECK(up.dim == 1 && (int)up.segs.size() == hp.hc && in.dim == 0 && in.segs.size() == 1);
			CHECK(dn.dim == 0 && dn.segs == up.segs && adn.dim == 0 && adn.segs == up.segs);
			CHECK(aup.dim == 1 && aup.segs == up.segs);
			// the PLE key's rows of the share in each stream, its value's of the share
			CHECK(pk.dim == 1 && pk.segs == up.segs && pv.dim == 1 && pv.segs == in.segs);
			for (const auto &[a, b] : dn.segs)
				for (int64_t i = a; i < b; i++)
					down[i]++;
			for (int64_t i = in.segs[0].first; i < in.segs[0].second; i++)
				cols[i]++;
			CHECK(in.segs[0].first == lo && in.segs[0].second == hi);
			for (int st = 0; st < hp.hc; st++) {
				CHECK(up.segs[st].first == st * hp.n_embd + lo &&
					up.segs[st].second == st * hp.n_embd + hi);
				for (int64_t i = up.segs[st].first; i < up.segs[st].second; i++)
					rows[i]++;
			}
		}
		CHECK(next == hp.n_embd);
		for (int v : P > 1 ? rows : std::vector<int>{})
			CHECK(v == 1);
		for (int v : P > 1 ? down : std::vector<int>{})
			CHECK(v == 1);
		for (int v : P > 1 ? cols : std::vector<int>{})
			CHECK(v == 1);
	}
	// a layer's all-reduces (stage_plan.h), both families split, a value's floats and a node's own of them at P 2:
	// a mix's projection down added (hc_lr + hc = 20); the mixer's input put together of the shares (an n_embd / P
	// each); the mixer's partial sums added (n_embd); the FFN's input put together, then the router's logits added
	// (n_expert); the experts' partial sums added; with the PLE layer (layer 1) split, before them its value put
	// together of the shares, then per stream the key's two sums added. A node's partial sum: its own share, then
	// what is added.
	hp.n_layer = 5;
	hp.ple_layers = { 1 };
	const std::vector<AllreduceSpec> layer = { { 0, 20 }, { 32, 0 }, { 0, 64 }, { 0, 20 }, { 32, 8 }, { 0, 64 } };
	std::vector<AllreduceSpec> want = layer;
	want.push_back({ 32, 8 });
	for (int il = 1; il <= 2; il++)
		want.insert(want.end(), layer.begin(), layer.end());
	const StagePlan two = stage_plan(hp, 2, all, 0, 2, false);
	CHECK(alike(two.allreduces, want));
	CHECK(want[1].value(2) == 64 && want[1].partial() == 32 && want[4].value(2) == 72 && want[4].partial() == 40 &&
		want[5].partial() == 64 && want[6].value(2) == 72 && want[6].partial() == 40);
	CHECK(alike(stage_plan(hp, 4, all, 1, 1, false).allreduces.at(0), AllreduceSpec{ 16, 8 }) &&
		stage_plan(hp, 4, all, 1, 1, false).allreduces.at(0).partial() == 24);
	// a step's all-reduces numbered in its order from 0, the head's after the layers': six a layer, the PLE layer's
	// first in its layer with its products split; with P = 1 neither family split (the plan's splits none), two a
	// layer
	CHECK(two.allreduces.size() == 19 && stage_plan(hp, 1, all, 0, 2, false).allreduces.size() == 6 &&
		stage_plan(hp, 1, all, 0, 2, false).splits == Splits{});
	CHECK(stage_plan(hp, 2, all, 1, 1, false).allreduces.size() == 7 &&
		stage_plan(hp, 2, all, 2, 3, false).allreduces.size() == 12);
	// the mixes whole: the mixer's and the experts' partial sums alone a layer (and the PLE layer's first if its
	// products are split)
	const std::vector<AllreduceSpec> whole = { { 0, 64 }, { 0, 64 } };
	std::vector<AllreduceSpec> ple = { { 32, 8 } };
	ple.insert(ple.end(), whole.begin(), whole.end());
	CHECK(alike(stage_plan(hp, 2, {}, 1, 1, false).allreduces, whole) &&
		alike(stage_plan(hp, 2, { .ple = true }, 1, 1, false).allreduces, ple));
	CHECK(stage_plan(hp, 2, {}, 0, 2, false).allreduces.size() == 6 &&
		stage_plan(hp, 2, { .ple = true }, 0, 2, false).allreduces.size() == 7);
	// with the handoff, a stage between two others hands its last layer's experts' all-reduce on (not among its
	// own) and waits for the stage before's first; the last stage hands none on
	const StagePlan mid = stage_plan(hp, 2, all, 1, 1, true), end = stage_plan(hp, 2, all, 2, 4, true);
	CHECK(mid.allreduces.size() == 6 && alike(*mid.handoff, AllreduceSpec{ 0, 64 }) &&
		alike(*mid.handed_in, AllreduceSpec{ 0, 64 }));
	CHECK(end.allreduces.size() == 18 && !end.handoff && end.handed_in);
}
