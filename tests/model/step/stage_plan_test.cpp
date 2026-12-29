// Tests of a stage's plan (model/step/stage_plan.h).
#include "model/step/stage_plan.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "model/hparams.h"
#include "model/shard.h"
#include "tests/check.h"

using namespace model;

static bool alike(const AllreduceSpec &a, const AllreduceSpec &b) { return a.own == b.own && a.added == b.added; }

static bool alike(const std::vector<AllreduceSpec> &a, const std::vector<AllreduceSpec> &b)
{
	return std::equal(a.begin(), a.end(), b.begin(), b.end(),
		[](const AllreduceSpec &x, const AllreduceSpec &y) { return alike(x, y); });
}

// Of every range of a model's layers, on 1 to 16 nodes, split in each way, with the handoff and without: the subgraphs
// come in a step's order, each at a place that rises, and the all-reduces are numbered from 0 in that order. A stage
// with a handoff has no last subgraph: its last layer's experts hand off their all-reduce, and the subgraph before
// gives the rest.
TEST(stage_plan_orders_the_subgraphs_of_every_range_and_split)
{
	Hparams hp{};
	hp.n_layer = 40;
	hp.n_embd = 2048;
	hp.hc = 4;
	hp.hc_lr = 24;
	hp.n_expert = 256;
	hp.ple_layers = { 1 };
	using Kind = SubgraphKind;
	const AllreduceSpec experts{ 0, hp.n_embd };
	for (const StageEnds ends : { StageEnds::whole_hidden_state, StageEnds::handoff })
		for (int P : { 1, 2, 4, 8, 16 })
			for (const Splits splits : { Splits{}, Splits{ .mixes = true }, Splits{ .ple = true },
				     Splits{ .mixes = true, .ple = true } })
				for (int first = 0; first < hp.n_layer; first++)
					for (int last = first; last < hp.n_layer; last++) {
						const StagePlan plan = stage_plan(hp, P, splits, first, last, ends);
						const Splits used_splits = P > 1 ? splits : Splits{};
						const bool goes_by_handoff = ends == StageEnds::handoff && P > 1;
						const bool has_handoff = goes_by_handoff && last < hp.n_layer - 1;
						CHECK(plan.handoff.has_value() == has_handoff &&
							(!has_handoff || alike(*plan.handoff, experts)));
						CHECK(plan.incoming_handoff.has_value() ==
								(goes_by_handoff && first > 0) &&
							(!plan.incoming_handoff ||
								alike(*plan.incoming_handoff, experts)));
						CHECK(plan.first == first && plan.last == last && plan.P == P &&
							plan.splits == used_splits);
						std::vector<Kind> want;
						std::vector<int> layers;
						for (int il = first; il <= last; il++) {
							std::vector<Kind> kinds;
							if (used_splits.ple && hp.is_ple(il))
								kinds.push_back(Kind::ple);
							if (used_splits.mixes)
								kinds.insert(kinds.end(),
									{ Kind::attn_mix, Kind::attn_in, Kind::mixer,
										Kind::ffn_mix, Kind::ffn_in });
							else if (has_handoff && il == last)
								kinds.insert(kinds.end(),
									{ Kind::attn_in, Kind::mixer, Kind::ffn_mix,
										Kind::ffn_in });
							else
								kinds.insert(kinds.end(),
									{ Kind::attn_in, Kind::mixer, Kind::ffn_in });
							kinds.insert(kinds.end(), { Kind::router, Kind::experts });
							want.insert(want.end(), kinds.begin(), kinds.end());
							layers.insert(layers.end(), kinds.size(), il);
						}
						if (!has_handoff) {
							want.push_back(Kind::last);
							layers.push_back(last);
						}
						CHECK(plan.subgraphs.size() == want.size());
						if (plan.subgraphs.size() != want.size())
							continue;
						uint32_t number = 0;
						for (size_t i = 0; i < want.size(); i++) {
							const Subgraph &subgraph = plan.subgraphs[i];
							CHECK(subgraph.kind == want[i] && subgraph.il == layers[i]);
							CHECK(subgraph.place ==
								(subgraph.kind == Kind::last
										? layer_graphs * hp.n_layer
										: layer_graphs * subgraph.il +
											std::to_underlying(
												subgraph.kind)));
							CHECK(i == 0 || subgraph.place > plan.subgraphs[i - 1].place);
							CHECK(subgraph.opens ==
								(subgraph.kind != Kind::last &&
									(i == 0 ||
										plan.subgraphs[i - 1].il !=
											subgraph.il)));
							CHECK(subgraph.ple_inline ==
								(subgraph.opens && subgraph.kind != Kind::ple &&
									hp.is_ple(subgraph.il)));
							const bool is_mix_input = subgraph.kind == Kind::attn_in ||
								subgraph.kind == Kind::ffn_in;
							const bool is_mix = subgraph.kind == Kind::attn_mix ||
								subgraph.kind == Kind::ffn_mix;
							CHECK(subgraph.is_handoff ==
								(has_handoff && subgraph.kind == Kind::experts &&
									subgraph.il == last));
							CHECK(subgraph.gives_stage_output ==
								(has_handoff &&
									subgraph.kind ==
										(used_splits.mixes ? Kind::ffn_in
												   : Kind::ffn_mix) &&
									subgraph.il == last));
							CHECK(subgraph.projected ==
								(is_mix_input && i > 0 &&
									plan.subgraphs[i - 1].kind ==
										(subgraph.kind == Kind::attn_in
												? Kind::attn_mix
												: Kind::ffn_mix)));
							CHECK(!used_splits.mixes || !is_mix_input ||
								subgraph.projected);
							CHECK(subgraph.allreduce.has_value() ==
								(subgraph.kind != Kind::router &&
									subgraph.kind != Kind::last &&
									!subgraph.is_handoff &&
									(used_splits.mixes ||
										(!is_mix_input && !is_mix))));
							CHECK(subgraph.allreduce_number == number);
							if (subgraph.allreduce) {
								CHECK(alike(plan.allreduces.at(number),
									*subgraph.allreduce));
								number++;
							}
							if ((subgraph.kind == Kind::attn_mix && !subgraph.opens) ||
								(subgraph.kind == Kind::attn_in && !used_splits.mixes &&
									!subgraph.opens) ||
								(is_mix_input && used_splits.mixes)) {
								const Subgraph &before = plan.subgraphs.at(i - 1);
								CHECK(before.allreduce &&
									before.allreduce_number + 1 ==
										(subgraph.allreduce
												? subgraph.allreduce_number
												: number));
							}
						}
						CHECK(plan.allreduces.size() == number);
					}
}

// The floats a token of each all-reduce, in the step's order: a node's own of a value that is put together of shares,
// and what is added over the nodes.
TEST(stage_plan_gives_each_allreduce_its_floats)
{
	Hparams hp{};
	hp.n_embd = 64;
	hp.hc = 4;
	hp.hc_lr = 16;
	hp.n_expert = 8;
	hp.n_layer = 5;
	hp.ple_layers = { 1 };
	const Splits all{ .mixes = true, .ple = true };
	// The attention's mix, its input, the mixer, the FFN's mix, its input with the router's logits, the experts.
	const std::vector<AllreduceSpec> layer = { { 0, 20 }, { 32, 0 }, { 0, 64 }, { 0, 20 }, { 32, 8 }, { 0, 64 } };
	std::vector<AllreduceSpec> want = layer;
	want.push_back({ 32, 8 });  // the PLE layer's value, and its key's two sums a stream
	for (int il = 1; il <= 2; il++)
		want.insert(want.end(), layer.begin(), layer.end());
	const StagePlan two = stage_plan(hp, 2, all, 0, 2, StageEnds::whole_hidden_state);
	CHECK(alike(two.allreduces, want));
	CHECK(want[1].sum(2) == 64 && want[1].partial_sum() == 32 && want[4].sum(2) == 72 &&
		want[4].partial_sum() == 40 && want[5].partial_sum() == 64 && want[6].sum(2) == 72 &&
		want[6].partial_sum() == 40);
	CHECK(alike(stage_plan(hp, 4, all, 1, 1, StageEnds::whole_hidden_state).allreduces.at(0),
		      AllreduceSpec{ 16, 8 }) &&
		stage_plan(hp, 4, all, 1, 1, StageEnds::whole_hidden_state).allreduces.at(0).partial_sum() == 24);
	// The PLE layer has one more. With one node a stage nothing is split.
	CHECK(two.allreduces.size() == 19 &&
		stage_plan(hp, 1, all, 0, 2, StageEnds::whole_hidden_state).allreduces.size() == 6 &&
		stage_plan(hp, 1, all, 0, 2, StageEnds::whole_hidden_state).splits == Splits{});
	CHECK(stage_plan(hp, 2, all, 1, 1, StageEnds::whole_hidden_state).allreduces.size() == 7 &&
		stage_plan(hp, 2, all, 2, 3, StageEnds::whole_hidden_state).allreduces.size() == 12);
	// With the mixes whole a layer adds up the mixer's and the experts' partial sums alone.
	const std::vector<AllreduceSpec> whole = { { 0, 64 }, { 0, 64 } };
	std::vector<AllreduceSpec> ple = { { 32, 8 } };
	ple.insert(ple.end(), whole.begin(), whole.end());
	CHECK(alike(stage_plan(hp, 2, {}, 1, 1, StageEnds::whole_hidden_state).allreduces, whole) &&
		alike(stage_plan(hp, 2, { .ple = true }, 1, 1, StageEnds::whole_hidden_state).allreduces, ple));
	CHECK(stage_plan(hp, 2, {}, 0, 2, StageEnds::whole_hidden_state).allreduces.size() == 6 &&
		stage_plan(hp, 2, { .ple = true }, 0, 2, StageEnds::whole_hidden_state).allreduces.size() == 7);
	// The handoff is not among the step's own.
	const StagePlan middle = stage_plan(hp, 2, all, 1, 1, StageEnds::handoff),
			last = stage_plan(hp, 2, all, 2, 4, StageEnds::handoff);
	CHECK(middle.allreduces.size() == 6 && alike(*middle.handoff, AllreduceSpec{ 0, 64 }) &&
		alike(*middle.incoming_handoff, AllreduceSpec{ 0, 64 }));
	CHECK(last.allreduces.size() == 18 && !last.handoff && last.incoming_handoff);
}

// Where the floats of a sum lie: a value's shares come rank by rank and are read token by token, what is added after
// them.
TEST(sum_format_says_where_the_floats_of_a_sum_lie)
{
	// a share of 2 floats and 3 added a token, 2 nodes, 3 tokens
	const SumFormat format{ AllreduceSpec{ 2, 3 }, 2, 3 };
	CHECK(format.own_floats() == 6 && format.added_floats() == 9 && format.partial_sum_floats() == 15);
	CHECK(format.value_floats() == 21 && format.added_begin() == 12 && format.shares_per_token() == 4);
	// the value as it comes; a share's float says where it is from: 100 rank + 10 token + place
	std::vector<float> value, shares;
	for (int rank = 0; rank < 2; rank++)
		for (int token = 0; token < 3; token++)
			for (int place = 0; place < 2; place++)
				value.push_back(static_cast<float>(100 * rank + 10 * token + place));
	for (int i = 0; i < 9; i++)
		value.push_back(static_cast<float>(-1 - i));
	format.put_token_by_token(value, shares);
	const std::vector<float> by_token = { 0, 1, 100, 101, 10, 11, 110, 111, 20, 21, 120, 121, -1, -2, -3, -4, -5,
		-6, -7, -8, -9 };
	CHECK(value == by_token);
	// one token's shares are in order as they come
	std::vector<float> one = { 1, 2, 3, 4, 5 };
	const std::vector<float> same = one;
	SumFormat{ AllreduceSpec{ 2, 1 }, 2, 1 }.put_token_by_token(one, shares);
	CHECK(one == same);
	std::vector<float> partial_sum = { 1, 2 };
	const std::vector<float> added = { 7, 8, 9 }, whole = { 1, 2, 7, 8, 9 };
	SumFormat::append_added(partial_sum, added);
	CHECK(partial_sum == whole);
}

TEST(stage_output_format_has_the_inject_after_every_tokens_streams)
{
	Hparams hp{};
	hp.n_embd = 64;
	hp.hc = 4;
	const StageOutputFormat one_node = stage_output_format(hp, 1), split = stage_output_format(hp, 2);
	CHECK(one_node.floats() == 256 && one_node.inject == 0 && stage_output_floats(hp, 1) == 256);
	CHECK(split.floats() == 260 && split.inject_begin(3) == 768 && stage_output_floats(hp, 2) == 260);
}
