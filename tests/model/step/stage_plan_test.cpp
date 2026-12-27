// Tests of a stage's plan (model/step/stage_plan.h).
#include <algorithm>
#include <cmath>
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

// A stage's plan (stage_plan.h), for every range of a model's 40 layers, the PLE layer at 1, P 1 to 16 and each way of
// splitting a layer (none with P = 1): each layer's subgraphs in a step's order (the PLE layer's share on the PLE layer
// with its products split, then with the mixes split the attention's mix, its input, the mixer, the FFN's mix, its
// input, else the attention's input, the mixer, the FFN's input, after its mix in the last layer of a stage that hands
// on; then the router, the experts) and the last subgraph after them; each at its place, rising; the first of a layer
// opens it; the PLE layer whole in the subgraph that opens it if its products are whole; an all-reduce after each but
// the router, the last and the mixes' projections and inputs whole, numbered from 0 in order, a subgraph without one
// numbered as the next; a subgraph that reads the all-reduce before it (the PLE layer's rest after its share, the mix's
// inputs split) follows one, numbered one less than its own (build_subgraph, model/step/subgraph.h). With the handoff
// and P > 1, a stage before the last has no last subgraph: its last layer's experts hand their all-reduce on
// (StagePlan::handoff, not among the step's), and that layer's FFN mix, or its input with the mixes split, gives what
// the stage hands on besides, before them; a stage after the first waits for the stage before's first (handed_in), the
// experts' all-reduce of its last layer
TEST(stage_plan)
{
	Hparams hp{};
	hp.n_layer = 40;
	hp.n_embd = 2048;
	hp.hc = 4;
	hp.hc_lr = 24;
	hp.n_expert = 256;
	hp.ple_layers = { 1 };
	using K = SubgraphKind;
	const AllreduceSpec experts{ 0, hp.n_embd };
	for (bool handoff : { false, true })
		for (int P : { 1, 2, 4, 8, 16 })
			for (const Splits sp :
				{ Splits{}, Splits{ .mixes = true }, Splits{ .ple = true }, Splits{ true, true } })
				for (int first = 0; first < hp.n_layer; first++)
					for (int last = first; last < hp.n_layer; last++) {
						const StagePlan plan = stage_plan(hp, P, sp, first, last, handoff);
						const Splits on = P > 1 ? sp : Splits{};
						const bool hands_on = handoff && P > 1 && last < hp.n_layer - 1;
						CHECK(plan.handoff.has_value() == hands_on &&
							(!hands_on || alike(*plan.handoff, experts)));
						CHECK(plan.handed_in.has_value() == (handoff && P > 1 && first > 0) &&
							(!plan.handed_in || alike(*plan.handed_in, experts)));
						CHECK(plan.first == first && plan.last == last && plan.P == P &&
							plan.splits == on);
						std::vector<K> want;
						std::vector<int> il_of;
						for (int il = first; il <= last; il++) {
							std::vector<K> ks;
							if (on.ple && hp.is_ple(il))
								ks.push_back(K::ple);
							if (on.mixes)
								ks.insert(ks.end(),
									{ K::attn_mix, K::attn_in, K::mixer, K::ffn_mix,
										K::ffn_in });
							else if (hands_on && il == last)
								ks.insert(ks.end(),
									{ K::attn_in, K::mixer, K::ffn_mix,
										K::ffn_in });
							else
								ks.insert(
									ks.end(), { K::attn_in, K::mixer, K::ffn_in });
							ks.insert(ks.end(), { K::router, K::experts });
							want.insert(want.end(), ks.begin(), ks.end());
							il_of.insert(il_of.end(), ks.size(), il);
						}
						if (!hands_on) {
							want.push_back(K::last);
							il_of.push_back(last);
						}
						CHECK(plan.subgraphs.size() == want.size());
						if (plan.subgraphs.size() != want.size())
							continue;
						uint32_t number = 0;
						for (size_t i = 0; i < want.size(); i++) {
							const Subgraph &p = plan.subgraphs[i];
							CHECK(p.kind == want[i] && p.il == il_of[i]);
							CHECK(p.place ==
								(p.kind == K::last
										? layer_graphs * hp.n_layer
										: layer_graphs * p.il + (int)p.kind));
							CHECK(i == 0 || p.place > plan.subgraphs[i - 1].place);
							CHECK(p.opens ==
								(p.kind != K::last &&
									(i == 0 || plan.subgraphs[i - 1].il != p.il)));
							CHECK(p.ple_inline ==
								(p.opens && p.kind != K::ple && hp.is_ple(p.il)));
							const bool mix_in = p.kind == K::attn_in || p.kind == K::ffn_in;
							const bool mix = p.kind == K::attn_mix || p.kind == K::ffn_mix;
							CHECK(p.hands_on ==
								(hands_on && p.kind == K::experts && p.il == last));
							CHECK(p.gives_handed ==
								(hands_on &&
									p.kind == (on.mixes ? K::ffn_in : K::ffn_mix) &&
									p.il == last));
							CHECK(p.projected ==
								(mix_in && i > 0 &&
									plan.subgraphs[i - 1].kind ==
										(p.kind == K::attn_in ? K::attn_mix
												      : K::ffn_mix)));
							CHECK(!on.mixes || !mix_in || p.projected);
							CHECK(p.ar.has_value() ==
								(p.kind != K::router && p.kind != K::last &&
									!p.hands_on &&
									(on.mixes || (!mix_in && !mix))));
							CHECK(p.ar_number == number);
							if (p.ar) {
								CHECK(alike(plan.allreduces.at(number), *p.ar));
								number++;
							}
							if ((p.kind == K::attn_mix && !p.opens) ||
								(p.kind == K::attn_in && !on.mixes && !p.opens) ||
								(mix_in && on.mixes)) {
								const Subgraph &before = plan.subgraphs.at(i - 1);
								CHECK(before.ar &&
									before.ar_number + 1 ==
										(p.ar ? p.ar_number : number));
							}
						}
						CHECK(plan.allreduces.size() == number);
					}
}
