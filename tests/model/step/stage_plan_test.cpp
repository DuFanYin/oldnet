// Tests of a stage's plan (model/step/stage_plan.h).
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

#include "tests/model/harness.h"
#include "base/clock.h"
#include "device/pad.h"
#include "ggml-cpu.h"
#include "layout/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"

using namespace base;
using namespace model;

// A stage's plan (stage_plan.h), for every range of a model's 40 layers, the PLE layer at 1, and P 1 to 16: each
// layer's subgraphs in a step's order (the PLE layer's share with P > 1 on the PLE layer, then the attention's mix, its
// input, the mixer, the FFN's mix, its input, the router, the experts) and the last subgraph after them; each at its
// place, rising; the first of a layer opens it; the PLE layer whole in the attention's mix with P = 1; an all-reduce
// after each but the router and the last, numbered from 0 in order; a subgraph that reads the all-reduce before it (the
// attention's mix after the PLE share, the mix's inputs) has one, numbered one less than its own (build_subgraph,
// model/step/subgraph.h)
void test_stage_plan()
{
	Hparams hp{};
	hp.n_layer = 40;
	hp.n_embd = 2048;
	hp.hc = 4;
	hp.hc_lr = 24;
	hp.n_expert = 256;
	hp.ple_layers = { 1 };
	using K = SubgraphKind;
	for (int P : { 1, 2, 4, 8, 16 })
		for (int first = 0; first < hp.n_layer; first++)
			for (int last = first; last < hp.n_layer; last++) {
				const StagePlan plan = stage_plan(hp, P, first, last);
				CHECK(plan.first == first && plan.last == last && plan.P == P);
				std::vector<K> want;
				std::vector<int> il_of;
				for (int il = first; il <= last; il++)
					for (K k : { K::PLE, K::ATTN_MIX, K::ATTN_IN, K::MIXER, K::FFN_MIX, K::FFN_IN, K::ROUTER, K::EXPERTS })
						if (k != K::PLE || (P > 1 && hp.is_ple(il))) {
							want.push_back(k);
							il_of.push_back(il);
						}
				want.push_back(K::LAST);
				il_of.push_back(last);
				CHECK(plan.subgraphs.size() == want.size());
				if (plan.subgraphs.size() != want.size())
					continue;
				uint32_t number = 0;
				for (size_t i = 0; i < want.size(); i++) {
					const Subgraph &p = plan.subgraphs[i];
					CHECK(p.kind == want[i] && p.il == il_of[i]);
					CHECK(p.place == (p.kind == K::LAST ? LAYER_GRAPHS * hp.n_layer : LAYER_GRAPHS * p.il + (int)p.kind));
					CHECK(i == 0 || p.place > plan.subgraphs[i - 1].place);
					CHECK(p.opens == (p.kind != K::LAST && (i == 0 || plan.subgraphs[i - 1].il != p.il)));
					CHECK(p.ple_inline == (P == 1 && p.kind == K::ATTN_MIX && hp.is_ple(p.il)));
					CHECK(p.ar.has_value() == (p.kind != K::ROUTER && p.kind != K::LAST));
					if (p.ar) {
						CHECK(p.ar_number == number && plan.allreduces.at(number) == *p.ar);
						number++;
					}
					if ((p.kind == K::ATTN_MIX && !p.opens) || p.kind == K::ATTN_IN || p.kind == K::FFN_IN) {
						const Subgraph &before = plan.subgraphs.at(i - 1);
						CHECK(before.ar && before.ar_number + 1 == p.ar_number);
					}
				}
				CHECK(plan.allreduces.size() == number);
			}
}
