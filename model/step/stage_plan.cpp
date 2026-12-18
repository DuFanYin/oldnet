#include "model/step/stage_plan.h"

#include "base/util.h"

using namespace base;

namespace model {

StagePlan stage_plan(const Hparams &hp, int P, int first, int last)
{
	if (P < 1 || first < 0 || last >= hp.n_layer || first > last)
		die("a stage's plan: layers %d-%d of %d, %d nodes a layer", first, last, hp.n_layer, P);
	const int64_t share = hp.n_embd / P, mix = (int64_t)hp.hc_lr + hp.hc;
	StagePlan plan;
	plan.first = first;
	plan.last = last;
	plan.P = P;
	auto add = [&](SubgraphKind kind, int il, bool opens, std::optional<AllreduceSpec> ar) {
		Subgraph p;
		p.kind = kind;
		p.il = il;
		p.place = kind == SubgraphKind::LAST ? LAYER_GRAPHS * hp.n_layer : LAYER_GRAPHS * il + (int)kind;
		p.opens = opens;
		p.ple_inline = kind == SubgraphKind::ATTN_MIX && P == 1 && hp.is_ple(il);
		p.ar = ar;
		if (ar) {
			p.ar_number = (uint32_t)plan.allreduces.size();
			plan.allreduces.push_back(*ar);
		}
		plan.subgraphs.push_back(p);
	};
	for (int il = first; il <= last; il++) {
		const bool ple = P > 1 && hp.is_ple(il);
		if (ple)
			add(SubgraphKind::PLE, il, true, AllreduceSpec{ share, 2 * (int64_t)hp.hc });
		add(SubgraphKind::ATTN_MIX, il, !ple, AllreduceSpec{ 0, mix });
		add(SubgraphKind::ATTN_IN, il, false, AllreduceSpec{ share, 0 });
		add(SubgraphKind::MIXER, il, false, AllreduceSpec{ 0, hp.n_embd });
		add(SubgraphKind::FFN_MIX, il, false, AllreduceSpec{ 0, mix });
		add(SubgraphKind::FFN_IN, il, false, AllreduceSpec{ share, hp.n_expert });
		add(SubgraphKind::ROUTER, il, false, std::nullopt);
		add(SubgraphKind::EXPERTS, il, false, AllreduceSpec{ 0, hp.n_embd });
	}
	add(SubgraphKind::LAST, last, false, std::nullopt);
	return plan;
}

}	// namespace model
