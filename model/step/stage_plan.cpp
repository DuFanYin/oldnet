#include "model/step/stage_plan.h"

#include <format>
#include <stdexcept>

namespace model {

StagePlan stage_plan(const Hparams &hp, int P, int first, int last)
{
	if (P < 1 || first < 0 || last >= hp.n_layer || first > last)
		throw std::logic_error(std::format("a stage's plan: layers {}-{} of {}, {} nodes a layer", first, last,
		                                   hp.n_layer, P));
	const int64_t share = hp.n_embd / P, mix = (int64_t)hp.hc_lr + hp.hc;
	StagePlan plan;
	plan.first = first;
	plan.last = last;
	plan.P = P;
	auto add = [&](SubgraphKind kind, int il, bool opens, std::optional<AllreduceSpec> ar) {
		Subgraph p;
		p.kind = kind;
		p.il = il;
		p.place = kind == SubgraphKind::last ? layer_graphs * hp.n_layer : layer_graphs * il + (int)kind;
		p.opens = opens;
		p.ple_inline = kind == SubgraphKind::attn_mix && P == 1 && hp.is_ple(il);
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
			add(SubgraphKind::ple, il, true, AllreduceSpec{ share, 2 * (int64_t)hp.hc });
		add(SubgraphKind::attn_mix, il, !ple, AllreduceSpec{ 0, mix });
		add(SubgraphKind::attn_in, il, false, AllreduceSpec{ share, 0 });
		add(SubgraphKind::mixer, il, false, AllreduceSpec{ 0, hp.n_embd });
		add(SubgraphKind::ffn_mix, il, false, AllreduceSpec{ 0, mix });
		add(SubgraphKind::ffn_in, il, false, AllreduceSpec{ share, hp.n_expert });
		add(SubgraphKind::router, il, false, std::nullopt);
		add(SubgraphKind::experts, il, false, AllreduceSpec{ 0, hp.n_embd });
	}
	add(SubgraphKind::last, last, false, std::nullopt);
	return plan;
}

}	// namespace model
