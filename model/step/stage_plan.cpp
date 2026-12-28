#include "model/step/stage_plan.h"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace model {

void SumFormat::put_token_by_token(std::vector<float> &value, std::vector<float> &shares) const
{
	if (per_token.own == 0 || token_count == 1)  // no shares, or one token's: in order as they are
		return;
	const size_t token_floats = (size_t)per_token.own;
	shares.assign(value.begin(), value.begin() + (long)added_begin());
	for (int rank = 0; rank < P; rank++)
		for (int token = 0; token < token_count; token++)
			std::copy_n(shares.data() + ((size_t)rank * token_count + token) * token_floats, token_floats,
				value.data() + ((size_t)token * P + rank) * token_floats);
}

StagePlan stage_plan(const UnsplitHparams &hp, int P, const Splits &sp, int first, int last, bool handoff)
{
	if (P < 1 || first < 0 || last >= hp.n_layer || first > last)
		throw std::logic_error(std::format(
			"a stage's plan: layers {}-{} of {}, {} nodes a layer", first, last, hp.n_layer, P));
	const int64_t share = hp.n_embd / P, mix = (int64_t)hp.hc_lr + hp.hc;
	StagePlan plan;
	plan.first = first;
	plan.last = last;
	plan.P = P;
	plan.splits = P > 1 ? sp : Splits{};
	const bool has_handoff = handoff && P > 1 && last < hp.n_layer - 1;
	if (handoff && P > 1 && first > 0)
		plan.incoming_handoff = AllreduceSpec{ 0, hp.n_embd };
	auto add = [&](SubgraphKind kind, int il, bool opens, std::optional<AllreduceSpec> allreduce) {
		Subgraph p;
		p.kind = kind;
		p.il = il;
		p.place = kind == SubgraphKind::last ? layer_graphs * hp.n_layer : layer_graphs * il + (int)kind;
		p.opens = opens;
		p.ple_inline = opens && kind != SubgraphKind::ple && hp.is_ple(il);
		p.is_handoff = has_handoff && kind == SubgraphKind::experts && il == last;
		p.gives_stage_output = has_handoff &&
			kind == (plan.splits.mixes ? SubgraphKind::ffn_in : SubgraphKind::ffn_mix) && il == last;
		p.projected = !plan.subgraphs.empty() &&
			(plan.subgraphs.back().kind == SubgraphKind::attn_mix ||
				plan.subgraphs.back().kind == SubgraphKind::ffn_mix);
		p.allreduce_number = (uint32_t)plan.allreduces.size();
		if (p.is_handoff)
			plan.handoff = allreduce;
		else {
			p.allreduce = allreduce;
			if (allreduce)
				plan.allreduces.push_back(*allreduce);
		}
		plan.subgraphs.push_back(p);
	};
	for (int il = first; il <= last; il++) {
		const bool ple = plan.splits.ple && hp.is_ple(il);
		if (ple)
			add(SubgraphKind::ple, il, true, AllreduceSpec{ share, 2 * (int64_t)hp.hc });
		if (plan.splits.mixes) {
			add(SubgraphKind::attn_mix, il, !ple, AllreduceSpec{ 0, mix });
			add(SubgraphKind::attn_in, il, false, AllreduceSpec{ share, 0 });
			add(SubgraphKind::mixer, il, false, AllreduceSpec{ 0, hp.n_embd });
			add(SubgraphKind::ffn_mix, il, false, AllreduceSpec{ 0, mix });
			add(SubgraphKind::ffn_in, il, false, AllreduceSpec{ share, hp.n_expert });
		} else {
			add(SubgraphKind::attn_in, il, !ple, std::nullopt);
			add(SubgraphKind::mixer, il, false, AllreduceSpec{ 0, hp.n_embd });
			if (has_handoff && il == last)  // the stage output is made with the projection down
				add(SubgraphKind::ffn_mix, il, false, std::nullopt);
			add(SubgraphKind::ffn_in, il, false, std::nullopt);
		}
		add(SubgraphKind::router, il, false, std::nullopt);
		add(SubgraphKind::experts, il, false, AllreduceSpec{ 0, hp.n_embd });
	}
	if (!has_handoff)
		add(SubgraphKind::last, last, false, std::nullopt);
	return plan;
}

}  // namespace model
