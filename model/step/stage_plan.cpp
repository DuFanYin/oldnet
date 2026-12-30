#include "model/step/stage_plan.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "common/numbers.h"

namespace model {

void SumFormat::put_token_by_token(std::vector<float> &value, std::vector<float> &shares) const
{
	if (per_token.own == 0 || token_count == 1)  // no shares, or one token's: in order as they are
		return;
	const int64_t token_floats = per_token.own;
	shares.assign(value.begin(), value.begin() + added_begin());
	const float *share = shares.data();  // each in turn, of a rank's tokens and then the next rank's
	for (int64_t rank = 0; rank < P; rank++)
		for (int64_t token = 0; token < token_count; token++, share += token_floats)
			std::copy_n(share, token_floats, value.data() + (token * P + rank) * token_floats);
}

StagePlan stage_plan(const UnsplitHparams &hp, int P, const Splits &sp, int first, int last, StageEnds ends)
{
	if (P < 1 || first < 0 || last >= hp.n_layer || first > last)
		throw std::logic_error(std::format(
			"a stage's plan: layers {}-{} of {}, {} nodes a layer", first, last, hp.n_layer, P));
	const int64_t share = hp.n_embd / P, mix = hp.hc_lr + hp.hc;
	StagePlan plan;
	plan.first = first;
	plan.last = last;
	plan.P = P;
	plan.splits = P > 1 ? sp : Splits{};
	const bool goes_by_handoff = ends == StageEnds::handoff && P > 1;
	const bool has_handoff = goes_by_handoff && last < hp.n_layer - 1;
	if (goes_by_handoff && first > 0)
		plan.incoming_handoff = AllreduceSpec{ .added = hp.n_embd };
	auto add = [&](SubgraphKind kind, int il, std::optional<AllreduceSpec> allreduce = std::nullopt) {
		const Subgraph *before = plan.subgraphs.empty() ? nullptr : &plan.subgraphs.back();
		Subgraph p;
		p.kind = kind;
		p.il = il;
		p.place = kind == SubgraphKind::last ? layer_graphs * hp.n_layer
						     : layer_graphs * il + std::to_underlying(kind);
		p.opens = !before || before->il != il;
		p.ple_inline = p.opens && kind != SubgraphKind::ple && hp.is_ple(il);
		p.is_handoff = has_handoff && kind == SubgraphKind::experts && il == last;
		p.gives_stage_output = has_handoff &&
			kind == (plan.splits.mixes ? SubgraphKind::ffn_in : SubgraphKind::ffn_mix) && il == last;
		p.projected =
			before && (before->kind == SubgraphKind::attn_mix || before->kind == SubgraphKind::ffn_mix);
		p.allreduce_number = common::narrow<uint32_t>(plan.allreduces.size());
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
		if (plan.splits.ple && hp.is_ple(il))
			add(SubgraphKind::ple, il, AllreduceSpec{ .own = share, .added = 2 * int64_t{ hp.hc } });
		if (plan.splits.mixes) {
			add(SubgraphKind::attn_mix, il, AllreduceSpec{ .added = mix });
			add(SubgraphKind::attn_in, il, AllreduceSpec{ .own = share });
			add(SubgraphKind::mixer, il, AllreduceSpec{ .added = hp.n_embd });
			add(SubgraphKind::ffn_mix, il, AllreduceSpec{ .added = mix });
			add(SubgraphKind::ffn_in, il, AllreduceSpec{ .own = share, .added = hp.n_expert });
		} else {
			add(SubgraphKind::attn_in, il);
			add(SubgraphKind::mixer, il, AllreduceSpec{ .added = hp.n_embd });
			if (has_handoff && il == last)  // the stage output is made with the projection down
				add(SubgraphKind::ffn_mix, il);
			add(SubgraphKind::ffn_in, il);
		}
		add(SubgraphKind::router, il);
		add(SubgraphKind::experts, il, AllreduceSpec{ .added = hp.n_embd });
	}
	if (!has_handoff)
		add(SubgraphKind::last, last);
	return plan;
}

}  // namespace model
