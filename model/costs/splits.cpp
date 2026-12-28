#include "model/costs/splits.h"

#include <algorithm>
#include <optional>

#include "model/tensor_part.h"
#include "model/tensor_table.h"

namespace model {

protocol::AllreduceBytes bytes_per_token(const AllreduceSpec &allreduce)
{
	return { (size_t)allreduce.own * sizeof(float), (size_t)allreduce.added * sizeof(float) };
}

planning::SplitEffect split_effect(const GgufModel &gguf, int P, const Splits &splits)
{
	Hparams hparams;
	hparams.load(gguf);
	const auto allreduces_with = [&](const Splits &chosen) {
		std::vector<protocol::AllreduceBytes> allreduces;
		for (const AllreduceSpec &allreduce :
			stage_plan(hparams, P, chosen, 0, hparams.n_layer - 1, true).allreduces)
			allreduces.push_back(bytes_per_token(allreduce));
		return allreduces;
	};
	planning::SplitEffect effect;
	effect.allreduces_whole = allreduces_with({});
	effect.allreduces_split = allreduces_with(splits);
	for (const auto &[name, tensor] : gguf.index.tensors) {
		const std::optional<TensorRow> row = find_tensor(name);
		const SplitFamily family =
			row && row->scope == TensorScope::layer ? row->of_layer->family : SplitFamily::always;
		const bool is_of_families =
			(family == SplitFamily::mixes && splits.mixes) || (family == SplitFamily::ple && splits.ple);
		if (!is_of_families)
			continue;
		uint64_t largest_share = 0;
		for (int rank = 0; rank < P; rank++)
			largest_share = std::max(largest_share,
				tensor_buffer_bytes(name, tensor, split_ranges(hparams, name, P, splits, rank)));
		effect.saved_bytes += tensor_buffer_bytes(name, tensor, {}) - largest_share;
	}
	return effect;
}

}  // namespace model
