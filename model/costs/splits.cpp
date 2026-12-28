#include "model/costs/splits.h"

#include <algorithm>

#include "model/weights.h"

namespace model {

protocol::AllreduceBytes bytes_per_token(const AllreduceSpec &allreduce)
{
	return { (size_t)allreduce.own * sizeof(float), (size_t)allreduce.added * sizeof(float) };
}

Splits choose_splits(const GgufModel &gguf, int P, const planning::Speeds &speeds)
{
	if (P < 2)
		return {};
	Hparams hparams;
	hparams.load(gguf);
	// how long a decode step of all the layers waits at their all-reduces
	const auto wait_ms = [&](const Splits &splits) {
		double ms = 0;
		for (const AllreduceSpec &allreduce :
			stage_plan(hparams, P, splits, 0, hparams.n_layer - 1, true).allreduces)
			ms += planning::allreduce_ms(speeds.network, P, bytes_per_token(allreduce), 1);
		return ms;
	};
	// how many bytes a node reads less, of the weights that are split so and are whole otherwise
	const auto saved_bytes = [&](const Splits &splits) {
		uint64_t saved = 0;
		for (const auto &[name, tensor] : gguf.tensors) {
			if (split_ranges(hparams, name, P, splits, 0).dim < 0 ||
				split_ranges(hparams, name, P, {}, 0).dim >= 0)
				continue;
			uint64_t largest_share = 0;
			for (int rank = 0; rank < P; rank++)
				largest_share = std::max(largest_share,
					tensor_buffer_bytes(
						name, tensor, split_ranges(hparams, name, P, splits, rank)));
			saved += tensor_buffer_bytes(name, tensor, {}) - largest_share;
		}
		return saved;
	};
	const double unsplit_ms = wait_ms({});
	const auto is_sooner = [&](const Splits &splits) {
		return planning::read_ms(speeds, saved_bytes(splits)) > wait_ms(splits) - unsplit_ms;
	};
	return { .mixes = is_sooner({ .mixes = true }), .ple = is_sooner({ .ple = true }) };
}

}  // namespace model
