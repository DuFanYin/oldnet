#include "planning/recovery_bound.h"

#include <algorithm>
#include <cmath>

using namespace protocol;

namespace planning {

double RecoveryBound::longest_s(const RequestSteps &steps, int32_t next, int32_t behind, int pulls) const
{
	const auto step_s = [&](int32_t step) { return steps.token_count(step) > 1 ? chunk_s : token_s; };
	next = std::clamp(next, 0, steps.step_count() - 1);
	double again_s = (stages - 1) * step_s(next);
	for (int32_t step = std::max(next - behind, 0); step <= next; step++)
		again_s += step_s(step);
	return detect_s + std::min(pulls, max_pulls) * pull_and_write_s + load_s + again_s;
}

RecoveryBound recovery_bound(
	const Conditions &conditions, const Chosen &chosen, int shards_per_node, const RecoveryCosts &costs)
{
	constexpr int spreads_to_detect = 2;  // the word of the node that moves, and of one that follows it
	constexpr int loads_with_one_ahead = 2;
	RecoveryBound recovery;
	recovery.detect_s = chosen.timeout_s +
		spreads_to_detect * gossip_spread_s(conditions.N, chosen.gossip_interval_s, conditions.one_way_delay_s);
	recovery.pull_and_write_s =
		conditions.longest_pull_s / (1 - costs.lost_share) + costs.range_retries_s + conditions.load_s;
	recovery.max_pulls = conditions.nodes_per_shard() * shards_per_node - 1;
	recovery.load_s = loads_with_one_ahead * conditions.load_s;
	recovery.stages = conditions.G;
	recovery.token_s = costs.token_s;
	recovery.chunk_s = costs.chunk_s;
	return recovery;
}

RecoveryCosts plan_recovery_costs(const Demands &demands, const Conditions &conditions, const Settings &settings)
{
	uint64_t weights_bytes = 0;  // of the largest shard
	for (const ModelShape::StageShape &stage_shape : demands.shape.stages)
		weights_bytes = std::max(weights_bytes, stage_shape.weights_bytes);
	const double range_bytes = std::min(static_cast<double>(weights_bytes), settings.range_kb * 1024.0);
	const double ranges = range_bytes > 0 ? std::ceil(static_cast<double>(weights_bytes) / range_bytes) : 0;
	const double range_rounds = rounds_asked_again(range_bytes / piece_bytes * conditions.loss, conditions.loss);
	const int resends = conditions.nodes_per_shard();
	return { .lost_share = conditions.loss,
		.range_retries_s = ranges * range_rounds * retry_interval_ms(settings) / 1e3,
		.token_s = resends * conditions.step_s,
		.chunk_s = resends * conditions.chunk_step_s };
}

}  // namespace planning
