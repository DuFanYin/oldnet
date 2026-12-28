#include "simulator/oracle/recovery_rates.h"

#include <algorithm>
#include <optional>
#include <ranges>

namespace simulator {

std::vector<int> RecoveryRates::Step::pacing_device_kinds(const std::vector<std::set<int>> &kinds) const
{
	std::vector<int> device_kind_by_stage;
	const size_t shards_a_stage = kinds.size() / stages.size();
	for (size_t stage = 0; stage < stages.size(); stage++) {
		const std::vector<double> &compute_s = stages[stage].compute_s;
		const auto is_faster = [&](int a, int b) { return compute_s[(size_t)a] < compute_s[(size_t)b]; };
		std::optional<int> slowest;  // the kind of the slowest shard so far, by its fastest node
		for (size_t shard = stage * shards_a_stage; shard < (stage + 1) * shards_a_stage; shard++) {
			if (kinds[shard].empty())
				continue;
			const int fastest = *std::min_element(kinds[shard].begin(), kinds[shard].end(), is_faster);
			if (!slowest || is_faster(*slowest, fastest))
				slowest = fastest;
		}
		device_kind_by_stage.push_back(slowest.value_or(0));
	}
	return device_kind_by_stage;
}

double RecoveryRates::Step::all_stages_s(const std::vector<int> &device_kind_by_stage) const
{
	double computed_s = 0;
	for (int kind : device_kind_by_stage)
		computed_s = std::max(computed_s, head_s[(size_t)kind]);
	double waited_s = ask_s;
	for (size_t stage = 0; stage < stages.size(); stage++) {
		computed_s += stages[stage].compute_s[(size_t)device_kind_by_stage[stage]];
		waited_s += stages[stage].wait_for_others_s;
	}
	return computed_s + waited_s;
}

double RecoveryRates::Step::catch_up_s(size_t stage, const std::vector<int> &device_kind_by_stage) const
{
	const Stage &on = stages[stage];
	return std::max(on.compute_s[(size_t)device_kind_by_stage[stage]] + on.wait_for_others_s, on.log_s);
}

size_t RecoveryRates::Step::slowest_stage(const std::vector<int> &device_kind_by_stage) const
{
	size_t slowest = 0;
	for (size_t stage = 1; stage < stages.size(); stage++)
		if (catch_up_s(stage, device_kind_by_stage) > catch_up_s(slowest, device_kind_by_stage))
			slowest = stage;
	return slowest;
}

double RecoveryRates::Step::max_log_s() const { return std::ranges::max(std::views::transform(stages, &Stage::log_s)); }

double RecoveryRates::Step::max_uplink_s() const
{
	return std::ranges::max(std::views::transform(stages, &Stage::uplink_s));
}

}  // namespace simulator
