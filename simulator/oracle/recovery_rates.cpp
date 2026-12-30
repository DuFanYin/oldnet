#include "simulator/oracle/recovery_rates.h"

#include <algorithm>
#include <optional>
#include <ranges>

#include "common/indexed_vector.h"

using common::IndexedVector;

namespace simulator {

IndexedVector<int> RecoveryRates::Step::pacing_device_kinds(const IndexedVector<std::set<int>> &kinds) const
{
	IndexedVector<int> device_kind_by_stage;
	const int shards_per_stage = kinds.size() / stages.size();
	for (int stage = 0; stage < stages.size(); stage++) {
		const IndexedVector<double> &compute_s = stages[stage].compute_s;
		const auto is_faster = [&](int a, int b) { return compute_s[a] < compute_s[b]; };
		std::optional<int> slowest;  // the kind of the slowest shard so far, by its fastest node
		for (int shard = stage * shards_per_stage; shard < (stage + 1) * shards_per_stage; shard++) {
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

double RecoveryRates::Step::all_stages_s(const IndexedVector<int> &device_kind_by_stage) const
{
	double computed_s = 0;
	for (int kind : device_kind_by_stage)
		computed_s = std::max(computed_s, head_s[kind]);
	double waited_s = ask_s;
	for (int stage = 0; stage < stages.size(); stage++) {
		computed_s += stages[stage].compute_s[device_kind_by_stage[stage]];
		waited_s += stages[stage].wait_for_others_s;
	}
	return computed_s + waited_s;
}

double RecoveryRates::Step::catch_up_s(int stage, const IndexedVector<int> &device_kind_by_stage) const
{
	const Stage &on = stages[stage];
	return std::max(on.compute_s[device_kind_by_stage[stage]] + on.wait_for_others_s, on.log_s);
}

int RecoveryRates::Step::slowest_stage(const IndexedVector<int> &device_kind_by_stage) const
{
	int slowest = 0;
	for (int stage = 1; stage < stages.size(); stage++)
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
