#include "simulator/oracle/recovery_rates.h"

#include <algorithm>
#include <ranges>

#include "common/indexed_vector.h"

using common::IndexedVector;

namespace simulator {

namespace {

// The way of a step's values to one node: the kind of device that each stage so far goes by.
struct Way {
	IndexedVector<int> device_kind_by_stage;
	double computed_s = 0;
};

}  // namespace

// The nodes on a stage go by the slowest of those that they are paired with in it, and of those that these are paired
// with, and so on.
static NodesByShard<int> kinds_that_pace(
	const NodesByShard<int> &kinds, int first_shard, int shards_per_stage, const IndexedVector<double> &compute_s)
{
	NodesByShard<int> pacing;
	for (int shard = first_shard; shard < first_shard + shards_per_stage; shard++)
		pacing.push_back(kinds[shard]);
	for (int round = 1; round < shards_per_stage; round++)
		for (IndexedVector<int> &of_shard : pacing)
			for (int place = 0; place < of_shard.size(); place++)
				for (const IndexedVector<int> &others : pacing) {
					const int paired =
						others.empty() ? of_shard[place] : others[place % others.size()];
					if (compute_s[paired] > compute_s[of_shard[place]])
						of_shard[place] = paired;
				}
	return pacing;
}

IndexedVector<int> RecoveryRates::Step::pacing_device_kinds(const NodesByShard<int> &kinds) const
{
	const int shards_per_stage = kinds.size() / stages.size();
	const auto is_shorter = [](const Way &a, const Way &b) { return a.computed_s < b.computed_s; };
	NodesByShard<Way> ways_before;
	for (int stage = 0; stage < stages.size(); stage++) {
		const IndexedVector<double> &compute_s = stages[stage].compute_s;
		NodesByShard<Way> ways;
		for (const IndexedVector<int> &of_shard :
			kinds_that_pace(kinds, stage * shards_per_stage, shards_per_stage, compute_s)) {
			ways.push_back({});
			for (int place = 0; place < of_shard.size(); place++) {
				Way way;
				way.device_kind_by_stage.assign(stage, 0);
				for (const IndexedVector<Way> &before : ways_before)
					if (!before.empty())
						way = std::max(way, before[place % before.size()], is_shorter);
				way.device_kind_by_stage.push_back(of_shard[place]);
				way.computed_s += compute_s[of_shard[place]];
				ways.back().push_back(std::move(way));
			}
		}
		ways_before = std::move(ways);
	}
	Way slowest;
	slowest.device_kind_by_stage.assign(stages.size(), 0);
	for (const IndexedVector<Way> &of_shard : ways_before)
		if (!of_shard.empty())
			slowest = std::max(slowest, *std::ranges::min_element(of_shard, is_shorter), is_shorter);
	return slowest.device_kind_by_stage;
}

double RecoveryRates::Step::token_s(const IndexedVector<int> &device_kind_by_stage) const
{
	double computed_s = 0;
	for (int kind : device_kind_by_stage)
		computed_s = std::max(computed_s, head_s[kind]);
	return computed_s + head_waits_s;
}

double RecoveryRates::Step::all_stages_s(const IndexedVector<int> &device_kind_by_stage) const
{
	double made_s = token_s(device_kind_by_stage);
	for (int stage = 0; stage < stages.size(); stage++)
		made_s += stages[stage].step_s(device_kind_by_stage[stage]);
	return made_s;
}

double RecoveryRates::Step::made_again_s(int stage, const IndexedVector<int> &device_kind_by_stage) const
{
	const Stage &on = stages[stage];
	return on.rows_s + std::max(on.compute_s[device_kind_by_stage[stage]] + on.wait_for_others_s, on.log_s);
}

int RecoveryRates::Step::slowest_stage(const IndexedVector<int> &device_kind_by_stage) const
{
	int slowest = 0;
	for (int stage = 1; stage < stages.size(); stage++)
		if (made_again_s(stage, device_kind_by_stage) > made_again_s(slowest, device_kind_by_stage))
			slowest = stage;
	return slowest;
}

double RecoveryRates::Step::max_log_s() const { return std::ranges::max(std::views::transform(stages, &Stage::log_s)); }

}  // namespace simulator
