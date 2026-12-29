#include "simulator/oracle/step_pace.h"

#include <algorithm>
#include <set>

#include "common/numbers.h"
#include "common/time.h"
#include "simulator/oracle/expected_step_time.h"

using namespace protocol;

namespace simulator {

// ---- what happens

void StepPace::on_kv_cache_step_changed(int node)
{
	const int shard = truth_.loaded_shard(node);
	for (uint32_t request : facts_.requests_to_progress) {
		start_catching_up_if_behind(request);
		if (const auto it = recovering_.find(request); it != recovering_.end())
			record_recovery_step(node, request, it->second);
		else if (shard != no_shard && cluster_.env.layout.is_last_stage(shard))
			record_steady_step(request, truth_.last_produced_step(request, facts_.connected_nodes));
	}
}

// The next step waits for the nodes to notice the loss.
void StepPace::on_nodes_failed()
{
	for (uint32_t request : facts_.requests_to_progress)
		end_steady_steps(request);
}

void StepPace::on_run_end()
{
	for (const auto &[request, reference] : cluster_.env.references)
		end_steady_steps(request);
}

void StepPace::update_loaded_shards()
{
	std::set<int> shards;
	for (const auto &[node, shard] : truth_.nodes_with_loaded_shard())
		shards.insert(shard);
	is_every_shard_loaded_ = std::ssize(shards) == cluster_.env.layout.S;
	if (!is_every_shard_loaded_) {
		for (uint32_t request : facts_.requests_to_progress) {
			recovering_[request] = {};
			end_steady_steps(request);
		}
		return;
	}
	for (auto &[request, recovering] : recovering_)
		if (recovering.phase == RecoveryPhase::waiting)
			start_catching_up(request, recovering);
}

void StepPace::start_catching_up_if_behind()
{
	for (uint32_t request : facts_.requests_to_progress)
		start_catching_up_if_behind(request);
}

void StepPace::drop_other_requests()
{
	for (const auto &[request, reference] : cluster_.env.references)
		if (!facts_.requests_to_progress.contains(request)) {
			end_steady_steps(request);
			recovering_.erase(request);
		}
}

void StepPace::stop_measuring()
{
	recovering_.clear();
	steady_steps_.clear();
}

std::vector<std::string> StepPace::find_slow_parts() const
{
	std::vector<std::string> slow;
	for (const auto &[request, recovering] : recovering_) {
		const bool has_step_to_make =
			recovering.last_step_at_start + 1 < cluster_.env.references.at(request).steps.step_count();
		if (recovering.phase == RecoveryPhase::waiting || !has_step_to_make)
			continue;
		if (const MeasuredPart part = measured_so_far(request, recovering); part.is_slow())
			slow.push_back(describe(part) + ", and has not yet");
	}
	return slow;
}

// ---- a request that some shard is behind

void StepPace::start_catching_up_if_behind(uint32_t request)
{
	if (!is_every_shard_loaded_ || recovering_.contains(request) || !is_behind(request))
		return;
	end_steady_steps(request);
	start_catching_up(request, recovering_[request]);
}

// Each shard counts by its most advanced node (before_first_step: some shard has no node that computes, or no step).
int32_t StepPace::slowest_shard_step(uint32_t request) const
{
	return std::max(std::ranges::min(truth_.farthest_step_by_shard(request)), before_first_step);
}

// Some shard's most advanced node is behind by more than the current step, and the request has a step left. One step
// behind is normal, as the shards of a stage do not end a step at the same time. The logs do not count: a log may hold
// a value before its step ends.
bool StepPace::is_behind(uint32_t request) const
{
	const int32_t last_step = truth_.last_produced_step(request, facts_.connected_nodes);
	if (last_step + 1 >= cluster_.env.references.at(request).steps.step_count())
		return false;
	return slowest_shard_step(request) + 1 < last_step;
}

void StepPace::start_catching_up(uint32_t request, RecoveringRequest &recovering)
{
	recovering = { .phase = RecoveryPhase::catching_up,
		.since = cluster_.env.queue.now,
		.last_step_at_start = truth_.last_step_replayable(request, facts_.connected_nodes) };
	for (int32_t step = slowest_shard_step(request) + 1; step <= recovering.last_step_at_start; step++)
		recovering.expected_s += catch_up_step_s(facts_, request, step);
	if (recovering.expected_s > 0)
		recovering.expected_s += (facts_.rates.stage_count - 1) *
			catch_up_step_s(facts_, request, recovering.last_step_at_start);
	else
		start_step(request, recovering);
}

// If the request had nothing to catch up on, its last step waits for no log.
void StepPace::start_step(uint32_t request, RecoveringRequest &recovering)
{
	const bool has_caught_up = recovering.expected_s > 0;
	const int32_t last_step =
		std::max(truth_.last_produced_step(request, facts_.connected_nodes), before_first_step);
	const double logs_s = has_caught_up ? unwritten_logs_s(facts_, request, last_step) : 0;
	recovering = { .phase = RecoveryPhase::stepping,
		.since = cluster_.env.queue.now,
		.last_step_at_start = last_step,
		.expected_s = all_stages_step_s(facts_, request, last_step + 1) +
			facts_.rates.stage_count * facts_.rates.lone_value_delay_s + logs_s };
}

bool StepPace::has_ended(uint32_t request, const RecoveringRequest &recovering) const
{
	switch (recovering.phase) {
	case RecoveryPhase::waiting:
		return false;
	case RecoveryPhase::catching_up:
		return slowest_shard_step(request) >= recovering.last_step_at_start;
	case RecoveryPhase::stepping:
		return truth_.last_produced_step(request, facts_.connected_nodes) > recovering.last_step_at_start;
	}
	return false;
}

// A KV cache of the node is at another step.
void StepPace::record_recovery_step(int node, uint32_t request, RecoveringRequest &recovering)
{
	if (!has_ended(request, recovering))
		return;
	MeasuredPart part = measured_so_far(request, recovering);
	part.node = node;
	part.shard = truth_.current_shard(node);
	measured_.add(part);
	if (recovering.phase == RecoveryPhase::catching_up)
		start_step(request, recovering);
	else
		recovering_.erase(request);
}

// Without the node that ends it.
MeasuredPart StepPace::measured_so_far(uint32_t request, const RecoveringRequest &recovering) const
{
	return { .part = recovering.phase == RecoveryPhase::stepping ? RecoveryPart::resumed : RecoveryPart::caught_up,
		.request = request,
		.ended_at_s = facts_.now_s(),
		.took_s = common::ns_to_s((cluster_.env.queue.now - recovering.since).ns()),
		.expected_s = recovering.expected_s };
}

// ---- a request that goes on with nothing lost

void StepPace::record_steady_step(uint32_t request, int32_t last_step)
{
	SteadySteps &steady = steady_steps_[request];
	if (last_step <= before_first_step || last_step <= steady.last_step)
		return;
	const Time now = cluster_.env.queue.now;
	if (steady.first_step != no_step) {
		steady.expected_s += (last_step - steady.last_step) * all_stages_step_s(facts_, request, last_step);
		steady.last_step = last_step;
		steady.last_at = now;
	} else if (cluster_.env.references.at(request).steps.token_count(last_step) == 1)
		steady = { .since = now, .first_step = last_step, .last_step = last_step };
}

void StepPace::end_steady_steps(uint32_t request)
{
	const auto it = steady_steps_.find(request);
	if (it == steady_steps_.end())
		return;
	const SteadySteps &steady = it->second;
	// One late step moves the ratio of n steps by 1/n of what it is late, so fewer steps say too little about the
	// pace. Chosen by hand.
	constexpr int min_steady_steps = 5;
	if (steady.last_step >= steady.first_step + min_steady_steps)
		measured_.add({ .part = RecoveryPart::steady,
			.request = request,
			.ended_at_s = facts_.now_s(),
			.took_s = common::ns_to_s((steady.last_at - steady.since).ns()),
			.expected_s = steady.expected_s });
	steady_steps_.erase(it);
}

}  // namespace simulator
