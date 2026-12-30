#include "simulator/oracle/step_pace.h"

#include <algorithm>
#include <set>

#include "common/numbers.h"
#include "common/time.h"
#include "simulator/oracle/expected_catch_up.h"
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
			record_step(request, truth_.last_produced_step(request, facts_.connected_nodes));
	}
}

// The next step waits for the nodes to notice the loss. A recovery is due to take what it takes the nodes that are
// left, from this loss on.
void StepPace::on_nodes_failed()
{
	last_failed_at_ = cluster_.env.queue.now;
	for (uint32_t request : facts_.requests_to_progress)
		end_row(request);
	for (auto &[request, recovering] : recovering_)
		recovering = {};
	update_loaded_shards();
}

void StepPace::on_run_end()
{
	for (const auto &[request, reference] : cluster_.env.references)
		end_row(request);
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
			end_row(request);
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
			end_row(request);
			recovering_.erase(request);
		}
}

void StepPace::start_new_requests()
{
	for (uint32_t request : facts_.requests_to_progress) {
		const bool goes_on = rows_.contains(request) || recovering_.contains(request);
		if (!goes_on && truth_.last_produced_step(request, facts_.connected_nodes) <= before_first_step)
			start_request(request);
	}
	if (facts_.requests_to_progress.empty())
		last_idle_at_ = cluster_.env.queue.now;
}

void StepPace::stop_measuring()
{
	recovering_.clear();
	rows_.clear();
	begun_chunks_.clear();
	last_idle_at_ = cluster_.env.queue.now;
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
	end_row(request);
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
	const int32_t last_step = truth_.last_step_replayable(request, facts_.connected_nodes);
	recovering = { .phase = RecoveryPhase::catching_up,
		.since = cluster_.env.queue.now,
		.last_step_at_start = last_step,
		.expected_s = catch_up_s(facts_, request, last_step) };
	if (recovering.expected_s <= 0)
		start_step(request, recovering);
}

// If the request had nothing to catch up on, its last step waits for no log. If a node was lost just now, the step may
// wait for its answer.
void StepPace::start_step(uint32_t request, RecoveringRequest &recovering)
{
	const bool has_caught_up = recovering.expected_s > 0;
	const int32_t last_step =
		std::max(truth_.last_produced_step(request, facts_.connected_nodes), before_first_step);
	const double logs_s = has_caught_up ? unwritten_logs_s(facts_, request, last_step) : 0;
	const double asked_in_vain_s = last_failed_at_ == cluster_.env.queue.now ? given_up_s(facts_.rates) : 0;
	recovering = { .phase = RecoveryPhase::stepping,
		.since = cluster_.env.queue.now,
		.last_step_at_start = last_step,
		.expected_s = all_stages_step_s(facts_, request, last_step + 1) +
			facts_.rates.stage_count * facts_.rates.lone_value_delay_s + logs_s + asked_in_vain_s };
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
	else {
		last_step_at_ = cluster_.env.queue.now;
		go_on_after_recovery(request, recovering);
		recovering_.erase(request);
	}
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

// It begins when its requester asks it, or when the one before it is done. The nodes may still have to notice a loss
// then, or the requester may not have reached them before. Neither is timed.
void StepPace::start_request(uint32_t request)
{
	const Requester *requester = cluster_.process_of_request(request);
	if (!requester)
		return;
	const Time since = std::max(requester->started_at(), last_step_at_);
	const Duration timeout = Duration::from_s(facts_.rates.timeout_s);
	if (since < last_idle_at_ || (last_failed_at_.is_set() && since < last_failed_at_ + timeout))
		return;
	const double before_first_chunk_s = request_arrival_s(facts_, requester->id()) +
		all_stages_step_s(facts_, request, 0) - following_step_s(facts_, request, 0);
	rows_[request] = { .part = RecoveryPart::prompt,
		.since = since,
		.first_step = before_first_step,
		.last_step = before_first_step,
		.expected_s = before_first_chunk_s };
}

// The step has just been made. A chunk that a stage had begun before may have waited for what was lost.
void StepPace::start_row_after(uint32_t request, int32_t step)
{
	const RequestSteps &steps = cluster_.env.references.at(request).steps;
	const bool is_of_prompt = step + 1 < steps.prompt_step_count();
	if (is_of_prompt) {
		const int32_t farthest = std::ranges::max(truth_.farthest_step_by_shard(request));
		if (step <= begun_chunks_.try_emplace(request, farthest + 1).first->second)
			return;
	} else if (steps.token_count(step) > 1)
		return;
	// One late step moves the ratio of n steps by 1/n of what it is late. Chosen by hand.
	constexpr int min_steps_in_a_row = 5;
	rows_[request] = { .part = is_of_prompt ? RecoveryPart::prompt : RecoveryPart::steady,
		.since = cluster_.env.queue.now,
		.first_step = step,
		.last_step = step,
		.min_count = min_steps_in_a_row };
}

// The chunks after the first step made count with it: the stages behind the one that caught up may have had that step's
// inputs before.
void StepPace::go_on_after_recovery(uint32_t request, const RecoveringRequest &recovering)
{
	const int32_t last_step = truth_.last_produced_step(request, facts_.connected_nodes);
	if (last_step + 1 < cluster_.env.references.at(request).steps.prompt_step_count())
		rows_[request] = { .part = RecoveryPart::prompt,
			.since = recovering.since,
			.first_step = recovering.last_step_at_start,
			.last_step = last_step,
			.expected_s = recovering.expected_s };
}

void StepPace::record_step(uint32_t request, int32_t last_step)
{
	if (last_step <= before_first_step)
		return;
	const auto it = rows_.find(request);
	if (it == rows_.end()) {
		start_row_after(request, last_step);
		return;
	}
	StepsInARow &row = it->second;
	if (last_step <= row.last_step)
		return;
	const Time now = cluster_.env.queue.now;
	const int32_t last_chunk = cluster_.env.references.at(request).steps.prompt_step_count() - 1;
	const int32_t step = row.part == RecoveryPart::prompt ? std::min(last_step, last_chunk) : last_step;
	row.expected_s += (step - row.last_step) * following_step_s(facts_, request, step);
	row.last_step = step;
	row.last_at = now;
	last_step_at_ = now;
	if (step == last_chunk) {
		end_row(request);
		start_row_after(request, step);
	}
}

void StepPace::end_row(uint32_t request)
{
	begun_chunks_.erase(request);
	const auto it = rows_.find(request);
	if (it == rows_.end())
		return;
	const StepsInARow &row = it->second;
	if (row.last_at.is_set() && row.last_step >= row.first_step + row.min_count)
		measured_.add({ .part = row.part,
			.request = request,
			.ended_at_s = facts_.now_s(),
			.took_s = common::ns_to_s((row.last_at - row.since).ns()),
			.expected_s = row.expected_s });
	rows_.erase(it);
}

}  // namespace simulator
