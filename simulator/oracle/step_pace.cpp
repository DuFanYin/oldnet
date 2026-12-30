#include "simulator/oracle/step_pace.h"

#include <algorithm>
#include <set>

#include "common/numbers.h"
#include "common/time.h"
#include "simulator/oracle/expected_catch_up.h"
#include "simulator/oracle/expected_step_time.h"
#include "simulator/oracle/step_schedule.h"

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
void StepPace::on_nodes_failed(Time failed)
{
	last_failed_at_ = cluster_.env.queue.now;
	for (uint32_t request : facts_.requests_to_progress)
		end_row(request, failed);
	for (auto &[request, recovering] : recovering_)
		cut_short(request, recovering, failed, "a node was lost, and it began again");
	update_loaded_shards();
}

void StepPace::on_run_end()
{
	for (const auto &[request, reference] : cluster_.env.references)
		end_row(request, cluster_.env.queue.now);
}

void StepPace::update_loaded_shards()
{
	std::set<int> shards;
	for (const auto &[node, shard] : truth_.nodes_with_loaded_shard())
		shards.insert(shard);
	is_every_shard_loaded_ = std::ssize(shards) == cluster_.env.layout.S;
	if (!is_every_shard_loaded_) {
		for (uint32_t request : facts_.requests_to_progress) {
			cut_short(request, recovering_[request], cluster_.env.queue.now,
				"a shard was left with no node that computes");
			end_row(request, cluster_.env.queue.now);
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
			end_row(request, last_step_at_);
			if (const auto it = recovering_.find(request); it != recovering_.end()) {
				cut_short(request, it->second, cluster_.env.queue.now,
					"its request was over, or no longer to go on");
				recovering_.erase(it);
			}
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
	const std::string reason = "the nodes no longer all reach each other, or cannot compute a request";
	for (auto &[request, recovering] : recovering_)
		cut_short(request, recovering, cluster_.env.queue.now, reason);
	for (const auto &[request, row] : rows_)
		measured_.leave_unjudged(row.part, reason);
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
		if (const MeasuredPart part = measured_until(cluster_.env.queue.now, request, recovering);
			part.is_slow())
			slow.push_back(describe(part) + ", and has not yet");
	}
	return slow;
}

// ---- a request that some shard is behind

void StepPace::start_catching_up_if_behind(uint32_t request)
{
	if (!is_every_shard_loaded_ || recovering_.contains(request) || !is_behind(request))
		return;
	end_row(request, cluster_.env.queue.now);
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
	if (recovering.expected_s > 0)
		recovering.expected_s += asked_in_vain_s();
	else
		start_step(request, recovering);
	recovering.expected_s += later_request_kept_s(request);
}

// A node computes one request, the first of those that lack a token. If it has steps of a later one in its KV cache, it
// goes over only once no node has said for a failure timeout that it has all tokens of this one
// (RequestHeaders::choose_request).
double StepPace::later_request_kept_s(uint32_t request) const
{
	const auto goes_on = [&](uint32_t other) {
		return other != request &&
			truth_.last_produced_step(other, facts_.connected_nodes) + 1 <
			cluster_.env.references.at(other).steps.step_count();
	};
	const bool is_any_kept = std::ranges::any_of(truth_.nodes_with_loaded_shard(), [&](const auto &loaded) {
		return std::ranges::any_of(cluster_.nodes[loaded.node].compute.kv_caches, [&](const auto &entry) {
			const auto &kv_cache = entry.second;
			return kv_cache.position_count > 0 && goes_on(cluster_.env.number_in_run(kv_cache.request));
		});
	});
	return is_any_kept ? facts_.rates.timeout_s : 0;
}

// If a node was lost just now, the first step from here on may wait for its answer.
double StepPace::asked_in_vain_s() const
{
	return last_failed_at_ == cluster_.env.queue.now ? given_up_s(facts_.rates) : 0;
}

// If the request had nothing to catch up on, its next step waits for no log.
void StepPace::start_step(uint32_t request, RecoveringRequest &recovering)
{
	const bool has_caught_up = recovering.expected_s > 0;
	const int32_t last_step =
		std::max(truth_.last_produced_step(request, facts_.connected_nodes), before_first_step);
	StepSchedule schedule = has_caught_up ? StepSchedule::after_catch_up(facts_, request, last_step)
					      : StepSchedule(facts_.rates.stage_count);
	recovering = { .phase = RecoveryPhase::stepping,
		.since = cluster_.env.queue.now,
		.last_step_at_start = last_step,
		.expected_s = schedule.add_step(facts_, request, last_step + 1) +
			facts_.rates.stage_count * facts_.rates.lone_value_delay_s + asked_in_vain_s() };
}

// It waits again.
void StepPace::cut_short(uint32_t request, RecoveringRequest &recovering, Time until, const std::string &reason)
{
	if (recovering.phase != RecoveryPhase::waiting)
		measured_.cut_short(measured_until(until, request, recovering), reason);
	recovering = {};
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
	MeasuredPart part = measured_until(cluster_.env.queue.now, request, recovering);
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
MeasuredPart StepPace::measured_until(Time until, uint32_t request, const RecoveringRequest &recovering) const
{
	return { .part = recovering.phase == RecoveryPhase::stepping ? RecoveryPart::resumed : RecoveryPart::caught_up,
		.request = request,
		.ended_at_s = facts_.now_s(),
		.took_s = common::ns_to_s((std::max(until, recovering.since) - recovering.since).ns()),
		.expected_s = recovering.expected_s,
		.besides_s = facts_.rates.longest_outage_s };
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
	if (since < last_idle_at_ || (last_failed_at_.is_set() && since < last_failed_at_ + timeout)) {
		measured_.leave_unjudged(RecoveryPart::prompt, "it began before the nodes were known to be there");
		return;
	}
	rows_.insert_or_assign(request,
		StepsInARow{ .part = RecoveryPart::prompt,
			.since = since,
			.first_step = before_first_step,
			.last_step = before_first_step,
			.expected_s = request_arrival_s(facts_, requester->id()),
			.schedule = StepSchedule(facts_.rates.stage_count) });
}

// The step has just been made. A chunk that a stage had begun before may have waited for what was lost.
void StepPace::start_row_after(uint32_t request, int32_t step)
{
	const RequestSteps &steps = cluster_.env.references.at(request).steps;
	const bool is_of_prompt = step + 1 < steps.prompt_step_count();
	if (is_of_prompt) {
		const int32_t farthest = std::ranges::max(truth_.farthest_step_by_shard(request));
		const auto [begun, is_first] = begun_chunks_.try_emplace(request, farthest + 1);
		if (is_first)
			measured_.leave_unjudged(RecoveryPart::prompt, "its next chunks were begun before a loss");
		if (step <= begun->second)
			return;
	}
	// One late step moves the ratio of n steps by 1/n of what it is late. Chosen by hand.
	constexpr int min_steps_in_a_row = 5;
	rows_.insert_or_assign(request,
		StepsInARow{ .part = is_of_prompt ? RecoveryPart::prompt : RecoveryPart::steady,
			.since = cluster_.env.queue.now,
			.first_step = step,
			.last_step = step,
			.schedule = StepSchedule::after(facts_, request, step),
			.min_count = min_steps_in_a_row });
}

// The chunks after the first step made count with it: the stages behind the one that caught up may have had that step's
// inputs before.
void StepPace::go_on_after_recovery(uint32_t request, const RecoveringRequest &recovering)
{
	const int32_t last_step = truth_.last_produced_step(request, facts_.connected_nodes);
	if (last_step + 1 < cluster_.env.references.at(request).steps.prompt_step_count())
		rows_.insert_or_assign(request,
			StepsInARow{ .part = RecoveryPart::prompt,
				.since = recovering.since,
				.first_step = recovering.last_step_at_start,
				.last_step = last_step,
				.expected_s = recovering.expected_s,
				.schedule = StepSchedule::after(facts_, request, last_step) });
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
	while (row.last_step < step)
		row.expected_s += row.schedule.add_step(facts_, request, ++row.last_step);
	row.last_at = now;
	last_step_at_ = now;
	if (step == last_chunk) {
		end_row(request, now);
		start_row_after(request, step);
	}
}

void StepPace::end_row(uint32_t request, Time until)
{
	begun_chunks_.erase(request);
	const auto it = rows_.find(request);
	if (it == rows_.end())
		return;
	const StepsInARow &row = it->second;
	const bool has_step_to_make = row.last_step + 1 < cluster_.env.references.at(request).steps.step_count();
	if (has_step_to_make) {
		StepsInARow with_next = row;
		with_next.expected_s += with_next.schedule.add_step(facts_, request, row.last_step + 1);
		if (const MeasuredPart part = measured_until(until, request, with_next); part.is_slow()) {
			measured_.add(part);
			rows_.erase(it);
			return;
		}
	}
	if (row.last_at.is_set() && row.last_step >= row.first_step + row.min_count)
		measured_.add(measured_until(row.last_at, request, row));
	else
		measured_.leave_unjudged(row.part, "it was cut short after too few steps");
	rows_.erase(it);
}

MeasuredPart StepPace::measured_until(Time until, uint32_t request, const StepsInARow &row) const
{
	return { .part = row.part,
		.request = request,
		.ended_at_s = facts_.now_s(),
		.took_s = common::ns_to_s((std::max(until, row.since) - row.since).ns()),
		.expected_s = row.expected_s,
		.besides_s = facts_.rates.longest_outage_s };
}

}  // namespace simulator
