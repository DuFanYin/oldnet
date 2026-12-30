#include "simulator/oracle/step_schedule.h"

#include <algorithm>
#include <ranges>

#include "simulator/oracle/expected_step_time.h"

using namespace protocol;

namespace simulator {

StepSchedule::StepSchedule(int stage_count) { stages_.assign(stage_count, {}); }

StepSchedule StepSchedule::after(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	// What more steps leave unwritten is no longer.
	constexpr int steps_looked_at = max_unwritten_steps + 2;
	StepSchedule schedule(facts.rates.stage_count);
	for (int32_t made = std::max(step + 1 - steps_looked_at, 0); made <= step; made++)
		schedule.add_step(facts, request, made);
	return schedule;
}

StepSchedule StepSchedule::after_catch_up(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RecoveryRates::Step &rates = step_rates(facts, request, step);
	StepSchedule schedule(facts.rates.stage_count);
	for (int stage = 0; stage < schedule.stages_.size(); stage++) {
		double written_at_s = 0;
		for (double &of_step_s : schedule.stages_[stage].written_at_s)
			of_step_s = written_at_s += rates.stages[stage].log_s;
	}
	return schedule;
}

double StepSchedule::add_step(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RecoveryRates::Step &rates = step_rates(facts, request, step);
	const common::IndexedVector<int> device_kind_by_stage = pacing_device_kinds(facts);
	const int32_t last_chunk = facts.truth.cluster.env.references.at(request).steps.prompt_step_count() - 1;
	double input_at_s = step <= last_chunk ? 0 : last_made_at_s_;
	for (int stage = 0; stage < stages_.size(); stage++) {
		Stage &on = stages_[stage];
		const RecoveryRates::Step::Stage &takes = rates.stages[stage];
		const double begins_at_s = std::max({ input_at_s, on.free_at_s, on.written_at_s.front() });
		on.free_at_s = begins_at_s + takes.step_s(device_kind_by_stage[stage]);
		const double written_at_s = std::max(on.written_at_s.back(), on.free_at_s) + takes.log_s;
		std::ranges::rotate(on.written_at_s, on.written_at_s.begin() + 1);
		on.written_at_s.back() = written_at_s;
		input_at_s = on.free_at_s;
	}
	const double made_at_s = step < last_chunk ? input_at_s : input_at_s + rates.token_s(device_kind_by_stage);
	const double step_s = made_at_s - last_made_at_s_;
	last_made_at_s_ = made_at_s;
	const RowsRead rows = step <= last_chunk ? RowsRead::ahead : RowsRead::as_it_begins;
	return beside_copies_s(facts, step_s, rates.max_log_s(), rows);
}

}  // namespace simulator
