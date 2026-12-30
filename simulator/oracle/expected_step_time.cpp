#include "simulator/oracle/expected_step_time.h"

#include <algorithm>
#include <set>

#include "common/indexed_vector.h"
#include "protocol/serving/log.h"
#include "simulator/oracle/copies_under_way.h"

using namespace protocol;

namespace simulator {

const RecoveryRates::Step &step_rates(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RequestSteps &steps = facts.truth.cluster.env.references.at(request).steps;
	const bool is_chunk = steps.token_count(std::clamp(step, 0, steps.step_count() - 1)) > 1;
	return is_chunk ? facts.rates.chunk_step : facts.rates.token_step;
}

double with_requests_taking_turns_s(const RecoveryFacts &facts, double step_s)
{
	return step_s * static_cast<double>(std::max<size_t>(1, facts.requests_to_progress.size()));
}

static IndexedVector<int> pacing_device_kinds(const RecoveryFacts &facts)
{
	const SimulationEnvironment &env = facts.truth.cluster.env;
	IndexedVector<std::set<int>> kinds(env.layout.S);
	for (const auto &[node, shard] : facts.truth.nodes_with_loaded_shard())
		kinds[shard].insert(env.devices.kind_or_nominal(node));
	return facts.rates.token_step.pacing_device_kinds(kinds);
}

// ---- a step

double all_stages_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RecoveryRates::Step &rates = step_rates(facts, request, step);
	const double step_s = rates.all_stages_s(pacing_device_kinds(facts));
	const double log_s = rates.max_log_s();
	const bool may_be_delayed = facts.rates.max_storage_turn_s + log_s > step_s;  // by copies
	double delayed_step_s = 0;
	if (may_be_delayed) {
		// The step also reads the table rows of the token before it. If every storage with a stage's tables is
		// busy with copies, that read waits for a turn too, and only one step goes by for each turn.
		const CopiesUnderWay copies(facts.truth);
		const int steps_per_turn = copies.delay_table_rows() ? 1 : max_unwritten_steps;
		delayed_step_s = copies.min_step_s(facts.rates, log_s, steps_per_turn);
	}
	return with_requests_taking_turns_s(facts, std::max(step_s, delayed_step_s));
}

double step_made_again_s(const RecoveryFacts &facts, const RecoveryRates::Step &rates)
{
	const IndexedVector<int> device_kind_by_stage = pacing_device_kinds(facts);
	const int slowest = rates.slowest_stage(device_kind_by_stage);
	const double step_s = rates.made_again_s(slowest, device_kind_by_stage);
	const double log_s = rates.stages[slowest].log_s;
	const bool may_be_delayed = facts.rates.max_storage_turn_s + log_s > step_s;  // by copies
	const double delayed_step_s =
		may_be_delayed ? CopiesUnderWay(facts.truth).min_step_s(facts.rates, log_s, max_unwritten_steps) : 0;
	return with_requests_taking_turns_s(facts, std::max(step_s, delayed_step_s));
}

double following_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const bool is_of_prompt = step < facts.truth.cluster.env.references.at(request).steps.prompt_step_count();
	return is_of_prompt ? step_made_again_s(facts, step_rates(facts, request, step))
			    : all_stages_step_s(facts, request, step);
}

double given_up_s(const RecoveryRates &rates) { return Timing::retry_intervals_before_given_up * rates.first_answer_s; }

// The number of the last request, asked and answered; the request's own number said; the request asked for and given:
// five ways. The requester asks for the number of one node after another, from the one that its endpoint gives, each
// until it is unresponsive.
double request_arrival_s(const RecoveryFacts &facts, int requester)
{
	const SimulatedCluster &cluster = facts.truth.cluster;
	const int nodes = cluster.env.layout.N;
	int gone = 0;
	while (gone < nodes && !cluster.is_running((requester + gone) % nodes))
		gone++;
	constexpr double round_trips = 2.5;
	return round_trips * facts.rates.first_answer_s + gone * given_up_s(facts.rates);
}

double unwritten_logs_s(const RecoveryFacts &facts, uint32_t request, int32_t last_step)
{
	const RecoveryRates::Step &rates = step_rates(facts, request, last_step);
	return max_unwritten_steps * rates.stages[rates.slowest_stage(pacing_device_kinds(facts))].log_s;
}

}  // namespace simulator
