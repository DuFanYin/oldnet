#include "simulator/oracle/expected_step_time.h"

#include <algorithm>
#include <vector>

#include "common/indexed_vector.h"
#include "protocol/serving/log.h"
#include "simulator/oracle/resource_shares.h"

using namespace protocol;

namespace simulator {

double beside_copies_s(const RecoveryFacts &facts, double step_s, double log_s, RowsRead rows)
{
	const double turn_s = facts.rates.max_storage_turn_s;
	if (turn_s <= 0)
		return step_s;
	const CopiesUnderWay copies(facts.truth);
	// Such a read comes at any moment of the turn, so it waits for half of one on average.
	if (rows == RowsRead::as_it_begins && copies.delay_table_rows())
		return std::max(step_s + turn_s / 2, copies.min_step_s(facts.rates, log_s, 1));
	return std::max(step_s, copies.min_step_s(facts.rates, log_s, max_unwritten_steps));
}

double step_made_again_s(const RecoveryFacts &facts, const RecoveryRates::Step &rates)
{
	const IndexedVector<int> device_kind_by_stage = pacing_device_kinds(facts);
	const int slowest = rates.slowest_stage(device_kind_by_stage);
	const double step_s = rates.made_again_s(slowest, device_kind_by_stage);
	const double log_s = rates.stages[slowest].log_s;
	return beside_copies_s(facts, step_s, log_s, RowsRead::ahead);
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

}  // namespace simulator
