// Builds a run from its options, and works out how long it and a recovery in it may take.
#pragma once
#include <cstdint>
#include <memory>

#include "common/time.h"
#include "device/devices.h"
#include "planning/budget.h"
#include "planning/numbers.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/oracle/oracle.h"
#include "simulator/oracle/recovery_rates.h"
#include "simulator/run/options.h"

namespace simulator {

// What the options of a run come to. It is worked out once: what plans the run, builds it and judges it all goes by it.
struct RunFacts {
	// The options must outlive it. Throws std::invalid_argument if no group may run on the layout; for a kind that
	// no run could use (device/kinds.h); for a slow node that does not exist or is of another kind already; and if
	// the model's profile is of another layout.
	explicit RunFacts(const SimulateOptions &run_options);
	RunFacts(SimulateOptions &&) = delete;  // options that are a temporary would not outlive it

	const SimulateOptions &options;
	const protocol::Layout layout;
	const device::Devices devices;
	const device::NetworkSpec network;  // with the nominal device's core, as in the plan of a real run
	// Of the settings not given (SimulateOptions::given), the ones about time and rate follow from the network
	// (set_from_network), and the failure timeout from the run's conditions (planning::run_settings).
	const protocol::Settings settings;
	const ModelOnLayout model;
	const planning::Conditions conditions;

	// The share of datagrams that are lost, or so late that they are asked for again. Times are divided by the
	// share that arrives, so it stays below 1.
	double lost_share() const;
	double lost_ask_share() const;  // of asks: the ask or its answer is lost
};

// Only with SimulateOptions::model_data. Throws std::invalid_argument if the data is of another layout.
planning::Budget plan_of(const RunFacts &facts);
// Throws std::invalid_argument if a fault is not valid; and, with model data, if the data is of another layout or the
// plan does not fit the nodes.
[[nodiscard]] std::unique_ptr<SimulatedCluster> build(const RunFacts &facts, uint64_t seed);

// What the oracle judges recoveries by.
RecoveryRates rates_of(const RunFacts &facts);
RecoveryBound recovery_bound_of(const RunFacts &facts, const RecoveryRates &rates);
// The longest a run may take.
protocol::Time latest_end_at(const RunFacts &facts, const SimulatedCluster &cluster);
// How long after its start a request's last token is due at the latest, if nothing is lost: the time of its steps on
// the nodes that the run starts with, times unharmed_request_margin. The steps' time is an average, so one request
// may take longer than it; the margin is what a run waits for it before the request counts as not done.
inline constexpr double unharmed_request_margin = 1.4;
double longest_unharmed_request_s(const RunFacts &facts);

}  // namespace simulator
