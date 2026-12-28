// Builds a run from its options, and works out how long it and a recovery in it may take.
#pragma once
#include <cstdint>
#include <memory>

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

protocol::Layout layout_of(const SimulateOptions &options);
// Throws std::invalid_argument for a kind that no run could use (device/kinds.h), and for a slow node that does not
// exist or is of another kind already.
device::Devices devices_of(const SimulateOptions &options);
// Of the settings not given (SimulateOptions::given), the ones about time and rate follow from the
// network (set_from_network), and the failure timeout from the run's conditions (planning::failure_timeout_ms).
protocol::Settings run_settings(const SimulateOptions &options);
// Only with SimulateOptions::model_data. Throws std::invalid_argument if the data is of another layout.
planning::Budget plan_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
planning::Conditions conditions_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
// Throws std::invalid_argument if a fault is not valid; if no group may run on the layout; and, with model data, if the
// data is of another layout or the plan does not fit the nodes.
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &options, uint64_t seed);

// What the oracle judges recoveries by.
RecoveryBound recovery_bound_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
RecoveryRates rates_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
// The longest a run may take.
uint64_t latest_end_at(const SimulateOptions &options, const SimulatedCluster &cluster);
// How long after its start a request's last token is due at the latest, if nothing is lost: the time of its steps on
// the nodes that the run starts with, times what the oracle allows for steady steps (max_ratio_of).
double longest_unharmed_request_s(const SimulateOptions &options);

}  // namespace simulator
