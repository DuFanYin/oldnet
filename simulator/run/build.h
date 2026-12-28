// Builds a run from its options: the layout, the devices, the settings, the conditions, and the cluster with its
// requests and faults. Also works out how long the run and a recovery in it may take, and the rates a recovery is
// judged by.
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
// The nodes' devices. Throws std::invalid_argument for a kind that no run could use (device/kinds.h), and for a slow
// node that does not exist or is of another kind already.
device::Devices devices_of(const SimulateOptions &options);
// The options' settings. Of those not given (SimulateOptions::given), the ones about time and rate follow from the
// network (set_from_network), and the failure timeout from the run's conditions (planning::failure_timeout_ms).
protocol::Settings run_settings(const SimulateOptions &options);
// The plan of a run with model data (SimulateOptions::model_data). Throws std::invalid_argument if the data is of
// another layout.
planning::Budget plan_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
// The conditions of a run (planning/numbers.h). What the model costs is taken from its profile.
planning::Conditions conditions_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
// The cluster of a run with this seed, with its faults scheduled. bad: set to true if a fault does not parse. Throws
// std::invalid_argument if no group may run on the layout; and, with model data, if the data is of another layout or
// the plan does not fit the nodes.
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &options, uint64_t seed, bool *bad = nullptr);

// What the oracle judges recoveries by: the longest a whole one may take, and the rates its parts are held against.
RecoveryBound recovery_bound_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
RecoveryRates rates_of(
	const SimulateOptions &options, const protocol::Layout &layout, const protocol::Settings &settings);
// The longest a run may take.
uint64_t latest_end_ns(const SimulateOptions &options, const SimulatedCluster &cluster);
// How long after its start a request's last token is due at the latest, in seconds, if nothing is lost. It is the time
// of its steps through every stage and the head, on the nodes the run starts with (rates_of), times what the oracle
// allows for steady steps (max_ratio_of). A scenario uses it to place a fault after a request is made, whatever the
// settings.
double longest_unharmed_request_s(const SimulateOptions &options);

}  // namespace simulator
