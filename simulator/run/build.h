// A run built: its layout and settings of the options (with a model's data, the planning's), its conditions, its
// cluster with its requesters and its faults; the longest it, and a recovery in it, may take, and what sets a recovery's pace.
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
#include "simulator/run/options.h"

namespace simulator {

protocol::Layout layout_of(const SimulateOptions &o);
device::Devices devices_of(const SimulateOptions &o);	// the nodes'
// the settings wanted: the options', the times that follow from the network (derive_times), but those the options set
protocol::Settings wanted(const SimulateOptions &o);
// the plan of a run with a model's data (std::invalid_argument: the data is of another layout)
planning::Budget planned(const SimulateOptions &o, const protocol::Layout &layout, const protocol::Settings &set);
// the conditions of a run (planning/numbers.h), as its simulation has them
planning::Conditions conditions_of(const SimulateOptions &o, const protocol::Layout &layout, const protocol::Settings &set);
// the cluster of a run of o with seed, its faults scheduled (bad: one did not parse).
// With a model's data (SimulateOptions::data) its settings are the planning's: std::invalid_argument if the data is not
// of the run's layout, or the plan's heaviest node does not fit the device
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &o, uint64_t seed, bool *bad = nullptr);
Recovery recovery_of(const SimulateOptions &o, const protocol::Layout &layout, const protocol::Settings &set);	// (Oracle)
Rates rates_of(const SimulateOptions &o, const protocol::Layout &layout, const protocol::Settings &set);		// (Pace)
uint64_t longest(const SimulateOptions &o, const SimulatedCluster &sim);	// the longest a run may take, ns
// Within how long of its start a request's last token is to be made with nothing lost, s: each of its steps through
// every stage and the head as the run's facts have it take on the nodes it starts with (rates_of), as many times over as the oracle lets a request
// that goes on be (Pace::most, of walked). What a scenario goes by whose faults are to fall once a request is made, at
// whatever pace the run's settings have it go
double made_within(const SimulateOptions &o);

}	// namespace simulator
