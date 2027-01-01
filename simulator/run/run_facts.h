// What a run is, from its options: its layout, devices, network, settings and model, and the conditions they make.
#pragma once
#include <algorithm>

#include "device/devices.h"
#include "device/network.h"
#include "planning/numbers.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "simulator/model/model_on_layout.h"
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

	// The longest that time_on, given a kind's slowdown, says of the kinds of device that the nodes are of.
	template <class TimeOn> double max_over_device_kinds(TimeOn time_on) const
	{
		double max_s = 0;
		for (const auto &[kind, of_kind] : devices.nodes_by_kind(layout.N))
			max_s = std::max(max_s, time_on(devices.slowdown_of(kind)));
		return max_s;
	}
};

}  // namespace simulator
