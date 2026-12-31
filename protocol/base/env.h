// What stays the same for a node's whole life. The node builds one, and its units keep a reference to it.
#pragma once
#include <cstdint>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace protocol {

struct Env {
	const int32_t id;
	const Layout &layout;
	const GroupConfig config;
	const Timing timing;
	const uint32_t group_id;  // make_group_id of the layout, the configuration and the timing
	// protocol::step_uplink_time of the settings and the layout: how long a lower priority may wait behind a step.
	// Like those above it has no default: whoever builds an Env and leaves it out gets a warning.
	const Duration step_uplink_time;
	const Graph graph{ layout, config };
	const Link own_link = config.link;

	// How many providers the node's downlink takes in at once, each with an uplink of the group's link.
	int max_providers() const { return own_link.max_providers(config.link); }
	// How long after an ask a value still missing is asked for again, whichever node was asked.
	Duration retry_interval() const { return timing.retry_interval(config.link); }
};

}  // namespace protocol
