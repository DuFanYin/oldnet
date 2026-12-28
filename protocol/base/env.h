// What stays the same for a node's whole life. The node builds one, and its units keep a reference to it.
#pragma once
#include <cstdint>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace protocol {

struct Env {
	const int id;
	const Layout &layout;
	const GroupConfig config;
	const Timing timing;
	const uint32_t group_id;
	const Graph graph;
	const Link own_link;

	// group_id: make_group_id of the layout, the configuration and the timing.
	Env(int id, const Layout &layout, const GroupConfig &group_config, const Timing &timing, uint32_t group_id)
		: id(id),
		  layout(layout),
		  config(group_config),
		  timing(timing),
		  group_id(group_id),
		  graph(layout, group_config),
		  own_link(group_config.link)
	{
	}

	// How many providers the node's downlink takes in at once, each with an uplink of the group's link.
	int max_providers() const { return own_link.max_providers(config.link); }
	// How long after an ask a value still missing is asked for again, whichever node was asked.
	uint64_t retry_interval() const { return timing.retry_interval(config.link); }
};

}  // namespace protocol
