// What stays the same for a node's whole life: its number, the layout, the group's configuration, the timing and the
// graph. The node builds one, and its units keep a reference to it.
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
	const Link own_link;  // how fast it sends and receives

	// group_id: the digest of the layout, the configuration and the timing (make_group_id)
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

	// How many providers the node's downlink takes in at once, if each has the group's link.
	int max_providers() const { return own_link.max_providers(config.link); }
	// How long after an ask a value is asked for again, by the group's link, whichever node was asked.
	uint64_t retry_interval() const { return timing.retry_interval(config.link); }
};

}  // namespace protocol
