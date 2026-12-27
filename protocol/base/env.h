// What stays the same as long as a node lives: its number, the group's layout, terms and timetable, the group's
// identity, the value graph. The node builds one; a unit that reads any of it keeps a reference to it.
#pragma once
#include <cstdint>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace protocol {

struct Env {
	// group: the group's identity, a digest of the other three (group_identity)
	Env(int id, const Layout &layout, const Terms &terms, const Timing &times, uint32_t group)
		: id(id), layout(layout), terms(terms), times(times), group(group), graph(layout, terms)
	{
	}
	const int id;
	const Layout &layout;
	const Terms terms;
	const Timing times;
	const uint32_t group;
	const Graph graph;
};

}	// namespace protocol
