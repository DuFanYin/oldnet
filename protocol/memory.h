// What a node holds of the protocol's at most, item by item, as a node's budget counts it (runtime/node/budget.h) and the
// simulator checks every node against it: a request's values, kept and in flight, and the checkpoints in memory. They
// follow from the layout, the link, the settings and the bytes a token of each kind of value is, not from a model: the
// runtime gives the model's (model/costs/layer_costs.h), the simulator its stand-in's, and both sum alike.
#pragma once
#include <cstdint>

#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/settings.h"

namespace protocol {

// A token's bytes of each kind of value a stage makes or takes
struct ValueBytes {
	uint64_t sums = 0;		// a layer's all-reduces' sums (but the PLE layer's own)
	uint64_t ple_sum = 0;		// the PLE layer's own all-reduce's sum
	uint64_t partial_most = 0;	// the largest partial sum
	uint64_t hand = 0;		// what the stage hands on
	uint64_t handoff = 0;		// a partial sum of the handoff (and the handoff's sum, as large)
};

// A request's values on a node of a stage of P shards: per layer of the stage, of the PLE layer's own all-reduce, and
// besides; kept (retention) and in flight
struct RequestValues {
	uint64_t kept_layer = 0, kept_ple = 0, kept = 0, flight_layer = 0, flight_ple = 0, flight = 0;
	uint64_t of_stage(uint64_t layers, bool ple) const
	{
		return layers * (kept_layer + flight_layer) + (ple ? kept_ple + flight_ple : 0) + kept + flight;
	}
};
RequestValues request_values_most(const Layout &layout, const Link &link, const Settings &s, const ValueBytes &b);

// The checkpoints a node holds in memory, of the largest, most bytes: what waits to be written and the copies coming to
// it, within the storage's cap; one being written and one KV cache made or taken whole; and those it gives, its copies to
// the storage locations and those pulled of its storage alike, at most checkpoints_given_most at once
uint64_t checkpoints_held_most(const Layout &layout, uint64_t most);

}	// namespace protocol
