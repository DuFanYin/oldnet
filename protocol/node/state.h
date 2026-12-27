// A node's state as whoever runs it reads it (Node::state): one value, the same for all that follow a node from
// outside. And the events between two such values: what happened to the node from one to the other. A node says none
// of this itself: whoever runs it reads its state after each input and holds it against the one before.
#pragma once
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// All of it is as of the node's last settle; every input that changes any of it settles.
struct NodeState {
	int32_t shard = -1;		// the shard it is on (-1: none: no process has started)
	bool loaded = false;		// that shard's weights are loaded: it can compute
	std::vector<int32_t> stored;	// the shards whose weights its storage holds, ascending
	struct Pull {			// a shard's weights being pulled into its storage
		int32_t shard = -1;
		int32_t done = 0, of = 0;	// the ranges written, of so many
		bool operator==(const Pull &) const = default;
	};
	std::optional<Pull> pull;	// (none: it pulls no weights)
	RequestId request;		// the one its lane computes (none: it computes none)
	// which KV cache of its lane the record's is: another number once that one is dropped (0: it computes no request)
	uint32_t kv_cache = 0;
	LaneRecord rec;			// the lane's record of that request
	bool operator==(const NodeState &) const = default;
};

// One thing that happened to a node: its kind, and what it carries, each by name.
struct NodeEvent {
	using Value = std::variant<int64_t, std::vector<int32_t>>;
	std::string_view kind;
	std::vector<std::pair<std::string_view, Value>> with;
	bool operator==(const NodeEvent &) const = default;
};

// What happened to a node between two of its states, in the order it is to be read in:
//
//   assigned  shard, was     it is on another shard (was -1: its process started)
//   pulled    shard, done,   how far that shard's weights are pulled into its storage, in ranges: as the pull begins,
//             of             as each tenth of them is written, and once they all are
//   stores    shards         its storage holds these shards' weights: all of them, said when that changes
//   ready     shard          its shard's weights are loaded
//   computes  requester,     its lane computes another request (requester -1: none)
//             request
//   dropped   cache          it let go of its KV cache of the request it computes, which included that step
//   through   step           its KV cache includes that step
//   step      step           it begins to compute that step
//
// A step begun and not gone through was cut short: by `dropped`, or by any event that says its KV cache is another's
// (assigned, computes). A process that starts is held against NodeState{}, the state of no process: what it says
// first is how it differs from that, so one that starts with an empty storage says no `stores`, and whoever reads the
// events takes a node's state as NodeState{} from where its process starts.
std::vector<NodeEvent> events(const NodeState &before, const NodeState &after);

}	// namespace protocol
