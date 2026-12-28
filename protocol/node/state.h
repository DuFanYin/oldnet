// A node's state as one value, for whoever runs or watches the node (Node::state), and the events between two such
// values. A node reports no events itself: whoever runs it reads its state after each input and compares it with the
// one before.
#pragma once
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// Every input that changes any of this ends in Node::reconcile, so what is read after an input agrees with itself.
struct NodeState {
	int32_t shard = no_shard;            // the shard it is on (no_shard: no process has started)
	bool is_loaded = false;              // that shard's weights are loaded, so it can compute
	std::vector<int32_t> stored_shards;  // the shards whose weights its storage holds, ascending
	struct PullState {                   // the pull of a shard's weights into its storage
		int32_t shard = no_shard;
		int32_t written_count = 0, range_count = 0;  // how many ranges are written, and of how many
		bool operator==(const PullState &) const = default;
	};
	std::optional<PullState> pull;  // none: it pulls no weights
	RequestId request;              // the request its lane computes (none: it computes none)
	// Which KV cache the lane record is about: the number changes when that KV cache is dropped (0: it computes no
	// request).
	uint32_t kv_cache_version = 0;
	LaneRecord lane_record;  // the lane's record of that request
	bool operator==(const NodeState &) const = default;
};

// One thing that happened to a node: its kind, and its values by name.
struct NodeEvent {
	using Value = std::variant<int64_t, std::vector<int32_t>>;
	std::string_view kind;
	std::vector<std::pair<std::string_view, Value>> values;
	bool operator==(const NodeEvent &) const = default;
};

// What happened to a node between two of its states, in the order it is to be read:
//
//   assigned         shard, was          it is on another shard (was -1: its process started)
//   pulled           shard, done, of     `done` of the `of` ranges of that shard's weights are in its storage: when
//                                        the pull begins, at each tenth, and at the end (then before `storage`)
//   storage          shards              its storage holds these shards' weights (all of them), after a change
//   ready            shard               its shard's weights are loaded
//   request_started  requester, request  its lane computes another request (requester -1: none)
//   dropped          cache               it dropped its KV cache of the request it still computes, which included the
//                                        steps up to this one (-1: no step yet)
//   step_done        step                its KV cache includes this step
//   step_started     step                it begins to compute this step
//
// A step that was started and not done was cut short: by `dropped`, or by an event that means another KV cache
// (`assigned`, `request_started`).
//
// A process that starts is compared with NodeState{}, the state of no process, so its first events are how it differs
// from that. One that starts with an empty storage has no `storage` event. Whoever reads the events must therefore
// reset a node to NodeState{} where its process starts.
std::vector<NodeEvent> events_between(const NodeState &before, const NodeState &after);

}  // namespace protocol
