// The moments of a run that a fault can be aimed at (faults.h). Each belongs to a decision: `before`, when its facts
// begin to come together, or `after`, once it is made.
// Moments are seen from outside, by comparing a node's state (protocol::NodeState) before and after an input, and by
// counting a requester's tokens. The protocol knows nothing of them.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include "protocol/base/names.h"
#include "protocol/node/node.h"

namespace simulator {

// All nodes order the requests alike, so only the first node to begin a request, or to put it off for another, counts.
enum class Decision : uint8_t {
	begin,    // the first node starts to compute a request; before: its requester starts to ask
	put_off,  // the first node switches from an unfinished request to an earlier one
	replay,   // a node without a KV cache begins to recompute the steps in its log
	leave,    // a node leaves its shard for another
	done,     // a requester has its last token; before: it has all but the last
	token,    // a requester has one more token: a clock that follows the run
};

struct DecisionPoint {
	Decision decision = Decision::token;
	bool is_made = true;  // false: before
	auto operator<=>(const DecisionPoint &) const = default;
	// The others come at a requester: it starts to ask, or takes a token.
	bool is_of_a_node() const { return is_made && decision != Decision::done && decision != Decision::token; }
};

struct Moment {
	Decision decision = Decision::token;
	bool is_made = true;                     // false: before
	int node = protocol::no_node;            // the node that decides (no_node: a requester's moment)
	int shard = protocol::no_shard;          // the shard it belongs to; for `leave`, the one left (no_shard: none)
	int shard_to_read = protocol::no_shard;  // the shard whose stored data is needed next (no_shard: none)
	bool operator==(const Moment &) const = default;
	// "after-leave". nullopt: no such moment.
	static std::optional<DecisionPoint> parse_moment_name(const std::string &name);
	std::string str() const;
};

class Moments {
public:
	using Then = std::function<void(const Moment &)>;
	// Calls `then` once, at the k-th moment of this kind (from 1).
	void call_at_moment(DecisionPoint point, int nth, Then then)
	{
		waiting_.emplace(Key{ .point = point, .nth = nth }, std::move(then));
	}

	// A node's state over one input. is_put_off: the request it computed before is still in its queue, behind the
	// one it computes now.
	void record_node_change(
		int node, const protocol::NodeState &before, const protocol::NodeState &now, bool is_put_off);
	void record_request_start() { record_moment({ .decision = Decision::begin, .is_made = false }); }
	void record_tokens(int count_before, int count_now, int asked_count);
	int count_of(Decision decision) const;  // made so far

	Then on_every_moment;  // if set

private:
	struct Key {
		DecisionPoint point;
		int nth;
		auto operator<=>(const Key &) const = default;
	};
	void record_moment(const Moment &moment);

	std::multimap<Key, Then> waiting_;
	std::map<DecisionPoint, int> count_;
	std::set<protocol::RequestId> begun_;
	// Each request put off, with the one computed instead.
	std::set<std::pair<protocol::RequestId, protocol::RequestId>> put_off_;
};

}  // namespace simulator
