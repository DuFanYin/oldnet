// The moments of a run that a fault can be aimed at (faults.h). The hard case for the protocol is a fault during a
// decision that cannot be taken back, made on facts that were true a moment ago. So each moment belongs to a decision:
// `before`, when its facts begin to come together, or `after`, once it is made.
// Moments are seen from outside, by comparing a node's state (protocol::NodeState) before and after an input, and by
// counting a requester's tokens. The protocol knows nothing of them.
// All nodes order the requests alike, so when a request is begun or put off, only the first node to do so counts as
// deciding it.
#pragma once
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include "protocol/base/names.h"
#include "protocol/node/node.h"

namespace simulator {

// The decisions. moments.cpp has the names that faults give them. There is none for "this node takes that one for
// failed": it shows only in what follows, such as a node moving to another shard.
enum class Decision {
	begin,    // the first node starts to compute a request; before: its requester starts to ask
	put_off,  // a node switches from an unfinished request to an earlier one
	replay,   // a node without a KV cache begins to recompute the steps in its log
	leave,    // a node leaves its shard for another
	done,     // a requester has its last token; before: it has all but the last
	token,    // a requester has one more token: a clock that follows the run
};

// A kind of moment: the decision, and whether it is made (after) or about to be made (before).
struct DecisionPoint {
	Decision decision = Decision::token;
	bool is_made = true;
	auto operator<=>(const DecisionPoint &) const = default;
	// Whether it comes at a node. The others come at a requester: it starts to ask, or takes a token. No node
	// decides there.
	bool is_of_a_node() const { return is_made && decision != Decision::done && decision != Decision::token; }
};

struct Moment {
	Decision decision = Decision::token;
	bool is_made = true;                     // false: before
	int node = protocol::no_node;            // the node that decides or moves (no_node: a requester's moment)
	int shard = protocol::no_shard;          // the shard it belongs to; for `leave`, the one left (no_shard: none)
	int shard_to_read = protocol::no_shard;  // the shard whose stored data is needed next (no_shard: none)
	bool operator==(const Moment &) const = default;
	// Parses "after-leave"; nullopt: no such moment.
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
	Then on_every_moment;  // called at every moment, if set

	// Finds the moments in the change of a node's state over one input. is_put_off: the request it computed before
	// is still in its queue, behind the one it computes now.
	void record_node_change(
		int node, const protocol::NodeState &before, const protocol::NodeState &now, bool is_put_off);
	// The same for a requester: it starts to ask; how many tokens it had before and has now, of those it asked for.
	void record_request_start() { record_moment({ .decision = Decision::begin, .is_made = false }); }
	void record_tokens(size_t count_before, size_t count_now, size_t asked_count);
	int count_of(Decision decision) const;  // how often it was made so far

private:
	struct Key {
		DecisionPoint point;
		int nth;
		auto operator<=>(const Key &) const = default;
	};
	std::multimap<Key, Then> waiting_;
	std::map<DecisionPoint, int> count_;
	std::set<protocol::RequestId> begun_;
	// Each request put off, with the one computed instead.
	std::set<std::pair<protocol::RequestId, protocol::RequestId>> put_off_;
	void record_moment(const Moment &moment);
};

}  // namespace simulator
