// When each node was last known alive, and from that which nodes have failed (spec: NodeLiveness).
//
// Only a datagram that echoes this node's stamp counts, and what it says is dated by that stamp. So a node is never
// recorded as alive later than it was, however long the datagram was on its way.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/memory.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

class Liveness {
public:
	// nominal: the link the settings assume. nodes: their number; an endpoint numbered from there on is a
	// requester.
	Liveness(const Timing &timing, const Link &nominal, int32_t nodes);
	// A node that hears no echo for this long is cut off itself, and takes no other as failed. A requester sends
	// least often, once per refresh interval, and unresponsive_after() allows for what is lost or late. The failure
	// timeout must be longer (Settings::refresh_interval_ms).
	Duration isolated_after() const { return isolated_after_; }
	// Since when this node hears others: its first echo, or the first after it heard none for isolated_after()
	// (no_time: never). A node's timeout starts here at the earliest. Otherwise a node that was cut off would take
	// every other as failed as soon as it hears again.
	Time connected_since() const { return connected_since_; }

	// Records a datagram heard at `now`. Call PeerRecords::clear_foreign_echo on it first. If it echoes this node's
	// stamp of time s, its sender (if a node) was alive at s, and each node in its liveness ages was alive at s
	// less its age. Without an echo it changes nothing.
	void record_datagram(const Datagram &datagram, Time now);

	// When the node was last known alive, by this node's clock (no_time: unknown).
	Time last_known_alive(int32_t node) const { return last_known_alive_[node]; }
	// Whether an echo was heard, from any endpoint, within isolated_after.
	bool is_connected(Time now) const
	{
		return last_echo_at_.is_set() && now - std::min(now, last_echo_at_) < isolated_after_;
	}
	// Whether the node has not been known alive for a failure timeout while this node heard others. False for every
	// node while this one hears no one.
	bool is_failed(int32_t node, Time now) const { return is_connected(now) && now >= fails_at(node); }
	// When the node fails if nothing more is heard of it; of a failed node, when it failed.
	Time fails_at(int32_t node) const
	{
		return std::max(last_known_alive(node), connected_since_) + failure_timeout_;
	}

	// A node fails by time alone. take_changes() returns the nodes for which is_failed() changed since the last
	// call, so that what is derived from it (Placement::set_failed) is updated for them only. was_reported_failed()
	// is its value as of that call. While this node hears no one, no change is reported. The first call after it
	// hears again reports every failed node as alive.
	bool was_reported_failed(int32_t node) const { return reported_failed_[node] != 0; }
	std::vector<int32_t> take_changes(Time now);

	// For a datagram (Datagram::liveness_ages): how long ago each node was last known alive, for as many nodes from
	// first_node on as fit. In units of age_unit, rounded up, so that no node looks alive later than it was.
	// age_unknown: unknown, or longer than a byte can say. own_id: this node, alive at `now`.
	std::vector<uint8_t> make_liveness_ages(int32_t first_node, int32_t own_id, Time now) const;

	// Memory budget, per node: last_known_alive_, reported_failed_, its place in expiries_ or in failed_ (the
	// smaller of the two), and its place in revived_.
	static uint64_t max_memory_bytes(const Layout &layout)
	{
		const uint64_t nodes_ = static_cast<uint64_t>(layout.N);
		return allocated_bytes(nodes_ * sizeof(uint64_t)) + allocated_bytes(nodes_ * sizeof(uint8_t)) +
			nodes_ * tree_entry_bytes<decltype(expiries_)::value_type> +
			allocated_bytes(growth * nodes_ * sizeof(int32_t));
	}

private:
	const Duration failure_timeout_;
	const Duration isolated_after_;
	const int32_t nodes_;
	Time connected_since_;
	void record_alive(int32_t node, Time alive_at);
	void mark_alive(int32_t node);
	void mark_failed(int32_t node);

	IndexedVector<Time> last_known_alive_;  // by node
	Time last_echo_at_;                     // when the last echo was heard (no_time: never)
	// As of the last take_changes(). Every node is in expiries_ or in failed_: mark_alive and mark_failed move it,
	// and reported_failed_ with it.
	IndexedVector<uint8_t> reported_failed_;       // by node: whether it had failed
	std::set<std::pair<Time, int32_t>> expiries_;  // the nodes not failed, by when to check each next
	std::set<int32_t> failed_;
	std::vector<int32_t> revived_;        // failed nodes known alive since, to be checked
	Time connected_since_at_last_check_;  // connected_since at that call
};

}  // namespace protocol
