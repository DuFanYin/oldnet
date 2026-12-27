// When each node was last known alive, and from that which nodes have failed (spec: NodeLiveness).
//
// Only a datagram that echoes this endpoint's stamp counts, and what it says is dated by that stamp. So a node is never
// recorded as alive later than it was, however long the datagram was on its way.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

class Liveness {
public:
	// nominal: the link the settings assume. nodes: their number; an endpoint numbered from there on is a
	// requester.
	Liveness(const Timing &timing, const Link &nominal, int32_t nodes);
	const uint64_t failure_timeout;
	// With no echo heard for this long, this endpoint is the one cut off. A requester, which sends least often,
	// sends once per refresh interval, and its datagram may be late by as much as an answer may. The failure
	// timeout is at least this plus the oldest age a live node normally reaches, so an endpoint that is cut off
	// stops judging before it takes a live node as failed.
	const uint64_t isolated_after;
	const int32_t nodes;
	// Since when this endpoint hears others: its first echo, or the first after it heard none for isolated_after
	// (0: never). A node's timeout starts here at the earliest. Otherwise an endpoint that was cut off would take
	// every node as failed as soon as it hears again.
	uint64_t connected_since = 0;

	// Records a datagram heard at `now`. Call PeerRecords::clear_foreign_echo on it first. If it echoes this
	// endpoint's stamp of time s, its sender (if a node) was alive at s, and each node in its liveness ages was
	// alive at s less its age. Without an echo it changes nothing.
	void record_datagram(const Datagram &datagram, uint64_t now);

	// When the node was last known alive, by this endpoint's clock (0: unknown).
	uint64_t last_known_alive(int32_t node) const { return last_known_alive_[(size_t)node]; }
	// Whether an echo was heard, from any endpoint, within isolated_after.
	bool is_connected(uint64_t now) const
	{
		return last_echo_at_ != 0 && now - std::min(now, last_echo_at_) < isolated_after;
	}
	// Whether the node has not been known alive for a failure timeout while this endpoint heard others. False for
	// every node while this endpoint hears no one.
	bool is_failed(int32_t node, uint64_t now) const { return is_connected(now) && now >= fails_at(node); }

	// is_failed() changes with time alone. take_changes() returns the nodes for which it changed since the last
	// call, so that what is derived from it (Placement::set_failed) is updated for them only. was_reported_failed()
	// is its value as of that call. While this endpoint hears no one, no change is reported. Once it hears again,
	// every failed node is reported alive until a timeout from then.
	bool was_reported_failed(int32_t node) const { return reported_failed_[(size_t)node] != 0; }
	std::vector<int32_t> take_changes(uint64_t now);

	// For a datagram (Datagram::liveness_ages): how long ago each node was last known alive, for as many nodes from
	// first_node on as fit. In units of age_unit, rounded up, so that no node looks alive later than it was.
	// age_unknown: unknown, or longer than a byte can say. own_id: this node, alive now.
	std::vector<uint8_t> make_liveness_ages(int32_t first_node, int32_t own_id, uint64_t now) const;

	// Memory per node, for the budget: last_known_alive_, reported_failed_, and the node's place in expiries_ or
	// failed_.
	static constexpr uint64_t bytes_per_node = 8 + 1 + 48;
	static uint64_t max_memory_bytes(const Layout &layout) { return (uint64_t)layout.N * bytes_per_node; }

private:
	// When the node fails, if nothing more is heard of it.
	uint64_t fails_at(int32_t node) const
	{
		return std::max(last_known_alive(node), connected_since) + failure_timeout;
	}
	void record_alive(int32_t node, uint64_t alive_at);
	void mark_alive(int32_t node);
	void mark_failed(int32_t node);

	std::vector<uint64_t> last_known_alive_;  // by node
	uint64_t last_echo_at_ = 0;               // when the last echo was heard (0: never)
	// As of the last take_changes(). Every node is in expiries_ or in failed_.
	std::vector<uint8_t> reported_failed_;             // by node: whether it had failed
	std::set<std::pair<uint64_t, int32_t>> expiries_;  // the nodes not failed, by when to check each next
	std::set<int32_t> failed_;                         // the failed nodes
	std::vector<int32_t> revived_;                     // failed nodes known alive since, to be checked
	uint64_t connected_since_at_last_check_ = 0;       // connected_since at that call
};

}  // namespace protocol
