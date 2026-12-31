// What a node knows of the others: what each endpoint said last (PeerRecords), when each node was last known alive
// (Liveness), and where each node is (Roster, and Placement derived from it). It also picks the node to gossip with.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/membership/liveness.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/membership/roster.h"

namespace protocol {

// What a datagram was found to be as it was recorded (Membership::record_datagram), against what its sender had said
// before.
struct RecordedDatagram {
	// Its echo showed that the storage was wiped, and this node is in a later incarnation now: the caller must give
	// the storage the number (NodeStorage::raise_incarnation).
	bool has_raised_incarnation = false;
	bool owes_datagram = false;  // one should go back now for the rosters' sake (Roster::record_datagram)
	// The sender had said nothing later that came before this (PeerRecords::is_said_before_latest): what it says of
	// things that change stands.
	bool is_latest_word = false;
	bool is_superseded = false;  // PeerRecords::is_superseded: what it asks for here, it has asked for again
	// The request that the sender, a node, computed by what it said before, and no longer does (none: it computes
	// the same one, or computed none).
	RequestId left_request;
};

class Membership {
public:
	// changed: the list to which an endpoint is added when what is known of it changes (ChangeList::changed_nodes).
	Membership(const Env &env, std::vector<int32_t> &changed);
	// What it knows, to read. Every change to these goes through this class.
	const PeerRecords &peer_records() const { return peer_records_; }
	const Liveness &liveness() const { return liveness_; }
	const Placement &placement() const { return placement_; }
	const Roster &roster() const { return roster_; }

	// ---- the process

	void start_process(Time now, const Incarnation &incarnation) { peer_records_.start_process(now, incarnation); }
	void set_reading_lag(Duration waited) { peer_records_.set_reading_lag(waited); }  // PeerRecords
	// If the storage was wiped, the node may start with an incarnation number that others already know. That shows
	// in a datagram's echo, which record_datagram looks at, and in another node's roster entry for this node: by
	// such an entry this moves to a later incarnation, and returns whether it did. The caller must then give the
	// storage the number (NodeStorage::raise_incarnation).
	bool raise_incarnation_past_roster();
	// Sets this node's own roster entry (Roster::set_own_entry), under its current incarnation. Returns whether the
	// entry changed.
	bool update_own_entry(int32_t shard, const StorageDiff &storage_diff, const std::vector<int32_t> &shards)
	{
		return roster_.set_own_entry(peer_records_.incarnation(), shard, storage_diff, shards);
	}
	std::vector<int32_t> update_due_retries(Time now) { return peer_records_.update_due_retries(now); }

	// ---- what comes in
	// Records a datagram from another endpoint: what it says of itself and of its lane, its liveness ages and its
	// roster entries. Its echo comes first: one of another process of this node shows a wiped storage
	// (PeerRecords::raise_incarnation_past_echo), and one that is not of this node's incarnation is cleared in the
	// datagram (PeerRecords::clear_foreign_echo). A requester beyond GroupConfig::max_requesters is ignored. If the
	// datagram shows that the network was cut, the timeouts that the cut may have caused are voided
	// (PeerRecords::void_timeouts).
	RecordedDatagram record_datagram(Datagram &datagram, Time now);
	// Forgets the requesters that have timed out (PeerRecords::forget_timed_out_requesters). Called once per
	// refresh interval.
	void forget_timed_out_requesters(Time now);

	// ---- what goes out
	// The roster entries for a datagram to `to`, within `room` bytes (Roster::entries_to_send).
	std::vector<RosterEntry> entries_to_send(int32_t to, size_t room, Time now);
	// Puts this node's stamp in a datagram that is about to be sent to `to`, and returns the stamp's time. Records
	// that the datagram asks, if it wants an answer, and that its roster entries were sent.
	Time stamp_and_record(int32_t to, Datagram &datagram, Time now);
	// Whether what is queued for `to` need not be sent: it is a failed node, or a requester that has timed out.
	bool is_unreachable(int32_t to, Time now) const
	{
		return env_.layout.is_node(to) ? liveness_.is_failed(to, now) : peer_records_.has_timed_out(to, now);
	}

	// ---- gossip
	// Liveness ages and roster entries spread through gossip. Once per gossip interval a node picks the next of all
	// other nodes, in a fixed order of its own. Failed nodes keep their turn, so that the two sides of a cut
	// network find each other again.
	//
	// A gossip has three steps: this node asks, the partner answers with its liveness ages, and this node replies
	// with its own. Both send their ages with an echo of what the other has just said, for ages without an echo
	// cannot be dated.

	// The node to ask now (no_node: none). starts_interval: a gossip interval begins, so the next node is due.
	// Within an interval, the next one is due only if the partner has not answered for a retry interval.
	int32_t take_gossip_partner(Time now, bool starts_interval);
	// Records the stamp of the datagram that asked the partner.
	void record_gossip_ask(Time stamp) { gossip_ask_stamp_ = stamp; }
	// Whether the datagram is the partner's answer. True once per gossip: this node's liveness ages should then
	// go back to it.
	bool finish_gossip(const Datagram &datagram);

	// ---- what changed
	// The endpoints of which something may have changed since the last call; one may come twice. It changed by what
	// a node said, by a voided timeout, by a requester being forgotten, by time alone
	// (PeerRecords::take_time_changes), or because a node failed or came back (Liveness::take_changes). Placement
	// learns only here which nodes have failed (Placement::set_failed).
	std::vector<int32_t> take_changed_nodes(Time now);
	// To verify, after take_changed_nodes: a node that has failed by the placement but not by the liveness, or the
	// reverse (no_node: none).
	int32_t find_liveness_mismatch(Time now) const;

	// Without Placement: the caller adds Placement::expected_memory_bytes.
	static uint64_t max_memory_bytes(const Layout &layout, const GroupConfig &group_config)
	{
		return PeerRecords::max_memory_bytes(layout, group_config) + Liveness::max_memory_bytes(layout) +
			Roster::max_memory_bytes(layout, group_config);
	}

private:
	bool may_keep_record_of(int32_t endpoint) const;
	// Returns whether a datagram should go back now (Roster::record_datagram).
	bool record_and_note_changes(const Datagram &datagram, Time now);

	PeerRecords peer_records_;
	Liveness liveness_;    // updated by every datagram that PeerRecords records
	Placement placement_;  // written by Roster (where a node is) and by take_changed_nodes (whether it failed)
	Roster roster_;        // tells whom to ask; never evidence that a node holds a value

	const Env &env_;
	std::vector<int32_t> &changed_nodes_;  // the caller's list: what changed until take_changed_nodes
	const uint32_t gossip_stride_;         // from one partner to the next (gossip_stride)
	uint32_t gossip_count_ = 0;            // how many partners it has picked
	int32_t gossip_partner_ = no_node;     // the partner asked last (no_node: none, or it answered)
	Time partner_asked_at_;                // when it was asked
	Time gossip_ask_stamp_;                // the stamp of the datagram that asked it
};

}  // namespace protocol
