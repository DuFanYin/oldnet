// Where each node is and what its storage holds: one entry per node (RosterEntry), which becomes the same on every node
// (spec: Roster).
//
// The roster tells whom to ask and where the nodes are. It is never evidence that a node holds a value: an entry is as
// old as the path it came by.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/base/memory.h"
#include "protocol/base/settings.h"
#include "protocol/membership/placement.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// A node's entry is written by that node only. Of two entries for a node the later one stands
// (RosterEntry::is_later_than). Entries are added or replaced, never dropped.
//
// A node that has always been as the layout says (on its home shard, its storage as assigned, holding nothing of a
// shard it left) has no entry, so every roster starts empty. Once a node has an entry it keeps one, even when it is as
// the layout says again: another roster may still have the earlier one.
//
// A node never takes its own entry from another. Once another roster has one for it, it keeps its own in the roster. If
// that one is of the same incarnation, differs and has no lower version, the node issues its own again with a higher
// version. One of another incarnation with the same number or a higher one means that a wiped storage gave out a number
// again: the node then takes a later incarnation (conflicting_incarnation).
//
// Two rosters are made equal by anti-entropy. A node's datagrams carry the digest of its roster, the xor of its
// entries' digests. While two digests differ, each side sends the entries that changed since the two were last equal:
// first those changed since its last batch, then the rest from the latest back. It sends as many as fit one datagram,
// and the next batch once the peer echoed the last. What a peer was sent is tracked for its incarnation and starts over
// with another.
class Roster {
public:
	// placement: updated in the same call that stores an entry.
	Roster(const Env &env, Placement &placement);

	uint64_t digest() const { return digest_; }
	const RosterEntry *find_entry(int32_t node) const;  // nullptr: none; it is taken to be as the layout says

	// ---- a node's own entry
	// Sets what this node says of itself: the shard it is on (no_shard: none), what its storage holds, and
	// `shards_with_values`, those it holds values of a request from, the latest first. The entry lists the first
	// max_former_shards of these, without the shard it is on and its home, which are asked anyway. The version goes
	// up when one of the three differs from before. Returns whether the entry changed.
	bool set_own_entry(const Incarnation &incarnation, int32_t shard, const StorageDiff &storage_diff,
		const std::vector<int32_t> &shards_with_values);
	const RosterEntry &own_entry() const { return own_entry_; }
	// The latest incarnation, other than this node's own, in an entry for this node that another node sent
	// (nullopt: none). It may be an earlier one than this node's (PeerRecords::raise_incarnation_past).
	const std::optional<Incarnation> &conflicting_incarnation() const { return conflicting_incarnation_; }

	// ---- anti-entropy with one peer
	// Reads the roster part of a datagram: stores each entry that is later than the one it has, and compares the
	// digests. own_incarnation: this node's, which an echo must carry to count. A requester's datagram is ignored,
	// as it has no roster.
	//
	// Returns whether a datagram should go back now (entries_to_send says with which entries). While the digests
	// differ, it should if the peer was not sent every entry, or did not echo the last batch within a retry
	// interval; or if the peer sent entries. If this node has nothing to send, the digest alone goes back, at most
	// once per retry interval, so that the peer sends what is missing here.
	bool record_datagram(const Datagram &datagram, const Incarnation &own_incarnation, Time now);
	// record_datagram() asked for a datagram to the node, and none was made for it since.
	bool still_owes_datagram(int32_t node) const
	{
		return env_.layout.is_node(node) && peers_[node].is_datagram_owed;
	}
	// The entries for a datagram to `to`, within `room` bytes. There are none unless `to` is a node to which a
	// datagram is owed, or one that is responsive (`is_fresh_and_responsive`), and it may lack an entry. The
	// datagram then counts as the one owed. A batch that is not reported to record_sent() is given again.
	std::vector<RosterEntry> entries_to_send(int32_t to, size_t room, Time now, bool is_fresh_and_responsive);
	// The entries from entries_to_send() were sent, in the datagram with this stamp.
	void record_sent(int32_t to, Time stamp, Time now);

	// Memory budget, per node: its entry, with a bit per shard for the weights it stores beyond the layout's and
	// the shards it left; its place in by_last_change_; and its PeerSyncState.
	static uint64_t max_memory_bytes(const Layout &layout, const GroupConfig &)
	{
		const uint64_t entry = tree_entry_bytes<decltype(entries_)::value_type> +
			allocated_bytes((static_cast<uint64_t>(layout.S) + 7) / 8) +
			allocated_bytes(max_former_shards * sizeof(int32_t)) +
			tree_entry_bytes<decltype(by_last_change_)::value_type>;
		return static_cast<uint64_t>(layout.N) * entry +
			allocated_bytes(static_cast<uint64_t>(layout.N) * sizeof(PeerSyncState));
	}

private:
	struct KnownEntry {
		RosterEntry entry;
		uint64_t digest = 0;
		uint64_t changed_in_version = 0;  // version_ when it was last stored
	};
	// The entries that changed from `first` to `last` (values of KnownEntry::changed_in_version).
	struct VersionRange {
		uint64_t last = 0;
		uint64_t first = 0;  // 0: no range yet
	};
	// What a peer was sent. It has every entry changed up to equal_version. Of those changed later it was sent the
	// ones in `sent`.
	struct PeerSyncState {
		Incarnation incarnation;              // the peer's, as last heard
		uint64_t equal_version = 0;           // version_ when the two rosters were last equal (0: never)
		VersionRange sent;                    // first 0: nothing sent yet
		VersionRange sent_before_last_batch;  // `sent` before the last batch, which may be lost
		// the stamp of the datagram with the last batch (no_time: none since the two were equal)
		Time sent_stamp;
		Time sent_at;  // when that datagram was sent
		// when the digest alone was last sent to it, for lack of an entry to send (no_time: never)
		Time digest_sent_at;
		bool is_echoed = false;         // it echoed sent_stamp
		bool is_datagram_owed = false;  // a datagram should go to it now
		bool has_been_heard = false;    // it was heard: its incarnation is known
		// entries_to_send() gave a batch that record_sent() has not reported yet
		bool is_batch_unreported = false;
		bool is_unechoed() const { return sent_stamp.is_set() && !is_echoed; }
	};

	bool matches_layout(const RosterEntry &entry) const;
	void put_entry(const RosterEntry &entry);
	void merge_entries(PeerSyncState &sync_state, const std::vector<RosterEntry> &entries);
	void reissue_own_entry(const std::vector<RosterEntry> &entries);
	bool has_unsent_entries(const PeerSyncState &sync_state) const;
	void start_from_latest(PeerSyncState &sync_state) const;

	const Env &env_;
	Placement &placement_;
	std::map<int32_t, KnownEntry> entries_;  // by node
	// the nodes by KnownEntry::changed_in_version: the order in which the entries changed
	std::map<uint64_t, int32_t> by_last_change_;
	uint64_t digest_ = 0;
	uint64_t version_ = 0;        // one more each time an entry is stored
	RosterEntry own_entry_;       // what this node last said of itself (node no_node: nothing yet)
	bool has_own_entry_ = false;  // the roster has own_entry_
	std::optional<Incarnation> conflicting_incarnation_;
	IndexedVector<PeerSyncState> peers_;  // by node
};

}  // namespace protocol
