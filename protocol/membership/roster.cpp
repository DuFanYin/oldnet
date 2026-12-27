#include "protocol/membership/roster.h"

#include <algorithm>
#include <utility>

namespace protocol {

Roster::Roster(const Env &env, Placement &placement)
	: env_(env),
	  placement_(placement),
	  peers_((size_t)env.layout.N)
{
}

const RosterEntry *Roster::find_entry(int32_t node) const
{
	const auto found = entries_.find(node);
	return found == entries_.end() ? nullptr : &found->second.entry;
}

// ---- a node's own entry

bool Roster::set_own_entry(const Incarnation &incarnation, int32_t shard, const StorageDiff &storage_diff,
	const std::vector<int32_t> &shards_with_values)
{
	const int32_t home = env_.layout.home_shard(env_.id);
	std::vector<int32_t> former_shards;
	for (int32_t held_shard : shards_with_values) {
		const bool is_asked_anyway = held_shard == shard || held_shard == home;
		const bool is_new =
			std::find(former_shards.begin(), former_shards.end(), held_shard) == former_shards.end();
		if (former_shards.size() < max_former_shards && !is_asked_anyway && is_new)
			former_shards.push_back(held_shard);
	}
	std::sort(former_shards.begin(), former_shards.end());

	RosterEntry entry{ .node = env_.id,
		.incarnation = incarnation,
		.version = own_entry_.version,
		.shard = shard,
		.storage_diff = storage_diff,
		.former_shards = std::move(former_shards) };
	const bool is_first = own_entry_.node != env_.id;
	if (!is_first &&
		(entry.shard != own_entry_.shard || entry.storage_diff != own_entry_.storage_diff ||
			entry.former_shards != own_entry_.former_shards))
		entry.version++;
	if (!is_first && entry == own_entry_)
		return false;
	own_entry_ = std::move(entry);
	has_own_entry_ = has_own_entry_ || !matches_layout(own_entry_);
	if (has_own_entry_)
		store_entry(own_entry_);
	return true;
}

bool Roster::matches_layout(const RosterEntry &entry) const
{
	return entry.shard == env_.layout.home_shard(entry.node) && entry.storage_diff == StorageDiff{} &&
		entry.former_shards.empty();
}

void Roster::store_entry(const RosterEntry &entry)
{
	StoredEntry &stored = entries_[entry.node];
	if (stored.changed_in_version != 0) {
		digest_ ^= stored.digest;
		by_last_change_.erase(stored.changed_in_version);
	}
	stored.entry = entry;
	stored.digest = roster_entry_digest(entry);
	stored.changed_in_version = ++version_;
	digest_ ^= stored.digest;
	by_last_change_.emplace(stored.changed_in_version, entry.node);
	// In its own placement a node is always at its home. It asks nothing of itself, and its home gives it its
	// position among the askers.
	const int32_t shard = entry.node == env_.id ? env_.layout.home_shard(env_.id) : entry.shard;
	placement_.update_node(entry.node, shard, entry.former_shards, entry.storage_diff.extra_shards());
}

// ---- anti-entropy with one peer

bool Roster::record_datagram(const Datagram &datagram, const Incarnation &own_incarnation, uint64_t now)
{
	if (!env_.layout.is_node(datagram.sender))
		return false;
	PeerSyncState &sync_state = peers_[(size_t)datagram.sender];
	const Incarnation &incarnation = datagram.stamp.incarnation;
	// From an earlier process: it says nothing of the roster its node has now.
	if (sync_state.has_been_heard && incarnation < sync_state.incarnation)
		return false;
	// A new process starts with an empty roster.
	if (sync_state.has_been_heard && incarnation != sync_state.incarnation)
		sync_state = PeerSyncState{};
	sync_state.incarnation = incarnation;
	sync_state.has_been_heard = true;
	if (sync_state.sent_first_version == 0)
		start_from_latest(sync_state);

	merge_entries(sync_state, datagram.roster_entries);
	reissue_own_entry(datagram.roster_entries);
	if (sync_state.sent_stamp != 0 && datagram.echo.incarnation == own_incarnation &&
		datagram.echo.time >= sync_state.sent_stamp)
		sync_state.is_echoed = true;
	if (datagram.roster_digest == digest_) {
		sync_state.equal_version = version_;
		start_from_latest(sync_state);
		sync_state.sent_stamp = 0;
		sync_state.is_datagram_owed = false;
		return false;
	}

	const bool has_more = sync_state.is_unechoed() ? now - sync_state.sent_at >= env_.retry_interval()
						       : has_unsent_entries(sync_state);
	// If the peer sent entries and the rosters still differ, answering keeps the exchange going.
	if (!has_more && datagram.roster_entries.empty()) {
		// Nothing to send, and the peer sent nothing: it has what is missing here. It is sent the digest alone,
		// at most once per retry interval, so that it sends that.
		if (sync_state.is_unechoed() ||
			(sync_state.digest_sent_at != 0 && now - sync_state.digest_sent_at < env_.retry_interval()))
			return false;
		sync_state.digest_sent_at = now;
	}
	sync_state.is_datagram_owed = true;
	return true;
}

// Stores the peer's entries that are later than the ones here. The peer has these already: if it was sent every change
// up to here, that still holds afterwards.
void Roster::merge_entries(PeerSyncState &sync_state, const std::vector<RosterEntry> &entries)
{
	const bool was_told_all = sync_state.sent_last_version == version_;
	for (const RosterEntry &received : entries) {
		if (!env_.layout.is_node(received.node) || received.node == env_.id)
			continue;
		const RosterEntry *stored = find_entry(received.node);
		if (!stored || received.is_later_than(*stored))
			store_entry(received);
	}
	if (was_told_all)
		sync_state.sent_last_version = version_;
}

// Handles entries for this node that another node keeps. From then on this node keeps its own entry in the roster, so
// that an older one there is replaced. If one of this incarnation differs from its own and is not earlier, its own
// takes a higher version. One of another incarnation is noted for the caller (conflicting_incarnation).
void Roster::reissue_own_entry(const std::vector<RosterEntry> &entries)
{
	bool sender_has_own_entry = false;
	uint32_t own_version = own_entry_.version;
	for (const RosterEntry &received : entries) {
		if (received.node != env_.id)
			continue;
		sender_has_own_entry = true;
		if (received.incarnation != own_entry_.incarnation)
			conflicting_incarnation_ =
				std::max(conflicting_incarnation_, std::optional(received.incarnation));
		else if (received != own_entry_ && received.version >= own_entry_.version)
			own_version = std::max(own_version, received.version + 1);
	}
	if (!sender_has_own_entry || own_entry_.node != env_.id)
		return;
	if (has_own_entry_ && own_version == own_entry_.version)
		return;
	own_entry_.version = own_version;
	has_own_entry_ = true;
	store_entry(own_entry_);
}

bool Roster::has_unsent_entries(const PeerSyncState &sync_state) const
{
	if (sync_state.sent_last_version < version_)
		return true;
	const auto next = by_last_change_.upper_bound(sync_state.equal_version);
	return next != by_last_change_.end() && next->first < sync_state.sent_first_version;
}

// As if nothing was sent since the two were equal: the next batch begins with the latest entries.
void Roster::start_from_latest(PeerSyncState &sync_state) const
{
	sync_state.sent_last_version = version_;
	sync_state.sent_first_version = version_ + 1;
}

std::vector<RosterEntry> Roster::entries_to_send(int32_t to, size_t room, uint64_t now, bool is_fresh_and_responsive)
{
	// A requester keeps no roster.
	if (!env_.layout.is_node(to))
		return {};
	PeerSyncState &sync_state = peers_[(size_t)to];
	const bool was_owed = std::exchange(sync_state.is_datagram_owed, false);
	if (sync_state.equal_version == version_ || !(was_owed || is_fresh_and_responsive))
		return {};
	if (sync_state.sent_first_version == 0)
		start_from_latest(sync_state);
	// The last batch is still on its way.
	if (!sync_state.is_batch_unreported && sync_state.is_unechoed() &&
		now - sync_state.sent_at < env_.retry_interval())
		return {};
	// The last batch was never sent, or was lost: it is sent again.
	if (sync_state.is_batch_unreported || sync_state.is_unechoed()) {
		sync_state.sent_last_version = sync_state.previous_last_version;
		sync_state.sent_first_version = sync_state.previous_first_version;
	}

	const uint64_t old_last_version = sync_state.sent_last_version;
	const uint64_t old_first_version = sync_state.sent_first_version;
	std::vector<RosterEntry> entries;
	const auto add_if_fits = [&](int32_t node) {
		const RosterEntry &entry = entries_.at(node).entry;
		const size_t bytes =
			roster_entry_bytes(entry) + (entries.empty() ? 1 : 0);  // (their count goes with the first)
		if (bytes > room || entries.size() >= max_roster_entries)
			return false;
		room -= bytes;
		entries.push_back(entry);
		return true;
	};
	// First the entries changed since the last batch, earliest first. Then the older ones, latest first, back to
	// when the two rosters were equal.
	auto later = by_last_change_.upper_bound(sync_state.sent_last_version);
	for (; later != by_last_change_.end() && add_if_fits(later->second); ++later)
		sync_state.sent_last_version = later->first;
	if (later == by_last_change_.end())
		for (auto earlier = by_last_change_.lower_bound(sync_state.sent_first_version);
			earlier != by_last_change_.begin();) {
			--earlier;
			if (earlier->first <= sync_state.equal_version || !add_if_fits(earlier->second))
				break;
			sync_state.sent_first_version = earlier->first;
		}
	if (!entries.empty()) {
		sync_state.previous_last_version = old_last_version;
		sync_state.previous_first_version = old_first_version;
		sync_state.is_batch_unreported = true;
	}
	return entries;
}

void Roster::record_sent(int32_t to, uint64_t stamp, uint64_t now)
{
	if (!env_.layout.is_node(to))
		return;
	PeerSyncState &sync_state = peers_[(size_t)to];
	sync_state.sent_stamp = stamp;
	sync_state.sent_at = now;
	sync_state.is_echoed = false;
	sync_state.is_batch_unreported = false;
}

}  // namespace protocol
