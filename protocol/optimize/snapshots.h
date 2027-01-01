// Snapshots of KV caches (GroupConfig::snapshot_every; 0: none). After every so many steps the nodes on a shard save
// the KV cache into the storage, and the nodes that store the shard's weights pull it: whoever comes on the shard goes
// on from one instead of from the request's first step. Here is what only saves that replay; going on from one is the
// core's (RequestRun::install_snapshot). This unit changes the core's state only through what the node hands it.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/catch_up.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/missing_values.h"
#include "protocol/io/compute.h"
#include "protocol/membership/vacant_shards.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/log.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/stored_objects.h"

namespace protocol {

class Snapshots {
public:
	// Of one request on one shard the storage keeps the latest two: while the latest is being written or pulled,
	// the one before it is whole everywhere.
	static constexpr size_t kept_count = 2;

	Snapshots(const Env &env, const Verifier &verify, const StoredObjects &stored_objects,
		const HostedShard &hosted_shard, const RequestHeaders &headers, const Lane &lane)
		: env_(env),
		  verify_(verify),
		  stored_objects_(stored_objects),
		  hosted_shard_(hosted_shard),
		  request_headers_(headers),
		  lane_(lane)
	{
	}

	// ---- the steps a snapshot is kept of
	// The latest of them once the request's tokens are here through `last_token_step` (no_step: none): every stage
	// has done that step, so every node counts alike.
	int32_t latest_kept_step(int32_t last_token_step) const
	{
		return env_.config.last_snapshot_step(last_token_step);
	}
	// The one before it (no_step: none).
	int32_t earlier_kept_step(int32_t last_token_step) const
	{
		const int32_t latest = latest_kept_step(last_token_step);
		return latest >= env_.config.snapshot_every ? latest - env_.config.snapshot_every : no_step;
	}
	// Whether a node on a shard takes a snapshot after this step: one of those two, or a later one.
	bool is_taken_after(int32_t step, int32_t last_token_step) const
	{
		const int32_t earlier = earlier_kept_step(last_token_step);
		return env_.config.is_snapshot_step(step) && (earlier == no_step || step >= earlier);
	}

	// ---- taking one
	// Has the compute side save the run's KV cache after this step, if is_taken_after and the storage holds none.
	// Called when the step is done and before the next one starts.
	void take_after(const RequestRun &run, int32_t step, ComputeSide &compute) const;

	// ---- which stay
	// Drops all but the latest kept_count of a request on a shard, and all of a request that has ended or has every
	// token, with the pull of one. Once nothing is left to drop, it looks again only when what the storage holds,
	// which requests are unfinished, or the snapshot being pulled has changed.
	void drop_unneeded(StoredObjects &stored_objects);

	// ---- pulling one into the storage
	// The snapshot to pull now for the request that the lane computes (nullopt: none; the name is of its range 0),
	// of the two kept steps alone: no node pulls one that the others have dropped.
	// - Of its own shard, once it stores the weights: one past what its storage has and past its KV cache's next
	//   step, the earlier first: it goes on from that while the later comes. Its next step's it takes itself.
	// - Of each other shard that the layout has it store: the latest. One being pulled goes on while it is one of
	//   the two: given up for the latest each time, a slow pull would never end. The shards come in turn from the
	//   one as many places after its own as a stage has shards. So the nodes that store the same shards do not
	//   all ask one shard's nodes, and where they store whole stages they all begin on another stage than their
	//   own: each fills the log of that first, the same one for the same steps, and they go on in step. Were some
	//   to begin with shards of their own stage, whose log they have, the askers would come to a node by chance,
	//   and every step goes by the node that got the most.
	// None while it pulls its own shard's weights.
	std::optional<ValueName> choose_pull() const;
	// Sets the snapshot to pull (nullopt: none) and its size, and gives up any other pull.
	void set_pull(StoredObjects &stored_objects, const std::optional<ValueName> &snapshot, uint64_t bytes);
	// set_pull of what choose_pull names. Once that is the one being pulled, it chooses again only when something
	// that choose_pull reads has changed (PullKey).
	void update_pull(StoredObjects &stored_objects);
	const StoredObjects::PullProgress *pull_progress() const  // nullptr: none is being pulled
	{
		return pulled_snapshot_ ? stored_objects_.find_pull(*pulled_snapshot_) : nullptr;
	}
	// What to fetch now for the snapshot being pulled: first what installing it takes of the log and the log lacks
	// (log_values_to_fetch), then its ranges; at most max_fetched_names with those that wait to be written. So a
	// node that holds a snapshot can install it. As what a step waits for only where the node's own shard does: it
	// is the first there and no other is past that step. Else, as a copy. What the log lacks is looked for again
	// only when something that it follows from has changed (LogValuesKey).
	MoreForStorage values_to_fetch(Logs &logs, const ShardPeers &shard_peers, const CatchUp &catch_up);

	// ---- memory budget
	// The most values fetched at once for the snapshot being pulled: as many as ranges of weights.
	static uint64_t max_fetched_names(const GroupConfig &group_config)
	{
		return group_config.snapshot_every > 0 ? max_weights_names(group_config) : 0;
	}
	// The most bytes of snapshots on their way into the storage (0 with no snapshots). The one that the node saved,
	// as the largest stage's with every position filled: its write waits behind all else, and the node may be on
	// another stage by then. And of the one that it pulls, the ranges in memory and max_fetched_names values of the
	// log. tokens: the most of a step.
	static uint64_t max_to_storage_bytes(const GroupConfig &group_config, int tokens);

private:
	// What the logs lack up to the snapshot's step, at most max_names: of Graph::shared_log_values, unless the node
	// is on that stage and logs them anyway, then the shard's partial sums of the handoff. Looks no farther past
	// the first of each than max_rounds_ahead rounds of names: within so many one that was lost comes again.
	static constexpr int max_rounds_ahead = 4;
	std::vector<ValueName> log_values_to_fetch(Logs &logs, const ValueName &snapshot, int max_names) const;
	Priority pull_priority(const ValueName &snapshot, const ShardPeers &shard_peers, const CatchUp &catch_up) const;
	bool is_pull_of_ended_request() const
	{
		return pulled_snapshot_ && !request_headers_.is_unfinished(pulled_snapshot_->request);
	}
	// The snapshots that do not stay, by request and shard, each group's latest first.
	std::vector<ValueName> find_unneeded() const;
	// Whether set_pull of this would change nothing.
	bool is_pulled(const std::optional<ValueName> &snapshot) const
	{
		return snapshot == pulled_snapshot_ && (!snapshot || pull_progress());
	}
	// What drop_unneeded follows from.
	struct DropKey {
		uint64_t stored_version = 0, unfinished_version = 0;
		std::optional<ValueName> pulled_snapshot;
		bool operator==(const DropKey &) const = default;
	};
	// What choose_pull and is_pulled read. Of the request's tokens only latest_kept_step counts, and whether the
	// storage holds a shard's weights or a snapshot changes with its version.
	struct PullKey {
		RequestId request;  // of the lane's loaded request
		int32_t latest_kept_step = no_step, current_shard = no_shard, kv_cache_step = no_step;
		uint64_t stored_version = 0;
		bool is_pulling_own_shard = false, is_pull_in_progress = false;
		std::optional<ValueName> pulled_snapshot;
		bool operator==(const PullKey &) const = default;
	};
	PullKey make_pull_key() const;
	// What log_values_to_fetch reads: the snapshot, the request that the lane computes, the shard that the node is
	// on, and what the logs hold.
	struct LogValuesKey {
		ValueName snapshot;
		RequestId request;  // of the lane's loaded request
		int32_t current_shard = no_shard;
		uint64_t held_version = 0;  // Logs::held_version
		bool operator==(const LogValuesKey &) const = default;
	};
	// log_values_to_fetch, computed again only when its key has changed.
	const std::vector<ValueName> &lacking_log_values(Logs &logs, const ValueName &snapshot, int max_names);

	const Env &env_;
	const Verifier &verify_;
	const StoredObjects &stored_objects_;
	const HostedShard &hosted_shard_;
	const RequestHeaders &request_headers_;
	const Lane &lane_;
	std::optional<ValueName> pulled_snapshot_;  // the one set last; its pull may be over (pull_progress)
	CacheKey<DropKey> settled_drop_key_;        // the last key with which drop_unneeded found nothing to do
	CacheKey<PullKey> settled_pull_key_;        // the last key with which update_pull found nothing to do
	CacheKey<LogValuesKey> log_values_key_;     // the key that lacking_log_values_ was computed for
	std::vector<ValueName> lacking_log_values_;
};

}  // namespace protocol
