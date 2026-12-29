// Node 1 of a small two-stage layout, and what it has heard of the others. For tests of who holds a value, whom it is
// asked of, and which names are missing.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/exchange/fetch_target.h"
#include "protocol/exchange/holders.h"
#include "protocol/membership/membership.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/stored_objects.h"
#include "tests/protocol/null_storage.h"

namespace peers_fixture {

using namespace protocol;

inline const Verifier verify_off{ false, {} }, verify_on{ true, {} };

inline constexpr uint64_t failure_timeout = 4000, refresh_interval = 1000;

// The incarnation the node always speaks in.
inline Incarnation incarnation_of(int32_t node) { return Incarnation{ 1, (uint32_t)node + 5 }; }

// The node sends `membership` a datagram that echoes the stamp `echo` of the node that owns it. It says that the sender
// is on this shard, that its KV cache of `request` is after step `kv_cache_step`, and that its log is complete through
// `log_step`. extra_shard: it also stores the weights of this shard, besides those the layout gives it (-1: none).
// alive_node: it has just heard this node (-1: none).
inline void receive_record(Membership &membership, const RequestId &request, int32_t log_step, int32_t node,
	int32_t shard, int32_t kv_cache_step, uint64_t echo, uint64_t now, int32_t extra_shard = -1,
	int32_t alive_node = -1)
{
	Datagram datagram;
	datagram.sender = node;
	if (alive_node >= 0) {
		datagram.first_age_node = alive_node;
		datagram.liveness_ages = { 0 };
	}
	datagram.stamp = Stamp{ incarnation_of(node), now };
	datagram.echo = Stamp{ membership.peer_records().incarnation, echo };
	datagram.node_record.shard = shard;
	datagram.node_record.is_loaded = true;
	if (extra_shard >= 0)
		datagram.node_record.storage_diff.add_extra(extra_shard);
	NamedLaneRecord &lane = datagram.lane;
	lane.request = request;
	lane.record.kv_cache_step = kv_cache_step;
	lane.record.log_progress.shared_through = log_step;
	lane.record.log_progress.partial_sums_through = log_step;
	// its own roster entry: where it is and what it stores
	datagram.roster_entries = { RosterEntry{
		node, datagram.stamp.incarnation, (uint32_t)now, shard, datagram.node_record.storage_diff, {} } };
	membership.peer_records().clear_foreign_echo(datagram);
	membership.record_datagram(datagram, now);
}

// Two stages of one shard with two nodes each: nodes 0 and 2 on shard 0, nodes 1 and 3 on shard 1. With more nodes,
// they alternate between the shards in the same way. Node 1 is the asker, or `id`: it lacks the output of stage 0 for
// step 3.
struct World {
	const Layout layout;
	GroupConfig group_config;
	const Optimizations optimizations;
	const Timing timing{ 0, refresh_interval, failure_timeout };
	const Env env;
	std::vector<int32_t> changed_nodes;  // nodes about which something changed, until taken
	Membership membership;
	LaneRecord lane_record;
	const RequestId request;               // the one the lane computes
	int32_t log_step = before_first_step;  // the log step a node reports in receive_record
	explicit World(int nodes = 4, int shards_per_stage = 1, int32_t id = 1, int shards_per_node = 1)
		: layout(make_block_layout(2, shards_per_stage, nodes, shards_per_node)),
		  group_config(make_group_config()),
		  env(id, layout, group_config, timing, 0),
		  membership(env, changed_nodes),
		  request{ nodes, 1 }
	{
		lane_record.kv_cache_step = 2;
	}
	GroupConfig make_group_config() const
	{
		GroupConfig group_config;
		group_config.model = ModelShape(layout.G);
		return group_config;
	}
	void receive_record(int32_t node, int32_t shard, int32_t kv_cache_step, uint64_t echo, uint64_t now,
		int32_t extra_shard = -1, int32_t alive_node = -1)
	{
		peers_fixture::receive_record(
			membership, request, log_step, node, shard, kv_cache_step, echo, now, extra_shard, alive_node);
	}
	void receive_datagram(const Datagram &datagram, uint64_t now) { membership.record_datagram(datagram, now); }
	std::vector<int32_t> candidates(const ValueName &name, uint64_t now) const;
};

// Node 1 at one moment, on this shard (-1: none): who can provide what it lacks, and whom it asks.
struct AskerAt {
	const World &world;
	const uint64_t now;
	tests::NullStorage storage;
	StoredObjects stored_objects;
	HostedShard hosted_shard;
	ProviderSlots slots;  // all free, unless the test takes some
	Holders holders;
	AskerAt(const World &world, uint64_t now, int32_t shard = 1, const Verifier &verify = verify_off)
		: world(world),
		  now(now),
		  stored_objects(world.env, storage),
		  hosted_shard(world.env, stored_objects),
		  slots(world.env.max_providers()),
		  holders(world.env, verify, world.membership.peer_records(), world.membership.placement(),
			  hosted_shard, slots)
	{
		hosted_shard.move_to_shard(shard);
		start_run();
	}
	// Starts anew, like a run that begins now.
	void start_run()
	{
		holders.switch_request(&world.request);
		holders.update_nodes({}, now);
	}
	// Whom it asks when no hook is attached: as Fetcher::choose_target, except for an input of the head's partial
	// sum.
	FetchTarget choose_target(const MissingValue &missing_value, FetchState &fetch)
	{
		start_run();
		fetch.start_attempt(
			holders.counterpart(missing_value), holders.is_paired_first(missing_value), false, now);
		const FetchTarget target = choose_provider(holders, missing_value, fetch,
			holders.will_counterpart_produce_soon(missing_value, fetch, now), now);
		if (target.node != no_node || missing_value.only_from_likely_holder)
			return target;
		return FetchTarget(holders.next_candidate(missing_value, fetch, now));
	}
};

inline std::vector<int32_t> World::candidates(const ValueName &name, uint64_t now) const
{
	return AskerAt{ *this, now }.holders.all_candidates(MissingValue{ name });
}

}  // namespace peers_fixture
