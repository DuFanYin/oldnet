// Tests of the snapshots of KV caches (protocol/optimize/snapshots.h): the steps one is kept of, when one is taken,
// which stay and which are dropped, which one a node pulls, and what it asks for to get it.
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/exchange/holders.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/membership.h"
#include "protocol/optimize/snapshots.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetcher_fixture.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using fetcher_fixture::OneFetcher;
using lane_fixture::held_snapshot_steps;
using lane_fixture::OneLane;
using lane_fixture::snapshot_bytes;
using lane_fixture::SnapshotLane;

namespace {

// SnapshotLane with its snapshots. Of the other nodes it has heard nothing.
struct SnapshotNode : SnapshotLane {
	using SnapshotLane::SnapshotLane;
	Snapshots snapshots{ env, verify, stored_objects, hosted_shard, headers, lane };
	std::vector<int32_t> changed_nodes;
	Membership membership{ env, changed_nodes };
	ProviderSlots slots{ env.max_providers() };
	Holders holders{ env, verify, membership.peer_records(), membership.placement(), membership.liveness(),
		hosted_shard, slots };
	CatchUp catch_up{ env, membership.peer_records(), membership.placement(), hosted_shard, holders };
	// The names it fetches now for the snapshot being pulled, each as an extra copy.
	std::vector<ValueName> names_to_fetch()
	{
		std::vector<ValueName> names;
		for (const MissingValue &missing_value : snapshots.values_to_fetch(logs, {}, catch_up).missing_values) {
			CHECK(missing_value.priority == Priority::extra_copy && needs_slot(missing_value));
			CHECK_EQ(missing_value.is_for_log(), !is_range(missing_value.name));
			names.push_back(missing_value.name);
		}
		return names;
	}
};

// Node 2 is on shard 2, as node 6 is, of the last of two stages of two shards, and stores the weights of two shards. It
// computes a request and pulls a snapshot of step 3.
struct SnapshotPuller : OneFetcher {
	Snapshots snapshots{ env, verify, stored_objects, hosted_shard, headers, lane };
	SnapshotPuller()
		: OneFetcher(2, lane_fixture::two_by_two(), lane_fixture::with_snapshots(lane_fixture::two_by_two()))
	{
		stored_objects.restore(layout.assigned_shards(2), {});
		start_run();
		// its stage is ahead of it: from now on it asks the others on its shard how far they are
		receive_record(3, 3, 3);
		prepare_asks();
		now += retry_interval;
	}
	// The priority it fetches the snapshot of this shard with, the nodes with it on its own shard being these.
	Priority priority_of(int32_t shard, const ShardPeers &shard_peers = {})
	{
		const ValueName snapshot = snapshot_name(request, shard, 3, 0);
		snapshots.set_pull(stored_objects, snapshot, snapshot_bytes);
		prepare_asks();
		return snapshots.values_to_fetch(logs, shard_peers, fetcher.catch_up()).priority;
	}
};

}  // namespace

TEST(snapshots_are_kept_of_the_two_latest_steps_that_the_tokens_have_passed)
{
	SnapshotNode node;
	const Snapshots &snapshots = node.snapshots;
	CHECK_EQ(snapshots.latest_kept_step(0), no_step);
	CHECK_EQ(snapshots.latest_kept_step(1), 1);
	CHECK_EQ(snapshots.earlier_kept_step(1), no_step);
	CHECK_EQ(snapshots.latest_kept_step(6), 5);
	CHECK_EQ(snapshots.earlier_kept_step(6), 3);
	// a node on the shard takes one after those two steps and after any later one
	CHECK(!snapshots.is_taken_after(1, 6) && snapshots.is_taken_after(3, 6) && snapshots.is_taken_after(7, 6));
	CHECK(!snapshots.is_taken_after(4, 6), "no snapshot is taken after step 4");
	CHECK(snapshots.is_taken_after(1, -1));
}

// ---- taking one

TEST(snapshots_one_is_taken_after_each_step_one_is_kept_of)
{
	SnapshotNode node;
	RequestRun &run = *node.lane.run();
	node.advance();
	const auto finish_step = [&](int32_t step) {
		run.on_step_done(step, {});
		node.snapshots.take_after(run, step, node.compute);
	};
	finish_step(0);
	CHECK(node.compute.saved_snapshots.empty(), "no snapshot is taken after step 0");
	finish_step(1);
	CHECK(node.compute.saved_snapshots == std::vector{ node.snapshot(0, 1) });
	// the storage holds that one: replaying past the step takes no other
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	finish_step(1);
	CHECK_EQ(node.compute.saved_snapshots.size(), 1u);
	finish_step(3);
	CHECK_EQ(node.compute.saved_snapshots.size(), 2u);
}

TEST(snapshots_none_is_taken_of_a_step_that_the_others_have_dropped)
{
	SnapshotNode node;
	node.put_tokens_through(3);
	RequestRun &run = *node.lane.run();
	node.advance();
	const auto finish_step = [&](int32_t step) {
		run.on_step_done(step, {});
		node.snapshots.take_after(run, step, node.compute);
	};
	finish_step(1);
	CHECK(node.compute.saved_snapshots == std::vector{ node.snapshot(0, 1) }, "the earlier of the two kept");
	node.compute.saved_snapshots.clear();
	node.put_tokens_through(5);
	node.advance();
	finish_step(1);
	CHECK(node.compute.saved_snapshots.empty());
	finish_step(3);
	CHECK(node.compute.saved_snapshots == std::vector{ node.snapshot(0, 3) });
}

// ---- which stay

TEST(snapshots_the_latest_two_of_a_request_on_a_shard_stay)
{
	SnapshotNode node;
	StoredObjects &stored_objects = node.stored_objects;
	stored_objects.record_stored(node.snapshot(0, 1), 100);
	stored_objects.record_stored(node.snapshot(0, 3), 200);
	stored_objects.record_stored(node.snapshot(1, 1), 300);
	node.snapshots.drop_unneeded(stored_objects);
	CHECK(node.storage.dropped_objects.empty());
	// the earliest goes once a third is whole, and not before
	stored_objects.record_stored(node.snapshot(0, 5), 400);
	node.snapshots.drop_unneeded(stored_objects);
	CHECK(node.storage.dropped_objects == std::vector{ node.snapshot(0, 1) });
	CHECK(!stored_objects.holds(node.snapshot(0, 1)) && stored_objects.holds(node.snapshot(1, 1)));
	CHECK(held_snapshot_steps(stored_objects, node.request, 0) == (std::vector<int32_t>{ 3, 5 }));
}

TEST(snapshots_of_a_request_that_is_over_are_dropped)
{
	SnapshotNode node;
	Snapshots &snapshots = node.snapshots;
	StoredObjects &stored_objects = node.stored_objects;
	const RequestId other{ 6, 1 };
	node.headers.merge_reports(4, std::vector{ RequestReport{ other, 0 } }, 0, true, [](int32_t) { return true; });
	node.put_request(other);
	stored_objects.record_stored(node.snapshot(0, 1), 100);
	stored_objects.record_stored(node.snapshot(1, 1), 100);
	stored_objects.record_stored(snapshot_name(other, 0, 1, 0), 100);
	snapshots.set_pull(stored_objects, node.snapshot(1, 3), snapshot_bytes);
	snapshots.drop_unneeded(stored_objects);
	CHECK(node.storage.dropped_objects.empty() && snapshots.pull_progress());
	// the requester says a higher number: its request before is over
	node.headers.merge_reports(4, std::vector{ RequestReport{ RequestId{ node.request.requester, 2 }, 0 } }, 0,
		true, [](int32_t) { return true; });
	snapshots.drop_unneeded(stored_objects);
	CHECK(node.storage.dropped_objects == (std::vector{ node.snapshot(0, 1), node.snapshot(1, 1) }));
	CHECK(!snapshots.pull_progress() && stored_objects.holds(snapshot_name(other, 0, 1, 0)));
	CHECK(!stored_objects.holds(node.snapshot(0, 1)) && !stored_objects.holds(node.snapshot(1, 1)));
	CHECK(node.storage.given_up_objects == std::vector{ node.snapshot(1, 3) }, "its pull is given up too");
}

// ---- pulling one into the storage

TEST(snapshots_one_is_pulled_at_a_time)
{
	SnapshotNode node;
	Snapshots &snapshots = node.snapshots;
	StoredObjects &stored_objects = node.stored_objects;
	snapshots.set_pull(stored_objects, node.snapshot(1, 1), snapshot_bytes);
	CHECK(stored_objects.pulled_snapshot_step(node.request, 1) == 1 &&
		stored_objects.pulled_snapshot_step(node.request, 0) == no_step);
	stored_objects.write_range(node.snapshot(1, 1, 0), std::vector<char>(10), Priority::background);
	snapshots.set_pull(stored_objects, node.snapshot(1, 1), snapshot_bytes);
	CHECK(node.storage.given_up_objects.empty() &&
			stored_objects.ranges_to_fetch(*snapshots.pull_progress(), 8) ==
				std::vector{ node.snapshot(1, 1, 1) },
		"the same one goes on");
	// another one: what was written of the first is dropped, and the first begins anew if it is set again
	snapshots.set_pull(stored_objects, node.snapshot(1, 3), snapshot_bytes);
	CHECK(node.storage.given_up_objects == std::vector{ node.snapshot(1, 1) });
	snapshots.set_pull(stored_objects, std::nullopt, 0);
	CHECK(node.storage.given_up_objects == (std::vector{ node.snapshot(1, 1), node.snapshot(1, 3) }));
	CHECK(!snapshots.pull_progress() && node.storage.dropped_objects.empty());
	snapshots.set_pull(stored_objects, std::nullopt, 0);
	CHECK_EQ(node.storage.given_up_objects.size(), 2u);
	// one that is whole is not given up
	snapshots.set_pull(stored_objects, node.snapshot(1, 5), snapshot_bytes);
	for (int32_t range : { 0, 1 }) {
		stored_objects.write_range(node.snapshot(1, 5, range), std::vector<char>(10), Priority::background);
		stored_objects.record_range_written(node.storage.writes.back());
	}
	CHECK(!snapshots.pull_progress() && stored_objects.pulled_snapshot_step(node.request, 1) == no_step);
	snapshots.set_pull(stored_objects, std::nullopt, 0);
	CHECK(stored_objects.holds(node.snapshot(1, 5)) && node.storage.given_up_objects.size() == 2u);
}

TEST(snapshots_pulled_are_the_one_a_node_goes_on_from_then_the_latest_of_each_shard_it_stores)
{
	SnapshotNode node;
	const Snapshots &snapshots = node.snapshots;
	CHECK(!snapshots.choose_pull(), "no token yet: no step is known to be done on every stage");
	node.put_tokens_through(3);
	// its own shard first, the earlier of the two steps before the later
	CHECK(snapshots.choose_pull() == node.snapshot(0, 1));
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	CHECK(snapshots.choose_pull() == node.snapshot(0, 3));
	node.stored_objects.record_stored(node.snapshot(0, 3), snapshot_bytes);
	// then the other shard it stores: the latest alone
	CHECK(snapshots.choose_pull() == node.snapshot(1, 3));
	node.stored_objects.record_stored(node.snapshot(1, 3), snapshot_bytes);
	CHECK(!snapshots.choose_pull());
	// of a shard whose weights it does not store it pulls none
	SnapshotNode without;
	without.stored_objects.restore({ 0 }, {});
	without.put_tokens_through(1);
	without.stored_objects.record_stored(without.snapshot(0, 1), snapshot_bytes);
	CHECK(!without.snapshots.choose_pull());
}

// A pull that takes longer than an interval is finished all the same: until two later steps are kept, whoever comes on
// the shard can go on from that snapshot. Only one of the node's own shard, which it goes on from itself, comes before.
TEST(snapshots_one_being_pulled_goes_on_while_it_is_one_of_the_two_kept)
{
	SnapshotNode node;
	Snapshots &snapshots = node.snapshots;
	node.put_tokens_through(1);
	node.stored_objects.record_stored(node.snapshot(0, 1), snapshot_bytes);
	CHECK(snapshots.choose_pull() == node.snapshot(1, 1));
	snapshots.update_pull(node.stored_objects);
	CHECK(snapshots.pull_progress() && snapshots.pull_progress()->object == node.snapshot(1, 1));
	node.put_tokens_through(3);
	CHECK(snapshots.choose_pull() == node.snapshot(0, 3), "one of its own shard, which it lacks, comes first");
	node.stored_objects.record_stored(node.snapshot(0, 3), snapshot_bytes);
	CHECK(snapshots.choose_pull() == node.snapshot(1, 1), "the later one of the other shard waits");
	node.put_tokens_through(5);
	node.stored_objects.record_stored(node.snapshot(0, 5), snapshot_bytes);
	CHECK(snapshots.choose_pull() == node.snapshot(1, 5), "it is kept no more");
}

// Nodes that store the same shards pass a step together. Each begins at the shard of the next stage that is where its
// own is in its stage: no two at the same one, and all with the log of a stage beside, which that shard's snapshot
// needs and theirs does not.
TEST(snapshots_of_the_other_shards_are_pulled_from_the_one_a_stage_after_its_own_on)
{
	const Layout layout = make_block_layout(2, 2, 4, 4);  // each of the four nodes stores all four shards
	const std::map<int, std::vector<int32_t>> shards_by_node{ { 0, { 2, 3, 1 } }, { 1, { 3, 0, 2 } },
		{ 3, { 1, 2, 0 } } };
	for (const auto &[id, shards] : shards_by_node) {
		OneLane node(id, lane_fixture::with_snapshots(layout), layout);
		const Snapshots snapshots(
			node.env, node.verify, node.stored_objects, node.hosted_shard, node.headers, node.lane);
		node.stored_objects.restore({ 0, 1, 2, 3 }, {});
		node.begin_request();
		node.put_request();
		node.load_weights();
		for (int32_t step = 0; step <= 1; step++)
			node.headers.put_value(token_name(node.request, step), encode_token(7));
		node.stored_objects.record_stored(snapshot_name(node.request, id, 1, 0), snapshot_bytes);
		for (int32_t shard : shards) {
			const ValueName next = snapshot_name(node.request, shard, 1, 0);
			CHECK(snapshots.choose_pull() == next);
			node.stored_objects.record_stored(next, snapshot_bytes);
		}
	}
}

// A node a step behind the first on its shard is at the snapshot's step next: it takes that snapshot itself.
TEST(snapshots_none_is_pulled_of_its_shard_that_the_kv_cache_is_past_or_comes_to_next)
{
	SnapshotNode node;
	node.put_tokens_through(3);
	node.advance();
	node.lane.run()->on_step_done(0, {});
	node.lane.run()->on_step_done(1, {});
	CHECK(node.snapshots.choose_pull() == node.snapshot(0, 3));
	node.lane.run()->on_step_done(2, {});
	CHECK(node.snapshots.choose_pull() == node.snapshot(1, 3), "its next step is the snapshot's");
	node.lane.run()->on_step_done(3, {});
	CHECK(node.snapshots.choose_pull() == node.snapshot(1, 3));
}

TEST(snapshots_one_is_pulled_by_the_partial_sums_up_to_it_and_then_its_ranges)
{
	SnapshotNode node;
	node.put_tokens_through(1);
	CHECK(node.names_to_fetch().empty(), "none is being pulled");
	node.snapshots.set_pull(node.stored_objects, node.snapshot(1, 1), snapshot_bytes);
	const ValueName sum_0 = partial_sum_name(node.request, 1, handoff_allreduce, 0),
			sum_1 = partial_sum_name(node.request, 1, handoff_allreduce, 1);
	CHECK(node.names_to_fetch() == (std::vector{ sum_0, sum_1 }));
	// Those pulled that wait to be written take the room, in whichever log they are: here in the log of another
	// request, where a snapshot whose pull was given up left them.
	const LogId other_log{ RequestId{ 6, 1 }, 0 };
	const int max_names = static_cast<int>(Snapshots::max_fetched_names(node.env.config));
	for (int32_t step = 0; step < max_names; step++) {
		CHECK_EQ(node.names_to_fetch().size(), static_cast<size_t>(std::min(2, max_names - step)));
		node.logs.put(other_log, partial_sum_name(other_log.request, 1, handoff_allreduce, step), node.bytes,
			node.storage, LoggedFor::snapshot);
	}
	CHECK(node.names_to_fetch().empty());
	node.logs.drop_logs_through(other_log.request, node.storage);
	node.log_partial_sum(1, 1);
	CHECK(node.names_to_fetch() == std::vector{ sum_0 });
	node.log_partial_sum(1, 0);
	// the log has them up to the step: now the snapshot itself
	CHECK(node.names_to_fetch() == (std::vector{ node.snapshot(1, 1, 0), node.snapshot(1, 1, 1) }));
}

// Every node stores all four shards. Node 2 is on shard 2, of the last stage: of stage 0, whose shards' snapshots it
// pulls, its own log has the outputs that it took, here of step 0 alone. What else a snapshot needs of that stage's log
// it fetches first: once for the stage, then each shard's partial sums. On that stage itself it fetches only those, as
// its steps and the backfill log the rest.
TEST(snapshots_of_another_stage_are_pulled_after_what_its_log_lacks)
{
	const Layout layout = make_block_layout(2, 2, 4, 4);
	GroupConfig group_config = lane_fixture::with_snapshots(layout);
	group_config.model.stages[0].allreduces = { AllreduceBytes{ .own = 0, .added = 8 } };
	SnapshotNode node(2, group_config, layout);
	node.put_tokens_through(1);
	const RequestId &request = node.request;
	const auto output = [&](int32_t step) { return stage_output_name(request, 0, step); };
	const auto sum = [&](int32_t step) { return sum_name(request, 0, 0, step); };
	const auto partial_sum = [&](int32_t shard, int32_t step) {
		return partial_sum_name(request, shard, handoff_allreduce, step);
	};
	node.logs.put(LogId{ request, 1 }, output(0), node.bytes, node.storage);
	node.snapshots.set_pull(node.stored_objects, node.snapshot(0, 1), snapshot_bytes);
	const std::vector<ValueName> lacking{ sum(0), sum(1), output(1), partial_sum(0, 0), partial_sum(0, 1) };
	CHECK(node.names_to_fetch() == lacking);
	for (const ValueName &name : lacking)
		node.logs.put(LogId{ request, 0 }, name, node.bytes, node.storage, LoggedFor::snapshot);
	CHECK(node.names_to_fetch() == (std::vector{ node.snapshot(0, 1, 0), node.snapshot(0, 1, 1) }));
	node.snapshots.set_pull(node.stored_objects, node.snapshot(1, 1), snapshot_bytes);
	CHECK(node.names_to_fetch() == (std::vector{ partial_sum(1, 0), partial_sum(1, 1) }));
	// No step's sum but the first is lacking for as many names as it looks at from there on: no later one is asked
	// for.
	const int32_t last_step = 63;
	node.put_tokens_through(last_step);
	for (int32_t step = 0; step <= last_step / 2; step++)
		for (const ValueName &name : { sum(step), output(step), partial_sum(0, step) })
			if (step != 2 || name != sum(2))
				node.logs.put(LogId{ request, 0 }, name, node.bytes, node.storage, LoggedFor::backfill);
	node.snapshots.set_pull(node.stored_objects, node.snapshot(0, last_step), snapshot_bytes);
	CHECK(node.names_to_fetch().front() == sum(2) && node.names_to_fetch()[1] == partial_sum(0, last_step / 2 + 1));
	SnapshotNode on_the_stage(0, group_config, layout);
	on_the_stage.put_tokens_through(1);
	on_the_stage.snapshots.set_pull(on_the_stage.stored_objects, node.snapshot(1, 1), snapshot_bytes);
	CHECK(on_the_stage.names_to_fetch() == (std::vector{ partial_sum(1, 0), partial_sum(1, 1) }));
}

// It is fetched as what a step waits for only where the node is to go on from it and its shard waits for that: the
// snapshot is of the node's own shard, no lower node is on the shard, and every node there says that it has no KV cache
// at that step.
// Anything else adds a copy.
TEST(snapshots_one_is_pulled_as_what_a_step_waits_for_only_where_its_shard_waits_for_it)
{
	CHECK(SnapshotPuller().priority_of(2) == Priority::extra_copy, "node 6 is there and was not heard");
	SnapshotPuller behind, past;
	behind.receive_record(6, 2);
	CHECK(behind.priority_of(2) == Priority::step);
	CHECK(behind.priority_of(3) == Priority::extra_copy);
	CHECK(behind.priority_of(2, ShardPeers{ .lowest_alive_below_self = 1 }) == Priority::extra_copy);
	past.receive_record(6, 3);
	CHECK(past.priority_of(2) == Priority::extra_copy);
}
