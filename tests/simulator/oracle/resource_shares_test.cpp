// Every row of the table of who goes first at a node's uplink, its downlink, its storage and its core: a state set by
// hand, a question, and the number worked out by hand.
#include "simulator/oracle/resource_shares.h"

#include <array>

#include "protocol/base/names.h"
#include "tests/check.h"
#include "tests/simulator/oracle/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// round_rates, and storages of 20 bytes a second. Shard 4 is on nodes 4 and 13; nodes 3, 5, 12 and 14 store it too.
RecoveryRates with_storage()
{
	RecoveryRates rates = round_rates();
	rates.storage_by_device_kind[0].bytes_per_s = 20;
	return rates;
}

struct Asked {
	HandSetCluster cluster;
	RecoveryFacts facts;

	explicit Asked(const RecoveryRates &rates = with_storage())
		: cluster(rates),
		  facts{ .truth = cluster.truth, .rates = rates }
	{
	}
	ResourceShares now()
	{
		facts.connected_nodes = cluster.truth.connected_nodes();
		facts.requests_to_progress = { 1 };
		return ResourceShares(facts);
	}
};

constexpr int provider = 3;

}  // namespace

// Of what is of one priority each has its part, and what one does not need the others have.
TEST(resource_shares_go_by_what_waits_for_the_work)
{
	const std::array<ResourceUse, 5> uses{ { { Work::step, Priority::step, 0.25 },
		{ Work::log, Priority::unpaired_step, 0.25 }, { Work::log, Priority::background, 0.1 },
		{ Work::load, Priority::background, 1 }, { Work::copy, Priority::step, 0 } } };
	CHECK(is_near(share_left(uses, Work::copy, Priority::step), 0.75));
	CHECK(is_near(share_left(uses, Work::copy, Priority::step, 2), 0.375));
	CHECK(is_near(share_left(uses, Work::copy, Priority::unpaired_step), 0.5));
	CHECK(is_near(share_left(uses, Work::copy, Priority::background), 0.2));  // (1 - 0.25 - 0.25 - 0.1) / 2
	CHECK_EQ(share_left(uses, Work::copy, Priority::extra_copy), 0);
	CHECK_EQ(share_left({}, Work::copy, Priority::extra_copy), 1);
}

// The first copy of shard 4's weights goes with what steps wait for, and a further copy has what that leaves.
TEST(resource_shares_give_a_first_copy_before_a_further_one)
{
	Asked asked;
	asked.cluster.pass(1);
	asked.cluster.kill({ 13 });
	asked.cluster.restart_wiped(4);
	// Until it misses node 13, node 4 takes no first copy.
	CHECK_EQ(asked.now().given_bytes_per_s(provider, Work::copy, Priority::extra_copy, 1), 10);
	// If node 13 had left the shard before it was lost, there is none to miss.
	asked.facts.last_shards[13] = 5;
	CHECK(asked.now().given_bytes_per_s(provider, Work::copy, Priority::extra_copy, 1) < 10);
	asked.facts.last_shards.clear();
	asked.cluster.pass(5);
	const ResourceShares shares = asked.now();
	CHECK_EQ(shares.given_bytes_per_s(provider, Work::copy, Priority::step, 1), 10);
	CHECK_EQ(shares.given_bytes_per_s(provider, Work::copy, Priority::step, 2), 5);
	// Node 4 takes 20 bytes a second, all that its storage writes: with a load it would take turns. The five nodes
	// that store the shard give 4 each, and read them before they load: a fifth of a storage's time.
	CHECK(is_near(shares.given_bytes_per_s(provider, Work::copy, Priority::extra_copy, 1), 6));
	CHECK(is_near(shares.storage_share(provider, Work::load, Priority::background), 0.8));
	CHECK(is_near(shares.storage_share(4, Work::load, Priority::background), 0.5));
	CHECK_EQ(shares.storage_share(4, Work::copy, Priority::extra_copy), 0);
}

TEST(resource_shares_of_a_storage_that_loads)
{
	Asked asked;
	asked.cluster.sim->nodes[provider].compute.weights = FakeCompute::Weights::loading;
	const ResourceShares shares = asked.now();
	CHECK_EQ(shares.storage_share(provider, Work::copy, Priority::step), 1);
	CHECK_EQ(shares.storage_share(provider, Work::copy, Priority::background), 0.5);
	CHECK_EQ(shares.storage_share(provider, Work::copy, Priority::extra_copy), 0);
	CHECK_EQ(shares.given_bytes_per_s(provider, Work::copy, Priority::extra_copy, 1), 0);
}

// Node 4 lacks the logs of steps 0 to 5, and takes 20 bytes a second of them: two steps of 10 bytes a round of a
// second. The four other nodes of the stage that have them give 5 each. If node 13 is no farther, the request waits.
TEST(resource_shares_give_a_log_first_only_where_the_whole_shard_is_behind)
{
	RecoveryRates rates = with_storage();
	for (RecoveryRates::Step::Stage &stage : rates.token_step.stages) {
		stage.sum_bytes = stage.input_bytes = 5;
		stage.fill_round_s = 1;
	}
	const std::vector<int> all_but_4{ 0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17 };
	for (const bool is_whole_shard_behind : { true, false }) {
		Asked asked(rates);
		asked.cluster.kill({ 18, 19, 20, 21 });
		std::vector<int> ahead = all_but_4;
		if (!is_whole_shard_behind)
			ahead.push_back(13);
		asked.cluster.log_through(ahead, 5);
		asked.cluster.reach_step(ahead, 5);
		if (is_whole_shard_behind)
			asked.cluster.kill({ 13 });
		const ResourceShares shares = asked.now();
		const LackedLog *lacked = shares.lacked_log_of(4);
		CHECK(lacked != nullptr);
		if (!lacked)
			return;
		CHECK_EQ(lacked->bytes, 60);
		CHECK_EQ(lacked->is_holding_up, is_whole_shard_behind);
		const auto holders = static_cast<double>(lacked->holders.size());
		const double given = 20 / holders;
		CHECK(is_near(shares.given_bytes_per_s(provider, Work::copy, Priority::step, 1),
			is_whole_shard_behind ? std::max(10 - given, 5.0) : 10));
		CHECK(is_near(shares.given_bytes_per_s(provider, Work::copy, Priority::extra_copy, 1), 10 - given),
			std::format("{} of {} holders",
				shares.given_bytes_per_s(provider, Work::copy, Priority::extra_copy, 1), holders));
		// It writes 20 bytes a second, as much as its storage can: a load beside it has every other turn.
		CHECK(is_near(shares.storage_share(4, Work::load, Priority::background), 0.5));
		CHECK_EQ(shares.lacked_log_of(provider), nullptr);
	}
}

// Node 4 has no KV cache yet, and its log has the inputs of steps 0 to 5, but not what they gave. It lacks that only
// once there is a snapshot of its shard to install, and up to there: the earlier one of node 13's last two, if node 4
// stores the shard's weights, or a later one that it has itself.
TEST(resource_shares_count_the_outputs_that_a_snapshot_needs)
{
	RecoveryRates rates = with_storage();
	for (RecoveryRates::Step::Stage &stage : rates.token_step.stages)
		stage.sum_bytes = stage.input_bytes = 5;
	Asked asked(rates);
	const std::vector<int> all = asked.cluster.truth.connected_nodes();
	asked.cluster.log_through(all, 5);
	asked.cluster.reach_step(all, 5);
	SimulatedNode &node = asked.cluster.sim->nodes[4];
	node.compute.weights = FakeCompute::Weights::none;
	const RequestId id{ .requester = asked.cluster.sim->env.layout.N, .number = 1 };
	for (auto &[log, by_name] : node.storage.logs)
		std::erase_if(by_name, [](const auto &entry) {
			return entry.first.kind == ValueKind::stage_output && entry.first.stage() == 1;
		});
	CHECK_EQ(asked.now().lacked_log_of(4), nullptr);
	for (int32_t step : { 1, 3, 4 })
		asked.cluster.sim->nodes[13].storage.snapshots[snapshot_name(id, 4, step, 0)] = {};
	const std::set<int> stored = std::exchange(node.storage.shards, {});
	CHECK_EQ(asked.now().lacked_log_of(4), nullptr);
	node.storage.shards = stored;
	const ResourceShares shares = asked.now();
	const LackedLog *lacked = shares.lacked_log_of(4);
	CHECK(lacked && lacked->steps == 4 && lacked->bytes == 4 * 5 && !lacked->is_holding_up);
	CHECK(lacked && std::ranges::contains(lacked->holders, 13));
	node.storage.snapshots[snapshot_name(id, 4, 4, 0)] = {};
	const ResourceShares with_its_own = asked.now();
	const LackedLog *up_to_its_own = with_its_own.lacked_log_of(4);
	CHECK(up_to_its_own && up_to_its_own->steps == 5);
}

// A step of 3 s: a node gives 3 bytes of it to a node of every other shard, reads its rows in 0.3 s and writes its log
// in 0.6 s. A node alone on its shard gives to two of each other shard.
TEST(resource_shares_leave_what_the_steps_do_not_take)
{
	RecoveryRates rates = with_storage();
	for (RecoveryRates::Step::Stage &stage : rates.token_step.stages) {
		stage.uplink_bytes = 3;
		stage.compute_s = { 0.7 };
		stage.rows_s = 0.3;
		stage.log_s = 0.6;
	}
	Asked asked(rates);
	const ResourceShares two = asked.now();
	CHECK(is_near(two.given_bytes_per_s(provider, Work::copy, Priority::step, 1), 9));
	CHECK(is_near(two.given_bytes_per_s(provider, Work::copy, Priority::extra_copy, 1), 9));
	CHECK(is_near(two.storage_share(provider, Work::copy, Priority::step), 0.9));
	CHECK(is_near(two.storage_share(provider, Work::copy, Priority::unpaired_step), 0.7));
	CHECK(is_near(two.storage_share(provider, Work::load, Priority::background), 0.7));
	// A node that has not loaded its shard makes no steps, and takes their logs in beside its load.
	FakeCompute &compute = asked.cluster.sim->nodes[4].compute;
	compute.weights = FakeCompute::Weights::none;
	const ResourceShares while_loading = asked.now();
	CHECK_EQ(while_loading.storage_share(4, Work::copy, Priority::step), 1);
	CHECK(is_near(while_loading.storage_share(4, Work::load, Priority::background), 0.8));
	CHECK(is_near(while_loading.storage_share(4, Work::copy, Priority::extra_copy), 0.8));
	compute.weights = FakeCompute::Weights::loaded;
	asked.cluster.kill({ 12, 21 });
	CHECK(is_near(asked.now().given_bytes_per_s(provider, Work::copy, Priority::step, 1), 8));
}

// Two ranges of 10 bytes are asked of a node at a time, and the next when one is whole. Each is answered in 0.5 s, read
// in 0.5 s and sent in 1 s.
TEST(resource_shares_of_a_node_that_waits_for_each_answer)
{
	RecoveryRates rates = with_storage();
	Asked asked(rates);
	CHECK_EQ(asked.now().range_bytes_per_s(provider, Priority::step, 1), 10);
	// While a range is answered and read, the other one is sent by itself, and leaves a fifth of the link unused.
	rates.window_stall_share = 0.2;
	Asked stalled(rates);
	CHECK(is_near(stalled.now().range_bytes_per_s(provider, Priority::step, 1), 10 / 1.2));
	rates.range_retry_s = 2.5;
	Asked later(rates);
	CHECK(is_near(later.now().range_bytes_per_s(provider, Priority::step, 1), 2 * 10 / (0.5 + 0.5 + 1 + 2.5)));
	// It holds three ranges for others: each read in 0.5 s, sent in 1 s and held for two answers' time, and then
	// until its lost pieces have come.
	const double held_s = ReadsForPeers::range_held_s(0.5, 1, 0.5, 0) + 2.5;
	CHECK(is_near(later.now().range_bytes_per_s(provider, Priority::step, 10), 3 * 10 / held_s / 10));
}

TEST(resource_shares_of_a_node_that_takes)
{
	Asked asked;
	const auto taken_per_s = [](const ResourceShares &shares, Priority priority, const std::vector<double> &offers,
					 size_t max_providers) {
		return shares.taken_ranges(provider, priority, offers, max_providers).bytes_per_s;
	};
	const ResourceShares free = asked.now();
	CHECK_EQ(taken_per_s(free, Priority::background, { 6, 7, 8 }, 2), 15);
	CHECK_EQ(taken_per_s(free, Priority::background, { 15, 0, 15 }, 3), 20);  // its storage
	CHECK_EQ(free.log_bytes_taken_per_s(60, 2), 20);                          // two at once
	CHECK_EQ(free.log_bytes_taken_per_s(30, 2), 15);
	asked.cluster.sim->nodes[provider].compute.weights = FakeCompute::Weights::loading;
	const ResourceShares loading = asked.now();
	CHECK_EQ(taken_per_s(loading, Priority::background, { 10, 10 }, 2), 10);
	CHECK_EQ(taken_per_s(loading, Priority::extra_copy, { 10, 10 }, 2), 0);
	Asked unlimited(round_rates());
	CHECK_EQ(taken_per_s(unlimited.now(), Priority::background, { 10, 10, 10 }, 3), 25);  // its link
}

// Each provider sends its last ranges of 10 bytes for one to two times as long as it takes over one. Of two alike the
// later one is done two thirds of the way on average, a sixth after the middle; of three, a fourth after it. One that
// takes 2.5 s over a range beside two that take 1.25 s, 1.5 s on average, is done later by as much more. Where the
// storage of the node that takes them holds them up, no link waits.
TEST(resource_shares_of_the_last_ranges_of_an_object)
{
	Asked asked;
	const ResourceShares shares = asked.now();
	const auto last_ones_s = [&](const std::vector<double> &offers) {
		return shares.taken_ranges(provider, Priority::background, offers, 3).last_ones_s;
	};
	CHECK(is_near(last_ones_s({ 10 }), 0));
	CHECK(is_near(last_ones_s({ 7, 7 }), 10 / 7.0 / 6));
	CHECK(is_near(last_ones_s({ 8, 8, 4 }), 1.5 * (2.5 - 1.5) + 1.5 / 4));
	CHECK_EQ(last_ones_s({ 15, 15 }), 0);
}

// A turn that has begun is not taken back, whatever it is of.
TEST(resource_shares_let_a_turn_that_has_begun_end)
{
	Asked asked;
	RecoveryRates rates = round_rates();
	rates.max_storage_turn_s = 4;
	CHECK_EQ(asked.now().copies().min_step_s(rates, 1, 2), 0);
	const uint64_t job = asked.cluster.sim->nodes[provider].device.add_storage_job(
		Priority::extra_copy, [] { return 4'000'000'000; }, [] {});
	const CopiesUnderWay copies(asked.cluster.truth);
	CHECK(job > 0 && copies.use_storage_of(provider) && !copies.use_storage_of(4));
	CHECK_EQ(copies.min_step_s(rates, 1, 2), 3);
}

// Node 13, on shard 4, has a snapshot of it after step 7; node 4, on that shard too, takes its own after that step.
// Node 3 stores the shard and lacks the snapshot, whatever of its log or of its ranges came already: it takes one in
// until it has that, or a later one, whole. Not one that does not store the weights, nor once the request has ended.
TEST(resource_shares_know_who_takes_a_snapshot_by_what_the_storages_have)
{
	Asked asked;
	SimulatedCluster &sim = *asked.cluster.sim;
	const RequestId id{ .requester = sim.env.layout.N, .number = 1 };
	asked.cluster.reach_step(asked.cluster.truth.connected_nodes(), 7);
	for (int node = 0; node < sim.env.layout.N; node++)
		asked.cluster.is_assigned(node, { sim.env.layout.home_shard(node) });
	asked.cluster.is_assigned(3, { 3, 4 });
	const auto copies = [&] { return CopiesUnderWay(asked.cluster.truth); };
	CHECK(!copies().is_taking(3) && !copies().use_storage_of(13));
	sim.nodes[13].storage.snapshots[snapshot_name(id, 4, 7, 0)] = {};
	CHECK(copies().is_taking(3) && copies().use_storage_of(13));
	const RequestMarks marks = sim.nodes[3].storage.marks;
	sim.nodes[3].storage.marks.put(RequestMark{ .request = { .requester = id.requester, .number = 2 } });
	CHECK(!copies().is_taking(3) && !copies().use_storage_of(13));
	sim.nodes[3].storage.marks = marks;
	CHECK(!copies().is_taking(4) && !copies().is_taking(13) && !copies().is_taking(5));
	CHECK(copies().takers_from(13) == 0, "no weights");
	sim.nodes[3].storage.snapshots[snapshot_name(id, 4, 3, 0)] = {};
	CHECK(copies().is_taking(3), "its own is of an earlier step");
	sim.nodes[3].storage.snapshots[snapshot_name(id, 4, 7, 0)] = {};
	CHECK(!copies().is_taking(3) && !copies().use_storage_of(13));
}

// The pieces of weights that a core takes in leave the rest to what it computes, until the weights are there.
TEST(resource_shares_of_a_core)
{
	RecoveryRates rates = with_storage();
	rates.downlink_bytes_per_s = 20;
	rates.core_work.weights_piece_taken_s = 0.01 * piece_bytes;
	Asked asked(rates);
	CHECK_EQ(asked.now().core_share_for_compute(4, 0), 1);
	asked.cluster.stores(4, { 4, 5 });  // it lacks one shard of 100 bytes
	CHECK(is_near(asked.now().core_share_for_compute(4, 0), 0.8));
	CHECK_EQ(asked.now().core_share_for_compute(4, 5), 1);
}

}  // namespace simulator
