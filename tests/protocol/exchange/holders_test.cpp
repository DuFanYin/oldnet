// Tests of who holds a value and who will produce it (protocol/exchange/holders.h).
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/exchange/fetcher.h"
#include "protocol/exchange/holders.h"
#include "tests/check.h"
#include "tests/protocol/exchange/peers_fixture.h"

using namespace protocol;
using namespace peers_fixture;

// Node 2 pulled the weights of shard 1 and is back on shard 0. It says that it stores them, so node 1, whose storage
// was emptied, can ask it for them.
TEST(holders_a_node_that_pulled_weights_is_a_candidate_while_it_stores_them)
{
	World world;
	const ValueName name = weights_name(1, 0);
	CHECK(world.candidates(name, 10000) == (std::vector<int32_t>{ 3 }));
	world.receive_record(2, 0, 2, 9000, 10000, 1);
	CHECK(world.candidates(name, 10000) == (std::vector<int32_t>{ 3, 2 }));
	world.receive_record(2, 0, 2, 9500, 10500);  // it does not store them any more
	CHECK(world.candidates(name, 10500) == (std::vector<int32_t>{ 3 }));
}

// The nodes that store the weights being pulled are counted among those that answer: none before any is heard, then the
// layout's node, then also one that pulled them. A node that pulls nothing counts none.
TEST(holders_count_the_responsive_nodes_that_store_the_weights_being_pulled)
{
	World world;
	const auto count_storing = [&](uint64_t now, bool is_pulling = true) {
		AskerAt asker{ world, now };  // on shard 1, with empty storage
		if (is_pulling)
			asker.hosted_shard.start_pull();
		return asker.holders.count_nodes_to_pull_from(now);
	};
	CHECK(count_storing(100) == 0);
	world.receive_record(3, 1, 2, 150, 200);
	CHECK(count_storing(300) == 1);
	world.receive_record(2, 0, 2, 250, 300, 1);
	CHECK(count_storing(400) == 2 && count_storing(400, false) == 0);
	world.receive_record(2, 0, 2, 350, 400);  // it does not store them any more
	CHECK(count_storing(500) == 1);
}

// The same when node 1 learns it from a roster entry that node 0 passes on, before it has heard node 2 itself.
TEST(holders_a_roster_entry_passed_on_says_what_a_node_stores)
{
	const ValueName weights = weights_name(1, 0);
	auto pass_on = [](World &world, uint64_t now) {
		Datagram datagram;
		datagram.sender = 0;
		datagram.stamp = Stamp{ Incarnation{ 1, 5 }, now };
		datagram.echo = Stamp{ world.membership.peer_records.incarnation, now - 50 };
		RosterEntry entry{ 2, Incarnation{ 1, 7 }, 1, 0, {}, {} };
		entry.storage_diff.add_extra(1);
		datagram.roster_entries = { entry };
		world.receive_datagram(datagram, now);
	};
	World world;
	world.receive_record(3, 1, 2, 150, 200);
	CHECK(world.candidates(weights, 300) == (std::vector<int32_t>{ 3 }));
	const uint64_t version_before = world.membership.roster.version();
	pass_on(world, 300);
	CHECK(world.candidates(weights, 300) == (std::vector<int32_t>{ 3, 2 }) &&
		world.membership.roster.version() > version_before);
	world.receive_record(2, 0, 2, 350, 400);  // it does not store them any more
	CHECK(world.candidates(weights, 400) == (std::vector<int32_t>{ 3 }));
	pass_on(world, 450);  // the old entry again: the later one stays
	CHECK(world.candidates(weights, 450) == (std::vector<int32_t>{ 3 }));
}

// The counterpart is chosen among the nodes that have not failed. Node 1 is the first on shard 1, so for the output of
// stage 0 it has the first such node of shard 0: node 0, then node 2 when node 0 has failed, then node 4 when node 2
// has moved to shard 1.
TEST(holders_the_counterpart_is_a_node_that_has_not_failed)
{
	World world(8);  // shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const ValueName name = stage_output_name(world.request, 0, 3);
	const auto counterpart = [&](uint64_t now) {
		world.membership.take_changed_nodes(now);  // failures are taken up in a node's reconcile
		return AskerAt{ world, now }.holders.counterpart(MissingValue{ name });
	};
	CHECK(counterpart(100) == 0);
	world.receive_record(2, 0, 3, 150, 200);
	CHECK(counterpart(300) == 0);  // not failed yet
	for (uint64_t t = 200 + failure_timeout / 8; t <= failure_timeout + 200; t += failure_timeout / 8)
		world.receive_record(2, 0, 3, t - 50, t);
	CHECK(world.membership.liveness.is_failed(0, failure_timeout + 300) &&
		!world.membership.liveness.is_failed(2, failure_timeout + 300) &&
		counterpart(failure_timeout + 300) == 2);
	world.receive_record(4, 0, 3, failure_timeout + 240, failure_timeout + 290);
	world.receive_record(2, 1, 3, failure_timeout + 250, failure_timeout + 300);
	CHECK(world.membership.placement.is_on_shard(2, 1) && counterpart(failure_timeout + 400) == 4);
	// On no shard there is no counterpart.
	CHECK(AskerAt(world, failure_timeout + 400, -1).holders.counterpart(MissingValue{ name }) == -1);
}

// A value for the log backfill (MissingValue::is_for_log) has only the nodes of the asker's own stage as candidates;
// for a step, the same value has those of both stages. max_step is the farthest log among the nodes of a stage that say
// anything (no_step: none does), whatever nodes of another stage say.
TEST(holders_log_backfill_is_asked_only_of_the_own_stage)
{
	World world(8);  // shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const ValueName name = stage_output_name(world.request, 0, 3);
	MissingValue backfill{ name };
	backfill.is_for_log = true;
	CHECK(world.candidates(name, 100) == (std::vector<int32_t>{ 0, 2, 4, 6, 3, 5, 7 }));
	CHECK(AskerAt(world, 100).holders.all_candidates(backfill) == (std::vector<int32_t>{ 3, 5, 7 }));
	CHECK(world.log_progress(100).max_step(1) == no_step);
	world.log_step = 5;
	world.receive_record(3, 1, 5, 150, 200);
	CHECK(world.log_progress(210).max_step(1) == 5);
	world.log_step = 9;
	world.receive_record(5, 1, 9, 250, 300);
	world.log_step = 12;
	world.receive_record(2, 0, 12, 350, 400);  // (of stage 0)
	CHECK(world.log_progress(410).max_step(1) == 9 && world.log_progress(410).max_step(0) == 12);
}

// The nodes of a stage that ask for the same logged value ask as many different nodes of the stage that made it: each
// starts at the one with its own position. It is so whether those nodes' logs just reached the step or are all equally
// far past it, and so for the log backfill, asked of the own stage, where a node never asks itself.
TEST(holders_askers_of_a_logged_value_each_start_at_another_node)
{
	const int shards_per_stage = 4, nodes = 16;  // two nodes a shard, eight a stage
	const Layout layout = make_block_layout(2, shards_per_stage, nodes, 1);
	for (const int32_t log_step : { 3, 9 })
		for (const bool is_for_log : { false, true }) {
			std::map<int32_t, int> asked_counts;  // how many asked each node
			for (int32_t asker = 0; asker < nodes; asker++) {
				if (layout.stage(layout.home_shard(asker)) != 1)
					continue;
				World world(nodes, shards_per_stage, asker);
				world.log_step = log_step;
				for (int32_t node = 0; node < nodes; node++)
					if (node != asker)
						world.receive_record(node, layout.home_shard(node), log_step, 150, 200);
				MissingValue missing_value{ stage_output_name(world.request, 0, 3) };
				missing_value.is_for_log = is_for_log;
				const AskerAt at(world, 210, layout.home_shard(asker));
				const int32_t node =
					at.holders.choose_holder(missing_value, FetchState(), at.slots, 210);
				CHECK(node != no_node && node != asker &&
					layout.stage(layout.home_shard(node)) == (is_for_log ? 1 : 0));
				asked_counts[node]++;
			}
			CHECK(asked_counts.size() == 8,
				std::format("logs at {}, for the log {}: {} nodes asked", log_step, is_for_log,
					asked_counts.size()));
		}
}

// PeerLogProgress, updated one node at a time, answers the same as a search through all nodes.
TEST(holders_log_progress_answers_as_a_search_through_all_nodes_does)
{
	uint32_t random_state = 4321;
	const auto draw_below = [&](uint32_t n) {
		return (random_state = random_state * 1103515245u + 12345u) / 65536u % n;
	};
	const int stages = 3, nodes = 40;
	PeerLogProgress log_progress(stages, nodes);
	std::vector<std::pair<int, int32_t>> positions((size_t)nodes, { -1, no_step });
	for (int iteration = 0; iteration < 4000; iteration++) {
		const int32_t node = (int32_t)draw_below(nodes);
		positions[(size_t)node] = { (int)draw_below(stages + 1) - 1, (int32_t)draw_below(9) - 1 };
		log_progress.set_progress(node, positions[(size_t)node].first, positions[(size_t)node].second);
		const int stage = (int)draw_below(stages);
		const int32_t step = (int32_t)draw_below(9), first_node = (int32_t)draw_below(nodes),
			      excluded = (int32_t)draw_below(nodes);
		const auto is_suitable = [&](int32_t other) { return other % 3 != excluded % 3; };
		int32_t max_step = no_step;
		std::pair<std::tuple<int32_t, bool, int32_t>, int32_t> holder{ { INT32_MAX, false, 0 }, -1 };
		std::pair<std::pair<int32_t, int32_t>, int32_t> closest_behind{ { INT32_MIN, 0 }, -1 };
		for (int32_t other = 0; other < nodes; other++) {
			const auto &[other_stage, other_step] = positions[(size_t)other];
			if (other_stage != stage)
				continue;
			max_step = std::max(max_step, other_step);
			// The nearest log first; of equally far ones, those with an id before `first_node` last.
			if (is_suitable(other) && other_step >= step)
				holder = std::min(holder, { { other_step, other < first_node, other }, other });
			if (is_suitable(other) && other_step < step)
				closest_behind = std::max(closest_behind, { { other_step, other }, other });
		}
		CHECK(log_progress.max_step(stage) == max_step &&
				log_progress.find_holder(stage, step, first_node, is_suitable) == holder.second &&
				log_progress.find_closest_behind(stage, step, is_suitable) == closest_behind.second,
			std::format("after {} changes", iteration));
	}
	CHECK(log_progress.max_step(-1) == no_step &&
		log_progress.find_closest_behind(-1, 3, [](int32_t) { return true; }) == -1);
}

// Of more candidates than max_candidates_looked_at, only those from the asker's own offset on are looked at, and
// count_nodes_to_pull_from counts among the same ones. Fifty nodes store the shard by the layout. Seven of them answer:
// three that are nearby and four that are not.
TEST(holders_count_storing_nodes_only_among_the_nearby_candidates)
{
	World world(100);  // shard 1: the odd nodes
	const ValueName object = weights_name(1, 0);
	const std::vector<int32_t> nearby =
		AskerAt(world, 210).holders.candidates_from_own_offset(MissingValue{ object });
	const std::set<int32_t> nearby_set(nearby.begin(), nearby.end());
	CHECK(nearby_set.size() + 1 >= (size_t)Holders::max_candidates_looked_at && nearby_set.size() < 49,
		std::to_string(nearby_set.size()));
	int nearby_count = 0, other_count = 0;
	for (int32_t node = 3; node < 100; node += 2)
		if (int &count = nearby_set.count(node) ? nearby_count : other_count;
			count < (nearby_set.count(node) ? 3 : 4)) {
			world.receive_record(node, 1, 2, 150, 200);
			count++;
		}
	AskerAt asker(world, 210);
	asker.hosted_shard.start_pull();
	CHECK(asker.hosted_shard.pull_progress() && asker.hosted_shard.pull_progress()->object == object);
	CHECK(nearby_count == 3 && other_count == 4 && asker.holders.count_nodes_to_pull_from(210) == 3);
}

// The first update reads every node heard so far; a later one reads only the nodes it is given. max_stage_log_step is
// the farthest log of the node's own stage.
TEST(holders_read_every_record_once_and_then_only_the_changed_ones)
{
	World world;  // nodes 0 and 2 on shard 0 (stage 0), 1 and 3 on shard 1 (stage 1); node 1 asks
	HostedShard hosted_shard(world.env);
	hosted_shard.move_to_shard(1);
	Holders holders(world.env, verify_on, world.membership.peer_records, world.membership.placement, hosted_shard);
	holders.switch_request(&world.request);
	CHECK(holders.max_stage_log_step() == no_step && holders.request_holder() == -1);
	world.log_step = 5;
	world.receive_record(3, 1, 4, 150, 200);
	world.log_step = 9;
	world.receive_record(2, 0, 6, 150, 200);
	holders.update_nodes({}, 300);  // the first update: all nodes are read
	CHECK(holders.max_stage_log_step() == 5 && holders.log_progress().max_step(0) == 9 &&
		holders.log_progress() == world.log_progress(300));
	// Nodes 3 and 2 both say more, but only the node given is read again.
	world.log_step = 7;
	world.receive_record(3, 1, 3, 350, 400);
	world.log_step = 11;
	world.receive_record(2, 0, 6, 350, 400);
	Holders selective(
		world.env, verify_off, world.membership.peer_records, world.membership.placement, hosted_shard);
	selective.switch_request(&world.request);
	selective.update_nodes({}, 300);
	world.log_step = 13;
	world.receive_record(2, 0, 6, 450, 480);
	CHECK(selective.update_nodes({ 3 }, 500) == std::vector<int32_t>{ 3 } && selective.max_stage_log_step() == 7 &&
		selective.log_progress().max_step(0) == 11);
	holders.update_nodes({ 2, 3 }, 500);
	CHECK(holders.max_stage_log_step() == 7 && holders.log_progress().max_step(0) == 13 &&
		holders.log_progress() == world.log_progress(500));
	// On no shard there is no own stage. When the request changes, nothing is kept.
	hosted_shard.move_to_shard(-1);
	CHECK(holders.max_stage_log_step() == no_step);
	hosted_shard.move_to_shard(1);
	Datagram datagram;
	datagram.sender = 3;
	datagram.stamp = Stamp{ incarnation_of(3), 600 };
	datagram.echo = Stamp{ world.membership.peer_records.incarnation, 590 };
	datagram.node_record.shard = 1;
	datagram.lane.request = world.request;
	datagram.lane.record.has_request = true;
	world.receive_datagram(datagram, 600);
	holders.update_nodes({ 3 }, 600);
	CHECK(holders.request_holder() == 3);
	holders.switch_request(nullptr);
	CHECK(holders.max_stage_log_step() == no_step && holders.request_holder() == -1);
}

// Nodes that came from another stage each have an offset of their own, after the nodes whose home the shard is. Here
// nodes 1, 3, 5 and 7 of stage 1 are on shard 0. Each goes by its own tables, which have the node itself at its home
// and the other three where they said they are.
TEST(holders_nodes_from_another_stage_each_start_at_a_different_candidate)
{
	const World world(8);
	const std::vector<int32_t> visitors{ 1, 3, 5, 7 };
	std::vector<uint32_t> offsets;
	for (int32_t node : visitors) {
		const Env env(node, world.layout, world.group_config, world.timing, 0);
		std::vector<int32_t> changed;
		Membership membership(env, changed);
		for (int32_t other : visitors)
			if (other != node)
				receive_record(membership, world.request, before_first_step, other, 0, 2, 150, 200);
		HostedShard hosted_shard(env);
		hosted_shard.move_to_shard(0);
		const Holders holders(env, verify_off, membership.peer_records, membership.placement, hosted_shard);
		offsets.push_back(holders.rotation_offset(MissingValue{ tables_name(0, 0) }));
		// Consecutive ranges have consecutive offsets.
		CHECK(holders.rotation_offset(MissingValue{ tables_name(0, 2) }) == offsets.back() + 2);
	}
	CHECK(offsets == (std::vector<uint32_t>{ 4, 5, 6, 7 }),
		std::format("{} {} {} {}", offsets[0], offsets[1], offsets[2], offsets[3]));
}
