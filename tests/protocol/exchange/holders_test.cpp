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
#include "tests/protocol/times.h"

using namespace protocol;
using namespace peers_fixture;

// Node 2 pulled the weights of shard 1 and is back on shard 0. It says that it stores them, so node 1, whose storage
// was wiped, can ask it for them.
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

// Node 3 stores them by the layout, and node 2 while it says that it pulled them.
TEST(holders_count_the_responsive_nodes_that_store_the_weights_being_pulled)
{
	World world;
	const auto count_storing = [&](uint64_t now, bool is_pulling = true) {
		AskerAt asker{ world, now };  // on shard 1, with empty storage
		if (is_pulling)
			asker.hosted_shard.start_pull();
		return asker.holders.count_nodes_to_pull_from(at(now));
	};
	CHECK(count_storing(100) == 0);
	world.receive_record(3, 1, 2, 150, 200);
	CHECK(count_storing(300) == 1);
	world.receive_record(2, 0, 2, 250, 300, 1);
	CHECK(count_storing(400) == 2 && count_storing(400, false) == 0);
	world.receive_record(2, 0, 2, 350, 400);  // it does not store them any more
	CHECK(count_storing(500) == 1);
}

// Node 0 passes on the entry of node 2, which node 1 has not heard itself.
TEST(holders_a_roster_entry_passed_on_says_what_a_node_stores)
{
	const ValueName weights = weights_name(1, 0);
	auto pass_on = [](World &world, uint64_t now) {
		Datagram datagram;
		datagram.sender = 0;
		datagram.stamp = Stamp{ Incarnation{ 1, 5 }, at(now) };
		datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(now - 50) };
		RosterEntry entry{ 2, Incarnation{ 1, 7 }, 1, 0, {}, {} };
		entry.storage_diff.add_extra(1);
		datagram.roster_entries = { entry };
		world.receive_datagram(datagram, now);
	};
	World world;
	world.receive_record(3, 1, 2, 150, 200);
	CHECK(world.candidates(weights, 300) == (std::vector<int32_t>{ 3 }));
	pass_on(world, 300);
	CHECK(world.candidates(weights, 300) == (std::vector<int32_t>{ 3, 2 }));
	world.receive_record(2, 0, 2, 350, 400);  // it does not store them any more
	CHECK(world.candidates(weights, 400) == (std::vector<int32_t>{ 3 }));
	pass_on(world, 450);  // the earlier entry again: the later one stays
	CHECK(world.candidates(weights, 450) == (std::vector<int32_t>{ 3 }));
}

// Node 1 is the first on shard 1, so for the output of stage 0 it has the first node of shard 0 that has not failed:
// node 0, then node 2 when node 0 has failed, then node 4 when node 2 has moved to shard 1.
TEST(holders_the_counterpart_is_a_node_that_has_not_failed)
{
	World world(8);  // shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const ValueName name = stage_output_name(world.request, 0, 3);
	const auto counterpart = [&](uint64_t now) {
		world.membership.take_changed_nodes(at(now));  // failures are taken up in a node's reconcile
		return AskerAt{ world, now }.holders.counterpart(MissingValue{ name });
	};
	CHECK(counterpart(100) == 0);
	world.receive_record(2, 0, 3, 150, 200);
	CHECK(counterpart(300) == 0);  // not failed yet
	for (uint64_t t = 200 + failure_timeout / 8; t <= failure_timeout + 200; t += failure_timeout / 8)
		world.receive_record(2, 0, 3, t - 50, t);
	CHECK(world.membership.liveness().is_failed(0, at(failure_timeout + 300)) &&
		!world.membership.liveness().is_failed(2, at(failure_timeout + 300)) &&
		counterpart(failure_timeout + 300) == 2);
	world.receive_record(4, 0, 3, failure_timeout + 240, failure_timeout + 290);
	world.receive_record(2, 1, 3, failure_timeout + 250, failure_timeout + 300);
	CHECK(world.membership.placement().is_on_shard(2, 1) && counterpart(failure_timeout + 400) == 4);
	// On no shard there is no counterpart.
	CHECK(AskerAt(world, failure_timeout + 400, -1).holders.counterpart(MissingValue{ name }) == -1);
}

// For a step, the same value has the nodes of both stages as candidates. The farthest log step an asker knows of is
// that of its own stage, whatever nodes of another stage say (no_step: none says anything).
TEST(holders_a_value_for_a_log_is_asked_only_of_the_logs_stage)
{
	World world(8);  // shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const ValueName name = stage_output_name(world.request, 0, 3);
	MissingValue backfill{ name };
	backfill.log_stage = 1;
	CHECK(world.candidates(name, 100) == (std::vector<int32_t>{ 0, 2, 4, 6, 3, 5, 7 }));
	CHECK(AskerAt(world, 100).holders.all_candidates(backfill) == (std::vector<int32_t>{ 3, 5, 7 }));
	// a node that fills a log of another stage asks that one
	CHECK(AskerAt(world, 100, 0).holders.all_candidates(backfill) == (std::vector<int32_t>{ 3, 5, 7 }));
	const auto max_log_step = [&](int32_t shard, uint64_t now) {  // as an asker on this shard knows it
		return AskerAt(world, now, shard).holders.max_stage_log_step();
	};
	CHECK(max_log_step(1, 100) == no_step);
	world.log_step = 5;
	world.receive_record(3, 1, 5, 150, 200);
	CHECK(max_log_step(1, 210) == 5);
	world.log_step = 9;
	world.receive_record(5, 1, 9, 250, 300);
	world.log_step = 12;
	world.receive_record(2, 0, 12, 350, 400);  // (of stage 0)
	CHECK(max_log_step(1, 410) == 9 && max_log_step(0, 410) == 12);
}

// Node 2, on stage 0, has the log of stage 1 through step 7, more than any node on that stage: it was there and left,
// or keeps it with snapshots. It says so to node 1, and counts as a holder of what the nodes of stage 1 log alike, not
// of one shard's partial sums nor of a later step. What it said on that stage itself does not count twice.
TEST(holders_a_node_that_says_it_has_the_log_of_a_stage_it_is_not_on_gives_it)
{
	World world(8);  // shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const auto say = [&](int32_t shard, uint64_t now) {
		Datagram datagram;
		datagram.sender = 2;
		datagram.stamp = Stamp{ incarnation_of(2), at(now) };
		datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(now - 50) };
		datagram.node_record.shard = shard;
		datagram.node_record.is_loaded = true;
		datagram.lane.request = world.request;
		datagram.lane.record.log_progress.shared_through = 3;
		datagram.lane.receiver_stage_log = OtherStageLog{ .stage = 1, .through = 7 };
		world.receive_datagram(datagram, now);
	};
	world.log_step = 5;
	world.receive_record(3, 1, 5, 150, 200);
	say(0, 200);
	AskerAt asker(world, 210);
	const auto holds = [&](const ValueName &name) { return asker.holders.holds(2, name, at(210)); };
	CHECK(asker.holders.max_stage_log_step() == 7);
	CHECK(holds(stage_output_name(world.request, 1, 7)) && holds(stage_output_name(world.request, 0, 7)));
	CHECK(!holds(stage_output_name(world.request, 1, 8)) &&
		!holds(partial_sum_name(world.request, 1, handoff_allreduce, 7)));
	MissingValue backfill{ stage_output_name(world.request, 0, 6) };
	backfill.priority = Priority::background;
	backfill.log_stage = 1;
	FetchState fetch;
	CHECK(asker.choose_target(backfill, fetch) == target_at(2, TargetRole::holder));
	say(1, 300);
	CHECK(AskerAt(world, 310).holders.max_stage_log_step() == 5);
}

// Node 1 lacks steps that the tokens are past. Those that may have its stage's log though they are on another are asked
// whether they do: node 4, which left the stage, and with snapshots node 6 too, which stores shard 1. Each once until
// it has had time to answer, none once enough say that they have it, and not again one that says it has none.
TEST(holders_the_nodes_off_the_stage_that_may_have_its_log_are_asked)
{
	const auto ask_at = [](bool with_snapshots) {
		World world(8, 1, 1, 1, with_snapshots ? 4 : 0);
		const auto hear = [&](int32_t node, std::vector<int32_t> former_shards, bool has_log, uint64_t now) {
			Datagram datagram;
			datagram.sender = node;
			datagram.stamp = Stamp{ incarnation_of(node), at(now) };
			datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(now - 50) };
			datagram.node_record.shard = 0;
			datagram.lane.request = world.request;
			if (has_log)
				datagram.lane.receiver_stage_log = OtherStageLog{ .stage = 1, .through = 9 };
			StorageDiff &stored = datagram.node_record.storage_diff;
			if (node == 6)
				stored.add_extra(1);
			datagram.roster_entries = { RosterEntry{ node, datagram.stamp.incarnation,
				static_cast<uint32_t>(now), 0, stored, std::move(former_shards) } };
			world.receive_datagram(datagram, now);
		};
		hear(4, { 1 }, false, 100);
		hear(6, {}, false, 100);
		hear(2, {}, false, 100);
		Datagram sent;
		world.membership.stamp_and_record(0, sent, at(150));  // what was heard before says nothing of now
		AskerAt asker(world, 200);
		const auto to_ask = [&](int32_t own_log_step, uint64_t now) {
			asker.holders.update_nodes({ 2, 4, 6 }, at(now));
			return asker.holders.nodes_to_ask_for_log(own_log_step, 10, at(now));
		};
		CHECK(to_ask(9, 200).empty(), "its log has the step before the last token's");
		const std::vector<int32_t> nodes = to_ask(3, 200);
		hear(4, { 1 }, true, 300);
		hear(6, {}, false, 300);
		CHECK(to_ask(3, 310).empty(), "both have answered");
		CHECK(asker.holders.max_stage_log_step() == 9);
		CHECK(to_ask(3, 300 + 2 * failure_timeout) == std::vector<int32_t>{ 4 },
			"what it said is no longer fresh; the other has none");
		return nodes;
	};
	CHECK(ask_at(false) == std::vector<int32_t>{ 4 });
	CHECK(ask_at(true) == (std::vector<int32_t>{ 4, 6 }));
}

// It is so whether the logs of the nodes asked just reached the step or are all equally far past it, and also for the
// log backfill, which is asked of the own stage.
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
				missing_value.log_stage = is_for_log ? 1 : no_stage;
				const AskerAt at(world, 210, layout.home_shard(asker));
				const int32_t node =
					at.holders.choose_holder(missing_value, FetchState(), Time::from_ns(210));
				CHECK(node != no_node && node != asker &&
					layout.stage(layout.home_shard(node)) == (is_for_log ? 1 : 0));
				asked_counts[node]++;
			}
			CHECK(asked_counts.size() == 8,
				std::format("logs at {}, for the log {}: {} nodes asked", log_step, is_for_log,
					asked_counts.size()));
		}
}

// The second node of each shard of the producing stage is behind the value. The askers whose counterparts are behind do
// not all take one node: each node that has the value is asked by the asker it is the counterpart of and by one more.
TEST(holders_askers_whose_counterparts_are_behind_take_different_nodes)
{
	const int shards_per_stage = 4, nodes = 16;  // two nodes a shard, eight a stage
	const Layout layout = make_block_layout(2, shards_per_stage, nodes, 1);
	std::map<int32_t, int> asked_counts;  // how many asked each node
	for (int32_t asker = 0; asker < nodes; asker++) {
		if (layout.stage(layout.home_shard(asker)) != 1)
			continue;
		World world(nodes, shards_per_stage, asker);
		for (int32_t node = 0; node < nodes; node++) {
			if (node == asker)
				continue;
			const bool is_behind = layout.stage(layout.home_shard(node)) == 0 && node >= layout.S;
			world.log_step = is_behind ? 1 : 3;
			world.receive_record(node, layout.home_shard(node), world.log_step, 150, 200);
		}
		const MissingValue missing_value{ stage_output_name(world.request, 0, 3) };
		const AskerAt at(world, 210, layout.home_shard(asker));
		const int32_t node = at.holders.choose_holder(missing_value, FetchState(), Time::from_ns(210));
		CHECK(node != no_node && layout.stage(layout.home_shard(node)) == 0 && node < layout.S,
			std::format("asker {} takes node {}", asker, node));
		asked_counts[node]++;
	}
	CHECK(asked_counts.size() == 4, std::format("{} nodes asked", asked_counts.size()));
	for (const auto &[node, count] : asked_counts)
		CHECK(count == 2, std::format("node {} is asked by {}", node, count));
}

TEST(holders_log_progress_answers_as_a_search_through_all_nodes_does)
{
	uint32_t random_state = 4321;
	const auto draw_below = [&](uint32_t n) {
		return (random_state = random_state * 1103515245u + 12345u) / 65536u % n;
	};
	const int stages = 3, nodes = 40;
	PeerLogProgress log_progress(stages, nodes);
	std::vector<std::vector<LogPosition>> positions(static_cast<size_t>(nodes));  // by node: one or two
	for (int iteration = 0; iteration < 4000; iteration++) {
		const int32_t node = static_cast<int32_t>(draw_below(nodes));
		const LogPosition own{ static_cast<int32_t>(draw_below(stages + 1)) - 1,
			static_cast<int32_t>(draw_below(9)) - 1 };
		LogPosition elsewhere{ static_cast<int32_t>(draw_below(stages + 1)) - 1,
			static_cast<int32_t>(draw_below(9)) - 1 };
		if (elsewhere.stage == own.stage)
			elsewhere = {};
		positions[static_cast<size_t>(node)] = { own, elsewhere };
		log_progress.set_progress(node, own, elsewhere);
		const int32_t stage = static_cast<int>(draw_below(stages));
		const int32_t step = static_cast<int32_t>(draw_below(9)),
			      excluded = static_cast<int32_t>(draw_below(nodes));
		const uint32_t offset = draw_below(100);
		const size_t limit = 1 + draw_below(6);
		const auto is_suitable = [&](int32_t other) { return other % 3 != excluded % 3; };
		int32_t max_step = no_step;
		int having_step = 0;
		std::vector<std::pair<int32_t, int32_t>> holders;  // the step of the log, the node
		std::pair<std::pair<int32_t, int32_t>, int32_t> closest_behind{ { INT32_MIN, 0 }, -1 };
		for (int32_t other = 0; other < nodes; other++) {
			const std::vector<LogPosition> &said = positions[static_cast<size_t>(other)];
			const auto of_stage = std::ranges::find(said, stage, &LogPosition::stage);
			if (of_stage == said.end())
				continue;
			const int32_t other_step = of_stage->step;
			having_step += other_step >= step;
			max_step = std::max(max_step, other_step);
			if (is_suitable(other) && other_step >= step)
				holders.push_back({ other_step, other });
			CHECK(log_progress.has_step(other, stage, step) == (other_step >= step),
				std::format("after {} changes, node {}", iteration, other));
			if (is_suitable(other) && other_step < step)
				closest_behind = std::max(closest_behind, { { other_step, other }, other });
		}
		CHECK(log_progress.have_step(having_step, stage, step) &&
			!log_progress.have_step(having_step + 1, stage, step));
		// Of the `limit` nearest logs, by step and then by id, the one at `offset` modulo their number.
		std::sort(holders.begin(), holders.end());
		holders.resize(std::min(holders.size(), limit));
		const int32_t holder = holders.empty() ? -1 : holders[offset % holders.size()].second;
		CHECK(log_progress.max_step(stage) == max_step &&
				log_progress.find_holder(stage, step, offset, limit, is_suitable) == holder &&
				log_progress.find_closest_behind(stage, step, is_suitable) == closest_behind.second,
			std::format("after {} changes", iteration));
	}
	CHECK(log_progress.max_step(-1) == no_step &&
		log_progress.find_closest_behind(-1, 3, [](int32_t) { return true; }) == -1);
}

// Fifty nodes store the shard by the layout. Seven of them answer: three that are nearby (candidates_from_own_offset)
// and four that are not.
// Every node stores every shard's weights, so 64 nodes may hold a snapshot of shard 5 and two do, those on it. Each of
// the 62 others asks one of the two for a range, and the next range of the other: both give as much.
TEST(holders_askers_of_a_snapshot_take_the_nodes_on_its_shard_in_turn)
{
	const int shards_per_stage = 16, nodes = 64, shard = 5;
	const Layout layout = make_block_layout(2, shards_per_stage, nodes, 32);
	for (const bool is_partial_sum : { false, true })
		for (int32_t part = 0; part < 3; part++) {    // a range of the snapshot, or the partial sum of a step
			std::map<int32_t, int> asked_counts;  // how many asked each node
			for (int32_t asker = 0; asker < nodes; asker++) {
				if (layout.home_shard(asker) == shard)
					continue;
				World world(nodes, shards_per_stage, asker, 32);
				world.log_step = 3;
				for (const int32_t node : { shard, shard + layout.S })
					world.receive_record(node, shard, 3, 150, 200);
				MissingValue missing_value{ is_partial_sum
						? partial_sum_name(world.request, shard, handoff_allreduce, part)
						: snapshot_name(world.request, shard, 3, part) };
				missing_value.log_stage = is_partial_sum ? 0 : no_stage;
				missing_value.priority = Priority::extra_copy;
				const AskerAt at(world, 210, layout.home_shard(asker));
				asked_counts[at.holders.choose_holder(
					missing_value, FetchState(), Time::from_ns(210))]++;
			}
			CHECK(asked_counts == (std::map<int32_t, int>{ { shard, 31 }, { shard + layout.S, 31 } }),
				std::format("partial sum {}, part {}: {} nodes asked, node {} by {}", is_partial_sum,
					part, asked_counts.size(), shard, asked_counts[shard]));
		}
}

TEST(holders_count_storing_nodes_only_among_the_nearby_candidates)
{
	World world(100);  // shard 1: the odd nodes
	const ValueName object = weights_name(1, 0);
	const std::vector<int32_t> nearby =
		AskerAt(world, 210).holders.candidates_from_own_offset(MissingValue{ object });
	const std::set<int32_t> nearby_set(nearby.begin(), nearby.end());
	CHECK(nearby_set.size() + 1 >= static_cast<size_t>(Holders::max_candidates_looked_at) && nearby_set.size() < 49,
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
	CHECK(nearby_count == 3 && other_count == 4 && asker.holders.count_nodes_to_pull_from(at(210)) == 3);
}

TEST(holders_read_every_record_once_and_then_only_the_changed_ones)
{
	World world;  // nodes 0 and 2 on shard 0 (stage 0), 1 and 3 on shard 1 (stage 1); node 1 asks
	tests::NullStorage storage;
	StoredObjects stored_objects(world.env, storage);
	HostedShard hosted_shard(world.env, stored_objects);
	// verify_on: each update compares what is kept with what all the records say.
	const ProviderSlots slots(world.env.max_providers());
	Holders holders(world.env, verify_on, world.membership.peer_records(), world.membership.placement(),
		world.membership.liveness(), hosted_shard, slots);
	const auto max_log_step = [&](const Holders &asker, int32_t shard) {  // of the stage this shard is in
		hosted_shard.move_to_shard(shard);
		return asker.max_stage_log_step();
	};
	holders.switch_request(&world.request);
	CHECK(max_log_step(holders, 1) == no_step && holders.request_holder() == -1);
	world.log_step = 5;
	world.receive_record(3, 1, 4, 150, 200);
	world.log_step = 9;
	world.receive_record(2, 0, 6, 150, 200);
	holders.update_nodes({}, at(300));  // the first update: all nodes are read
	CHECK(max_log_step(holders, 1) == 5 && max_log_step(holders, 0) == 9);
	// Nodes 3 and 2 both say more, but only the node given is read again.
	world.log_step = 7;
	world.receive_record(3, 1, 3, 350, 400);
	world.log_step = 11;
	world.receive_record(2, 0, 6, 350, 400);
	Holders selective(world.env, verify_off, world.membership.peer_records(), world.membership.placement(),
		world.membership.liveness(), hosted_shard, slots);
	selective.switch_request(&world.request);
	selective.update_nodes({}, at(300));
	world.log_step = 13;
	world.receive_record(2, 0, 6, 450, 480);
	CHECK(selective.update_nodes({ 3 }, at(500)) == std::vector<int32_t>{ 3 } && max_log_step(selective, 1) == 7 &&
		max_log_step(selective, 0) == 11);
	holders.update_nodes({ 2, 3 }, at(500));
	CHECK(max_log_step(holders, 1) == 7 && max_log_step(holders, 0) == 13);
	// On no shard there is no own stage. When the request changes, nothing is kept.
	CHECK(max_log_step(holders, no_shard) == no_step);
	Datagram datagram;
	datagram.sender = 3;
	datagram.stamp = Stamp{ incarnation_of(3), at(600) };
	datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(590) };
	datagram.node_record.shard = 1;
	datagram.lane.request = world.request;
	datagram.lane.record.has_request = true;
	world.receive_datagram(datagram, 600);
	holders.update_nodes({ 3 }, at(600));
	CHECK(holders.request_holder() == 3);
	holders.switch_request(nullptr);
	CHECK(max_log_step(holders, 1) == no_step && holders.request_holder() == -1);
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
		tests::NullStorage storage;
		StoredObjects stored_objects(env, storage);
		HostedShard hosted_shard(env, stored_objects);
		hosted_shard.move_to_shard(0);
		const ProviderSlots slots(env.max_providers());
		const Holders holders(env, verify_off, membership.peer_records(), membership.placement(),
			membership.liveness(), hosted_shard, slots);
		offsets.push_back(holders.rotation_offset(MissingValue{ tables_name(0, 0) }));
		// Consecutive ranges have consecutive offsets.
		CHECK(holders.rotation_offset(MissingValue{ tables_name(0, 2) }) == offsets.back() + 2);
	}
	CHECK(offsets == (std::vector<uint32_t>{ 4, 5, 6, 7 }),
		std::format("{} {} {} {}", offsets[0], offsets[1], offsets[2], offsets[3]));
}
