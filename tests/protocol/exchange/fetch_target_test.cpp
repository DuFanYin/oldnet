// Tests of which node is asked for a missing value (protocol/exchange/fetch_target.h).
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <vector>

#include "protocol/exchange/fetch_target.h"
#include "protocol/exchange/fetcher.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetch_table_fixture.h"
#include "tests/protocol/exchange/peers_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using namespace peers_fixture;
using namespace fetch_table_fixture;

// Node 5 sent a piece of a shard's weights, so the rest is asked from it, although node 3 stores them too. When it is
// back with empty storage it is not asked, although it has just been heard from.
TEST(fetch_target_is_not_a_sender_that_restarted)
{
	World world(6);
	const ValueName name = weights_name(1, 0);
	world.receive_record(3, 1, 2, 150, 200);
	world.receive_record(5, 1, 2, 150, 200);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	ask_node(table, fetch, 5, 205);
	table.take_piece(
		make_piece(name, std::vector<char>(3 * piece_bytes, 'x'), 0), 5, Incarnation{ 1, 10 }, at(206), ns(0));
	auto choose_node = [&](uint64_t now) {
		return AskerAt(world, now).choose_target(MissingValue{ name }, fetch).node;
	};
	CHECK(choose_node(210) == 5 && choose_node(220) == 5);
	Datagram datagram;
	datagram.sender = 5;
	datagram.stamp = Stamp{ Incarnation{ 2, 3 }, at(7) };
	datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(215) };
	datagram.node_record.shard = 1;
	datagram.node_record.storage_diff = world.layout.make_storage_diff(5, {}, {});
	world.receive_datagram(datagram, 230);
	CHECK(world.membership.peer_records().find_fresh_and_responsive(5, at(240)) && choose_node(240) == 3);
}

// Nodes 0, 2 and 4 on shard 0 computed step 3. Node 1 needs their stage output of it, and node 0 is its counterpart.
// Node 5 says it holds the value, but its record does not.
TEST(fetch_target_is_the_next_node_once_one_is_skipped)
{
	World world(6);
	const ValueName name = stage_output_name(world.request, 0, 3);
	for (int32_t node : { 0, 2, 4 }) {
		Datagram datagram;
		datagram.sender = node;
		datagram.stamp = Stamp{ Incarnation{ 1, static_cast<uint32_t>(node) + 5 }, at(200) };
		datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(150) };
		datagram.node_record.shard = 0;
		datagram.node_record.is_loaded = true;
		NamedLaneRecord &lane_record = datagram.lane;
		lane_record.request = world.request;
		lane_record.record.kv_cache_step = 3;
		lane_record.record.log_progress = LogProgress{ 3, before_first_step };
		world.membership.peer_records().clear_foreign_echo(datagram);
		world.receive_datagram(datagram, 200);
	}
	world.receive_record(5, 1, 2, 150, 200);
	world.receive_record(3, 1, 2, 150, 200);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	uint64_t time = 210;
	const auto answers = [&](int32_t node, bool is_held) {
		table.record_answer(Answer{ name, is_held }, node,
			Stamp{ Incarnation{ 1, static_cast<uint32_t>(node) + 5 }, at(time) }, { ns(1), ns(1), ns(1) });
	};
	const auto ask_and_answer = [&](int32_t node, bool is_held) {
		ask_node(table, fetch, node, ++time);
		answers(node, is_held);
	};
	AskerAt moment(world, 210, 1, verify_on);
	const auto choose_target = [&] { return moment.choose_target(MissingValue{ name }, fetch); };
	CHECK(choose_target() == target_at(0, TargetRole::holder));
	ask_and_answer(0, false);
	const FetchTarget next = choose_target();
	CHECK(next.role == TargetRole::holder && (next.node == 2 || next.node == 4));
	ask_node(table, fetch, next.node, ++time);
	CHECK(choose_target() == next);
	answers(next.node, false);
	CHECK(choose_target() == target_at(6 - next.node, TargetRole::holder));
	answers(5, true);
	CHECK(choose_target() == target_at(6 - next.node, TargetRole::holder));
	ask_and_answer(6 - next.node, false);
	CHECK(skipped_nodes(fetch) == (std::vector<int32_t>{ 0, 2, 4 }) &&
		choose_target() == target_at(5, TargetRole::holder));
	ask_and_answer(5, false);
	// the last candidate: it may hold the value although its record does not say so
	const FetchTarget by_name = choose_target();
	CHECK(by_name.node == 3 && by_name.role == TargetRole::candidate && by_name.cursor && !by_name.round_done);
	// a node asked in the round is not asked that way again: the round is done
	fetch.set_cursor(*by_name.cursor);
	CHECK(choose_target().node == -1 && choose_target().round_done);
	fetch.set_cursor({});
	ask_and_answer(3, false);
	CHECK(skipped_nodes(fetch) == (std::vector<int32_t>{ 0, 2, 3, 4, 5 }) && choose_target().node == -1 &&
		choose_target().round_done);
	// the provider says it holds the value: it is kept, whatever the records of others say
	fetch.start_new_round();
	ask_and_answer(5, true);
	CHECK(choose_target() == target_at(5, TargetRole::holder));
}

// Node 1, on stage 1, lacks stage 0's output of step 3. Node 2 has no weights loaded but says its log of stage 0, its
// home stage, has the step, so it is asked. To fill its log, node 1 prefers node 3 of its own stage, whose log has the
// value as an input. Node 2 is asked instead if node 3 is skipped or is already asked for another log value.
TEST(fetch_target_is_found_wherever_the_holders_log_is)
{
	World world(8);  // shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const ValueName name = stage_output_name(world.request, 0, 3);
	const auto reports = [&](int32_t node, int32_t shard, bool is_loaded) {
		Datagram datagram;
		datagram.sender = node;
		datagram.stamp = Stamp{ Incarnation{ 1, static_cast<uint32_t>(node) + 5 }, at(200) };
		datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(150) };
		datagram.node_record.shard = shard;
		datagram.node_record.is_loaded = is_loaded;
		datagram.lane.request = world.request;
		datagram.lane.record.log_progress = LogProgress{ 3, before_first_step };
		world.membership.peer_records().clear_foreign_echo(datagram);
		world.receive_datagram(datagram, 200);
	};
	reports(2, 0, false);
	FetchState fetch;
	AskerAt moment(world, 210, 1, verify_on);
	FetchTable other_table(&moment.slots);
	const auto choose_target = [&](const MissingValue &missing_value) {
		return moment.choose_target(missing_value, fetch);
	};
	CHECK(choose_target(MissingValue{ name }) == target_at(2, TargetRole::holder));
	reports(3, 1, true);
	MissingValue for_log{ name };
	for_log.log_stage = 1;
	for_log.priority = Priority::background;
	CHECK(choose_target(for_log) == target_at(3, TargetRole::holder));
	FetchTable table;
	table.replace_all({ for_log });
	FetchState &skipped_fetch = *table.find(name);
	ask_node(table, skipped_fetch, 3, 211);
	table.record_answer(Answer{ name }, 3, Stamp{ Incarnation{ 1, 8 }, at(211) }, { ns(1), ns(1), ns(1) });
	CHECK(skipped_fetch.is_skipped(3) &&
		moment.choose_target(for_log, skipped_fetch) == target_at(2, TargetRole::holder));
	MissingValue other_value{ sum_name(world.request, 1, 0, 3) };
	other_value.priority = Priority::background;
	other_value.log_stage = 1;
	other_table.replace_all({ other_value });
	ask_node(other_table, *other_table.find(other_value.name), 3, 211);
	CHECK(choose_target(for_log) == target_at(2, TargetRole::holder));
	ask_node(other_table, *other_table.find(other_value.name), 2, 212);
	CHECK(choose_target(for_log) == target_at(3, TargetRole::holder));
}

// The layout assigns the shard's weights to 25 nodes, of which four answer and say they store them, so eight ranges
// make two for each. The others were never heard from, or say they store none of it.
TEST(fetch_target_spreads_ranges_over_their_holders)
{
	World world(50);  // shard 1: the odd nodes
	const std::vector<int32_t> holders{ 7, 23, 25, 41 };
	for (int32_t node : holders)
		world.receive_record(node, 1, 2, 150, 200);
	Datagram datagram;
	datagram.sender = 9;
	datagram.stamp = Stamp{ Incarnation{ 1, 14 }, at(200) };
	datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(150) };
	datagram.node_record.shard = 1;
	datagram.node_record.storage_diff = world.layout.make_storage_diff(9, {}, {});
	world.membership.peer_records().clear_foreign_echo(datagram);
	world.receive_datagram(datagram, 200);
	AskerAt moment(world, 210);
	std::map<int32_t, int> counts;
	for (int32_t index = 3; index < 11; index++) {
		FetchState fetch;
		const MissingValue range{ weights_name(1, index) };
		const FetchTarget target = moment.choose_target(range, fetch);
		CHECK(target.role == TargetRole::holder && moment.holders.all_candidates(range).size() == 24);
		counts[target.node]++;
	}
	CHECK(counts == (std::map<int32_t, int>{ { 7, 2 }, { 23, 2 }, { 25, 2 }, { 41, 2 } }));
}

// A value of a step needs no slot. A range does, whatever waits for it.
TEST(fetch_target_has_a_provider_slot_if_the_value_needs_one)
{
	World world(50);  // shard 1: the odd nodes
	const std::vector<int32_t> holders{ 7, 23, 25, 41 };
	for (int32_t node : holders)
		world.receive_record(node, 1, 2, 150, 200);
	const int slot_count = world.env.config.link.max_providers();
	const auto range = [](int32_t index) {
		MissingValue missing_value{ weights_name(1, index) };
		missing_value.priority = Priority::background;
		return missing_value;
	};
	const auto choose_target = [&](AskerAt &moment, const MissingValue &missing_value) {
		FetchState fetch;
		return moment.choose_target(missing_value, fetch);
	};
	AskerAt full(world, 210);
	for (int k = 0; k < slot_count; k++)  // nodes of another shard, asked a moment ago
		full.slots.take_slot(2 + 2 * k, at(205), at(500));
	CHECK(needs_slot(range(3)) && full.slots.taken_count(at(210)) == slot_count &&
		choose_target(full, range(3)).node == -1);
	MissingValue awaited_range = range(3);
	awaited_range.priority = Priority::step;
	CHECK(needs_slot(awaited_range) && choose_target(full, awaited_range).node == -1);
	CHECK(!needs_slot(MissingValue{ stage_output_name(world.request, 0, 3) }));
	// one slot belongs to a node that holds the shard: every range is asked from it, and none from the other
	// holders
	AskerAt one(world, 210);
	for (int k = 0; k + 1 < slot_count; k++)
		one.slots.take_slot(2 + 2 * k, at(205), at(500));
	one.slots.take_slot(25, at(205), at(500));
	for (int32_t index = 3; index < 8; index++)
		CHECK(choose_target(one, range(index)) == target_at(25, TargetRole::holder));
	for (int32_t node : holders)
		world.receive_record(node, 1, 2, 450, 495);
	AskerAt sooner(world, 499), later(world, 500);
	for (int k = 0; k < slot_count; k++) {
		sooner.slots.take_slot(2 + 2 * k, at(205), at(500));
		later.slots.take_slot(2 + 2 * k, at(205), at(500));
	}
	const FetchTarget target = choose_target(later, range(9));
	CHECK(choose_target(sooner, range(9)).node == -1 && target.role == TargetRole::holder &&
		std::count(holders.begin(), holders.end(), target.node) == 1);
	// Without a slot, neither the last provider nor a node that sent a piece is asked. The round waits before the
	// node that cannot get a slot: nobody is passed over.
	FetchTable table;
	table.replace_all({ range(3) });
	FetchState &last_fetch = *table.find(range(3).name);
	ask_node(table, last_fetch, 23, 205);
	CHECK(full.choose_target(range(3), last_fetch).node == -1);
	table.record_answer(Answer{ range(3).name, true }, 23,
		Stamp{ world.membership.peer_records().last_incarnation(23), at(206) }, { ns(1), ns(1), ns(1) });
	CHECK(last_fetch.known_holder() == 23 && full.choose_target(range(3), last_fetch).node == -1 &&
		one.choose_target(range(3), last_fetch).node == 25);
	const FetchTarget waits = choose_target(full, range(3));
	CHECK(waits.waits_for_slot && !waits.round_done && waits.cursor && waits.cursor->is_started &&
		waits.cursor->next_key == waits.cursor->start);
	CHECK(!choose_target(one, range(3)).waits_for_slot && !choose_target(later, range(9)).waits_for_slot);
	// A value that fills a log needs a slot like a range does.
	MissingValue for_log{ stage_output_name(world.request, 0, 3) };
	for_log.priority = Priority::background;
	for_log.log_stage = 1;
	CHECK(needs_slot(for_log) && full.choose_target(for_log, last_fetch).node == -1);
}

// Every slot is taken. The round stops before the first candidate, which has none. The five that have one are asked
// meanwhile, each once, whether or not anything is heard of them; then nobody is, until a slot is free and the round
// goes on where it stopped. One that shows that it holds the value stays the one asked.
TEST(fetch_target_is_asked_once_past_the_node_that_waits_for_a_slot)
{
	World world(14);  // shard 1: the odd nodes
	const int slot_count = world.env.config.link.max_providers();
	MissingValue range{ weights_name(1, 3) };
	range.priority = Priority::background;
	FetchTable table;
	table.replace_all({ range });
	FetchState &fetch = *table.find(range.name);
	const auto ask = [&](AskerAt &moment) {
		const FetchTarget target = moment.choose_target(range, fetch);
		if (target.cursor)
			fetch.set_cursor(*target.cursor);
		fetch.set_is_asked_past_stop(target.is_past_stop);
		if (target.node != no_node)
			ask_node(table, fetch, target.node, moment.now);
		return target;
	};
	// The round's order, by a node whose slots are all free.
	const int32_t first = AskerAt(world, 100).choose_target(range, fetch).node;
	std::set<int32_t> others;
	for (int32_t node : AskerAt(world, 100).holders.all_candidates(range))
		if (node != first)
			others.insert(node);
	CHECK(first != no_node && std::ssize(others) == slot_count);
	const auto take_slots = [&](AskerAt &moment) {
		for (int32_t node : others)
			moment.slots.take_slot(node, at(100), at(500));
	};
	AskerAt full(world, 200), later(world, 500);
	take_slots(full);
	take_slots(later);
	std::set<int32_t> asked;
	for (int k = 0; k < slot_count; k++) {
		const FetchTarget target = ask(full);
		CHECK(target.is_past_stop && !target.waits_for_slot && asked.insert(target.node).second);
	}
	CHECK(asked == others);
	CHECK(ask(full).waits_for_slot && ask(full).node == no_node);
	const FetchTarget next = ask(later);
	CHECK(next.node == first && !next.is_past_stop);

	fetch.start_new_round();
	const int32_t holder = ask(full).node;
	table.record_answer(Answer{ range.name, true }, holder,
		Stamp{ world.membership.peer_records().last_incarnation(holder), at(201) }, { ns(1), ns(1), ns(1) });
	fetch.start_attempt(no_node, Pairing::any, false, at(210));
	CHECK(others.contains(holder) && !fetch.is_skipped(holder) && fetch.known_holder() == holder);
}

// The values that no step waits for are counted over all local places. A value that is already being fetched stays with
// its provider.
TEST(fetch_target_is_the_holder_asked_for_the_least)
{
	World world(50);  // shard 1: the odd nodes
	const std::vector<int32_t> holders{ 7, 23, 25, 41 };
	for (int32_t node : holders)
		world.receive_record(node, 1, 2, 150, 200);
	AskerAt moment(world, 210);
	FetchTable weights_table(&moment.slots), log_table(&moment.slots);
	const auto range = [&](int32_t index) {
		MissingValue missing_value{ weights_name(1, index) };
		missing_value.priority = Priority::background;
		return missing_value;
	};
	const auto ask_for_ranges =
		[&](const std::vector<int32_t> &indexes) {  // returns the node each range is asked from
		std::vector<MissingValue> missing_values;
		for (int32_t index : indexes)
			missing_values.push_back(range(index));
		weights_table.replace_all(missing_values);
		std::vector<int32_t> nodes;
		for (const MissingValue &missing_value : missing_values) {
			FetchState &fetch = *weights_table.find(missing_value.name);
			ask_node(weights_table, fetch, moment.choose_target(missing_value, fetch).node, 211);
			nodes.push_back(fetch.asked_node());
		}
		return nodes;
	};
	const std::vector<int32_t> first = ask_for_ranges({ 0, 1, 2, 3, 4 });
	CHECK(std::set<int32_t>(first.begin(), first.begin() + 4) ==
			std::set<int32_t>(holders.begin(), holders.end()) &&
		first[4] == first[0]);
	CHECK(moment.slots.asked_counts().at(first[0]) == 2 && moment.slots.asked_counts().at(first[3]) == 1 &&
		moment.slots.asked_counts().size() == 4);
	// the third range is complete
	std::vector<int32_t> next = ask_for_ranges({ 0, 1, 3, 4, 5 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[3], first[4], first[2] }));
	// all holders but one are asked for something, one of them for a log value
	const ValueName log_value = stage_output_name(world.request, 0, 3),
			next_log_value = stage_output_name(world.request, 0, 4);
	const auto for_log = [](const ValueName &name) {
		return MissingValue{ .name = name, .log_stage = 1, .priority = Priority::background };
	};
	log_table.replace_all({ for_log(log_value), MissingValue{ next_log_value } });
	ask_for_ranges({ 0, 1 });
	ask_node(log_table, *log_table.find(log_value), first[2], 211);
	next = ask_for_ranges({ 0, 1, 6 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[3] }));
	// a value of a step does not count
	log_table.replace_all({ MissingValue{ log_value }, for_log(next_log_value) });
	ask_node(log_table, *log_table.find(log_value), first[2], 211);
	ask_node(log_table, *log_table.find(next_log_value), first[3], 211);
	ask_for_ranges({ 0, 1 });
	next = ask_for_ranges({ 0, 1, 8 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[2] }));
}

// Of nine holders of a shard five are asked, each for two ranges, and a node that completed a range is asked for the
// next one, not a sixth node. Five other nodes that are asked for log values and do not hold the range do not keep it
// from those that do.
TEST(fetch_target_is_one_of_as_many_nodes_as_the_downlink_takes)
{
	World world(50);
	for (int32_t node = 3; node < 21; node += 2)
		world.receive_record(node, 1, 2, 150, 200);
	AskerAt moment(world, 210);
	FetchTable weights_table(&moment.slots), log_table(&moment.slots);
	const auto ask_for_ranges = [&](int32_t first_index) {
		std::vector<MissingValue> missing_values;
		for (int32_t index = first_index; index < first_index + 10; index++) {
			missing_values.push_back(MissingValue{ weights_name(1, index) });
			missing_values.back().priority = Priority::background;
		}
		weights_table.replace_all(missing_values);
		for (const MissingValue &missing_value : missing_values) {
			FetchState &fetch = *weights_table.find(missing_value.name);
			ask_node(weights_table, fetch, moment.choose_target(missing_value, fetch).node, 211);
		}
		return moment.slots.asked_counts();
	};
	const std::map<int32_t, int> counts = ask_for_ranges(0);
	CHECK(world.group_config.link.max_providers() == 5 && counts.size() == 5 &&
		std::all_of(counts.begin(), counts.end(), [](const auto &entry) { return entry.second == 2; }));
	for (int32_t first_index = 1; first_index < 8; first_index++)
		CHECK(ask_for_ranges(first_index) == counts);
	std::vector<MissingValue> log_values;
	for (int32_t step = 0; step < 5; step++)
		log_values.push_back(MissingValue{ .name = stage_output_name(world.request, 0, step),
			.log_stage = 1,
			.priority = Priority::background });
	log_table.replace_all(log_values);
	int32_t node = 31;
	for (const MissingValue &value : log_values)
		ask_node(log_table, *log_table.find(value.name), node += 2, 211);
	weights_table.replace_all(std::vector<MissingValue>{});
	MissingValue first{ weights_name(1, 0) };
	first.priority = Priority::background;
	weights_table.replace_all({ first });
	const int32_t holder = moment.choose_target(first, *weights_table.find(first.name)).node;
	CHECK(holder >= 3 && holder < 21);
}

// The counterpart does not have the value yet, and the other nodes of its stage do. While the counterpart will produce
// the value within fetch_ahead_steps, none of the others is asked: the value is on its way, and every node that knows
// a node ahead of the others would ask that one. If the counterpart is further behind, a node that has the value is
// asked at once. So is the counterpart itself if its log has the value already, though its step is not done. A node
// that the value is already asked from as a holder stays the node asked.
TEST(fetch_target_is_no_other_holder_while_the_counterpart_will_produce_the_value_soon)
{
	const int shards_per_stage = 4, nodes = 16;  // two nodes a shard, eight a stage
	const Layout layout = make_block_layout(2, shards_per_stage, nodes, 1);
	const int32_t asker = shards_per_stage, step = 3;  // the first node of stage 1
	const auto choose = [&](int32_t counterpart_step, int32_t node_asked_as_holder, int32_t steps_only_logged = 0) {
		World world(nodes, shards_per_stage, asker);
		const MissingValue missing_value{ stage_output_name(world.request, 0, step) };
		const int32_t counterpart =
			AskerAt(world, 100, layout.home_shard(asker)).holders.counterpart(missing_value);
		CHECK(counterpart != no_node && layout.stage(layout.home_shard(counterpart)) == 0);
		for (int32_t node = 0; node < nodes; node++) {
			if (node == asker)
				continue;
			const int32_t kv_cache_step = node == counterpart ? counterpart_step : step;
			world.log_step = kv_cache_step + (node == counterpart ? steps_only_logged : 0);
			world.receive_record(node, layout.home_shard(node), kv_cache_step, 150, 200);
		}
		FetchTable table;
		table.replace_all({ missing_value });
		FetchState &fetch = *table.find(missing_value.name);
		if (node_asked_as_holder != no_node)
			ask_node(table, fetch, node_asked_as_holder, 205);
		AskerAt at(world, 210, layout.home_shard(asker));
		const FetchTarget target = at.choose_target(missing_value, fetch);
		return std::pair{ target, counterpart };
	};
	for (const int32_t counterpart_step : { step - 1, step - fetch_ahead_steps }) {
		const auto [target, counterpart] = choose(counterpart_step, no_node);
		CHECK(target.node == counterpart && target.role == TargetRole::candidate,
			std::format("counterpart at step {}: node {} is asked", counterpart_step, target.node));
	}
	const auto [target, counterpart] = choose(step - fetch_ahead_steps - 1, no_node);
	CHECK(target.role == TargetRole::holder && target.node != counterpart &&
			layout.stage(layout.home_shard(target.node)) == 0,
		std::format("counterpart far behind: node {} is asked", target.node));
	const int32_t other = counterpart == 0 ? 1 : 0;
	CHECK(choose(step - 1, other).first == target_at(other, TargetRole::holder));
	CHECK(choose(step - 1, no_node, 1).first == target_at(counterpart, TargetRole::holder));
}

// The ask is left with node 0, which will produce the value soon, and stays with it: what node 0 gives its own asker
// leaves before all that another node sends. Node 2 was asked besides whether it has the value: once it says so, it is
// the one that gives it besides node 0, whatever others say meanwhile, until it says that it does not have the value.
TEST(fetch_target_stays_with_the_producer_and_one_node_that_says_it_has_the_value)
{
	World world(6);
	const ValueName name = stage_output_name(world.request, 0, 3);
	for (int32_t node : { 0, 2, 4 })
		world.receive_record(node, 0, 2, 150, 200);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	ask_node(table, fetch, 0, 205, TargetRole::soon_producer);
	uint64_t time = 210;
	const auto answers = [&](int32_t node, const Answer &answer) {
		const Incarnation incarnation = world.membership.peer_records().last_incarnation(node);
		table.record_answer(answer, node, Stamp{ incarnation, at(++time) }, {});
	};
	const auto choose = [&] {
		const FetchTarget target = AskerAt(world, ++time).choose_target(MissingValue{ name }, fetch);
		if (target.node != no_node)
			ask_node(table, fetch, target.node, time, target.role);
		return target;
	};
	const auto stays_with_0 = [&] { return choose().node != 2 && fetch.asked_node() == 0; };
	CHECK(stays_with_0());
	fetch.set_extra_asked_node(2);
	answers(2, Answer{ .name = name, .is_held = true, .bytes_ahead = 5000 });
	CHECK(stays_with_0() && fetch.known_holder() == 2);
	answers(4, Answer{ .name = name, .is_held = true });
	answers(0, Answer{ .name = name, .is_ask_kept = true });
	CHECK(stays_with_0() && fetch.known_holder() == 2, "one node at a time gives it besides the producer");
	answers(2, Answer{ .name = name });
	CHECK(stays_with_0() && fetch.known_holder() == no_node && fetch.is_skipped(2));
}
