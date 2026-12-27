// Tests of which node is asked for a missing value (protocol/exchange/fetch_target.h): a known holder first, the next
// one when a node is skipped, and never more nodes at once than there are provider slots.
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/exchange/fetch_target.h"
#include "protocol/exchange/fetcher.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetch_table_fixture.h"
#include "tests/protocol/exchange/peers_fixture.h"

using namespace protocol;
using namespace peers_fixture;
using namespace fetch_table_fixture;

// Node 5 sent a piece of a shard's weights, so the rest is asked from it, although node 3 stores them too. This lasts
// only while node 5 is in the same incarnation: after a restart with empty storage it is not asked, however soon it is
// back.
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
	table.take_piece(make_piece(name, std::vector<char>(3 * piece_bytes, 'x'), 0), 5, Incarnation{ 1, 10 }, 206, 0);
	auto choose_node = [&](uint64_t now) {
		return AskerAt(world, now).choose_target(MissingValue{ name }, fetch).node;
	};
	CHECK(choose_node(210) == 5 && choose_node(220) == 5);
	Datagram datagram;
	datagram.sender = 5;
	datagram.stamp = Stamp{ Incarnation{ 2, 3 }, 7 };
	datagram.echo = Stamp{ world.membership.peer_records.incarnation, 215 };
	datagram.node_record.shard = 1;
	datagram.node_record.storage_diff = world.layout.make_storage_diff(5, {}, {});
	world.receive_datagram(datagram, 230);
	CHECK(world.membership.peer_records.find_fresh_and_responsive(5, 240) && choose_node(240) == 3);
}

// A node skipped in this round is not asked again in it. The next holder by record is asked, then one that only said it
// holds the value, then the next candidate, then nobody. Nodes 0, 2 and 4 on shard 0 computed step 3. Node 1 needs
// their stage output of it, and node 0 is its counterpart. Node 5 says it holds the value, but its record does not.
TEST(fetch_target_is_the_next_node_once_one_is_skipped)
{
	World world(6);
	const ValueName name = stage_output_name(world.request, 0, 3);
	for (int32_t node : { 0, 2, 4 }) {
		Datagram datagram;
		datagram.sender = node;
		datagram.stamp = Stamp{ Incarnation{ 1, (uint32_t)node + 5 }, 200 };
		datagram.echo = Stamp{ world.membership.peer_records.incarnation, 150 };
		datagram.node_record.shard = 0;
		datagram.node_record.is_loaded = true;
		NamedLaneRecord &lane_record = datagram.lane;
		lane_record.request = world.request;
		lane_record.record.kv_cache_step = 3;
		lane_record.record.log_progress = LogProgress{ 3, before_first_step };
		world.membership.peer_records.clear_foreign_echo(datagram);
		world.receive_datagram(datagram, 200);
	}
	world.receive_record(5, 1, 2, 150, 200);
	world.receive_record(3, 1, 2, 150, 200);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	uint64_t time = 210;
	const auto answers = [&](int32_t node, bool is_held) {
		table.record_answer(Answer{ name, is_held }, node, Stamp{ Incarnation{ 1, (uint32_t)node + 5 }, time },
			{ 1, 1, 1 });
	};
	const auto ask_and_answer = [&](int32_t node, bool is_held) {  // the node is asked as a holder, and answers
		ask_node(table, fetch, node, ++time);
		answers(node, is_held);
	};
	AskerAt moment(world, 210, 1, verify_on);
	const auto choose_target = [&] { return moment.choose_target(MissingValue{ name }, fetch); };
	CHECK(choose_target() == (FetchTarget{ 0, true }));
	ask_and_answer(0, false);
	const FetchTarget next = choose_target();
	CHECK(next.is_holder && (next.node == 2 || next.node == 4));
	ask_node(table, fetch, next.node, ++time);
	CHECK(choose_target() == next);  // it stays with the provider
	answers(next.node, false);
	CHECK(choose_target() == (FetchTarget{ 6 - next.node, true }));
	answers(5, true);
	CHECK(choose_target() == (FetchTarget{ 6 - next.node, true }));
	ask_and_answer(6 - next.node, false);
	CHECK(skipped_nodes(fetch) == (std::vector<int32_t>{ 0, 2, 4 }) && choose_target() == (FetchTarget{ 5, true }));
	ask_and_answer(5, false);
	// the last candidate: it may hold the value although its record does not say so
	const FetchTarget by_name = choose_target();
	CHECK(by_name.node == 3 && !by_name.is_holder && by_name.cursor && !by_name.round_done);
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
	CHECK(choose_target() == (FetchTarget{ 5, true }));
}

// A node whose record says it holds the value is found, whatever else its record says and wherever its log is
// (Holders::choose_holder); with Settings::verify, missing one aborts. Node 1, on stage 1, lacks stage 0's output of
// step 3. Node 2 has no weights loaded but says its log of stage 0, its home stage, has the step, so it is asked. To
// fill its log, node 1 prefers node 3 of its own stage, whose log has the value as an input. Node 2 is asked instead if
// node 3 is skipped, or if node 3 is already asked for another log value and more providers are allowed.
TEST(fetch_target_is_found_wherever_the_holders_log_is)
{
	World world(8);  // shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const ValueName name = stage_output_name(world.request, 0, 3);
	const auto reports = [&](int32_t node, int32_t shard, bool is_loaded) {
		Datagram datagram;
		datagram.sender = node;
		datagram.stamp = Stamp{ Incarnation{ 1, (uint32_t)node + 5 }, 200 };
		datagram.echo = Stamp{ world.membership.peer_records.incarnation, 150 };
		datagram.node_record.shard = shard;
		datagram.node_record.is_loaded = is_loaded;
		datagram.lane.request = world.request;
		datagram.lane.record.log_progress = LogProgress{ 3, before_first_step };
		world.membership.peer_records.clear_foreign_echo(datagram);
		world.receive_datagram(datagram, 200);
	};
	reports(2, 0, false);
	FetchState fetch;
	AskerAt moment(world, 210, 1, verify_on);
	FetchTable other_table(&moment.slots);
	const auto choose_target = [&](const MissingValue &missing_value) {
		return moment.choose_target(missing_value, fetch);
	};
	CHECK(choose_target(MissingValue{ name }) == (FetchTarget{ 2, true }));
	reports(3, 1, true);
	MissingValue for_log{ name };
	for_log.is_for_log = true;
	for_log.priority = Priority::background;
	CHECK(choose_target(for_log) == (FetchTarget{ 3, true }));
	FetchTable table;
	table.replace_all({ for_log });
	FetchState &skipped_fetch = *table.find(name);
	ask_node(table, skipped_fetch, 3, 211);
	table.record_answer(Answer{ name }, 3, Stamp{ Incarnation{ 1, 8 }, 211 }, { 1, 1, 1 });
	CHECK(skipped_fetch.is_skipped(3) && moment.choose_target(for_log, skipped_fetch) == (FetchTarget{ 2, true }));
	MissingValue other_value{ sum_name(world.request, 1, 0, 3) };
	other_value.priority = Priority::background;
	other_table.replace_all({ other_value });
	ask_node(other_table, *other_table.find(other_value.name), 3, 211);
	CHECK(choose_target(for_log) == (FetchTarget{ 2, true }));
	ask_node(other_table, *other_table.find(other_value.name), 2, 212);
	CHECK(choose_target(for_log) == (FetchTarget{ 3, true }));
}

// The ranges pulled at once are spread over the nodes that hold them. The layout assigns the shard's weights to 25
// nodes, of which four answer and say they store them, so eight ranges make two for each. The others were never heard
// from, or say they store none of it.
TEST(fetch_target_spreads_ranges_over_their_holders)
{
	World world(50);  // shard 1: the odd nodes
	const std::vector<int32_t> holders{ 7, 23, 25, 41 };
	for (int32_t node : holders)
		world.receive_record(node, 1, 2, 150, 200);
	Datagram datagram;
	datagram.sender = 9;
	datagram.stamp = Stamp{ Incarnation{ 1, 14 }, 200 };
	datagram.echo = Stamp{ world.membership.peer_records.incarnation, 150 };
	datagram.node_record.shard = 1;
	datagram.node_record.storage_diff = world.layout.make_storage_diff(9, {}, {});
	world.membership.peer_records.clear_foreign_echo(datagram);
	world.receive_datagram(datagram, 200);
	AskerAt moment(world, 210);
	std::map<int32_t, int> counts;
	for (int32_t index = 3; index < 11; index++) {
		FetchState fetch;
		const MissingValue range{ weights_name(1, index) };
		const FetchTarget target = moment.choose_target(range, fetch);
		CHECK(target.is_holder && moment.holders.all_candidates(range).size() == 24);
		counts[target.node]++;
	}
	CHECK(counts == (std::map<int32_t, int>{ { 7, 2 }, { 23, 2 }, { 25, 2 }, { 41, 2 } }));
}

// The number of provider slots is a hard limit (ProviderSlots). While other nodes have all the slots, a range is asked
// from nobody, even though some nodes say they hold it. A holder that has a slot is asked for every range. Once the
// slots expire, another holder can be asked. A value that a step waits for needs no slot.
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
		full.slots.take_slot(2 + 2 * k, 205, 500);
	CHECK(needs_slot(range(3)) && full.slots.taken_count(210) == slot_count &&
		choose_target(full, range(3)).node == -1);
	MissingValue for_step = range(3);
	for_step.priority = Priority::step;
	CHECK(!needs_slot(for_step) && choose_target(full, for_step).is_holder);
	// one slot belongs to a node that holds the shard: every range is asked from it, and none from the other
	// holders
	AskerAt one(world, 210);
	for (int k = 0; k + 1 < slot_count; k++)
		one.slots.take_slot(2 + 2 * k, 205, 500);
	one.slots.take_slot(25, 205, 500);
	for (int32_t index = 3; index < 8; index++)
		CHECK(choose_target(one, range(index)) == (FetchTarget{ 25, true }));
	// slots expire by time, and no sooner
	for (int32_t node : holders)
		world.receive_record(node, 1, 2, 450, 495);
	AskerAt sooner(world, 499), later(world, 500);
	for (int k = 0; k < slot_count; k++) {
		sooner.slots.take_slot(2 + 2 * k, 205, 500);
		later.slots.take_slot(2 + 2 * k, 205, 500);
	}
	const FetchTarget target = choose_target(later, range(9));
	CHECK(choose_target(sooner, range(9)).node == -1 && target.is_holder &&
		std::count(holders.begin(), holders.end(), target.node) == 1);
	// Without a slot, neither the last provider nor a node that sent a piece is asked. The round waits before the
	// node that cannot get a slot: nobody is passed over.
	FetchTable table;
	table.replace_all({ range(3) });
	FetchState &last_fetch = *table.find(range(3).name);
	ask_node(table, last_fetch, 23, 205);
	CHECK(full.choose_target(range(3), last_fetch).node == -1);
	table.record_answer(Answer{ range(3).name, true }, 23,
		Stamp{ world.membership.peer_records.last_incarnation(23), 206 }, { 1, 1, 1 });
	CHECK(last_fetch.known_holder() == 23 && full.choose_target(range(3), last_fetch).node == -1 &&
		one.choose_target(range(3), last_fetch).node == 25);
	const FetchTarget waits = choose_target(full, range(3));
	CHECK(waits.waits_for_slot && !waits.round_done && waits.cursor && waits.cursor->is_started &&
		waits.cursor->next_key == waits.cursor->start);
	CHECK(!choose_target(one, range(3)).waits_for_slot && !choose_target(later, range(9)).waits_for_slot);
	// A value that fills a log needs a slot like a range does.
	MissingValue for_log{ stage_output_name(world.request, 0, 3) };
	for_log.priority = Priority::background, for_log.is_for_log = true;
	CHECK(needs_slot(for_log) && full.choose_target(for_log, last_fetch).node == -1);
}

// A new value that no step waits for is asked from the holder that is asked for the fewest such values, over all local
// stores. Node 1 pulls five ranges from four nodes, two of them from one node. The first node to complete its range
// gets the next one, whatever its id, and so does a node that is asked for nothing while the others are asked for log
// values. A value that is already being fetched stays with its provider.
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
	log_table.replace_all({ with_priority(Priority::background, log_value), MissingValue{ next_log_value } });
	ask_for_ranges({ 0, 1 });
	ask_node(log_table, *log_table.find(log_value), first[2], 211);
	next = ask_for_ranges({ 0, 1, 6 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[3] }));
	// a value that a step waits for does not count
	log_table.replace_all({ MissingValue{ log_value }, with_priority(Priority::background, next_log_value) });
	ask_node(log_table, *log_table.find(log_value), first[2], 211);
	ask_node(log_table, *log_table.find(next_log_value), first[3], 211);
	ask_for_ranges({ 0, 1 });
	next = ask_for_ranges({ 0, 1, 8 });
	CHECK(next == (std::vector<int32_t>{ first[0], first[1], first[2] }));
}

// No more nodes are asked at once than the downlink takes uplinks. Of nine holders of a shard five are asked, each for
// two ranges, and a node that completed a range is asked for the next one, not a sixth node. Five other nodes that are
// asked for log values and do not hold the range do not keep it from those that do.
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
		log_values.push_back(with_priority(Priority::background, stage_output_name(world.request, 0, step)));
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
