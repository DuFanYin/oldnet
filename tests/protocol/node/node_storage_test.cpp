// Tests of one node (protocol/node/node.h): the weights and tables that it pulls into its storage, from how many nodes
// at once and in which order, and those that it provides from its storage.
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <vector>

#include "protocol/node/node.h"
#include "tests/check.h"
#include "tests/protocol/node/harness.h"
#include "tests/protocol/times.h"

using namespace node_tests;

namespace {

// The ranges of weights it asked for since, by the node asked.
std::map<int, std::set<int32_t>> ranges_asked(const OneNode &fixture)
{
	std::map<int, std::set<int32_t>> ranges;
	for (const Sent &datagram : fixture.network.sent)
		for (const Ask &ask : datagram.asks)
			if (ask.name.kind == ValueKind::weights)
				ranges[datagram.to].insert(ask.name.range());
	return ranges;
}

// The other nodes, for a test that lasts seconds. Each answers at once when it is asked, and speaks by itself when it
// was asked nothing for half a second.
struct Others {
	OneNode &fixture;
	const std::vector<int> nodes;
	const int32_t shard;
	const bool is_loaded = true;
	std::map<int, uint64_t> last_heard_at = {};

	void hear_from_all(std::map<int, std::vector<Answer>> answers)
	{
		for (int32_t node : nodes)
			if (answers.count(node) || fixture.now - last_heard_at[node] > common::ms_to_ns(500)) {
				fixture.hear({ .node = node,
						     .shard = shard,
						     .is_loaded = is_loaded,
						     .answers = answers[node] },
					1000);
				last_heard_at[node] = fixture.now;
			}
	}
};

}  // namespace

// ---- what it pulls into its storage

// Until the tables are there the node says that it lacks them, and asks another node for the table rows of a step. From
// then on it says that it has them, and reads the rows from its own storage.
TEST(node_pulls_its_weights_and_then_its_tables_when_its_storage_is_empty)
{
	OneNode fixture({ .id = 0, .is_storage_empty = true });  // on stage 0, which reads tables
	const ValueName weights = weights_name(0, 0), tables = tables_name(0, 0);
	const auto storage_diff = [&] { return fixture.node.node_record().storage_diff; };
	fixture.hear_last_node();
	CHECK(fixture.node.current_shard() == 0 && !fixture.node.node_record().is_loaded);
	CHECK(fixture.network.asked_any(weights) && !fixture.network.asked_any(tables));
	CHECK(storage_diff().missing_weights == 1 && storage_diff().missing_tables);
	fixture.receive_range(weights);
	CHECK(fixture.storage.range_writes.size() == 1 && fixture.storage.range_writes[0].range == weights);
	CHECK(fixture.storage.stored_objects == std::vector<ValueName>{ weights } && fixture.compute.epoch == 1);
	fixture.finish_load();
	fixture.hear_last_node();
	CHECK(fixture.node.node_record().is_loaded && storage_diff().missing_weights == 0 &&
		storage_diff().missing_tables && fixture.network.asked_any(tables));
	// The rows of the first step are asked of another node. Nothing is computed without them.
	const RequestId request_a{ 9, 1 };
	const ValueName rows = table_rows_name(request_a, 0, 0);
	fixture.begin_request(short_request(request_a));
	CHECK(fixture.network.asked_any(rows) && fixture.compute.jobs.empty() && fixture.storage.row_reads.empty());
	// The tables come: the node says that it holds them, and reads the step's rows.
	fixture.receive_range(tables);
	CHECK(fixture.storage.stored_objects == (std::vector<ValueName>{ weights, tables }) &&
		!storage_diff().missing_tables);
	CHECK(fixture.storage.row_reads == std::vector<ValueName>{ rows } && fixture.compute.jobs.empty());
	fixture.node.input(at(fixture.now), RowsRead(rows, true, Bytes(6, 'r')));
	CHECK(fixture.compute.jobs.size() == 1 && fixture.compute.jobs[0].table_rows == Bytes(6, 'r') &&
		fixture.compute.epoch == 1);
	// The log needs no rows: it includes the step without them.
	fixture.compute_step();
	CHECK(fixture.lane.record().kv_cache_step == 0 && fixture.lane.record().log_progress.shared_through == 0);
	CHECK(!fixture.node.logs().find(LogId{ request_a, 0 })->contains(rows));
}

TEST(node_asks_for_no_table_rows_once_it_holds_the_tables)
{
	OneNode fixture({ .id = 0, .is_storage_empty = true });  // on stage 0, which reads tables
	const ValueName weights = weights_name(0, 0), tables = tables_name(0, 0);
	fixture.hear_last_node();
	fixture.receive_range(weights);
	fixture.finish_load();
	// the first step's rows come from another node, and the step is computed
	const RequestId request_a{ 9, 1 };
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(table_rows_name(request_a, 0, 0), Bytes(6, 'r'));
	CHECK(fixture.compute.jobs.size() == 1 && fixture.storage.row_reads.empty());
	const auto is_asking_for_next_rows = [&] {
		fixture.network.sent.clear();
		fixture.now += common::ms_to_ns(200);
		fixture.hear_last_node();
		return fixture.network.asked_any(table_rows_name(request_a, 0, 1));
	};
	// meanwhile the next step's rows are asked of another node
	CHECK(is_asking_for_next_rows());
	// the tables come while the step is still computed: the rows are asked of nobody
	fixture.receive_range(tables);
	CHECK(fixture.storage.stored_objects == (std::vector<ValueName>{ weights, tables }) &&
		fixture.compute.jobs.size() == 1);
	CHECK(!is_asking_for_next_rows() && fixture.storage.row_reads.empty());
}

// There are two stages of one shard, and both read tables. Node 4 is to hold both shards and both tables, the other
// nodes those of their own stage. Its storage is empty, and it pulls its own shard's weights, the other shard's, stage
// 0's tables and stage 1's, in that order.
TEST(node_pulls_everything_its_storage_is_to_hold)
{
	Layout layout = make_block_layout(2, 1, 5, 1);
	// (make_block_layout gives all storages of a block the same shards, so node 4's second one is added by hand.)
	layout.assigned_shards_by_node[4].insert(1);
	layout.assigned_nodes_by_shard[1].push_back(4);
	layout.table_stages = { 0, 1 };
	OneNode fixture({ .layout = layout, .id = 4, .is_storage_empty = true });
	const auto hear = [&](int32_t node) {
		Datagram datagram =
			fixture.make_datagram({ .node = node, .shard = layout.home_shard(node), .echo = Stamp{} }, 0);
		if (const auto last = fixture.network.last_stamps.find(node); last != fixture.network.last_stamps.end())
			datagram.echo = last->second;
		// Its roster is the same as the node's, so no entry is sent back.
		datagram.roster_digest = fixture.node.membership().roster().digest();
		fixture.receive(datagram);
	};
	const auto tick = [&] {  // ... then every node answers
		fixture.tick();
		for (int32_t node = 0; node < 4; node++)
			if (fixture.network.last_stamps.count(node))
				hear(node);
	};
	const auto receive_range = [&](const ValueName &range, int32_t sender) {
		hear(sender);
		fixture.receive_piece(sender, make_piece(range, Bytes(1, 'w'), 0));
		fixture.node.input(at(fixture.now), fixture.storage.written(range));
	};
	const ValueName weights_0 = weights_name(0, 0), weights_1 = weights_name(1, 0);
	const ValueName tables_0 = tables_name(0, 0), tables_1 = tables_name(1, 0);
	tick();
	CHECK(fixture.network.asked_any(weights_0) && !fixture.network.asked_any(tables_0));
	receive_range(weights_0, 0);
	fixture.finish_load();
	tick();
	CHECK(fixture.node.node_record().is_loaded && fixture.network.asked_any(weights_1) &&
		!fixture.network.asked_any(tables_0));
	receive_range(weights_1, 1);
	tick();
	CHECK(fixture.network.asked_any(tables_0) && !fixture.network.asked_any(tables_1));
	CHECK(fixture.storage.stored_objects == (std::vector<ValueName>{ weights_0, weights_1 }));
	receive_range(tables_0, 0);
	const auto holds_tables = [&](int32_t stage) {
		return fixture.layout.holds_tables(4, fixture.node.node_record().storage_diff, stage);
	};
	for (int32_t shard = 0; shard < fixture.layout.S; shard++)
		CHECK(fixture.layout.stores_weights(4, fixture.node.node_record().storage_diff, shard) ==
			(shard == 0 || shard == 1));
	CHECK(holds_tables(0) && !holds_tables(1));
	tick();
	CHECK(fixture.network.asked_any(tables_1));
	receive_range(tables_1, 1);
	tick();
	CHECK(fixture.storage.stored_objects == (std::vector<ValueName>{ weights_0, weights_1, tables_0, tables_1 }));
	CHECK(holds_tables(0) && holds_tables(1));
}

// ---- from which nodes it pulls, and how much at once

// When a pull begins, every node that may hold the shard is asked whether it is there. Here these are nodes 2, 4, 6 and
// 8, and node 2 does not answer. A retry interval later the others are asked for six ranges, two for each, and no range
// is asked of two nodes. (A node that was asked for a range before it answered may have one fewer: what it did not
// provide went to another.)
TEST(node_pulls_a_shard_from_all_its_holders_at_once)
{
	OneNode fixture({
		.layout = make_block_layout(2, 1, 11, 1),
		.id = 0,
		.is_storage_empty = true,
		.shard_bytes = 12 * GroupConfig{}.range_bytes,
	});
	fixture.hear_last_node();
	for (int32_t node : { 2, 4, 6, 8 })
		CHECK(fixture.network.asked_about_itself(node), std::format("{}", node));
	for (int32_t node : { 4, 6, 8 })
		fixture.hear_presence(node, 0);
	fixture.sent_after(fixture.retry_interval());
	std::set<int32_t> nodes;
	std::set<int32_t> all;
	size_t asks = 0;
	for (const auto &[node, ranges] : ranges_asked(fixture)) {
		CHECK(ranges.size() >= 1 && ranges.size() <= 3, std::format("{} of node {}", ranges.size(), node));
		nodes.insert(node);
		all.insert(ranges.begin(), ranges.end());
		asks += ranges.size();
	}
	CHECK(nodes == (std::set<int32_t>{ 4, 6, 8 }));
	CHECK(all == (std::set<int32_t>{ 0, 1, 2, 3, 4, 5 }) && asks == 6, std::format("{} asks", asks));
}

// Seven nodes hold the shard, and five are asked. One of the five says that it holds none of what it was asked for. Its
// ranges go to the other four, and not to the two that have no slot: its own slot counts until it expires, because what
// it sent before may still be on its way.
TEST(node_pulls_from_no_more_providers_at_once_than_its_downlink_takes)
{
	OneNode fixture({
		.layout = make_block_layout(2, 1, 17, 1),
		.id = 0,
		.is_storage_empty = true,
		.shard_bytes = 24 * GroupConfig{}.range_bytes,
	});
	fixture.hear_last_node();
	for (int32_t node : { 2, 4, 6, 8, 10, 12, 14 })
		fixture.hear_presence(node, 0);
	const auto next_asked = [&] {  // by node: the ranges it is asked for next
		fixture.sent_after(fixture.retry_interval());
		return ranges_asked(fixture);
	};
	const std::map<int, std::set<int32_t>> first = next_asked();
	CHECK(first.size() == 5 && fixture.slots_taken() == 5,
		std::format("{} nodes asked, {} slots taken", first.size(), fixture.slots_taken()));

	const auto &[node_without_shard, its_ranges] = *first.begin();
	std::vector<Answer> not_held;
	for (int32_t range : its_ranges)
		not_held.push_back(Answer{ weights_name(0, range) });
	fixture.hear({ .node = node_without_shard, .shard = 0, .is_loaded = false, .answers = not_held });
	bool went_to_others = false;
	for (int k = 0; k < 2; k++)
		for (const auto &[node, ranges] : next_asked()) {
			CHECK(first.count(node), std::format("node {} asked, that had no slot", node));
			for (int32_t range : its_ranges)
				went_to_others |= node != node_without_shard && ranges.count(range) > 0;
		}
	CHECK(went_to_others && fixture.slots_taken() == 5, std::format("{} slots taken", fixture.slots_taken()));
}

// After the last ask to a node, its slot counts until nothing more can come from it
// (Timing::provider_slot_expires_after). Node 0 asks node 2 for its shard's one range.
TEST(node_counts_a_provider_slot_as_taken_until_it_expires)
{
	OneNode fixture({ .id = 0, .is_storage_empty = true, .shard_bytes = 2 * piece_bytes });
	const ValueName range = weights_name(0, 0);
	fixture.hear_last_node();
	fixture.hear_presence(2, 0);
	fixture.advance(fixture.retry_interval());
	CHECK(fixture.network.asked(2, range) && fixture.slots_taken() == 1,
		std::format("{} slots taken", fixture.slots_taken()));
	// (It is asked again while it counts as responsive. The time runs from the last ask.)
	const uint64_t slot_lifetime =
		fixture.node.env.timing.provider_slot_expires_after(fixture.node.env.config.link).ns();
	uint64_t asked_at = fixture.now;
	int ticks = 0;
	for (; at(fixture.now) + fixture.node.tick_interval() < at(asked_at + slot_lifetime) && ticks < 1000; ticks++) {
		fixture.sent_after(fixture.node.tick_interval().ns());
		if (fixture.network.asked(2, range))
			asked_at = fixture.now;
		CHECK(fixture.slots_taken() == 1);
	}
	fixture.sent_after(asked_at + slot_lifetime - fixture.now);
	CHECK(ticks < 1000 && !fixture.network.asked(2, range) && fixture.slots_taken() == 0,
		std::format("{} slots taken after {} ticks", fixture.slots_taken(), ticks));
}

// Each of the seven nodes says at every ask that as much is queued before the range as ever. The ranges go round the
// five that have slots, and then wait for a slot for the sixth. While they wait nobody is asked for them, so the five
// slots expire, and the sixth and the seventh are asked. At no time do more than five nodes have a slot.
TEST(node_asks_other_providers_when_those_with_slots_send_nothing)
{
	OneNode fixture({
		.layout = make_block_layout(2, 1, 17, 1),
		.id = 0,
		.is_storage_empty = true,
		.shard_bytes = 24 * GroupConfig{}.range_bytes,
	});
	fixture.hear_last_node();
	Others others{ .fixture = fixture, .nodes = { 2, 4, 6, 8, 10, 12, 14 }, .shard = 0 };
	for (int32_t node : others.nodes)
		fixture.hear({ .node = node, .shard = 0 }, 1000);
	const uint64_t began_at = fixture.now,
		       slot_lifetime =
			       fixture.node.env.timing.provider_slot_expires_after(fixture.node.env.config.link).ns();
	const int max_providers = Link{}.max_providers();
	std::map<int, uint64_t> first, last;  // by node: when it was first asked, and last
	int max_at_once = 0;
	while (fixture.now < began_at + common::ms_to_ns(6000)) {
		std::map<int, std::vector<Answer>> answers;
		for (const Sent &datagram : fixture.sent_after(fixture.node.tick_interval().ns()))
			for (const Ask &ask : datagram.asks)
				if (ask.name.kind == ValueKind::weights) {
					// Only for what is held: no node keeps such an ask.
					CHECK(ask.only_if_held);
					first.try_emplace(datagram.to, fixture.now - began_at);
					last[datagram.to] = fixture.now;
					answers[datagram.to].push_back(held_answer(ask.name, 100000));
				}
		int at_once = 0;
		for (const auto &[node, asked_at] : last)
			at_once += fixture.now - asked_at < slot_lifetime;
		max_at_once = std::max(max_at_once, at_once);
		CHECK(fixture.slots_taken() <= max_providers);
		others.hear_from_all(answers);
	}
	uint64_t latest = 0;
	for (const auto &[node, asked_at] : first)
		latest = std::max(latest, asked_at);
	CHECK(first.size() == others.nodes.size() && latest < common::ms_to_ns(3000) && max_at_once == max_providers,
		std::format("{} asked, the last first after {} ms; {} at once", first.size(), latest / 1000000,
			max_at_once));
}

// The only other node that may hold the shard's weights says that it does not. So the round is over at once, but the
// next one begins only a retry interval after the node was asked.
TEST(node_begins_the_next_round_a_retry_interval_after_the_last_ask)
{
	OneNode fixture({ .is_storage_empty = true });
	const ValueName range = weights_name(1, 0);
	fixture.hear_last_node();
	fixture.hear({ .node = 3, .shard = 1 }, 1000);
	fixture.advance(fixture.retry_interval());
	CHECK(fixture.network.asked(3, range));
	for (int k = 0; k < 3; k++) {
		fixture.network.sent.clear();
		fixture.hear({ .node = 3, .shard = 1, .answers = { Answer{ range } } }, 1000);
		CHECK(!fixture.network.asked(3, range));
		fixture.advance(fixture.retry_interval());
		CHECK(fixture.network.asked(3, range));
	}
}

// No node is known to hold the range. A value that a step waits for is also searched for at other nodes while one keeps
// its ask. A range is not, as those nodes would send it without a slot.
TEST(node_searches_for_a_range_at_one_node_at_a_time)
{
	OneNode fixture({
		.layout = make_block_layout(2, 1, 17, 1),
		.id = 0,
		.is_storage_empty = true,
		.shard_bytes = 24 * GroupConfig{}.range_bytes,
	});
	fixture.hear_last_node();
	Others others{ .fixture = fixture, .nodes = { 2, 4, 6, 8, 10, 12, 14 }, .shard = 0, .is_loaded = false };
	for (int32_t node : others.nodes)  // on its shard, with none of its weights
		fixture.hear({ .node = node, .shard = 0, .is_loaded = false }, 1000);
	std::set<int32_t> asked;
	int asks = 0;
	for (const uint64_t until = fixture.now + common::ms_to_ns(3000); fixture.now < until;) {
		std::map<ValueName, std::set<int32_t>> asked_of;
		std::map<int, std::vector<Answer>> answers;
		for (const Sent &datagram : fixture.sent_after(fixture.node.tick_interval().ns()))
			for (const Ask &ask : datagram.asks)
				if (ask.name.kind == ValueKind::weights) {
					asked_of[ask.name].insert(datagram.to);
					asked.insert(datagram.to);
					asks++;
					answers[datagram.to].push_back(Answer{ ask.name });  // it does not have it
				}
		for (const auto &[name, nodes] : asked_of)
			CHECK(nodes.size() == 1, std::format("{} asked of {} nodes at once", name.str(), nodes.size()));
		others.hear_from_all(answers);
	}
	CHECK(asks > 0 && asked.size() > 1, std::format("{} asks of {} nodes", asks, asked.size()));
}

// ---- extra copies come after what is wanted more

// Node 2 is to hold the weights of a shard that it is not on, and asks each node that holds them for two ranges at
// once. Then a node of its stage has a log that goes further than node 2's own steps ask for. Node 2 goes on asking for
// the ranges it has begun and for no other, even when one of them comes, until its own log goes as far.
TEST(node_begins_no_range_of_an_extra_copy_while_other_background_values_are_missing)
{
	const Layout layout = make_block_layout(2, 2, 9, 2);
	const std::set<int32_t> &assigned = layout.assigned_shards_by_node[2];
	// the shard it is not on
	const int32_t other = *assigned.begin() == 2 ? *assigned.rbegin() : *assigned.begin();
	OneNode fixture({ .layout = layout, .id = 2, .shard_bytes = 8 * GroupConfig{}.range_bytes });
	const RequestId request_a{ 9, 1 };
	fixture.begin_request(Request{ .id = request_a, .n_gen = 40, .prompt = { 11 } });

	std::set<ValueName> backfill_asked;  // what it asked for to backfill its log
	const auto ask_ranges = [&] {
		std::map<int32_t, Priority> ranges;
		backfill_asked.clear();
		for (const Sent &datagram : fixture.sent_after(fixture.retry_interval()))
			for (const Ask &ask : datagram.asks)
				if (ask.name.kind == ValueKind::weights) {
					CHECK(ask.name.shard() == other);
					ranges[ask.name.range()] = ask.priority;
				} else if (ask.only_if_held)
					backfill_asked.insert(ask.name);
		// The two nodes on that shard are there.
		for (int32_t node = 0; node < fixture.last_node; node++)
			if (layout.home_shard(node) == other)
				fixture.hear_presence(node, other);
		return ranges;
	};
	const auto as_extra_copies = [](int32_t first, int32_t last) {  // these ranges, all as extra copies
		std::map<int32_t, Priority> ranges;
		for (int32_t range = first; range <= last; range++)
			ranges[range] = Priority::extra_copy;
		return ranges;
	};
	const auto receive_range = [&](int32_t range) {
		fixture.receive_value(weights_name(other, range), Bytes(4, 'w'));
		fixture.node.input(at(fixture.now), fixture.storage.written(weights_name(other, range)));
	};
	// Node 6 is on shard 2 too, and its storage holds the same. Its log goes through that step.
	const auto hear_stage_peer = [&](int32_t step) {
		fixture.hear({ .node = 6,
			.shard = 2,
			.computed_request = request_a,
			.record = record_logged_through(step) });
	};
	hear_stage_peer(before_first_step);
	CHECK(ask_ranges() == as_extra_copies(0, 1));  // (The two nodes on that shard have not been heard yet.)
	receive_range(0);
	CHECK(ask_ranges() == as_extra_copies(1, 6));
	hear_stage_peer(3);
	CHECK(fixture.network.asked(6, stage_output_name(request_a, 0, 3)));
	receive_range(1);
	CHECK(ask_ranges() == as_extra_copies(2, 6) && !backfill_asked.empty());
	for (const ValueName &name : std::set<ValueName>(backfill_asked)) {
		CHECK(name.step == 2 || name.step == 3);
		fixture.receive_value(
			name, name.kind == ValueKind::stage_output ? stage_output_bytes(11, 'h') : Bytes(4, 's'));
	}
	fixture.finish_writes();
	CHECK(ask_ranges() == as_extra_copies(2, 7) && backfill_asked.empty());
}

// The node pulls another stage's shard from nodes that take all five slots. Then a request comes whose log it must
// backfill, from a node that is none of the five. The log's values wait for a slot, and while they wait no new range is
// begun. So the slots expire, and the log is asked for, of the node that has it and of no other. This is so whether the
// five send their ranges, or say that they hold them and send nothing.
TEST(node_backfills_its_log_before_it_pulls_an_extra_copy)
{
	for (const bool sends_ranges : { true, false }) {
		OneNode fixture({
			.layout = make_block_layout(2, 3, 73, 2),
			.id = 3,
			.settings = { .range_kb = 1 },
			.shard_bytes = 2000 * 1024,
		});
		const RequestId request_a{ 73, 1 };
		CHECK(fixture.layout.assigned_shards_by_node[3] == (std::set<int32_t>{ 2, 3 }));
		CHECK(fixture.layout.stage(3) == 1 && fixture.layout.stage(4) == 1 && fixture.layout.stage(2) == 0);
		Others holders{
			.fixture = fixture, .nodes = { 2, 8, 14, 20, 26, 32, 38, 44, 50, 56, 62, 68 }, .shard = 2
		};
		const auto hear_stage_peer = [&] {  // node 4, of its stage: its log goes through step 9
			fixture.hear({ .node = 4,
					     .shard = 4,
					     .computed_request = request_a,
					     .record = record_logged_through(9) },
				1000);
		};
		fixture.hear_last_node();
		for (int32_t node : holders.nodes)
			fixture.hear({ .node = node, .shard = 2 }, 1000);

		const uint64_t started_at = fixture.now;
		uint64_t began_at = 0, log_asked_at = 0;  // when the request came, and when its log was first asked for
		std::set<int32_t> log_asked_of;           // the nodes its log was asked of
		// The ranges begun, and how many of them between those two times.
		std::set<ValueName> ranges;
		int begun_meanwhile = 0;
		size_t written = 0;
		while (fixture.now < started_at + common::ms_to_ns(4000)) {
			if (!began_at && fixture.now > started_at + common::ms_to_ns(1000)) {
				fixture.begin_request(
					Request{ .id = request_a, .n_gen = 12, .chunk_len = 40, .prompt = { 11 } });
				hear_stage_peer();
				began_at = fixture.now;
			}
			const std::vector<Sent> sent = fixture.sent_after(fixture.node.tick_interval().ns());
			std::map<int, std::vector<Answer>> answers;
			for (const Sent &datagram : sent)
				for (const Ask &ask : datagram.asks) {
					const bool of_a_holder =
						std::count(holders.nodes.begin(), holders.nodes.end(), datagram.to) > 0;
					if (ask.name.kind == ValueKind::weights && of_a_holder) {
						const bool is_new = ranges.insert(ask.name).second;
						begun_meanwhile += is_new && began_at && !log_asked_at;
						if (sends_ranges) {
							const Bytes bytes(1024, 'w');
							for (uint32_t offset : { 0u, piece_bytes }) {
								fixture.now += 1000;
								fixture.receive_piece(datagram.to,
									make_piece(ask.name, bytes, offset));
							}
						} else  // it holds it, and as much is queued before it as ever
							answers[datagram.to].push_back(held_answer(ask.name, 100000));
					}
					// beyond the inputs of its own next steps
					if (ask.name.kind == ValueKind::stage_output && ask.name.step >= 2) {
						CHECK(ask.only_if_held);
						log_asked_of.insert(datagram.to);
						if (!log_asked_at)
							log_asked_at = fixture.now;
					}
				}
			for (; written < fixture.storage.range_writes.size(); written++)
				fixture.node.input(
					at(fixture.now), RangeWritten(fixture.storage.range_writes[written]));
			holders.hear_from_all(answers);
			if (began_at)
				hear_stage_peer();
		}
		CHECK(log_asked_at != 0);
		const uint64_t waited = log_asked_at - began_at;
		// (New ranges stop only one round after the log's values are found waiting, so two ranges of each
		// provider may begin meanwhile.)
		const int max_ranges_at_once = Link{}.max_providers() * 2;
		CHECK(waited < common::ms_to_ns(sends_ranges ? 600 : 1500) &&
				begun_meanwhile <= 2 * max_ranges_at_once && log_asked_of == std::set<int32_t>{ 4 },
			std::format(
				"{}: the log first asked {} ms after the request, of {} nodes; {} ranges begun meanwhile",
				sends_ranges ? "given" : "not given", waited / 1000000, log_asked_of.size(),
				begun_meanwhile));
	}
}

// Node 4, its storage wiped, is on shard 0 with nodes 0, 2, 6 and 8. Node 1 stores shard 0's weights besides its own
// and provides them. While other nodes of its shard have the weights, what node 4 pulls is an extra copy. It still is
// when none of them has any, because nodes 0 and 2 are to pull them first. Once those two have failed, node 4's copy is
// the first.
TEST(node_pulls_the_first_copy_of_a_shard_before_extra_copies)
{
	OneNode fixture({
		.layout = make_block_layout(2, 1, 11, 1),
		.id = 4,
		.is_storage_empty = true,
		.shard_bytes = 12 * GroupConfig{}.range_bytes,
	});
	const auto pull_priorities = [&] {  // the priority of the ranges it asks for, a gossip interval later
		fixture.hear_presence(1, 1);
		fixture.advance_gossip_interval();
		fixture.hear_presence(1, 1);
		std::set<Priority> priorities;
		for (const Sent &datagram : fixture.sent_after(fixture.retry_interval()))
			for (const Ask &ask : datagram.asks)
				if (ask.name.kind == ValueKind::weights)
					priorities.insert(ask.priority);
		return priorities;
	};
	const auto entry = [](int32_t node, int32_t shard, const StorageDiff &storage_diff) {
		return RosterEntry{
			.node = node,
			.incarnation = { 1, static_cast<uint32_t>(node) + 10 },
			.version = 1,
			.shard = shard,
			.storage_diff = storage_diff,
			.former_shards = {},
		};
	};
	StorageDiff with_shard_0, without_weights;
	with_shard_0.add_extra(0);
	without_weights.missing_weights = 1;
	fixture.last_node_message.roster_entries = { entry(1, 1, with_shard_0) };
	fixture.hear_last_node();
	CHECK(pull_priorities() == std::set<Priority>{ Priority::extra_copy });
	fixture.last_node_message.roster_entries.clear();
	for (int32_t node : { 0, 2, 6, 8 })
		fixture.last_node_message.roster_entries.push_back(entry(node, 0, without_weights));
	fixture.hear_last_node();
	CHECK(pull_priorities() == std::set<Priority>{ Priority::extra_copy });
	fixture.fail_nodes({ 0, 2 });
	CHECK(pull_priorities() == std::set<Priority>{ Priority::step });
}

// Node 4 starts with its storage wiped on shard 0, where the layout has nodes 0, 2, 6 and 8. It has heard nobody and
// has not yet looked who is with it, which it does once per gossip interval. Nothing shows that the shard waits for its
// copy, so what it pulls meanwhile is an extra copy too.
TEST(node_that_has_just_started_pulls_no_first_copy_while_the_layout_has_others_on_its_shard)
{
	OneNode fixture({
		.layout = make_block_layout(2, 1, 11, 1),
		.id = 4,
		.is_storage_empty = true,
		.shard_bytes = 12 * GroupConfig{}.range_bytes,
	});
	std::set<Priority> priorities;
	const auto note_pulls = [&](const std::vector<Sent> &sent) {
		for (const Sent &datagram : sent)
			for (const Ask &ask : datagram.asks)
				if (ask.name.kind == ValueKind::weights)
					priorities.insert(ask.priority);
	};
	note_pulls(fixture.network.sent);
	CHECK(fixture.retry_interval() < fixture.node.env.timing.gossip_interval.ns());
	fixture.hear_presence(0, 0);
	note_pulls(fixture.sent_after(fixture.retry_interval()));
	CHECK(priorities == std::set<Priority>{ Priority::extra_copy },
		std::format("{} priorities, the first {}", priorities.size(),
			priorities.empty() ? -1 : static_cast<int>(*priorities.begin())));
}

// ---- what its storage holds, provided to those who ask

namespace {

// Three stages of one shard, all reading tables, and seven nodes. Node 2 is on shard 2. Its storage holds that shard's
// weights, of four ranges, and every stage's tables. Node 0 is on shard 0: whatever it asks for is an extra copy. Node
// 5 is on shard 2: its steps need that shard's weights.
struct AskedNode : OneNode {
	const std::vector<ValueName> &ranges_read = storage.range_reads;

	AskedNode()
		: OneNode({ .layout = reading_tables(), .id = 2, .shard_bytes = 4 * GroupConfig{}.range_bytes })
	{
		CHECK(wait_until_fresh());
	}
	// Node 5 asks for background values, node 0 for extra copies.
	void hear_asks_from(int asker, const std::vector<ValueName> &names)
	{
		std::vector<Ask> asks;
		for (const ValueName &name : names)
			asks.push_back(Ask{ .name = name,
				.length = 1,
				.priority = asker == 5 ? Priority::background : Priority::extra_copy });
		hear_node(asker, asks);
	}

private:
	static Layout reading_tables()
	{
		Layout layout = make_block_layout(3, 1, 7, 3);
		layout.table_stages = { 0, 1, 2 };
		return layout;
	}
	// The sender speaks from its home shard, loaded, with these asks, and echoes what it was sent last.
	void hear_node(int32_t sender, const std::vector<Ask> &asks = {})
	{
		const auto sent_last = network.last_stamps.find(sender);
		const Stamp echo = sent_last != network.last_stamps.end() ? sent_last->second : Stamp{};
		hear({ .node = sender, .shard = layout.home_shard(sender), .asks = asks, .echo = echo }, 0);
	}
	// Every other node speaks, and each tick answers what it was sent, until the records of nodes 0 and 5 are
	// fresh.
	bool wait_until_fresh()
	{
		const std::vector<int> others{ 0, 1, 3, 4, 5, 6 };
		for (int other : others)
			hear_node(other);
		for (int k = 0; k < 1000; k++) {
			tick();
			now += 1000;
			for (int other : others)
				if (network.last_stamps.count(other))
					hear_node(other);
			if (node.membership().peer_records().find_fresh(0, at(now)) &&
				node.membership().peer_records().find_fresh(5, at(now)))
				return true;
		}
		return false;
	}
};

}  // namespace

// Nodes 0 and 5 both ask for shard 2's weights, node 0 for an extra copy. They are read again for node 5, ahead of what
// is read for extra copies. The first read to come serves both, and node 5's pieces leave first.
TEST(node_sends_weights_first_to_the_nodes_on_that_shard)
{
	AskedNode fixture;
	const ValueName weights = weights_name(2, 0);
	fixture.hear_asks_from(0, { weights });
	fixture.hear_asks_from(5, { weights });
	CHECK(fixture.ranges_read == (std::vector<ValueName>{ weights, weights }));
	fixture.network.sent.clear();
	fixture.node.input(at(fixture.now), RangeRead(weights, true, Bytes(1, 'w')));
	for (int k = 0; k < 10; k++)
		fixture.tick();
	CHECK(fixture.network.count_pieces(0, weights) > 0 && fixture.network.count_pieces(5, weights) > 0);
	const auto first = std::find_if(fixture.network.sent.begin(), fixture.network.sent.end(),
		[&](const Sent &datagram) { return datagram.is_piece_of(weights); });
	CHECK(first->to == 5);
}

TEST(node_wipes_its_storage_and_restarts_when_a_read_fails)
{
	AskedNode fixture;
	const ValueName weights = weights_name(2, 0);
	fixture.hear_asks_from(0, { weights });
	CHECK(fixture.ranges_read == std::vector<ValueName>{ weights } && fixture.storage.restarts == 0);
	fixture.node.input(at(fixture.now), RangeRead(weights, false, {}));
	CHECK(fixture.storage.restarts == 1);

	OneNode reads_rows({ .id = 0 });
	const ValueName rows_of_no_run = table_rows_name(RequestId{ 9, 1 }, 0, 0);  // it computes no request
	reads_rows.node.input(at(reads_rows.now), RowsRead(rows_of_no_run, false, {}));
	CHECK(reads_rows.storage.restarts == 1);
}

// Reads for extra copies have a limit of their own. Node 0 asks for the tables of three stages, which are read, and for
// a range of shard 2's weights, which waits. Node 5 then asks for all four ranges of those weights, and three are read
// at once. The fourth is read once one of them has been provided and can no longer be asked for again as lost.
TEST(node_reads_for_extra_copies_leave_room_for_other_reads)
{
	AskedNode fixture;
	const ValueName tables_0 = tables_name(0, 0), tables_1 = tables_name(1, 0), tables_2 = tables_name(2, 0);
	const std::vector<ValueName> weights{ weights_name(2, 0), weights_name(2, 1), weights_name(2, 2),
		weights_name(2, 3) };
	fixture.hear_asks_from(0, { tables_0, tables_1, tables_2, weights[3] });
	CHECK(fixture.ranges_read == (std::vector<ValueName>{ tables_0, tables_1, tables_2 }));
	fixture.hear_asks_from(5, weights);
	CHECK(fixture.ranges_read ==
			(std::vector<ValueName>{ tables_0, tables_1, tables_2, weights[0], weights[1], weights[2] }),
		std::format("{} reads", fixture.ranges_read.size()));
	fixture.hear_asks_from(0, { weights[0] });
	CHECK(fixture.ranges_read.size() == 6);
	fixture.node.input(at(fixture.now), RangeRead(weights[0], true, Bytes(GroupConfig{}.range_bytes, 'r')));
	fixture.advance(common::ms_to_ns(2 * retry_interval_ms(fixture.settings)));
	CHECK(fixture.ranges_read.size() == 6);
	fixture.hear_asks_from(5, weights);
	fixture.advance(common::ms_to_ns(2 * retry_interval_ms(fixture.settings)));
	fixture.advance(common::ms_to_ns(2 * fixture.settings.tick_ms));
	CHECK(fixture.ranges_read.size() == 7 && fixture.ranges_read.back() == weights[3],
		std::format("{} reads", fixture.ranges_read.size()));
}

// Node 0's three tables take all the reads for extra copies, so its range of shard 2's weights waits behind them until
// node 5 asks for it.
TEST(node_reads_a_waiting_range_at_once_when_a_node_on_that_shard_asks_for_it)
{
	AskedNode fixture;
	const ValueName weights = weights_name(2, 0);
	const std::vector<ValueName> tables{ tables_name(0, 0), tables_name(1, 0), tables_name(2, 0) };
	fixture.hear_asks_from(0, tables);
	CHECK(fixture.ranges_read == tables);
	fixture.hear_asks_from(0, { tables[0], tables[1], tables[2], weights });
	CHECK(fixture.ranges_read == tables);
	fixture.hear_asks_from(5, { weights });
	CHECK(fixture.ranges_read == (std::vector<ValueName>{ tables[0], tables[1], tables[2], weights }));
}
