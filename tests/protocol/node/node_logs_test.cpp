// Tests of one node (protocol/node/node.h): the logs of its requests. What a step takes and makes goes into its stage's
// log. A dropped KV cache is made again from the log. A log is backfilled from the nodes of its stage. What a log holds
// is given to those who ask, a few reads at a time. And a request's header is completed.
#include <cstdint>
#include <cstdlib>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/base/formats.h"
#include "protocol/node/node.h"
#include "tests/check.h"
#include "tests/protocol/node/harness.h"

using namespace node_tests;

namespace {

// Node 1, on the last of two stages of one shard, computes step 0 of a request and has all its inputs. What the step
// takes and makes goes into the request's log at stage 1.
struct AtStep0 : OneNode {
	const RequestId request_a{ 5, 2 };
	const LogId log{ .request = request_a, .stage = 1 };
	const ValueName input = stage_output_name(request_a, 0, 0),
			head_sum = sum_name(request_a, 1, head_allreduce, 0),
			output = stage_output_name(request_a, 1, 0);

	AtStep0()
	{
		begin_request(short_request(request_a));
		receive_value(input, stage_output_bytes(11, 'a'));
		receive_value(head_sum, Bytes(4, 's'));
		CHECK(compute.jobs.size() == 1);
	}
};

}  // namespace

// ---- a step's values in its stage's log

// Each value of a step is written to its stage's log once, as the node comes to hold it: the input (stage 0's output),
// the head's sum, the stage's own output; but not the request and not the token. The log includes step 0 once all its
// values are handed to the storage, written or not. If the lane goes to another request before this one has ended, the
// log stays, and the request's next run has it again. When the request ends, its log is dropped.
TEST(node_logs_each_value_of_a_step_once)
{
	AtStep0 fixture;
	const RequestId request_b{ 6, 1 };
	fixture.compute_step(33);
	CHECK(fixture.storage.log_writes ==
		(LogValues{ { fixture.log, fixture.input }, { fixture.log, fixture.head_sum },
			{ fixture.log, fixture.output } }));
	CHECK(fixture.node.logs().find(fixture.log) &&
		fixture.node.logs().find(fixture.log)->unwritten_values().size() == 3);
	CHECK(fixture.lane.log_progress().shared_through == 0 &&
		fixture.lane.record().log_progress == fixture.lane.log_progress());
	fixture.finish_log_writes(3);
	CHECK(fixture.node.logs().find(fixture.log)->contains(fixture.output) &&
		fixture.node.logs().find(fixture.log)->unwritten_values().empty());
	CHECK(fixture.lane.log_progress().shared_through == 0);
	// b goes before a, which has not ended: a's log stays, and comes back with a
	fixture.switch_to_request(short_request(request_b, 22));
	CHECK(fixture.storage.logs_dropped.empty() && fixture.node.logs().find(fixture.log) &&
		fixture.node.logs().find(fixture.log)->contains(fixture.input));
	CHECK(fixture.lane.log_progress().shared_through == before_first_step);
	set_computed_request(fixture.last_node_message, fixture.request_a);
	fixture.last_node_message.request_reports.push_back(ended_report(request_b));
	fixture.hear_last_node();
	CHECK(fixture.lane.run_number() == 3 && fixture.lane.log_progress().shared_through == 0);
	CHECK(fixture.storage.logs_dropped.empty() && fixture.storage.log_writes.size() == 3);
	// a ended: its log is dropped
	fixture.last_node_message.request_reports = { ended_report(fixture.request_a) };
	fixture.hear_last_node();
	CHECK(fixture.storage.logs_dropped == std::vector<LogId>{ fixture.log } &&
		!fixture.node.logs().find(fixture.log));
}

// A run with no KV cache replays the steps that its stage's log holds. Step 0's inputs are read from the storage and
// asked of nobody. The step is computed as it was the first time, and what it makes, already in the log, is not written
// again. Step 1 is not in the log, so its input is asked of stage 0. The lane of node 1 computed a's step 0, went to b,
// and has a again.
TEST(node_replays_the_logged_steps_in_a_run_without_a_kv_cache)
{
	AtStep0 fixture;
	const RequestId request_b{ 6, 1 };
	fixture.compute_step(33);
	fixture.finish_log_writes(fixture.storage.log_writes.size());
	CHECK(fixture.storage.log_writes.size() == 3 && fixture.storage.log_reads.empty());
	fixture.switch_to_request(short_request(request_b, 22));
	fixture.net.sent.clear();
	set_computed_request(fixture.last_node_message, fixture.request_a);
	fixture.last_node_message.request_reports.push_back(ended_report(request_b));
	fixture.hear_last_node();
	CHECK(fixture.lane.record().kv_cache_step == before_first_step &&
		fixture.storage.log_reads ==
			(LogValues{ { fixture.log, fixture.input }, { fixture.log, fixture.head_sum } }));
	CHECK(!fixture.net.asked_any(fixture.input) && !fixture.net.asked_any(fixture.head_sum) &&
		fixture.net.asked_any(stage_output_name(fixture.request_a, 0, 1)));
	CHECK(fixture.compute.jobs.size() == 1);
	fixture.finish_log_read(fixture.log, fixture.input, stage_output_bytes(11, 'a'));
	CHECK(fixture.compute.jobs.size() == 2 && fixture.lane.is_in_memory(fixture.input));
	const StepJob replayed = fixture.compute.jobs[1];
	CHECK(replayed.run.number == 3 && replayed.step == 0);
	CHECK(replayed.tokens == std::vector<int32_t>{ 11 } && replayed.hidden_state == Bytes(4, 'a'));
	fixture.finish_log_read(fixture.log, fixture.head_sum, Bytes(4, 's'));
	fixture.compute_step(33);
	CHECK(fixture.lane.record().kv_cache_step == 0 && fixture.lane.record().first_missing_token_step == 1);
	CHECK(fixture.lane.is_in_memory(token_name(fixture.request_a, 0)) &&
		!fixture.lane.is_in_memory(fixture.head_sum));
	CHECK(fixture.storage.log_writes.size() == 3 && fixture.storage.log_reads.size() == 2);
	CHECK(!fixture.net.asked_any(fixture.input) && !fixture.net.asked_any(fixture.head_sum));
}

// A step's values are in memory while the step runs, and only in its stage's log afterwards (Graph::belongs_in_memory).
// Node 6, on stage 2 of four, has made step 0 and loses its KV cache: it reads the step's input from its log again.
// Then node 2 says that it is on the same shard, so node 6 may leave, and moves to the vacant shard 0. Its memory holds
// nothing of stage 2, but it still gives stage 2's values from its log.
TEST(node_has_a_finished_steps_values_only_in_its_log)
{
	OneNode fixture({ .layout = make_block_layout(4, 1, 9, 1), .id = 6 });
	const RequestId request_a{ 5, 1 };
	const ValueName input = stage_output_name(request_a, 1, 0), output = stage_output_name(request_a, 2, 0);
	const LogId log{ .request = request_a, .stage = 2 };
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(input, stage_output_bytes(11, 'a'));
	CHECK(fixture.compute.jobs.size() == 1);
	fixture.finish_stage_output();
	CHECK(fixture.lane.is_in_memory(input) && fixture.lane.is_in_memory(output));
	fixture.finish_step();
	CHECK(!fixture.lane.is_in_memory(input) && !fixture.lane.is_in_memory(output) &&
		fixture.storage.log_reads.empty());
	CHECK(fixture.storage.log_writes == (LogValues{ { log, input }, { log, output } }));
	fixture.node.input(fixture.now, ComputeAnswer::kv_cache_lost(fixture.ticket()));
	CHECK(fixture.storage.log_reads == (LogValues{ { log, input } }));
	fixture.finish_log_read(log, input, stage_output_bytes(11, 'a'));
	CHECK(fixture.lane.is_in_memory(input) && !fixture.lane.is_in_memory(output));

	const NodeMessage shard_peer{ .node = 2,
		.shard = 2,
		.computed_request = request_a,
		.record = { .kv_cache_step = 0, .has_request = true } };
	fixture.hear(shard_peer);
	fixture.fail_nodes({ 0, 4, 5, 7 });
	fixture.hear(shard_peer);  // it leaves only on a word said after it was matched
	CHECK(fixture.node.current_shard() == 0 && fixture.node.counts().moves == 1);
	CHECK(!fixture.lane.is_in_memory(input) && !fixture.lane.is_in_memory(output));
	fixture.hear_asks({ Ask{ output } });
	CHECK(fixture.storage.log_reads.size() == 2 && fixture.storage.log_reads.back().name == output);
	// The roster entry of a node lists the former shards that the logs in its storage belong to, so that it is
	// asked for their values. It leaves out its home shard, for which it is asked anyway: that is shard 2 here.
	// The node of at_home starts on its home shard, 0, with three logs. A log with a shard's own partial sum of the
	// handoff counts for that shard, one without for the first shard of its stage. The log of its own stage counts
	// for none, as that stage's nodes are asked anyway.
	CHECK(fixture.node.membership().roster.find_entry(6)->former_shards.empty() &&
		fixture.node.membership().roster.find_entry(6)->shard == 0);
	OneNode at_home({
		.layout = make_block_layout(3, 2, 13, 1),
		.id = 6,
		.logs = {
			{ .id = { request_a, 0 }, .names = { stage_output_name(request_a, 0, 0) } },
			{ .id = { request_a, 1 }, .names = { stage_output_name(request_a, 0, 0), partial_sum_name(request_a, 3, handoff_allreduce, 0) } },
			{ .id = { request_a, 2 }, .names = { stage_output_name(request_a, 1, 0) } },
		},
	});
	at_home.hear_last_node();
	CHECK(at_home.node.membership().roster.find_entry(6) &&
		at_home.node.membership().roster.find_entry(6)->former_shards == (std::vector<int32_t>{ 3, 4 }));
}

// ---- a log backfilled from the nodes of its stage

// A node backfills its log from the nodes of its stage alone, with the values that all its shards take (shared_inputs).
// It asks for five steps at once, as many as its downlink takes uplinks, and for more only once these are written. If
// two nodes have a value, the one that is asked for fewer is asked. If they say later that their logs end sooner, as
// nodes whose storage was wiped do, the steps past that are asked for no more within a refresh interval. Node 2 is on
// shard 2 of two stages of two shards, its weights not loaded. Nodes 3 and 7 are on the other shard.
TEST(node_backfills_its_log_from_the_nodes_of_its_stage)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 2, .is_storage_empty = true });
	const RequestId request_a{ 9, 1 };
	const auto hear_log_through = [&](int node,
					      int32_t step) {  // a node of shard 3: its log goes through that step
		fixture.hear({ .node = node,
			.shard = 3,
			.computed_request = request_a,
			.record = record_logged_through(step) });
	};
	fixture.begin_request(Request{ .id = request_a, .n_gen = 12, .prompt = { 11 } });
	CHECK(fixture.node.current_shard() == 2 && fixture.lane.record().has_request &&
		fixture.lane.record().kv_cache_step == no_step);
	fixture.receive_range(weights_name(2, 0));
	hear_log_through(7, 9);
	for (int32_t step = 0; step < 5; step++)
		for (const ValueName &name : shared_inputs(request_a, step)) {
			CHECK(fixture.net.asked(7, name), name.str());
			for (int node : { 0, 1, 4, 5 })
				CHECK(!fixture.net.asked(node, name));
		}
	CHECK(!fixture.net.asked(7, stage_output_name(request_a, 0, 5)) && fixture.storage.log_writes.empty());
	for (int32_t step = 0; step < 5; step++)
		for (const ValueName &name : shared_inputs(request_a, step))
			fixture.receive_value(name, shared_input_bytes(name));
	CHECK(fixture.storage.log_writes.size() == 15 &&
		fixture.storage.log_writes.front().log == (LogId{ request_a, 1 }));
	fixture.tick();
	CHECK(!fixture.net.asked(
		7, stage_output_name(request_a, 0, 5)));  // the storage has not written the first five yet
	hear_log_through(3, 9);
	fixture.finish_log_writes(15);
	fixture.tick();
	std::map<int, int> asked_of;  // by node: how many values of the next five steps it is asked for
	for (int32_t step = 5; step < 10; step++)
		for (const ValueName &name : shared_inputs(request_a, step)) {
			const int node = fixture.net.asked(7, name) ? 7 : 3;
			const int other_node = 10 - node;
			asked_of[node]++;
			CHECK(fixture.net.asked(node, name) && !fixture.net.asked(other_node, name), name.str());
		}
	CHECK(asked_of[3] + asked_of[7] == 15 && std::abs(asked_of[3] - asked_of[7]) == 1);
	CHECK(!fixture.net.asked_any(stage_output_name(request_a, 0, 10)) &&
		fixture.lane.record().kv_cache_step == no_step);

	hear_log_through(7, 6);
	hear_log_through(3, 6);
	const auto is_step_asked = [&](int32_t step) {
		return fixture.net.asked_any(stage_output_name(request_a, 0, step));
	};
	for (int k = 0; k < 8; k++)  // what they said before counts until the next refresh interval
		fixture.tick();
	CHECK(is_step_asked(8));
	const auto hear_both_for = [&](double ms) {  // both keep answering, and say nothing new
		for (const uint64_t until = fixture.now + ms_to_ns(ms); fixture.now < until;) {
			fixture.tick();
			hear_log_through(7, 6);
			hear_log_through(3, 6);
		}
	};
	hear_both_for(fixture.settings.refresh_interval_ms);
	fixture.net.sent.clear();
	hear_both_for(4 * fixture.settings.retry_interval_ms);
	CHECK(is_step_asked(5) && is_step_asked(6) && !is_step_asked(7) && !is_step_asked(8));
}

// The logs share one limit on what waits for the storage. Node 2 goes to another request while five steps of the last
// one are not written. It asks for none of the new one's log, for one step of it once one of the five is written, and
// for five once all are.
TEST(node_backfills_no_more_steps_than_its_storage_can_take)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 2, .is_storage_empty = true });
	fixture.receive_range(weights_name(2, 0));
	const RequestId request_a{ 9, 2 }, request_b{ 10, 1 };
	// Node 7, on shard 3, says that its log of the request goes through step 9.
	const auto begin = [&](const RequestId &request) {
		fixture.begin_request(Request{ .id = request, .n_gen = 12, .prompt = { 11 } });
		fixture.hear(
			{ .node = 7, .shard = 3, .computed_request = request, .record = record_logged_through(9) });
	};
	// How many steps of the request's log are asked for.
	const auto steps_asked = [&](const RequestId &request) {
		int steps = 0;
		for (int32_t step = 0; step < 10; step++)
			steps += fixture.net.asked(7, stage_output_name(request, 0, step));
		return steps;
	};
	const auto finish_step_writes = [&](int32_t step) {
		for (const ValueName &name : shared_inputs(request_a, step))
			fixture.node.input(fixture.now, StorageAnswer::log_written(LogId{ request_a, 1 }, name));
		fixture.tick();
	};
	begin(request_a);
	CHECK(steps_asked(request_a) == 5);
	for (int32_t step = 0; step < 5; step++)
		for (const ValueName &name : shared_inputs(request_a, step))
			fixture.receive_value(name, shared_input_bytes(name));
	CHECK(fixture.node.logs().count_unwritten_steps() == 5);
	begin(request_b);
	CHECK(steps_asked(request_b) == 0, std::format("{} steps", steps_asked(request_b)));
	finish_step_writes(0);
	CHECK(steps_asked(request_b) == 1, std::format("{} steps", steps_asked(request_b)));
	for (int32_t step = 1; step < 5; step++)
		finish_step_writes(step);
	CHECK(steps_asked(request_b) == 5 && fixture.node.logs().count_unwritten_steps() == 0,
		std::format("{} steps", steps_asked(request_b)));
}

// What no step waits for comes from at most five nodes at once: the weights of its own shard first, then its log, then
// extra copies. Node 2 is alone on its shard, with nothing in its storage. The one node that holds its shard's weights
// takes one of the five places, so the log is asked for four steps ahead, even while two ranges that came wait to be
// written. Once its weights are stored it asks for five steps, and for no range of the other shard it is to hold until
// its log is full.
TEST(node_backfills_its_log_with_the_provider_slots_its_weights_leave)
{
	OneNode fixture({
		.layout = make_block_layout(2, 2, 9, 2),
		.id = 2,
		.settings = { .range_kb = 1 },
		.is_storage_empty = true,
		.shard_bytes = 4 * 1024,
	});
	const RequestId request_a{ 9, 1 };
	const int own = 2, other = 3;  // the shards its storage is to hold
	CHECK(fixture.layout.assigned_shards_by_node[2] == (std::set<int>{ own, other }));
	fixture.fail_nodes({ 6 });
	fixture.begin_request(Request{ .id = request_a, .n_gen = 12, .prompt = { 11 } });
	// Node 7 is on shard 3, stores the weights of both shards, and says that its log goes through step 9.
	const auto hear_stage_peer = [&] {
		fixture.hear(
			{ .node = 7, .shard = 3, .computed_request = request_a, .record = record_logged_through(9) });
	};
	// How many ranges of that shard, and how many steps of its log, it asks anyone for now.
	const auto check_asked = [&](int32_t shard, size_t ranges, size_t steps) {
		fixture.net.sent.clear();
		for (int k = 0; k < 8; k++) {
			fixture.tick();
			hear_stage_peer();
		}
		std::set<ValueName> ranges_asked, steps_asked;
		for (const Sent &datagram : fixture.net.sent)
			for (const Ask &ask : datagram.asks)
				if (ask.name.kind == ValueKind::stage_output)
					steps_asked.insert(ask.name);
				else if (ask.name.kind == ValueKind::weights && ask.name.shard() == shard)
					ranges_asked.insert(ask.name);
		CHECK(ranges_asked.size() == ranges && steps_asked.size() == steps,
			std::format("{} ranges, {} steps", ranges_asked.size(), steps_asked.size()));
	};
	const auto receive_range = [&](int32_t range) {  // a range of its own shard's weights, in two pieces
		const Bytes bytes(1024, 'w');
		fixture.receive_value(make_piece(weights_name(own, range), bytes, 0));
		fixture.receive_value(make_piece(weights_name(own, range), bytes, piece_bytes));
	};
	hear_stage_peer();
	check_asked(own, 2, 4);
	receive_range(0);
	receive_range(1);
	check_asked(own, 1, 4);
	for (int32_t range = 0; range < 4; range++) {
		receive_range(range);
		fixture.node.input(fixture.now, StorageAnswer::range_written(weights_name(own, range)));
	}
	fixture.finish_load();
	CHECK(fixture.node.node_record().is_loaded);
	check_asked(own, 0, 5);
	check_asked(other, 0, 5);
	for (int32_t step = 0; step < 10; step++) {
		for (const ValueName &name : shared_inputs(request_a, step))
			fixture.receive_value(name, shared_input_bytes(name));
		fixture.finish_writes();
		fixture.tick();
	}
	check_asked(other, 2, 0);
}

// ---- what its logs hold, given to those who ask

// A value that is only in the log is read from the storage once for all who ask meanwhile. It then stays in memory
// until a lost piece of it can no longer be asked for again. While the step runs it is given from memory. An ask that
// wants it only if it is held (Ask::only_if_held) is served too, since a value in the log is held. If it cannot be
// read, the storage is wiped and the process restarted; but not if the request has ended and its log is dropped.
TEST(node_reads_a_logged_value_once_for_all_who_ask)
{
	AtStep0 fixture;
	const RequestId request_b{ 6, 1 };
	const auto sent_count = [&](const ValueName &name) {
		return fixture.net.count_pieces(fixture.last_node, name);
	};
	const auto ask = [&](const ValueName &name) { fixture.hear_asks({ Ask{ name } }); };
	fixture.finish_stage_output();
	ask(fixture.output);
	CHECK(fixture.lane.is_in_memory(fixture.input) && fixture.lane.is_in_memory(fixture.head_sum) &&
		fixture.lane.is_in_memory(fixture.output));
	CHECK(sent_count(fixture.output) == 1 && fixture.storage.log_reads.empty());
	fixture.finish_step(33);
	CHECK(!fixture.lane.is_in_memory(fixture.input) && !fixture.lane.is_in_memory(fixture.head_sum) &&
		!fixture.lane.is_in_memory(fixture.output));
	CHECK(fixture.node.logs().find(fixture.log)->contains(fixture.output) &&
		fixture.lane.record().log_progress.shared_through == 0);
	fixture.finish_log_writes(fixture.storage.log_writes.size());
	// the lane computes b; a's log stays
	fixture.switch_to_request(short_request(request_b, 22));
	CHECK(!fixture.lane.is_in_memory(fixture.input) && fixture.node.logs().find(fixture.log) &&
		fixture.node.logs().find(fixture.log)->contains(fixture.input));
	ask(fixture.input);
	ask(fixture.input);
	CHECK(fixture.storage.log_reads == (LogValues{ { fixture.log, fixture.input } }) &&
		sent_count(fixture.input) == 0);
	fixture.finish_log_read(fixture.log, fixture.input, stage_output_bytes(11, 'a'));
	CHECK(sent_count(fixture.input) == 1);
	ask(fixture.input);  // not given: the ask crossed the value on its way
	CHECK(sent_count(fixture.input) == 1);
	fixture.now += ms_to_ns(2 * fixture.settings.retry_interval_ms - 5);
	// An ask so much later means that the value was lost. It is still in memory, and is given with no read.
	ask(fixture.input);
	CHECK(sent_count(fixture.input) == 2 && fixture.storage.log_reads.size() == 1 &&
		fixture.node.memory_bytes() > 0);
	const uint64_t memory_before = fixture.node.memory_bytes();
	fixture.advance(ms_to_ns(2 * fixture.settings.retry_interval_ms));
	CHECK(fixture.node.memory_bytes() == memory_before);
	fixture.advance(
		ms_to_ns(2 * fixture.settings.tick_ms));  // long enough after its last piece left, it is dropped
	CHECK(fixture.node.memory_bytes() < memory_before);
	ask(fixture.input);  // read again
	CHECK(fixture.storage.log_reads.size() == 2 && sent_count(fixture.input) == 2);
	fixture.finish_log_read(fixture.log, fixture.input, stage_output_bytes(11, 'a'));
	CHECK(sent_count(fixture.input) == 3);
	// asked for only if it is held
	fixture.hear_asks({ Ask{ .name = fixture.head_sum, .only_if_held = true } });
	CHECK(fixture.storage.log_reads.size() == 3 && fixture.storage.log_reads.back().name == fixture.head_sum &&
		sent_count(fixture.head_sum) == 0);
	fixture.finish_log_read(fixture.log, fixture.head_sum, Bytes(4, 's'));
	CHECK(sent_count(fixture.head_sum) == 1);
	// a value in the log that cannot be read
	fixture.now += ms_to_ns(100);
	ask(fixture.output);
	CHECK(fixture.storage.log_reads.size() == 4 && fixture.storage.log_reads.back().name == fixture.output &&
		fixture.storage.restarts == 0);
	fixture.fail_log_read(fixture.log, fixture.output);
	CHECK(sent_count(fixture.output) == 1);
	CHECK(fixture.storage.restarts == 1);
	// a ends while a value of its log is read: the read finds no log, and that is no fault
	ask(fixture.output);
	CHECK(fixture.storage.log_reads.size() == 5 && fixture.storage.log_reads.back().name == fixture.output);
	fixture.last_node_message.request_reports = { ended_report(fixture.request_a) };
	fixture.hear_last_node();
	CHECK(!fixture.node.logs().find(fixture.log));
	fixture.fail_log_read(fixture.log, fixture.output);
	CHECK(fixture.storage.restarts == 1);
}

// A node that lacks pieces here and there of a value asks for each stretch of them in one datagram. All of them are
// given once the value is read from the log. What it asked for before is not, as the later asks replace it.
TEST(node_sends_every_range_asked_for_of_a_logged_value)
{
	AtStep0 fixture;
	fixture.finish_stage_output(Bytes(5 * piece_bytes, 'h'));
	fixture.finish_step(33);
	fixture.finish_log_writes(fixture.storage.log_writes.size());
	const auto sent_pieces = [&] {  // the pieces given
		std::vector<uint32_t> pieces;
		for (const Sent &datagram : fixture.net.sent)
			if (datagram.to == fixture.last_node && datagram.carries(fixture.output))
				pieces.push_back(datagram.piece->offset / piece_bytes);
		std::sort(pieces.begin(), pieces.end());
		return pieces;
	};
	CHECK(!fixture.lane.is_in_memory(fixture.output) && sent_pieces().empty());
	const auto ask = [&](const std::vector<uint32_t> &pieces) {
		std::vector<Ask> asks;
		for (uint32_t piece : pieces)
			asks.push_back(
				Ask{ .name = fixture.output, .offset = piece * piece_bytes, .length = piece_bytes });
		fixture.now += ms_to_ns(1);
		fixture.hear_asks(asks);
	};
	ask({ 1 });
	ask({ 0, 2, 4 });
	CHECK(fixture.storage.log_reads.size() == 1 && sent_pieces().empty());
	fixture.finish_log_read(fixture.log, fixture.output, Bytes(8 + 5 * piece_bytes, 'h'));
	CHECK(sent_pieces() == (std::vector<uint32_t>{ 0, 2, 4 }));
}

// A value in its logs is given whatever has become of the request here. Stage 0's output is in the logs of both stages,
// as the node took it on stage 1 and made it on stage 0. It is read from one of them, once, and given to each node that
// asked. If the storage cannot read it, the other log is not tried, because the whole storage is wiped. A value that is
// not written yet can be asked for all the same. If the request ends while a value is read, those who wait for it are
// told at once, and what was read is given to nobody and dropped.
TEST(node_provides_logged_values_of_a_request_it_no_longer_computes)
{
	const RequestId request_a{ 5, 2 }, request_b{ 6, 1 };
	const ValueName input = stage_output_name(request_a, 0, 0),
			head_sum = sum_name(request_a, 1, head_allreduce, 0);
	const auto hear_ask = [&](OneNode &fixture, int node) {  // the given node asks for stage 0's output
		fixture.hear({ .node = node,
			.shard = node % 2,
			.is_loaded = false,
			.asks = { Ask{ input } },
			.echo = Stamp{} });
	};
	for (const bool can_read : { true, false }) {
		const LogId of_stage_0{ request_a, 0 }, of_stage_1{ request_a, 1 };
		OneNode fixture({ .logs = { { .id = of_stage_0, .names = { input } },
					  { .id = of_stage_1, .names = { input, head_sum } } } });
		CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 1);
		hear_ask(fixture, 0);
		hear_ask(fixture, 2);
		// (The node goes on with the request, which it knows from its storage alone.)
		CHECK(fixture.storage.header_reads == std::vector<ValueName>{ request_name(request_a) });
		CHECK(fixture.storage.log_reads == (LogValues{ { of_stage_0, input } }));
		if (can_read)
			fixture.finish_log_read(of_stage_0, input, stage_output_bytes(11, 'a'));
		else
			fixture.fail_log_read(of_stage_0, input);
		CHECK(fixture.net.count_pieces(0, input) == can_read && fixture.net.count_pieces(2, input) == can_read);
		CHECK(fixture.storage.log_reads.size() == 1 && fixture.storage.restarts == !can_read);
	}
	// not written yet, and the lane computes b
	OneNode fixture;
	const LogId log{ request_a, 1 };
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(input, stage_output_bytes(11, 'a'));
	fixture.begin_request(short_request(request_b, 22));
	CHECK(!fixture.lane.is_in_memory(input) && fixture.node.logs().find(log) &&
		fixture.node.logs().find(log)->is_unwritten(input));
	hear_ask(fixture, 0);
	CHECK(fixture.storage.log_reads == (LogValues{ { log, input } }));
	// a ends meanwhile
	fixture.net.sent.clear();
	fixture.last_node_message.request_reports = { ended_report(request_a) };
	fixture.hear_last_node();
	CHECK(!fixture.node.logs().find(log));
	CHECK(std::any_of(fixture.net.sent.begin(), fixture.net.sent.end(),
		[](const Sent &datagram) { return datagram.to == 0; }));
	fixture.finish_log_read(log, input, stage_output_bytes(11, 'a'));
	CHECK(fixture.net.count_pieces(0, input) == 0 && fixture.storage.restarts == 0);
	const uint64_t memory_before = fixture.node.memory_bytes();
	fixture.advance(ms_to_ns(2 * fixture.settings.tick_ms));
	CHECK(fixture.node.memory_bytes() < memory_before);
}

// An ask is judged by when it came, not by when it is answered. An ask that crossed the value on its way does not have
// it sent twice, though the value is read from the log and answered long after. An ask that comes later does, since
// what was sent was lost.
TEST(node_judges_an_ask_by_when_it_arrived)
{
	AtStep0 fixture;
	fixture.finish_stage_output();
	fixture.hear_asks({ Ask{ fixture.output } });
	CHECK(fixture.net.count_pieces(fixture.output) == 1);
	fixture.finish_step(33);
	fixture.hear_asks({ Ask{ fixture.output } });
	CHECK(fixture.net.count_pieces(fixture.output) == 1 &&
		fixture.storage.log_reads == (LogValues{ { fixture.log, fixture.output } }));
	fixture.now += ms_to_ns(3 * fixture.settings.retry_interval_ms);  // the ask has not expired yet
	fixture.finish_log_read(fixture.log, fixture.output, Bytes(4, 'h'));
	CHECK(fixture.net.count_pieces(fixture.output) == 1);
	fixture.hear_asks({ Ask{ fixture.output } });
	CHECK(fixture.net.count_pieces(fixture.output) == 2 && fixture.storage.log_reads.size() == 1);
}

// A node answers each value it is asked for in the datagram that answers the ask (Answer). The value is held, with
// nothing queued before it. Or it is held in the log and still to be read. Or it is not held and the ask is kept, for a
// later step of the request it computes. Or it is not held, for a request that neither its lane nor its logs know.
TEST(node_answers_whether_it_holds_a_value_or_keeps_the_ask)
{
	AtStep0 fixture;
	const RequestId request_b{ 6, 1 };
	const ValueName later = stage_output_name(fixture.request_a, 1, 5),
			other = stage_output_name(RequestId{ 7, 1 }, 1, 0);
	using Answers = std::vector<Answer>;
	// What it answers the last node, which asks for these.
	const auto ask_for = [&](const std::vector<ValueName> &names) {
		std::vector<Ask> asks;
		for (const ValueName &name : names)
			asks.push_back(Ask{ name });
		fixture.net.sent.clear();
		fixture.last_node_message.wants_answer = true;
		fixture.hear_asks(asks);
		fixture.last_node_message.wants_answer = false;
		return fixture.net.answers_to(fixture.last_node);
	};
	fixture.finish_stage_output();
	CHECK(ask_for({ fixture.output, later, other }) ==
		(Answers{ held_answer(fixture.output), kept_answer(later), Answer{ other } }));
	CHECK(ask_for({}).empty());
	// The step is done and the lane computes b: a's values are only in its log.
	fixture.finish_step(33);
	fixture.finish_log_writes(fixture.storage.log_writes.size());
	fixture.switch_to_request(short_request(request_b, 22));
	CHECK(!fixture.lane.is_in_memory(fixture.input) && fixture.node.logs().find(fixture.log) &&
		fixture.node.logs().find(fixture.log)->contains(fixture.input));
	CHECK(ask_for({ fixture.input }) ==
		(Answers{ { .name = fixture.input, .is_held = true, .is_reading = true } }));
	CHECK(fixture.storage.log_reads.size() == 1);
	fixture.finish_log_read(fixture.log, fixture.input, stage_output_bytes(11, 'a'));
	CHECK(ask_for({ fixture.input, other }) == (Answers{ held_answer(fixture.input), Answer{ other } }));
}

// A node reads three values of its logs at a time, the first asked for first, and tells those who ask that it is
// reading. So what it holds in memory for others does not grow with their number. Three nodes ask for the same three
// values, and one of them for a fourth. Each value is read once and given to every node that asked for it.
TEST(node_reads_three_logged_values_at_a_time)
{
	OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1) });
	const RequestId request_a{ 9, 2 }, request_b{ 10, 1 };
	const LogId log{ request_a, 1 };
	std::vector<ValueName> logged_values;
	for (int32_t step = 0; step < 4; step++)
		logged_values.push_back(stage_output_name(request_a, 0, step));
	fixture.begin_request(Request{ .id = request_a, .n_gen = 8, .prompt = { 11 } });
	for (int32_t step = 0; step < 4; step++) {
		// With the token that the step before gave.
		fixture.receive_value(logged_values[(size_t)step], stage_output_bytes(step == 0 ? 11 : 32 + step, 'a'));
		CHECK(fixture.compute.jobs.size() == (size_t)step + 1);
		fixture.receive_value(sum_name(request_a, 1, head_allreduce, step), Bytes(4, 's'));
		fixture.compute_step(33 + step);
		fixture.finish_writes();
	}
	fixture.switch_to_request(short_request(request_b, 22));
	for (const ValueName &name : logged_values)
		CHECK(!fixture.lane.is_in_memory(name) && fixture.node.logs().find(log)->contains(name));

	// The given node asks for these. Returns what it is answered at once.
	const auto hear_ask = [&](int node, const std::vector<ValueName> &names) {
		std::vector<Ask> asked;
		for (const ValueName &name : names)
			asked.push_back(Ask{ name });
		fixture.net.sent.clear();
		fixture.hear({ .node = node,
				     .shard = node % 2,
				     .is_loaded = false,
				     .asks = asked,
				     .wants_answer = true,
				     .echo = Stamp{} },
			1000);
		return fixture.net.answers_to(node);
	};
	const std::vector<ValueName> three{ logged_values[2], logged_values[0], logged_values[1] };
	for (int node : { 3, 5, 7 }) {
		const std::vector<Answer> answers = hear_ask(node, three);
		CHECK(answers.size() == 3);
		for (size_t index = 0; index < 3; index++)
			CHECK(answers[index] == (Answer{ .name = three[index], .is_held = true, .is_reading = true }));
	}
	CHECK(hear_ask(7, { logged_values[3] }).size() == 1);
	CHECK(fixture.storage.log_reads ==
		(LogValues{ { log, logged_values[2] }, { log, logged_values[0] }, { log, logged_values[1] } }));
	fixture.net.sent.clear();
	for (size_t k = 0; k < fixture.storage.log_reads.size() && k < 10; k++)
		fixture.finish_log_read(log, fixture.storage.log_reads[k].name, stage_output_bytes(11, 'a'));
	CHECK(fixture.storage.log_reads ==
		(LogValues{ { log, logged_values[2] }, { log, logged_values[0] }, { log, logged_values[1] },
			{ log, logged_values[3] } }));
	std::map<ValueName, std::vector<int>> sent_to;
	for (const Sent &datagram : fixture.net.sent)
		if (datagram.piece && !datagram.piece->parity_count)
			sent_to[datagram.piece->name].push_back(datagram.to);
	for (const ValueName &name : three)
		CHECK(sent_to[name] == (std::vector<int>{ 3, 5, 7 }));
	CHECK(sent_to[logged_values[3]] == std::vector<int>{ 7 });
}

// ---- its request headers

// The tokens that a header lacks are asked of a node that says it has more of them, of that node alone, as background
// priority, and only so many at once. Once every token is in the storage, the run ends and the request's logs are
// dropped, though nobody said that the request ended. The node still reports the tokens, and gives them from its
// storage. Node 1 is on the last stage, where no step takes a token.
TEST(node_fetches_the_tokens_missing_from_a_request_header)
{
	const RequestId request_a{ 5, 1 };
	const LogId log{ request_a, 1 };
	const int32_t token_total = 40;  // a prompt of one step
	OneNode fixture;
	fixture.begin_request(Request{ .id = request_a, .n_gen = token_total, .prompt = { 11 } });
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	fixture.finish_writes();
	CHECK(fixture.lane.run_number() == 1 && fixture.lane.record().first_missing_token_step == 0 &&
		fixture.node.logs().find(log));

	NodeMessage message{ .node = 3,
		.shard = 1,
		.is_loaded = false,
		.computed_request = request_a,
		.record = { .has_request = true } };
	const auto hear_token_count = [&](int32_t tokens) {
		message.request_reports = { { request_a, tokens } };
		fixture.net.sent.clear();
		fixture.hear(message);
	};
	const auto token = [&](int32_t step) {
		Bytes bytes;
		append_int(bytes, 100 + step);
		return make_piece(token_name(request_a, step), bytes, 0);
	};
	const auto receive_token = [&](int32_t token_count,
					   int32_t step) {  // it says how many it has, and gives the token of that step
		hear_token_count(token_count);
		fixture.receive_piece(message.node, token(step));
	};
	// The tokens asked for since. They are all asked of the other node, and as background.
	const auto asked = [&] {
		std::set<int32_t> steps;
		for (const Sent &datagram : fixture.net.sent)
			for (const Ask &ask : datagram.asks)
				if (ask.name.kind == ValueKind::token) {
					CHECK(datagram.to == message.node && ask.priority == Priority::background);
					steps.insert(ask.name.step);
				}
		return steps;
	};
	const std::set<int32_t> last_five{ 35, 36, 37, 38, 39 };
	hear_token_count(token_total - 5);
	CHECK(asked().size() == (size_t)max_header_names && *asked().rbegin() == max_header_names - 1);
	for (int32_t step = 0; step < token_total - 5; step++)
		receive_token(token_total - 5, step);
	CHECK(fixture.lane.record().first_missing_token_step == token_total - 5 && fixture.lane.run_number() == 1);
	hear_token_count(token_total);
	CHECK(asked() == last_five);
	// Node 3 gives none of them. Node 2 says that it has as many, and is asked a retry interval later.
	message.node = 2;
	hear_token_count(token_total);
	CHECK(asked().empty());
	fixture.now += fixture.retry_interval();
	hear_token_count(token_total);
	CHECK(asked() == last_five);
	for (int32_t step = token_total - 5; step < token_total; step++)
		receive_token(token_total, step);
	CHECK(fixture.lane.record().first_missing_token_step == token_total && fixture.lane.run_number() == 1 &&
		fixture.storage.logs_dropped.empty());
	fixture.finish_writes();
	CHECK(!fixture.lane.request() && fixture.lane.run_number() == 0);
	// Every token is written.
	CHECK(fixture.node.request_headers().is_in_storage(request_name(request_a)) &&
		!fixture.node.request_headers().is_unfinished(request_a));
	CHECK(fixture.compute.ended_runs == std::vector<uint32_t>{ 1 });
	CHECK(fixture.storage.logs_dropped == std::vector<LogId>{ log } && !fixture.node.logs().find(log));
	CHECK(fixture.node.request_headers().consecutive_token_count(request_a) == token_total &&
		fixture.lane.record() == LaneRecord{});
	// Asked for a token, it reads it from its storage and gives it.
	const ValueName asked_token = token_name(request_a, 7);
	message.asks = { Ask{ asked_token } };
	hear_token_count(0);
	CHECK(fixture.storage.header_reads.back() == asked_token);
	fixture.net.sent.clear();
	fixture.finish_log_read(header_log_id(request_a), asked_token, token(7).bytes);
	CHECK(fixture.net.count_pieces(2, asked_token) >= 1);
}
