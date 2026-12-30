// Tests of one node (protocol/node/node.h): which request its lane computes, when a step begins, when the node goes to
// another shard, and the partial sums that it produces for the head.
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "protocol/node/node.h"
#include "tests/check.h"
#include "tests/protocol/node/harness.h"
#include "tests/protocol/times.h"

using namespace node_tests;

TEST(node_state_and_its_events_follow_a_pull_a_load_and_a_request)
{
	OneNode fixture({ .is_storage_empty = true });
	NodeState before;
	NodeState state = fixture.node.state();
	const auto events_since = [&] {  // since the state looked at last
		before = state;
		state = fixture.node.state();
		return events_between(before, state);
	};
	using Events = std::vector<NodeEvent>;
	const NodeEvent assigned{ "assigned", { { "shard", 1 }, { "was", -1 } } };
	const NodeEvent pulls{ "pulled", { { "shard", 1 }, { "done", 0 }, { "of", 1 } } };
	const NodeEvent pulled{ "pulled", { { "shard", 1 }, { "done", 1 }, { "of", 1 } } };
	const NodeEvent storage{ "storage",
		{ { "shards", std::vector<int32_t>{ 1 } }, { "tables", std::vector<int32_t>{} } } };
	const NodeEvent ready{ "ready", { { "shard", 1 } } };
	const NodeEvent request_started{ "request_started", { { "requester", 5 }, { "request", 2 } } };

	CHECK(state.shard == 1 && !state.is_loaded && state.stored_shards.empty() && !state.request &&
		state.kv_cache_version == 0);
	CHECK(state.pull == (NodeState::PullState{ .shard = 1, .written_count = 0, .range_count = 1 }));
	CHECK(events_between(before, state) == (Events{ assigned, pulls }));

	fixture.receive_range(weights_name(1, 0));
	CHECK(events_since() == (Events{ pulled, storage }));
	CHECK(state.stored_shards == std::vector<int32_t>{ 1 } && !state.pull && !state.is_loaded);

	fixture.finish_load();
	CHECK(events_since() == Events{ ready });
	CHECK(state.is_loaded);

	const RequestId request_a{ 5, 2 };
	fixture.begin_request(short_request(request_a));
	CHECK(events_since() == Events{ request_started });
	CHECK(state.request == request_a && state.kv_cache_version != 0 && state.lane_record == fixture.lane.record() &&
		state.lane_record.kv_cache_step == before_first_step);
}

TEST(node_computes_the_first_request_in_order)
{
	OneNode fixture;
	const RequestId request_a{ 5, 2 }, request_b{ 6, 1 };
	const Request full_request_a = short_request(request_a, 11), full_request_b = short_request(request_b, 22);
	// The last node reports request a and says that it has it. The node asks it for the request itself, and
	// computes nothing before that comes.
	set_computed_request(fixture.last_node_message, request_a);
	fixture.hear_last_node();
	CHECK(!fixture.lane.request() && fixture.lane.run_number() == 0 &&
		fixture.network.asked(4, request_name(request_a)));
	// a request that nobody reported is not wanted
	fixture.receive_value(request_name(request_b), encode_request(full_request_b));
	CHECK(fixture.unused_pieces() == 1 && !fixture.lane.request());
	fixture.receive_value(request_name(request_a), encode_request(full_request_a));
	CHECK(fixture.unused_pieces() == 1 && !fixture.lane.request());  // not before its mark is written
	fixture.finish_mark_writes();
	fixture.finish_header_reads();
	CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 1);
	CHECK(fixture.lane.record().has_request && fixture.lane.record().kv_cache_step == before_first_step);
	// Step 0's input: b's value for the same step is not a's.
	fixture.receive_value(stage_output_name(request_b, 0, 0), stage_output_bytes(22, 'b'));
	CHECK(fixture.unused_pieces() == 2 && fixture.compute.jobs.empty());
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	CHECK(fixture.compute.jobs.size() == 1);
	const StepJob job = fixture.compute.jobs[0];
	CHECK(job.run.number == 1 && job.run.request == request_a && job.step == 0);
	CHECK(job.tokens == std::vector<int32_t>{ 11 } && job.hidden_state == Bytes(4, 'a'));
	// The step ends with the head's all-reduce, even with one shard a stage. Stage 0's partial sum is asked for
	// while the step runs. While that is on its way, nobody is asked for the sum.
	CHECK(fixture.network.asked(0, partial_sum_name(request_a, 0, head_allreduce, 0)) &&
		!fixture.network.asked(3, sum_name(request_a, 1, head_allreduce, 0)));

	// Request b goes before a. The node has finished no step of a, so it switches at once, to a new run from the
	// start.
	set_computed_request(fixture.last_node_message, request_b);
	fixture.hear_last_node();
	CHECK(fixture.lane.request() == request_a &&
		fixture.lane.run_number() == 1);  // the request itself is still to come
	fixture.receive_request(full_request_b);
	CHECK(fixture.lane.request() == request_b && fixture.lane.run_number() == 2 &&
		fixture.compute.ended_runs == std::vector<uint32_t>{ 1 });
	CHECK(fixture.lane.record().first_missing_token_step == 0 &&
		fixture.lane.record().log_progress == LogProgress{});
	// Step 0's input is asked at once of node 0, the counterpart on stage 0. Node 0 stays silent for a retry
	// interval, so the next candidate, node 2, is asked. Node 4 gets a datagram with no ask for a value: it was
	// heard since it left one unanswered, so it is asked again a retry interval after that.
	const ValueName input = stage_output_name(request_b, 0, 0);
	CHECK(fixture.lane.record().kv_cache_step == before_first_step);
	CHECK(fixture.network.asked(4, request_name(request_b)));
	CHECK(fixture.network.asked(0, input) && !fixture.network.asked(2, input) && !fixture.network.asked(4, input));
	const size_t sent = fixture.network.sent.size();
	fixture.advance(fixture.retry_interval());
	size_t asking_for_values = 0;
	for (size_t k = sent; k < fixture.network.sent.size(); k++)
		asking_for_values += !fixture.network.sent[k].asks.empty();
	CHECK(asking_for_values == 1 && fixture.network.asked(2, input) && !fixture.network.asked(4, input));

	// What comes late of a: the value of the same name but for the request, and the answer of the compute side.
	const uint64_t unused = fixture.unused_pieces();
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	fixture.finish_step(44);
	CHECK(fixture.unused_pieces() == unused + 1 && fixture.compute.jobs.size() == 1);
	CHECK(!fixture.lane.is_in_memory(token_name(request_b, 0)) &&
		fixture.lane.record().first_missing_token_step == 0 &&
		fixture.lane.record().kv_cache_step == before_first_step);
	// a is reported again by a node that has not heard of b: b stays
	set_computed_request(fixture.last_node_message, request_a);
	fixture.hear_last_node();
	CHECK(fixture.lane.request() == request_b && fixture.lane.run_number() == 2);
	// b ended: the node goes back to a. It does not begin b again, whoever still computes it.
	fixture.last_node_message.request_reports = { ended_report(request_b) };
	fixture.hear_last_node();
	CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 3 &&
		fixture.compute.ended_runs == (std::vector<uint32_t>{ 1, 2 }));
	set_computed_request(fixture.last_node_message, request_b);
	fixture.hear_last_node();
	CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 3);
	// a ended too: it computes nothing, and nothing of either is kept
	fixture.last_node_message.request_reports = { ended_report(request_a) };
	fixture.hear_last_node();
	CHECK(!fixture.lane.request() && fixture.lane.run_number() == 0 && fixture.node.held_bytes().values() == 0);
	CHECK(fixture.compute.ended_runs == (std::vector<uint32_t>{ 1, 2, 3 }));
}

// ---- when it goes from one request to another

// The node has a KV cache of the later request, so it computes on for a failure timeout. If a live node says in that
// time that it has every token of the new request, the node stays. The word of a failed node, which echoes nothing,
// does not count.
TEST(node_switches_to_an_earlier_request_after_a_failure_timeout)
{
	const RequestId request_a{ 5, 2 }, request_b{ 6, 1 };
	enum class HasEveryToken { no_node, a_live_node, a_failed_node };
	for (const HasEveryToken who_has_every_token :
		{ HasEveryToken::no_node, HasEveryToken::a_live_node, HasEveryToken::a_failed_node }) {
		OneNode fixture;
		fixture.begin_request(short_request(request_a));
		fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
		fixture.finish_step(33);
		CHECK(fixture.lane.record().kv_cache_step == 0);
		if (who_has_every_token == HasEveryToken::a_failed_node)
			fixture.fail_nodes({ 3 });
		CHECK(fixture.node.membership().liveness().is_failed(3, at(fixture.now)) ==
			(who_has_every_token == HasEveryToken::a_failed_node));
		fixture.begin_request(short_request(request_b, 22));
		const uint64_t came_at = fixture.now;
		CHECK(fixture.lane.request() == request_a && fixture.node.request_headers().queued().size() == 2);
		if (who_has_every_token != HasEveryToken::no_node) {
			fixture.hear({ .node = 3,
					     .shard = 1,
					     .is_loaded = false,
					     .request_reports = { { request_b, 4 } },
					     .echo = Stamp{} },
				0);
			CHECK(fixture.lane.request() == request_a);
		}
		// (The last node keeps speaking: a node that hears nobody takes nobody as failed.)
		while (at(fixture.now) + 2 * fixture.node.tick_interval() <
			at(came_at) + fixture.node.env.timing.failure_timeout) {
			fixture.tick();
			fixture.last_node_message.echo =
				Stamp{ fixture.node.membership().peer_records().incarnation(), at(fixture.now) };
			fixture.hear_last_node();
		}
		fixture.node.input(at(fixture.now = came_at + fixture.node.env.timing.failure_timeout.ns() - 1),
			WakeupInput::tick);
		CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 1 &&
			fixture.lane.record().kv_cache_step == 0);
		fixture.advance(1);
		CHECK(fixture.lane.request() ==
			(who_has_every_token == HasEveryToken::a_live_node ? request_a : request_b));
	}
}

// Node 3, which failed, says that it has every token of the request, but echoes nothing: it sends, and hears nobody. So
// it is still failed, and the request is computed on. Its first word that echoes this node counts.
TEST(node_ignores_what_a_failed_node_says_of_requests_until_it_echoes)
{
	OneNode fixture;
	const RequestId request_a{ 5, 1 }, request_b{ 6, 1 };
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	fixture.finish_step(33);
	fixture.begin_request(short_request(request_b, 22));
	fixture.fail_nodes({ 3 });
	fixture.hear({ .node = 3,
		.shard = 1,
		.is_loaded = false,
		.request_reports = { { request_a, 4 } },
		.echo = Stamp{} });
	CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 1 &&
		fixture.lane.record().kv_cache_step == 0 && fixture.compute.dropped_kv_caches.empty());
	fixture.hear({ .node = 3, .shard = 1, .is_loaded = false, .request_reports = { { request_a, 4 } } });
	CHECK(fixture.lane.request() == request_b && fixture.lane.run_number() == 2);
}

// Node 3 says that it has every token of request a, and after that, that it has none. The first word comes after the
// second: it counts for nothing, since the word that stands is the one said later, not the one that came later.
TEST(node_ignores_what_a_node_said_of_requests_before_its_latest_word)
{
	OneNode fixture;
	const RequestId request_a{ 5, 1 }, request_b{ 6, 1 };
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	fixture.finish_step(33);
	fixture.begin_request(short_request(request_b, 22));
	const Datagram said_first = fixture.make_datagram(
		{ .node = 3, .shard = 1, .is_loaded = false, .request_reports = { { request_a, 4 } } });
	fixture.hear({ .node = 3, .shard = 1, .is_loaded = false, .request_reports = { { request_a, 0 } } });
	fixture.receive(said_first);
	CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 1);
	fixture.hear({ .node = 3, .shard = 1, .is_loaded = false, .request_reports = { { request_a, 4 } } });
	CHECK(fixture.lane.request() == request_b && fixture.lane.run_number() == 2);
}

// The compute side says that the storage has no weights of the shard that the node loads. The node took the storage to
// hold them, so the storage counts as lost. An answer to an earlier load changes nothing.
TEST(node_wipes_its_storage_and_restarts_when_a_load_fails)
{
	OneNode fixture;
	fixture.node.input(at(fixture.now), ShardLoaded(fixture.compute.epoch - 1, false));
	CHECK(fixture.storage.restarts == 0);
	fixture.node.input(at(fixture.now), ShardLoaded(fixture.compute.epoch, false));
	CHECK(fixture.storage.restarts == 1);
}

// A requester is no node, so its word does not count. When a live node says the same, the node goes to the next
// request.
TEST(node_keeps_its_kv_cache_when_only_a_requester_has_every_token)
{
	OneNode fixture;
	const RequestId request_a{ 5, 1 }, request_b{ 6, 1 };
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	fixture.finish_step(33);
	fixture.begin_request(short_request(request_b, 22));
	fixture.hear({ .node = request_a.requester, .is_loaded = false, .request_reports = { { request_a, 4 } } });
	CHECK(fixture.lane.request() == request_a && fixture.lane.run_number() == 1 &&
		fixture.lane.record().kv_cache_step == 0 && fixture.compute.dropped_kv_caches.empty());
	fixture.hear({ .node = 3, .shard = 1, .is_loaded = false, .request_reports = { { request_a, 4 } } });
	CHECK(fixture.lane.request() == request_b);
}

// Nodes 2 and 3 have every token of request a. Node 3 is failed when it first says so, and then is back. When node 2
// fails after that, node 3 is still a witness, so the node does not go back to request a.
TEST(node_counts_a_node_that_is_back_as_a_witness_from_the_same_datagram)
{
	OneNode fixture;
	const RequestId request_a{ 5, 1 }, request_b{ 6, 1 };
	fixture.begin_request(short_request(request_a));
	fixture.begin_request(short_request(request_b, 22));
	CHECK(fixture.lane.request() == request_a);
	fixture.fail_nodes({ 3 });
	fixture.hear({ .node = 2, .shard = 0, .is_loaded = false, .request_reports = { { request_a, 4 } } });
	CHECK(fixture.lane.request() == request_b);
	fixture.hear({ .node = 3,
		.shard = 1,
		.is_loaded = false,
		.request_reports = { { request_a, 4 } },
		.echo = Stamp{} });
	CHECK(fixture.lane.request() == request_b &&
		fixture.node.membership().liveness().is_failed(3, at(fixture.now)));
	fixture.hear({ .node = 3, .shard = 1, .is_loaded = false, .request_reports = { { request_a, 4 } } });
	CHECK(fixture.lane.request() == request_b &&
		!fixture.node.membership().liveness().is_failed(3, at(fixture.now)));
	fixture.fail_nodes({ 2 });
	CHECK(fixture.node.membership().liveness().is_failed(2, at(fixture.now)) &&
		!fixture.node.membership().liveness().is_failed(3, at(fixture.now)));
	CHECK(fixture.lane.request() == request_b);
}

// ---- when a step begins

// If the next step has as many tokens, what is built for this step serves it too (StepJob::next_has_same_size). The
// table rows of a prompt's next chunk can be read ahead (StepJob::next_tokens). Node 0 is on stage 0, which reads
// tables.
TEST(node_tells_its_compute_side_about_the_next_step)
{
	OneNode fixture({ .id = 0 });
	const RequestId request_a{ 5, 1 };
	fixture.begin_request(Request{ .id = request_a, .n_gen = 3, .chunk_len = 2, .prompt = { 11, 12, 13, 14 } });
	// the first chunk: the second has two tokens as well, and they are these
	CHECK(fixture.compute.jobs.size() == 1);
	const StepJob first = fixture.compute.jobs[0];
	CHECK(first.step == 0 && first.token_count == 2 && first.next_has_same_size &&
		first.next_tokens == (std::vector<int32_t>{ 13, 14 }));
	fixture.compute_step();
	// the last chunk: the next step has one generated token
	CHECK(fixture.compute.jobs.size() == 2);
	const StepJob second = fixture.compute.jobs[1];
	CHECK(second.step == 1 && second.token_count == 2 && !second.next_has_same_size && second.next_tokens.empty());
	// A prompt of one token: the next step has one token too, and is no chunk of the prompt. With one token to
	// generate, the prompt's step is the last.
	for (int n_gen : { 2, 1 }) {
		OneNode short_prompt({ .id = 0 });
		short_prompt.begin_request(
			Request{ .id = request_a, .n_gen = n_gen, .chunk_len = 2, .prompt = { 11 } });
		CHECK(short_prompt.compute.jobs.size() == 1);
		const StepJob only = short_prompt.compute.jobs[0];
		CHECK(only.token_count == 1 && only.next_has_same_size == (n_gen == 2) && only.next_tokens.empty());
	}
}

// Node 0 computes the six chunks of a prompt one after another, and its storage keeps up. Memory holds nothing of the
// finished steps.
TEST(node_begins_a_step_without_waiting_for_other_nodes)
{
	OneNode fixture({ .id = 0 });
	const RequestId request_a{ 5, 1 };
	fixture.begin_request(
		Request{ .id = request_a, .n_gen = 3, .chunk_len = 2, .prompt = std::vector<int32_t>(12, 11) });
	for (int32_t step = 0; step < 6; step++) {
		CHECK(fixture.compute.jobs.size() == static_cast<size_t>(step) + 1 &&
			fixture.compute.jobs.back().step == step);
		fixture.finish_stage_output();
		CHECK(fixture.lane.is_in_memory(stage_output_name(request_a, 0, step)));
		fixture.finish_step();
		CHECK(!fixture.lane.is_in_memory(stage_output_name(request_a, 0, step)));
		CHECK(fixture.lane.record().kv_cache_step == step &&
			fixture.lane.record().log_progress.shared_through == step);
		fixture.finish_writes();
	}
	CHECK(fixture.compute.jobs.size() == 6);  // step 6 takes the token of step 5
	CHECK(fixture.node.counts().steps_blocked_by_storage == 0);
}

// The storage may be at most two steps behind. It writes nothing at first, so the node stops after two steps, and goes
// on once the first of them is written. What waits to be written stays in memory, though no step takes it any more.
TEST(node_begins_no_step_while_its_storage_is_behind)
{
	OneNode fixture({ .id = 0 });
	const RequestId request_a{ 5, 1 };
	fixture.begin_request(
		Request{ .id = request_a, .n_gen = 3, .chunk_len = 2, .prompt = std::vector<int32_t>(12, 11) });
	const auto compute_step = [&](int32_t step) {
		CHECK(fixture.compute.jobs.back().step == step);
		fixture.compute_step();
	};
	const uint64_t before = fixture.node.held_bytes().values();
	compute_step(0);
	CHECK(fixture.compute.jobs.size() == 2 && !fixture.lane.is_blocked_by_storage() &&
		fixture.node.logs().count_unwritten_steps() == 1);
	compute_step(1);
	CHECK(fixture.compute.jobs.size() == 2 && fixture.lane.is_blocked_by_storage());
	CHECK(fixture.lane.record().kv_cache_step == 1 && fixture.node.logs().count_unwritten_steps() == 2);
	CHECK(!fixture.lane.is_in_memory(stage_output_name(request_a, 0, 0)) &&
		fixture.node.held_bytes().values() >= before + 2 * 12);
	for (int k = 0; k < 3; k++)
		fixture.hear_last_node();
	CHECK(fixture.compute.jobs.size() == 2);
	CHECK(fixture.node.counts().steps_blocked_by_storage == 1);  // one step blocked, however often it is looked at
	fixture.finish_log_writes(1);
	fixture.hear_last_node();
	CHECK(fixture.compute.jobs.size() == 3 && !fixture.lane.is_blocked_by_storage() &&
		fixture.node.logs().count_unwritten_steps() == 1);
	compute_step(2);
	CHECK(fixture.lane.is_blocked_by_storage() && fixture.node.counts().steps_blocked_by_storage == 2);
	fixture.finish_writes();
	fixture.hear_last_node();
	CHECK(fixture.compute.jobs.size() == 4 && fixture.node.logs().count_unwritten_steps() == 0);
}

// The storage writes nothing, so two steps of request a wait, and its third does not begin. Neither does the first of
// request b until they are written.
TEST(node_begins_no_step_while_the_last_requests_values_are_unwritten)
{
	OneNode fixture({ .id = 0 });
	const RequestId request_a{ 5, 2 }, request_b{ 6, 1 };
	const auto of_six_chunks = [](const RequestId &id) {
		return Request{ .id = id, .n_gen = 3, .chunk_len = 2, .prompt = std::vector<int32_t>(12, 11) };
	};
	const auto compute_step = [&](int32_t step) {
		CHECK(fixture.compute.jobs.back().run.number == 1 && fixture.compute.jobs.back().step == step);
		fixture.compute_step();
	};
	fixture.begin_request(of_six_chunks(request_a));
	compute_step(0);
	CHECK(fixture.node.logs().count_unwritten_steps() == 1 && fixture.compute.jobs.size() == 2 &&
		!fixture.lane.is_blocked_by_storage());
	compute_step(1);
	CHECK(fixture.compute.jobs.size() == 2 && fixture.lane.is_blocked_by_storage());
	fixture.switch_to_request(of_six_chunks(request_b));
	CHECK(fixture.compute.jobs.size() == 2 && fixture.lane.is_blocked_by_storage() &&
		fixture.lane.run_number() == 2);
	fixture.finish_writes();
	fixture.hear_last_node();
	CHECK(fixture.compute.jobs.size() == 3 && !fixture.lane.is_blocked_by_storage());
	CHECK(fixture.compute.jobs.back().run.number == 2 && fixture.compute.jobs.back().step == 0);
}

// ---- when it goes to another shard

// The node asks the lower node whether it is there, and moves once that node has answered, dropping its KV cache in the
// middle of a step. With two stages of one shard, node 2 is on shard 0 with node 0.
TEST(node_moves_to_a_vacant_shard_once_a_lower_node_is_on_its_own)
{
	OneNode fixture({ .id = 2 });
	const RequestId request_a{ 5, 1 };
	fixture.begin_request(Request{ .id = request_a, .n_gen = 3, .chunk_len = 2, .prompt = { 11, 12, 13, 14 } });
	CHECK(fixture.compute.jobs.size() == 1);
	fixture.compute_step();
	CHECK(fixture.lane.record().kv_cache_step == 0 && fixture.compute.jobs.size() == 2);
	// Nodes 1 and 3 failed, so shard 1 is vacant. Node 0 has said nothing: the node stays, with its KV cache and
	// its step, and asks node 0 whether it is there each gossip interval.
	fixture.fail_nodes({ 1, 3 });
	CHECK(fixture.node.current_shard() == 0 && fixture.node.counts().moves == 0);
	CHECK(fixture.compute.dropped_kv_caches.empty() && fixture.lane.record().kv_cache_step == 0);
	fixture.network.sent.clear();
	fixture.advance_gossip_interval();
	CHECK(fixture.node.current_shard() == 0);
	const auto is_ask = [](const Sent &datagram) {
		return datagram.to == 0 && datagram.wants_answer && !datagram.starts_gossip;
	};
	CHECK(std::any_of(fixture.network.sent.begin(), fixture.network.sent.end(), is_ask));
	// node 0 answers that it is on shard 0: the node moves, in the middle of step 1
	fixture.hear_presence(0, 0);
	fixture.advance_gossip_interval();
	CHECK(fixture.node.current_shard() == 1 && fixture.node.move_confirmed_by() == 0 &&
		fixture.node.counts().moves == 1);
	CHECK(fixture.compute.dropped_kv_caches == std::vector<uint32_t>{ 1 } &&
		fixture.lane.record().kv_cache_step == no_step);
}

// ---- the head's all-reduce

// What the node has made of the step meanwhile is in memory, to be given when asked for. Node 2 is on shard 2 of two
// stages of two shards. In the head's all-reduce it is the partner of shards 0 and 1.
TEST(node_record_gives_the_step_computed_until_the_step_is_done)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 2 });
	const RequestId request_a{ 9, 1 };
	const ValueName own_partial_sum = partial_sum_name(request_a, 2, head_allreduce, 0);
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	CHECK(fixture.compute.jobs.size() == 1 && fixture.lane.record().computing_step == 0 &&
		!fixture.lane.is_in_memory(stage_output_name(request_a, 1, 0)));
	// Its stage output, which is the head's input, is produced. Nothing of the head's all-reduce is there yet.
	fixture.finish_stage_output();
	CHECK(fixture.lane.record().computing_step == 0 &&
		fixture.lane.is_in_memory(stage_output_name(request_a, 1, 0)));
	// Its partial sum of the head's all-reduce is made of its own best and of those of the shards whose partner it
	// is, which it asks for.
	fixture.finish_head_partial_sum();
	CHECK(!fixture.lane.is_in_memory(own_partial_sum));
	fixture.receive_value(partial_sum_name(request_a, 0, head_allreduce, 0), Bytes(8, 'x'));
	CHECK(!fixture.lane.is_in_memory(own_partial_sum));
	fixture.receive_value(partial_sum_name(request_a, 1, head_allreduce, 0), Bytes(8, 'y'));
	CHECK(fixture.lane.is_in_memory(own_partial_sum));
	CHECK(fixture.lane.record().computing_step == 0 && fixture.lane.record().kv_cache_step == before_first_step);
	// the step is done: the record gives the KV cache
	fixture.finish_step(33);
	CHECK(fixture.lane.record().kv_cache_step == 0 && fixture.lane.record().computing_step == no_step);
}

// Node 4 moves from shard 0 to shard 1, which its storage does not hold. It is on shard 1 at once, but has shard 0
// loaded until it has pulled the other weights.
TEST(node_produces_head_partial_sums_of_the_shard_that_is_loaded)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 4 });
	const RequestId request_a{ 9, 1 };
	fixture.hear_presence(0, 0);
	fixture.fail_nodes({ 1, 5, 6, 7 });
	// (What node 0 said before the node was matched does not let it leave.)
	CHECK(fixture.node.current_shard() == 0 && fixture.node.counts().moves == 0);
	fixture.hear_presence(0, 0);
	CHECK(fixture.node.current_shard() == 1 && !fixture.node.node_record().is_loaded);
	fixture.begin_request(short_request(request_a));
	CHECK(fixture.lane.run_number() == 1);
	fixture.finish_on_demand_head(0);
	CHECK(fixture.lane.is_in_memory(partial_sum_name(request_a, 0, head_allreduce, 0)) &&
		!fixture.lane.is_in_memory(partial_sum_name(request_a, 1, head_allreduce, 0)));
}

// A partial sum of the head is produced from the last stage's output, without a KV cache. But it belongs to the weights
// that were loaded when the compute side was asked for it: once others are loaded, what was asked before is not
// answered.
TEST(node_produces_a_head_partial_sum_even_if_its_kv_cache_is_lost)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 4 });
	const RequestId request_a{ 9, 1 };
	fixture.begin_request(short_request(request_a));
	// Asked for its shard's partial sum of step 0, the node asks its compute side once it has the head's input.
	fixture.hear_asks({ Ask{ .name = partial_sum_name(request_a, 0, head_allreduce, 0), .length = 65536 } });
	fixture.receive_value(stage_output_name(request_a, 1, 0), stage_output_bytes(11, 'h'));
	CHECK(fixture.compute.head_steps == std::vector<int32_t>{ 0 });
	// The KV cache is lost. What was asked of the head is not, and the answer is taken.
	fixture.node.input(at(fixture.now), KvCacheLost(fixture.ticket()));
	CHECK(fixture.compute.dropped_kv_caches == std::vector<uint32_t>{ 1 } && fixture.compute.ended_runs.empty() &&
		fixture.compute.head_steps.size() == 1);
	fixture.finish_on_demand_head(0);
	CHECK(fixture.lane.is_in_memory(partial_sum_name(request_a, 0, head_allreduce, 0)) &&
		fixture.compute.head_steps.size() == 1);
	// Step 1's is asked for. Then the node moves to shard 1, pulls its weights and loads them. What was asked
	// before is not answered, and its input is dropped with it. Asked for shard 1's partial sum of that step, the
	// node takes the input again and asks its compute side.
	fixture.hear_asks({ Ask{ .name = partial_sum_name(request_a, 0, head_allreduce, 1), .length = 65536 } });
	fixture.receive_value(stage_output_name(request_a, 1, 1), stage_output_bytes(12, 'h'));
	CHECK(fixture.compute.head_steps == (std::vector<int32_t>{ 0, 1 }));
	fixture.hear_presence(0, 0);
	fixture.fail_nodes({ 1, 5, 6, 7 });
	// (What node 0 said before the node was matched does not let it leave.)
	CHECK(fixture.node.current_shard() == 0 && fixture.node.counts().moves == 0);
	fixture.hear_presence(0, 0);
	fixture.receive_range(weights_name(1, 0));
	CHECK(fixture.compute.epoch == 2);
	fixture.finish_load();
	CHECK(fixture.node.current_shard() == 1 && fixture.node.node_record().is_loaded);
	CHECK(fixture.compute.head_steps.size() == 2 && !fixture.lane.is_in_memory(stage_output_name(request_a, 1, 1)));
	fixture.hear_asks({ Ask{ .name = partial_sum_name(request_a, 1, head_allreduce, 1), .length = 65536 } });
	fixture.receive_value(stage_output_name(request_a, 1, 1), stage_output_bytes(12, 'h'));
	CHECK(fixture.compute.head_steps == (std::vector<int32_t>{ 0, 1, 1 }));
	fixture.finish_on_demand_head(1, 'n');
	CHECK(fixture.lane.is_in_memory(partial_sum_name(request_a, 1, head_allreduce, 1)));
}

// A node of the last stage asks for the partial sum of step 5. Node 4, on the first stage, has begun no step itself. It
// holds the input, the last stage's output of that step, until the partial sum is produced, and then drops it.
TEST(node_produces_the_head_partial_sum_of_a_step_it_never_began)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 4 });
	const RequestId request_a{ 9, 1 };
	const ValueName partial_sum = partial_sum_name(request_a, 0, head_allreduce, 5),
			input = stage_output_name(request_a, 1, 5);
	fixture.begin_request(Request{ .id = request_a, .n_gen = 16, .prompt = { 11 } });
	fixture.hear_asks({ Ask{ .name = partial_sum, .length = 65536 } });
	CHECK(fixture.compute.head_steps.empty());
	fixture.receive_value(input, stage_output_bytes(12, 'h'));
	CHECK(fixture.unused_pieces() == 0 && fixture.compute.head_steps == std::vector<int32_t>{ 5 },
		std::format("{} pieces unused, {} heads asked", fixture.unused_pieces(),
			fixture.compute.head_steps.size()));
	CHECK(fixture.lane.is_in_memory(input));
	fixture.finish_on_demand_head(5);
	CHECK(fixture.lane.is_in_memory(partial_sum) && !fixture.lane.is_in_memory(input));
}
