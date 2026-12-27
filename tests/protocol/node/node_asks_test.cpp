// Tests of one node (protocol/node/node.h): whom it asks for the inputs of a step, and when it asks again. A missing
// sum is asked of a node that holds it, before a partial sum that is still to be made. Without kept asks, the nodes
// that may hold a value are asked in turn. With them, an ask that the producer keeps is repeated only when there is
// something new, once a refresh interval, or once the value is late.
#include <cstdint>
#include <cstring>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/node/node.h"
#include "tests/check.h"
#include "tests/protocol/node/harness.h"

using namespace node_tests;

namespace {

// Node 2, on shard 2 of two stages of two shards, computes step 0 of a request. Nodes 3 and 7 are on the other shard of
// its stage. In the head's all-reduce it waits for the partial sums of shards 0, 1 and 3.
struct OnTheLastStage : OneNode {
	const RequestId request_a{ 9, 1 };

	explicit OnTheLastStage(const Settings &settings = {})
		: OneNode({ .layout = make_block_layout(2, 2, 9, 1), .id = 2, .settings = settings })
	{
		begin_request(short_request(request_a));
		receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
		CHECK(compute.jobs.size() == 1);
	}
	void reach_head()  // its stage output is made, and its best of the head's rows
	{
		finish_stage_output();
		finish_head_partial_sum();
	}
	void receive_stage_0_partial_sums()
	{
		receive_value(partial_sum_name(request_a, 0, head_allreduce, 0), Bytes(8, 'x'));
		receive_value(partial_sum_name(request_a, 1, head_allreduce, 0), Bytes(8, 'y'));
	}
	// Node 3 or 7 says how far it is with the request, and what it asks for.
	void hear_stage_peer(int peer, const LaneRecord &lane_record, const std::vector<Ask> &asks = {})
	{
		hear({ .node = peer,
			.shard = 3,
			.computed_request = request_a,
			.record = lane_record,
			.asks = asks,
			.wants_answer = !asks.empty() });
	}
};

// Node 2 of the same layout, about to begin step 0. Its counterparts are node 0, for stage 0's output and shard 0's
// partial sum of the handoff, and node 1, for shard 1's partial sum. It has asked each for its own values.
struct BeforeStep0 : OneNode {
	const RequestId request_a{ 9, 1 };
	const ValueName stage_output = stage_output_name(request_a, 0, 0);
	const ValueName partial_sum_0 = partial_sum_name(request_a, 0, handoff_allreduce, 0),
			partial_sum_1 = partial_sum_name(request_a, 1, handoff_allreduce, 0);

	BeforeStep0()
		: OneNode({ .layout = make_block_layout(2, 2, 9, 1), .id = 2 })
	{
		set_computed_request(last_node_message, request_a);
		hear_last_node();
		net.sent.clear();
		receive_value(request_name(request_a), encode_request(short_request(request_a)));
		CHECK(net.asked(0, stage_output) && net.asked(0, partial_sum_0) && net.asked(1, partial_sum_1));
	}
	// What node 0 or 1 says, having heard the last datagram sent to it: it is on the shard of its own number, at
	// step 0, with nothing made yet.
	NodeMessage producer_message(int producer) const
	{
		return { .node = producer,
			.shard = producer,
			.computed_request = request_a,
			.record = record_at_step(0),
			.echo = net.last_stamps.at(producer) };
	}
	void hear_producer(int producer, const std::vector<Answer> &answers)
	{
		NodeMessage message = producer_message(producer);
		message.answers = answers;
		hear(message);
	}
};

}  // namespace

// ---- the candidates for a value, in turn

// A node that says it holds a value but sends nothing of it is left, whatever it goes on saying. By their records nodes
// 0 and 2 hold stage 0's output of step 0. Node 0 says twice that it holds the value, and nothing comes nearer: node 2
// is asked. Node 2 does not hold it. When the other candidates have been asked too, the round is over. The next one
// begins with node 0 again, a retry interval after the last ask at the earliest.
TEST(node_asks_the_next_candidate_when_one_sends_nothing)
{
	OneNode fixture;
	const RequestId request_a{ 5, 1 };
	const ValueName name = stage_output_name(request_a, 0, 0);
	const auto hear = [&](int node, const std::vector<Answer> &answers) {
		const bool on_stage_0 = node % 2 == 0;
		const LaneRecord lane_record = on_stage_0 ? record_past_step(0) : LaneRecord{ .has_request = true };
		fixture.hear({ .node = node,
				     .shard = node % 2,
				     .computed_request = request_a,
				     .record = lane_record,
				     .answers = answers },
			1000);
	};
	const auto asked_after = [&](double ms) {  // the nodes asked for it that long after
		fixture.sent_after(ms_to_ns(ms));
		return fixture.net.asked_of(name);
	};
	using Nodes = std::set<int>;
	set_computed_request(fixture.last_node_message, request_a);
	fixture.hear_last_node();
	for (int node : { 0, 2, 3 })
		hear(node, {});
	fixture.net.sent.clear();
	fixture.receive_value(request_name(request_a), encode_request(short_request(request_a)));
	CHECK(fixture.net.asked(0, name) && !fixture.net.asked(2, name));
	hear(0, { held_answer(name) });
	CHECK(asked_after(fixture.settings.retry_interval_ms) == Nodes{ 0 });
	hear(0, { held_answer(name) });
	CHECK(asked_after(fixture.settings.tick_ms).empty());  // the value is not due to be asked for again yet
	CHECK(asked_after(fixture.settings.retry_interval_ms) == Nodes{ 2 });
	// (Nodes 3 and 4, which need the value too and do not say that they hold it, are the other candidates.)
	for (int attempt = 0; attempt < 2; attempt++) {
		fixture.net.sent.clear();
		hear(2, { Answer{ name } });
		if (attempt == 0)
			// at once
			CHECK(fixture.net.asked(3, name) != fixture.net.asked(4, name));
		asked_after(fixture.settings.retry_interval_ms);
	}
	int others_asked = 0;
	while (others_asked < 10 && asked_after(fixture.settings.retry_interval_ms) != Nodes{ 0 })
		others_asked++;
	CHECK(others_asked < 4, std::format("asked again after {}", others_asked));
	// What node 0 said before it was left counts no more. It is asked until it says twice again that nothing comes
	// nearer.
	hear(0, { held_answer(name) });
	CHECK(asked_after(fixture.settings.retry_interval_ms) == Nodes{ 0 });
	hear(0, { held_answer(name) });
	asked_after(fixture.settings.tick_ms);
	CHECK(asked_after(fixture.settings.retry_interval_ms) != Nodes{ 0 });
}

// The input of a head's partial sum is asked of the node that asked for the partial sum, as long as that node answers:
// it will make the input if it has not yet. If another node asks for the partial sum, that one is asked from then on.
// Once it answers no more, the input is looked for by name. Node 4 is on the first of two stages, without kept asks.
// Nodes 3 and 5 are on the last.
TEST(node_asks_the_last_asker_of_a_head_partial_sum_for_its_input)
{
	OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1), .id = 4, .settings = { .kept_asks = 0 } });
	const RequestId request_a{ 9, 1 };
	const ValueName partial_sum = partial_sum_name(request_a, 0, head_allreduce, 0),
			input = stage_output_name(request_a, 1, 0);
	// Node 3 or 5 says that it computes the request too, and may ask for the partial sum.
	const auto hear = [&](int node, const std::vector<Ask> &asks) {
		fixture.hear({ .node = node,
			.shard = 1,
			.computed_request = request_a,
			.record = begun_record(),
			.asks = asks,
			.wants_answer = !asks.empty() });
	};
	// The nodes asked for the input over twelve retry intervals. Before each, the others say this.
	const auto asked_while = [&](const auto &hear_others) {
		std::multiset<int> asked;
		fixture.net.sent.clear();
		for (int k = 0; k < 12; k++) {
			hear_others();
			fixture.advance(fixture.retry_interval());
			for (const Sent &datagram : fixture.net.sent)
				if (datagram.asks_for(input))
					asked.insert(datagram.to);
			fixture.net.sent.clear();
		}
		return asked;
	};
	const auto counts = [](const std::multiset<int> &asked, int node) {
		return std::format("asked {} times, of node {} {}", asked.size(), node, asked.count(node));
	};
	fixture.begin_request(short_request(request_a));
	const std::multiset<int> while_node_3_asks = asked_while([&] { hear(3, { Ask{ partial_sum } }); });
	CHECK(while_node_3_asks.size() >= 10 && while_node_3_asks.count(3) == while_node_3_asks.size(),
		counts(while_node_3_asks, 3));
	const std::multiset<int> while_node_5_asks = asked_while([&] {
		hear(3, {});
		hear(5, { Ask{ partial_sum } });
	});
	CHECK(while_node_5_asks.size() >= 10 && while_node_5_asks.count(5) == while_node_5_asks.size(),
		counts(while_node_5_asks, 5));
	const std::multiset<int> while_node_5_is_silent = asked_while([&] { hear(3, {}); });
	CHECK(while_node_5_is_silent.count(5) >= 1 &&
			while_node_5_is_silent.count(5) < while_node_5_is_silent.size() / 2,
		counts(while_node_5_is_silent, 5));
}

// The token that a step's table rows follow from is looked for by name, though the node that asked for the rows
// answers: that node does not make the token, and may lack it as well.
TEST(node_asks_other_nodes_than_the_asker_for_the_token_of_table_rows)
{
	OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1), .id = 4, .settings = { .kept_asks = 0 } });
	const RequestId request_a{ 9, 1 };
	fixture.begin_request(short_request(request_a));
	for (int k = 0; k < 12; k++) {
		fixture.hear({
			.node = 3,
			.shard = 1,
			.computed_request = request_a,
			.record = begun_record(),
			.asks = { Ask{ table_rows_name(request_a, 0, 1) } },
			.wants_answer = true,
		});
		fixture.advance(fixture.retry_interval());
	}
	const std::set<int> asked = fixture.net.asked_of(token_name(request_a, 0));
	CHECK(asked.size() >= 3, std::format("asked of {}", asked.size()));
	// Once it says that it has the token, it is asked, and no other node.
	fixture.net.sent.clear();
	LaneRecord with_token = begun_record();
	with_token.first_missing_token_step = 1;
	for (int k = 0; k < 3; k++) {
		fixture.hear({
			.node = 3,
			.shard = 1,
			.computed_request = request_a,
			.record = with_token,
			.asks = { Ask{ table_rows_name(request_a, 0, 1) } },
			.wants_answer = true,
		});
		fixture.advance(fixture.retry_interval());
	}
	CHECK(fixture.net.asked_of(token_name(request_a, 0)) == std::set<int>{ 3 });
}

// Table rows are asked of a node that stores the tables and says that it has the step's tokens, though another one that
// stores them comes first in this node's round.
TEST(node_asks_for_table_rows_where_the_tokens_are)
{
	OneNode fixture({ .layout = make_block_layout(2, 1, 8, 1),
		.id = 6,
		.settings = { .kept_asks = 0 },
		.is_storage_empty = true });
	const RequestId request_a{ 9, 1 };
	fixture.hear_last_node();
	fixture.receive_range(weights_name(0, 0));
	fixture.finish_load();
	fixture.begin_request(short_request(request_a));
	const ValueName rows = table_rows_name(request_a, 0, 0);
	std::set<int> asked_before;
	for (int k = 0; k < 6; k++) {
		fixture.hear({ .node = 0, .shard = 0 });
		fixture.hear({ .node = 2, .shard = 0 });
		fixture.advance(fixture.retry_interval());
		asked_before.merge(fixture.net.asked_of(rows));
	}
	CHECK(asked_before.size() > 1);  // none says that it computes the request
	fixture.net.sent.clear();
	for (int k = 0; k < 6; k++) {
		fixture.hear({ .node = 0, .shard = 0 });
		fixture.hear({ .node = 2, .shard = 0, .computed_request = request_a, .record = begun_record() });
		fixture.advance(fixture.retry_interval());
	}
	CHECK(fixture.net.asked_of(rows) == std::set<int>{ 2 });
}

// A failed node is not asked for a value when its turn comes, but the other candidates are. It is still asked whether
// it is there, and once it answers it has its turn again. Node 3 needs stage 0's output, which any other node may have:
// the nodes of stage 0 make it, those of its own stage take it.
TEST(node_asks_a_failed_node_for_no_value_until_it_answers)
{
	OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1), .id = 3, .settings = { .kept_asks = 0 } });
	const RequestId request_a{ 9, 1 };
	const ValueName name = stage_output_name(request_a, 0, 0);
	for (int node : { 0, 1, 2, 4, 5, 6, 7 })
		fixture.hear_presence(node, node % 2);
	fixture.fail_nodes({ 2 });
	fixture.begin_request(short_request(request_a));
	bool asked_about_itself = false;  // node 2
	// The nodes asked for the value in that span. All nodes it speaks to answer, node 2 only if it is back.
	const auto asked_in = [&](uint64_t span, bool is_back) {
		std::set<int> asked;
		for (const uint64_t until = fixture.now + span; fixture.now < until;) {
			fixture.sent_after(fixture.retry_interval());
			asked.merge(fixture.net.asked_of(name));
			asked_about_itself |= fixture.net.asked_about_itself(2);
			for (int node : fixture.net.receivers())
				if (node == fixture.last_node) {
					fixture.last_node_message.echo = fixture.net.last_stamps.at(node);
					fixture.hear_last_node();
				} else if (node != 2 || is_back)
					fixture.hear_presence(node, node % 2);
		}
		return asked;
	};
	const uint64_t two_timeouts = 2 * fixture.node.env.timing.failure_timeout;
	CHECK(fixture.node.membership().liveness.is_failed(2, fixture.now));
	CHECK(asked_in(two_timeouts, false) == (std::set<int>{ 0, 1, 4, 5, 6, 7, 8 }));
	CHECK(fixture.node.membership().liveness.is_failed(2, fixture.now));
	CHECK(asked_about_itself);
	CHECK(asked_in(two_timeouts, true) == (std::set<int>{ 0, 1, 2, 4, 5, 6, 7, 8 }));
	CHECK(!fixture.node.membership().liveness.is_failed(2, fixture.now));
}

// A counterpart that says nothing is asked all the same, and left after a retry interval for the next candidate, and so
// on. Node 3 of the last stage has node 2 as its counterpart. In the second case node 4 answers.
TEST(node_leaves_a_silent_counterpart_after_a_retry_interval)
{
	const RequestId request_a{ 9, 1 };
	const Request request{ .id = request_a, .n_gen = 16, .prompt = std::vector<int32_t>(16, 11) };
	const ValueName first = stage_output_name(request_a, 0, 0), second = stage_output_name(request_a, 0, 1);
	{  // no one answers
		OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1), .id = 3 });
		const auto asked = [&] {  // the nodes asked of the stage, all silent
			std::set<int> nodes;
			for (int node : { 0, 2, 4, 6 })
				if (fixture.net.asked(node, first))
					nodes.insert(node);
			return nodes;
		};
		set_computed_request(fixture.last_node_message, request_a);
		fixture.hear_last_node();
		fixture.net.sent.clear();
		fixture.receive_value(request_name(request_a), encode_request(request));
		CHECK(asked() == std::set<int>{ 2 });
		for (int k = 0; k < 2; k++) {
			fixture.sent_after(fixture.retry_interval());
			CHECK(asked().size() == 1 && !asked().count(2));
		}
	}
	// node 4 is at the first step
	OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1), .id = 3 });
	set_computed_request(fixture.last_node_message, request_a);
	fixture.hear_last_node();
	fixture.hear({ .node = 4,
		.shard = 0,
		.computed_request = request_a,
		.record = { .computing_step = 0, .has_request = true } });
	fixture.net.sent.clear();
	fixture.receive_value(request_name(request_a), encode_request(request));
	CHECK(!fixture.net.asked(4, first) && !fixture.net.asked(4, second) && fixture.net.asked(2, first) &&
		fixture.net.asked(2, second));
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(4, first) && fixture.net.asked(4, second) && !fixture.net.asked(2, first) &&
		!fixture.net.asked(2, second));
}

// ---- a sum, or the partial sums it is made of

// A sum is asked of a node that holds it, and a partial sum of one that will make it soon. Node 2 lacks shard 3's
// partial sum of the head's all-reduce. Its counterpart, node 3, is at the step and has not made it: node 3 is asked
// for the partial sum, and nobody for the sum. Once node 7 says that it has done the step it holds the sum, and is
// asked for it at once.
TEST(node_asks_for_a_sum_as_soon_as_a_node_holds_it)
{
	OnTheLastStage fixture;
	const ValueName partial_sum = partial_sum_name(fixture.request_a, 3, head_allreduce, 0),
			sum = sum_name(fixture.request_a, 1, head_allreduce, 0);
	fixture.reach_head();
	fixture.receive_stage_0_partial_sums();
	CHECK(fixture.lane.is_in_memory(partial_sum_name(fixture.request_a, 2, head_allreduce, 0)));
	fixture.hear_stage_peer(3, record_at_step(0));
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(3, partial_sum) && !fixture.net.asked(7, partial_sum));
	CHECK(!fixture.net.asked(3, sum) && !fixture.net.asked(7, sum));
	fixture.hear_stage_peer(7, record_past_step(0));
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(7, sum) && !fixture.net.asked(3, sum));
}

// The all-reduces of its own stage are asked for one step ahead, once the current step has all its sums. A step waits
// at one all-reduce of its own stage. Node 0, on shard 0, computes the first step of a prompt of five and asks for
// shard 1's partial sum, but for nothing of the next step. When that has come and the sum is made, it asks for the next
// step's partial sum, though the current step is still computed.
TEST(node_asks_for_its_stages_partial_sums_one_step_ahead)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 0, .own_allreduces = 1 });
	const RequestId request_a{ 9, 1 };
	const ValueName partial_sum = partial_sum_name(request_a, 1, 0, 0),
			next_partial_sum = partial_sum_name(request_a, 1, 0, 1);
	const auto hear_shard_1 = [&] {  // each node of shard 1 computes the first step too
		for (int node : { 1, 5 })
			fixture.hear({ .node = node,
				.shard = 1,
				.computed_request = request_a,
				.record = { .computing_step = 0, .has_request = true } });
	};
	const auto asked_of_shard_1 = [&](const ValueName &name) {
		return fixture.net.asked(1, name) || fixture.net.asked(5, name);
	};
	fixture.begin_request(
		Request{ .id = request_a, .n_gen = 4, .chunk_len = 2, .prompt = std::vector<int32_t>(10, 11) });
	CHECK(fixture.compute.jobs.size() == 1 && fixture.compute.jobs[0].step == 0);
	fixture.node.input(fixture.now, ComputeAnswer::partial_sum(fixture.ticket(), 0, Bytes(8, 'm')));
	CHECK(fixture.lane.record().computing_step == 0);
	hear_shard_1();
	fixture.sent_after(fixture.retry_interval());
	CHECK(asked_of_shard_1(partial_sum) && !asked_of_shard_1(next_partial_sum));
	fixture.receive_value(partial_sum, Bytes(8, 'x'));
	fixture.node.input(fixture.now, ComputeAnswer::sum(fixture.ticket(), 0, Bytes(8, 's')));
	CHECK(fixture.lane.record().computing_step == 0);
	hear_shard_1();
	fixture.sent_after(fixture.retry_interval());
	CHECK(asked_of_shard_1(next_partial_sum) && !asked_of_shard_1(partial_sum));
}

// ---- the asks it keeps for others

// If a value will not be made after all, those whose asks for it are kept are told so at once. Node 7 asks node 2 for
// its partial sum of the head's all-reduce, which is still to be made: the ask is kept. Then the sum comes from another
// node and ends the step, so the partial sum is never made. Node 7 is sent node 2's record, whose KV cache includes the
// step: so node 2 holds the sum.
TEST(node_tells_the_asker_when_the_value_of_a_kept_ask_will_not_be_made)
{
	OnTheLastStage fixture;
	const ValueName own_partial_sum = partial_sum_name(fixture.request_a, 2, head_allreduce, 0);
	fixture.reach_head();
	CHECK(!fixture.lane.is_in_memory(own_partial_sum));
	fixture.hear_stage_peer(7, record_at_step(0), { Ask{ own_partial_sum } });
	const auto said_to_node_7 = [&] {  // what it said to node 7 with no piece and no ask
		std::vector<Sent> said;
		for (const Sent &datagram : fixture.net.sent)
			if (datagram.to == 7 && !datagram.piece && datagram.asks.empty())
				said.push_back(datagram);
		return said;
	};
	fixture.net.sent.clear();
	fixture.receive_value(sum_name(fixture.request_a, 1, head_allreduce, 0), Bytes(8, 's'));
	// The ask waits: the step is not done yet.
	CHECK(said_to_node_7().empty() && !fixture.lane.is_in_memory(own_partial_sum));
	fixture.finish_step(33);
	const std::vector<Sent> said = said_to_node_7();
	CHECK(said.size() == 1, std::format("said to node 7 {} times", said.size()));
	CHECK(said[0].lane.record.kv_cache_step == 0,
		std::format("its KV cache {}", said[0].lane.record.kv_cache_step));
	CHECK(fixture.net.count_pieces(7, own_partial_sum) == 0);
}

// An ask kept for a node that goes on to another request is dropped: the value, made later, is not sent to it.
TEST(node_drops_a_kept_ask_when_the_asker_switches_requests)
{
	for (const bool switches_request : { false, true }) {
		OnTheLastStage fixture;
		const ValueName output = stage_output_name(fixture.request_a, 1, 0);
		// node 3, of the same stage, asks for the stage's output
		NodeMessage message{ .node = 3,
			.shard = 3,
			.computed_request = fixture.request_a,
			.asks = { Ask{ output } },
			.wants_answer = true };
		fixture.hear(message);
		message.asks.clear();
		if (switches_request)
			message.computed_request = RequestId{ 10, 1 };
		fixture.hear(message);
		fixture.net.sent.clear();
		fixture.finish_stage_output();
		CHECK(fixture.lane.is_in_memory(output));
		CHECK((fixture.net.count_pieces(3, output) > 0) == !switches_request);
	}
}

// Without kept asks (Settings::kept_asks 0) a node asks only those that may hold the value now, and keeps no ask
// itself. Node 3 is at the step and has not made its partial sum. No ask waits there, so the partial sum is asked of
// shard 3's nodes in turn. The sum is looked for too, since no partial sum is on its way. Node 7 has done the step, so
// it holds the sum and is asked for it.
TEST(node_keeps_no_ask_and_searches_at_once_without_kept_asks)
{
	OnTheLastStage fixture({ .kept_asks = 0 });
	const ValueName partial_sum = partial_sum_name(fixture.request_a, 3, head_allreduce, 0),
			sum = sum_name(fixture.request_a, 1, head_allreduce, 0);
	fixture.reach_head();
	fixture.receive_stage_0_partial_sums();
	fixture.hear_stage_peer(3, record_at_step(0));
	// Node 7 is asked for the partial sum, which it may hold, and node 3 again only when its turn comes: that it is
	// about to make the value brings its turn no sooner.
	std::multiset<int> partial_sum_asked_of, sum_asked_of;
	for (int retry = 0; retry < 8; retry++) {
		fixture.sent_after(fixture.retry_interval());
		partial_sum_asked_of.merge(std::multiset<int>(std::from_range, fixture.net.asked_of(partial_sum)));
		sum_asked_of.merge(std::multiset<int>(std::from_range, fixture.net.asked_of(sum)));
	}
	CHECK(partial_sum_asked_of.count(7) >= 1 && partial_sum_asked_of.count(3) >= 1 &&
			partial_sum_asked_of.count(3) <= partial_sum_asked_of.count(7),
		std::format("the partial sum asked of 3 {} times, of 7 {}", partial_sum_asked_of.count(3),
			partial_sum_asked_of.count(7)));
	CHECK(sum_asked_of.count(3) + sum_asked_of.count(6) + sum_asked_of.count(7) + sum_asked_of.count(8) >= 1);
	// Even after a refresh interval the partial sum is asked of one node a retry interval, with no extra search
	// beside it: asks with only_if_held belong to kept asks.
	for (const uint64_t until = fixture.now + 2 * ms_to_ns(fixture.settings.refresh_interval_ms);
		fixture.now < until;) {
		int partial_sum_asks = 0;
		for (const Sent &datagram : fixture.sent_after(fixture.retry_interval()))
			for (const Ask &ask : datagram.asks) {
				CHECK(!ask.only_if_held);
				partial_sum_asks += ask.name == partial_sum;
			}
		CHECK(partial_sum_asks <= 1, std::format("asked of {} at once", partial_sum_asks));
	}
	fixture.hear_stage_peer(7, record_past_step(0));
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(7, sum));
	// Node 7 asks for a value that the node makes later, its stage's output of step 1. The ask is not kept: once
	// the value is made it is sent to nobody. When node 7 asks again it is sent.
	const ValueName later_output = stage_output_name(fixture.request_a, 1, 1);
	fixture.net.sent.clear();
	fixture.hear_stage_peer(7, record_past_step(0), { Ask{ later_output } });
	fixture.receive_value(sum, Bytes(8, 's'));
	fixture.finish_step(33);
	fixture.receive_value(stage_output_name(fixture.request_a, 0, 1), stage_output_bytes(33, 'a'));
	CHECK(fixture.compute.jobs.size() == 2 && fixture.compute.jobs.back().step == 1);
	fixture.finish_stage_output();
	for (int k = 0; k < 4; k++)
		fixture.tick();
	CHECK(fixture.lane.is_in_memory(later_output) && fixture.net.count_pieces(later_output) == 0);
	fixture.hear_stage_peer(7, record_past_step(0), { Ask{ later_output } });
	CHECK(fixture.net.count_pieces(7, later_output) == 1);
}

// ---- the asks it leaves with others

// An ask is repeated until its receiver says that it keeps it. Node 2 asks node 0 for two values and node 1 for one.
// Node 0 has heard the asks but keeps neither, so both are repeated. Once each value's ask is kept, none is repeated a
// retry interval later. When shard 0's partial sum has come and a retry interval has passed, the other two values, made
// along with it, are late. They are asked for again each time, kept or not.
TEST(node_repeats_an_ask_until_it_is_kept_and_again_when_it_is_late)
{
	BeforeStep0 fixture;
	fixture.hear_producer(0, { Answer{ fixture.stage_output }, Answer{ fixture.partial_sum_0 } });
	fixture.hear_producer(1, { kept_answer(fixture.partial_sum_1) });
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(0, fixture.stage_output) && fixture.net.asked(0, fixture.partial_sum_0) &&
		!fixture.net.asked(1, fixture.partial_sum_1));
	fixture.hear_producer(0, { kept_answer(fixture.stage_output), kept_answer(fixture.partial_sum_0) });
	fixture.sent_after(fixture.retry_interval());
	CHECK(!fixture.net.asked(0, fixture.stage_output) && !fixture.net.asked(0, fixture.partial_sum_0) &&
		!fixture.net.asked(1, fixture.partial_sum_1));
	// Shard 0's partial sum comes. What was made with it is late a retry interval after that.
	fixture.receive_value(fixture.partial_sum_0, Bytes(8, 'p'));
	fixture.sent_after(fixture.node.tick_ns());
	CHECK(!fixture.net.asked(0, fixture.stage_output) && !fixture.net.asked(1, fixture.partial_sum_1));
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(0, fixture.stage_output) && fixture.net.asked(1, fixture.partial_sum_1) &&
		!fixture.net.asked(0, fixture.partial_sum_0));
	fixture.hear_producer(0, { kept_answer(fixture.stage_output) });
	fixture.hear_producer(1, { kept_answer(fixture.partial_sum_1) });
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(0, fixture.stage_output) && fixture.net.asked(1, fixture.partial_sum_1));
}

// That a node keeps an ask holds only for the incarnation that said so, and only until the node has made the value. A
// node that made the value has sent it, so what is missing was lost and is asked for.
TEST(node_repeats_a_kept_ask_when_the_producer_restarted_or_made_the_value)
{
	for (const bool has_restarted : { true, false }) {
		BeforeStep0 fixture;
		fixture.hear_producer(0, { kept_answer(fixture.stage_output), kept_answer(fixture.partial_sum_0) });
		fixture.hear_producer(1, { kept_answer(fixture.partial_sum_1) });
		fixture.sent_after(fixture.retry_interval());
		CHECK(!fixture.net.asked(0, fixture.stage_output) && !fixture.net.asked(0, fixture.partial_sum_0) &&
			!fixture.net.asked(1, fixture.partial_sum_1));
		NodeMessage message = fixture.producer_message(0);
		if (has_restarted)
			message.incarnation = Incarnation{ .number = 2, .nonce = 2 };
		else
			message.record = record_logged_through(0);
		fixture.hear(message);
		fixture.sent_after(fixture.retry_interval());
		CHECK(fixture.net.asked(0, fixture.stage_output) && fixture.net.asked(0, fixture.partial_sum_0) &&
			!fixture.net.asked(1, fixture.partial_sum_1));
	}
}

// An ask that a node keeps is still repeated once a refresh interval.
TEST(node_repeats_a_kept_ask_once_a_refresh_interval)
{
	BeforeStep0 fixture;
	int repeats = 0;
	// 1.5 s, in which the node answers each time it is asked.
	for (int k = 0; k < 30; k++) {
		if (fixture.net.asked(0, fixture.stage_output))
			fixture.hear_producer(
				0, { kept_answer(fixture.stage_output), kept_answer(fixture.partial_sum_0) });
		else
			fixture.hear_producer(0, {});
		fixture.sent_after(fixture.retry_interval());
		CHECK(fixture.net.asked(0, fixture.stage_output) == fixture.net.asked(0, fixture.partial_sum_0));
		repeats += fixture.net.asked(0, fixture.stage_output);
	}
	CHECK(repeats >= 1 && repeats <= 3,
		std::format("repeated {} times in {} ms", repeats, 30 * fixture.settings.retry_interval_ms));
}

// What a node makes only when asked is waited for in the same way. Node 2 asks nodes 0 and 1 for their shards' partial
// sums of the head's all-reduce. Node 0 keeps the ask: it is repeated only once a refresh interval. Node 1 says nothing
// about its ask, and is asked again a retry interval later. Once shard 1's partial sum has come, shard 0's, made from
// the same input, is late a retry interval after it, and is asked for each time.
TEST(node_repeats_a_kept_ask_for_an_on_demand_value_once_a_refresh_interval)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 2 });
	const RequestId request_a{ 9, 1 };
	const ValueName partial_sum_0 = partial_sum_name(request_a, 0, head_allreduce, 0),
			partial_sum_1 = partial_sum_name(request_a, 1, head_allreduce, 0);
	// Node 0 or 1, on the shard of its own number, has made the step.
	const auto hear_producer = [&](int node, const std::vector<Answer> &answers) {
		fixture.hear({
			.node = node,
			.shard = node,
			.computed_request = request_a,
			.record = record_logged_through(0),
			.answers = answers,
			.echo = fixture.net.last_stamps.at(node),
		});
	};
	const auto hear_node_0_if_asked = [&] {
		if (fixture.net.asked(0, partial_sum_0))
			hear_producer(0, { kept_answer(partial_sum_0) });
		else
			hear_producer(0, {});
	};
	fixture.begin_request(short_request(request_a));
	fixture.net.sent.clear();
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	CHECK(fixture.compute.jobs.size() == 1 && fixture.net.asked(0, partial_sum_0) &&
		fixture.net.asked(1, partial_sum_1));
	hear_producer(0, { kept_answer(partial_sum_0) });
	hear_producer(1, {});
	fixture.sent_after(fixture.retry_interval());
	CHECK(!fixture.net.asked(0, partial_sum_0) && fixture.net.asked(1, partial_sum_1));
	int repeats = 0;
	// 1.5 s, in which node 0 answers each time it is asked.
	for (int k = 0; k < 30; k++) {
		hear_node_0_if_asked();
		fixture.sent_after(fixture.retry_interval());
		repeats += fixture.net.asked(0, partial_sum_0);
	}
	CHECK(repeats >= 1 && repeats <= 3,
		std::format("repeated {} times in {} ms", repeats, 30 * fixture.settings.retry_interval_ms));
	hear_node_0_if_asked();
	fixture.receive_value(partial_sum_1, Bytes(8, 'y'));
	fixture.sent_after(fixture.node.tick_ns());
	CHECK(!fixture.net.asked(0, partial_sum_0));
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(0, partial_sum_0));
	hear_producer(0, { kept_answer(partial_sum_0) });
	fixture.sent_after(fixture.retry_interval());
	CHECK(fixture.net.asked(0, partial_sum_0));
}

// ---- the asks that one node keeps, refreshed together

namespace {

// How a datagram repeats the two asks that node 0 keeps. By name: h for stage 0's output, p for shard 0's partial sum.
// Or by a refresh that covers both: =2.
std::string how_repeated(const BeforeStep0 &fixture, const Sent &datagram)
{
	std::string how = datagram.asks_for(fixture.stage_output) ? "h" : "";
	how += datagram.asks_for(fixture.partial_sum_0) ? "p" : "";
	return how + (datagram.kept_ask_refresh ? std::format("={}", datagram.kept_ask_refresh->count) : "");
}

}  // namespace

// The asks that one node keeps are repeated together. Node 0 keeps the first one from the start, the second half a
// refresh interval later. When the first is due, one datagram repeats both, and so on once a refresh interval. Node 0
// said of each that it keeps it, so they are not named: the datagram gives their number and the digest of their names,
// and node 0 confirms it.
TEST(node_refreshes_all_asks_kept_at_one_node_together)
{
	BeforeStep0 fixture;
	const uint32_t digest = name_digest(fixture.stage_output) ^ name_digest(fixture.partial_sum_0);
	const uint64_t began = fixture.now, refresh_interval = fixture.node.env.timing.refresh_interval;
	std::string all;  // how each datagram to node 0 repeats either ask, once it keeps both
	bool was_refreshed = false;
	while (fixture.now < began + 4 * refresh_interval) {
		// node 0 says that it is there, and that it keeps what it was asked for
		NodeMessage message = fixture.producer_message(0);
		const bool keeps_both = fixture.now > began + refresh_interval / 2;
		if (fixture.net.asked(0, fixture.stage_output))
			message.answers.push_back(kept_answer(fixture.stage_output));
		if (fixture.net.asked(0, fixture.partial_sum_0))
			message.answers.push_back(
				keeps_both ? kept_answer(fixture.partial_sum_0) : Answer{ fixture.partial_sum_0 });
		Datagram answer = fixture.make_datagram(message);
		if (was_refreshed)
			answer.kept_ask_refresh_answer =
				KeptAskRefresh::Answer{ .matches = true, .refresh_digest = digest };
		was_refreshed = false;
		fixture.receive(answer);
		for (const Sent &datagram : fixture.sent_after(fixture.retry_interval())) {
			const std::string how = how_repeated(fixture, datagram);
			if (datagram.to != 0 || how.empty() || fixture.now <= began + refresh_interval * 3 / 4)
				continue;
			all += how + " ";
			if (datagram.kept_ask_refresh) {
				CHECK(datagram.kept_ask_refresh->digest == digest);
				was_refreshed = true;
			}
		}
	}
	CHECK(all == "=2 =2 =2 ", all);
}

namespace {

// Node 0 keeps both asks from the start, each time they are asked by name.
struct BothKept : BeforeStep0 {
	Incarnation incarnation_0{ .number = 1, .nonce = 2 };  // node 0's
	uint32_t digest = 0;                                   // of the last refresh

	// Node 0 says that it is there, that it keeps what it was just asked for by name, and this about the refresh.
	void hear_node_0(std::optional<KeptAskRefresh::Answer> refresh = {})
	{
		NodeMessage message = producer_message(0);
		message.incarnation = incarnation_0;
		for (const ValueName &name : { stage_output, partial_sum_0 })
			if (net.asked(0, name))
				message.answers.push_back(kept_answer(name));
		Datagram answer = this->make_datagram(message);
		answer.kept_ask_refresh_answer = refresh;
		receive(answer);
		net.sent.clear();
	}
	std::string next_repeat()  // how it repeats them a retry interval later ("": it does not)
	{
		advance(retry_interval());
		std::string how;
		for (const Sent &datagram : net.sent)
			if (datagram.to == 0) {
				how += how_repeated(*this, datagram);
				if (datagram.kept_ask_refresh)
					digest = datagram.kept_ask_refresh->digest;
			}
		return how;
	}
	// The first repeat before `until`, with node 0 answering all the while. That repeat is not answered yet.
	std::string first_repeat(uint64_t until)
	{
		std::string how;
		while (now < until && how.empty()) {
			hear_node_0();
			how = next_repeat();
		}
		return how;
	}
};

}  // namespace

// A refresh counts only if it is confirmed with the digest it gave. If node 0 says that its asks differ, confirms
// another digest, or says nothing of it, both asks are repeated by name. Once node 0 says again that it keeps them, the
// next repeat is a refresh.
TEST(node_repeats_asks_by_name_when_their_refresh_is_not_confirmed)
{
	enum class Answered { matches, differs, other_digest, nothing };
	for (const Answered answered :
		{ Answered::matches, Answered::differs, Answered::other_digest, Answered::nothing }) {
		const std::string what = std::format("case {}", (int)answered);
		BothKept fixture;
		const uint64_t refresh_interval = fixture.node.env.timing.refresh_interval;
		std::string how = fixture.first_repeat(fixture.now + 2 * refresh_interval);
		CHECK(how == "=2" &&
				fixture.digest ==
					(name_digest(fixture.stage_output) ^ name_digest(fixture.partial_sum_0)),
			how);
		std::optional<KeptAskRefresh::Answer> answer;
		if (answered == Answered::matches)
			answer = { .matches = true, .refresh_digest = fixture.digest };
		if (answered == Answered::differs)
			answer = { .matches = false, .refresh_digest = fixture.digest };
		if (answered == Answered::other_digest)
			answer = { .matches = true, .refresh_digest = fixture.digest ^ 1 };
		fixture.hear_node_0(answer);
		how = fixture.next_repeat();
		CHECK(how == (answered == Answered::matches ? "" : "hp"), what + ": " + how);
		// Now they are kept: nothing for most of a refresh interval, then a refresh.
		how = fixture.first_repeat(fixture.now + refresh_interval * 3 / 4);
		CHECK(how.empty(), what + ": " + how);
		how = fixture.first_repeat(fixture.now + refresh_interval);
		CHECK(how == "=2", what + ": " + how);
	}
}

// A node that restarted has said of no ask in this incarnation that it keeps it, so both are repeated by name.
TEST(node_repeats_asks_by_name_when_the_node_that_kept_them_restarted)
{
	BothKept fixture;
	const uint64_t began = fixture.now, refresh_interval = fixture.node.env.timing.refresh_interval;
	CHECK(fixture.first_repeat(began + refresh_interval / 2).empty());
	fixture.incarnation_0.nonce++;
	std::string how = fixture.first_repeat(began + refresh_interval);
	CHECK(how == "hp", how);
	CHECK(fixture.first_repeat(fixture.now + refresh_interval * 3 / 4).empty());
	how = fixture.first_repeat(fixture.now + refresh_interval);
	CHECK(how == "=2", how);  // kept by this incarnation, as it said
}

// A refresh from a node that left asks here. If its number and digest match what is kept for that node, the refresh is
// confirmed and those asks are kept on, as if repeated. If not, it is denied and none is kept on. Node 3 left an ask
// for the stage's output and does not name it again. Refreshed every refresh interval, the ask outlives the three
// intervals an ask is kept, and the value is sent once made. With no refresh, or with a wrong number or digest, the ask
// expires, and the value is not sent.
TEST(node_keeps_asks_on_when_their_refresh_matches)
{
	struct Case {
		const char *what;
		int count;            // how many asks the refresh covers (0: no refresh)
		uint32_t other_bits;  // the bits in which its digest is wrong
		bool matches;
	};
	for (const Case &test_case : { Case{ .what = "nothing said", .count = 0, .other_bits = 0, .matches = false },
		     Case{ .what = "as it is", .count = 1, .other_bits = 0, .matches = true },
		     Case{ .what = "as of two", .count = 2, .other_bits = 0, .matches = false },
		     Case{ .what = "as of another", .count = 1, .other_bits = 1, .matches = false } }) {
		OnTheLastStage fixture;
		const ValueName output = stage_output_name(fixture.request_a, 1, 0);
		std::optional<KeptAskRefresh> refresh;
		if (test_case.count > 0)
			refresh = { .count = (uint16_t)test_case.count,
				.digest = name_digest(output) ^ test_case.other_bits };
		// Node 3 sends these asks and this refresh. Returns what it is answered about the refresh.
		const auto hear = [&](const std::vector<Ask> &asks, const std::optional<KeptAskRefresh> &refresh) {
			Datagram datagram = fixture.make_datagram({ .node = 3,
				.shard = 3,
				.computed_request = fixture.request_a,
				.asks = asks,
				.wants_answer = true });
			datagram.kept_ask_refresh = refresh;
			fixture.net.sent.clear();
			fixture.receive(datagram);
			std::optional<KeptAskRefresh::Answer> answer;
			for (const Sent &sent : fixture.net.sent)
				if (sent.to == 3 && sent.kept_ask_refresh_answer)
					answer = sent.kept_ask_refresh_answer;
			return answer;
		};
		CHECK(!hear({ Ask{ output } }, {}));
		for (int k = 0; k < 4; k++) {  // four refresh intervals: an ask is kept for three
			for (const uint64_t until = fixture.now + fixture.node.env.timing.refresh_interval;
				fixture.now < until;)
				fixture.tick();
			const std::optional<KeptAskRefresh::Answer> answer = hear({}, refresh);
			CHECK(answer.has_value() == refresh.has_value(), test_case.what);
			CHECK(!answer ||
					(answer->matches == test_case.matches &&
						answer->refresh_digest == refresh->digest),
				test_case.what);
		}
		fixture.net.sent.clear();
		fixture.finish_stage_output();
		CHECK(fixture.lane.is_in_memory(output));
		CHECK((fixture.net.count_pieces(3, output) > 0) == test_case.matches, test_case.what);
	}
}

// ---- a value searched for while a node keeps its ask

// While the producer keeps the ask, the value is also searched for at other nodes: at once and one node a retry
// interval if the producer is behind, else one node a refresh interval. It is behind if nodes of its stage or of later
// ones are more than a step further, or if a token has been made; a prompt's tokens, known from the start, do not
// count. Node 3 lacks stage 0's output; its counterpart is node 2. Nodes 0, 4, 6 and 8 may hold the value. Nodes 1, 5
// and 7, on its own shard, are more likely to, and are asked together once a refresh interval.
TEST(node_searches_faster_for_a_value_when_the_node_keeping_its_ask_is_behind)
{
	struct Case {
		const char *what;
		int32_t step, kv_cache_step, other = no_step;  // the step whose input is missing; the step node 2's KV
							       // cache is through; node 4's
		bool has_token = false;                        // the first token is in its header
		bool is_behind;
	};
	const Case cases[] = {
		{ .what = "it began again", .step = 4, .kv_cache_step = before_first_step, .is_behind = true },
		{ .what = "as far as the node that asks", .step = 4, .kv_cache_step = 3, .is_behind = false },
		{ .what = "all begin", .step = 0, .kv_cache_step = before_first_step, .is_behind = false },
		{ .what = "another a step on",
			.step = 0,
			.kv_cache_step = before_first_step,
			.other = 0,
			.is_behind = false },
		{ .what = "another steps on",
			.step = 0,
			.kv_cache_step = before_first_step,
			.other = 2,
			.is_behind = true },
		{ .what = "a token is made",
			.step = 0,
			.kv_cache_step = before_first_step,
			.has_token = true,
			.is_behind = true },
	};
	const RequestId request_a{ 9, 1 };  // a prompt of five steps
	for (const Case &test_case : cases) {
		OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1), .id = 3 });
		const ValueName missing = stage_output_name(request_a, 0, test_case.step);
		fixture.begin_request(
			Request{ .id = request_a, .n_gen = 4, .chunk_len = 2, .prompt = std::vector<int32_t>(10, 11) });
		if (test_case.has_token) {
			fixture.last_node_message.request_reports.front().held_token_count = 1;
			fixture.hear_last_node();
			fixture.receive_value(token_name(request_a, 4), Bytes{ 33, 0, 0, 0 });
		}
		Bytes of_two_tokens(20, 'a');  // the number of tokens, the tokens, the hidden state
		const int32_t tokens[] = { 2, 11, 11 };
		memcpy(of_two_tokens.data(), tokens, sizeof(tokens));
		for (int32_t step = 0; step < test_case.step; step++) {
			fixture.receive_value(stage_output_name(request_a, 0, step), of_two_tokens);
			CHECK(fixture.compute.jobs.size() == (size_t)step + 1 &&
				fixture.compute.jobs.back().step == step);
			fixture.compute_step();
			fixture.finish_writes();
		}
		// A node of stage 0 says how far it is. Node 2 also says that it keeps the ask.
		const auto hear_kv_cache_step = [&](int node, int32_t kv_cache_step) {
			NodeMessage message{ .node = node,
				.shard = 0,
				.computed_request = request_a,
				.record = { .kv_cache_step = kv_cache_step, .has_request = true } };
			const auto last_stamp = fixture.net.last_stamps.find(node);
			message.echo = last_stamp != fixture.net.last_stamps.end() ? last_stamp->second : Stamp{};
			if (node == 2)
				message.answers = { kept_answer(missing) };
			fixture.hear(message);
		};
		if (test_case.other != no_step)
			hear_kv_cache_step(4, test_case.other);
		hear_kv_cache_step(2, test_case.kv_cache_step);

		// The times at which the others are asked for it from here on: one of nodes 0, 4, 6 and 8 each time,
		// and those of its own shard, seen by node 5. They are asked only for what they hold, so none keeps the
		// ask.
		const uint64_t began = fixture.now, refresh_interval = fixture.node.env.timing.refresh_interval,
			       time_step = fixture.retry_interval();
		std::vector<uint64_t> others_asked_at, own_shard_asked_at;
		std::set<int> asked_nodes;
		while (fixture.now < began + 3 * refresh_interval + refresh_interval / 2) {
			for (const Sent &datagram : fixture.sent_after(time_step))
				for (const Ask &ask : datagram.asks) {
					if (ask.name != missing || datagram.to == 2)
						continue;
					CHECK(ask.only_if_held);
					if (datagram.to % 2 == 0) {
						others_asked_at.push_back(fixture.now - began);
						asked_nodes.insert(datagram.to);
					} else if (datagram.to == 5)
						own_shard_asked_at.push_back(fixture.now - began);
				}
			for (int node : fixture.net.receivers())  // each answers; only node 2 speaks of the request
				if (node == 2)
					hear_kv_cache_step(2, test_case.kv_cache_step);
				else if (node == fixture.last_node) {
					fixture.last_node_message.echo = fixture.net.last_stamps.at(node);
					fixture.hear_last_node();
				} else
					fixture.hear_presence(node, node % 2);
		}
		const std::string found =
			std::format("{}: {} of the others asked, the first after {} ms", test_case.what,
				others_asked_at.size(), others_asked_at.empty() ? 0 : others_asked_at[0] / 1000000);
		const uint64_t retry_interval = fixture.node.env.timing.retry_interval({});
		if (test_case.is_behind) {
			CHECK(others_asked_at.size() > 20 && asked_nodes == (std::set<int>{ 0, 4, 6, 8 }), found);
			CHECK(others_asked_at[0] <= 2 * retry_interval && others_asked_at[3] <= 6 * retry_interval,
				found);
			CHECK(own_shard_asked_at.size() <= 4, found);
		} else {
			CHECK(others_asked_at.size() >= 2 && others_asked_at.size() <= 3 &&
					asked_nodes.size() == others_asked_at.size(),
				found);
			CHECK(others_asked_at[0] >= refresh_interval - time_step &&
					others_asked_at[0] <= refresh_interval + 2 * time_step,
				found);
			CHECK(own_shard_asked_at.size() <= 3, found);
		}
	}
}
