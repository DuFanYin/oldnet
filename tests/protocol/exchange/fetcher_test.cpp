// Tests of the fetching side (protocol/exchange/fetcher.h): which local place takes a piece, how asks are packed into
// datagrams, and what holds whatever an attached optimization answers (FetchHook).
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <vector>

#include "protocol/exchange/fetcher.h"
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetcher_fixture.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using namespace fetcher_fixture;
using lane_fixture::OneLane;

namespace {

// A hook that leaves every ask where the test says, and records what it is asked and told.
struct Attached : FetchHook {
	ProducerChoice choice;
	std::map<ValueName, int> choice_counts;  // how often it was asked for a producer, by value
	std::set<ValueName> ended_values;        // the values whose fetch ended
	std::map<ValueName, int> answer_counts;  // how often it was told of an answer, by value
	ProducerChoice choose_producer(LocalPlace, const MissingValue &missing_value, const FetchState &, Time) override
	{
		choice_counts[missing_value.name]++;
		return choice;
	}
	ExtraSearch find_extra_search(LocalPlace, const MissingValue &, const FetchState &, Time) override
	{
		return {};
	}
	std::vector<Ask> take_asks_to_repeat(LocalPlace, const MissingValue &, const FetchState &, bool, Time) override
	{
		return {};
	}
	std::map<int32_t, CombinedRefresh> take_refreshes() override { return {}; }
	void on_answer(LocalPlace, const Answer &answer, const AnswerSource &) override
	{
		answer_counts[answer.name]++;
	}
	void on_answer(const KeptAskRefresh::Answer &, const AnswerSource &) override {}
	std::vector<Deadline> on_piece(
		LocalPlace, const ValueName &, const FetchTable::PieceResult &, int32_t, Time) override
	{
		return {};
	}
	std::vector<Deadline> on_value_put(const ValueName &, Time) override { return {}; }
	void on_nodes_changed(const std::vector<int32_t> &) override {}
	void on_fetch_ended(LocalPlace, const ValueName &name) override { ended_values.insert(name); }
	void on_run_changed() override {}
};

}  // namespace

TEST(fetcher_gives_a_piece_to_the_local_places_that_are_missing_it)
{
	OneLane node;
	const RequestId other{ 6, 1 };  // a request this lane does not compute
	const auto accepting_local_places = [&](const ValueName &name) {
		std::vector<LocalPlace> out;
		for (LocalPlace local_place : all_local_places)
			if (can_use(local_place, name, node.lane, node.headers))
				out.push_back(local_place);
		return out;
	};
	const ValueName output = stage_output_name(node.request, 0, 1), token = token_name(node.request, 1);
	CHECK(accepting_local_places(weights_name(0, 0)) == std::vector<LocalPlace>{ LocalPlace::stored_objects } &&
		accepting_local_places(tables_name(0, 0)) == std::vector<LocalPlace>{ LocalPlace::stored_objects });
	// there is no run yet
	CHECK(accepting_local_places(output) == std::vector<LocalPlace>{ LocalPlace::stored_objects } &&
		accepting_local_places(request_name(node.request)) == std::vector<LocalPlace>{ LocalPlace::logs });
	node.begin_request();
	CHECK(accepting_local_places(output) ==
			(std::vector<LocalPlace>{ LocalPlace::stored_objects, LocalPlace::run }) &&
		accepting_local_places(stage_output_name(other, 0, 1)) ==
			std::vector<LocalPlace>{ LocalPlace::stored_objects });
	CHECK(accepting_local_places(request_name(node.request)) ==
			(std::vector<LocalPlace>{ LocalPlace::logs, LocalPlace::run }) &&
		accepting_local_places(token) == (std::vector<LocalPlace>{ LocalPlace::logs, LocalPlace::run }));
	CHECK(accepting_local_places(token_name(other, 1)) == std::vector<LocalPlace>{ LocalPlace::logs });
	node.put_request();
	CHECK(accepting_local_places(request_name(node.request)).empty());  // its header has it
	node.lane.run()->put_value(output, encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
	CHECK(accepting_local_places(output) == std::vector<LocalPlace>{ LocalPlace::stored_objects });
}

TEST(fetcher_packs_asks_into_datagrams)
{
	const RequestId request{ 9, 1 };
	struct Sent {
		int32_t to;
		Datagram datagram;
	};
	std::vector<Sent> sent;
	int header_count = 0;
	const auto start_datagram = [&](int32_t to) {
		header_count++;
		Datagram datagram;
		datagram.node_record.shard = to;  // to tell the headers apart
		return datagram;
	};
	const auto send = [&](int32_t to, Datagram &&datagram) { sent.push_back(Sent{ to, std::move(datagram) }); };
	const auto ask = [&](int32_t step, bool only_if_held = false, bool is_for_lost_bytes = false) {
		return Ask{ stage_output_name(request, 0, step), 0, 100, only_if_held, Priority::step,
			is_for_lost_bytes };
	};
	const size_t asks_per_datagram = (max_datagram_bytes - datagram_bytes(Datagram{})) / ask_bytes;
	const auto steps = [](const Datagram &datagram) {
		std::vector<int32_t> out;
		for (const Ask &ask_said : datagram.asks)
			out.push_back(ask_said.name.step);
		return out;
	};
	const auto consecutive = [](int32_t first, size_t count) {
		std::vector<int32_t> out;
		for (size_t i = 0; i < count; i++)
			out.push_back(first + static_cast<int32_t>(i));
		return out;
	};
	{
		// two full datagrams of asks and one more for node 5, one ask for node 3, and an answer wanted from
		// node 4
		OutgoingAsks asks;
		asks.add_probe(4);
		for (size_t index = 0; index < 2 * asks_per_datagram + 1; index++) {
			asks.add(5, ask(static_cast<int32_t>(index)));
			if (index == 0)
				asks.add(3, ask(9000));
		}
		pack_asks(std::move(asks), start_datagram, send);
		CHECK(sent.size() == 5 && header_count == 5,
			std::format("{} sent, {} heads", sent.size(), header_count));
		if (sent.size() != 5)
			return;
		std::vector<int32_t> to;
		for (const Sent &one : sent) {
			to.push_back(one.to);
			CHECK(one.datagram.wants_answer && one.datagram.node_record.shard == one.to &&
				!one.datagram.kept_ask_refresh && datagram_bytes(one.datagram) <= max_datagram_bytes);
		}
		CHECK(to == (std::vector<int32_t>{ 5, 5, 3, 4, 5 }));
		CHECK(steps(sent[0].datagram) == consecutive(0, asks_per_datagram) &&
			steps(sent[1].datagram) ==
				consecutive(static_cast<int32_t>(asks_per_datagram), asks_per_datagram) &&
			steps(sent[4].datagram) == consecutive(static_cast<int32_t>(2 * asks_per_datagram), 1));
		CHECK(steps(sent[2].datagram) == std::vector<int32_t>{ 9000 } && sent[3].datagram.asks.empty());
	}
	{
		// A refresh of steps 0 to 2 goes first. The asks it replaces are in no datagram, and the first is full
		// with the others.
		sent.clear();
		OutgoingAsks asks;
		const KeptAskRefresh refresh{ 3, 77 };
		Datagram with_refresh;
		with_refresh.kept_ask_refresh = refresh;
		const size_t asks_beside_it = (max_datagram_bytes - datagram_bytes(with_refresh)) / ask_bytes;
		for (size_t i = 0; i < asks_beside_it + 1; i++)
			asks.add(5, ask(static_cast<int32_t>(i)));
		for (const Ask &ask_said : { ask(0), ask(1, true), ask(2, false, true), ask(3) })
			asks.add(5, ask_said);
		asks.add(6, ask(0));
		asks.refreshes[5] = FetchHook::CombinedRefresh{ refresh, { ask(0).name, ask(1).name, ask(2).name } };
		pack_asks(std::move(asks), start_datagram, send);
		CHECK(sent.size() == 3);
		if (sent.size() != 3)
			return;
		std::vector<int32_t> expected_steps = consecutive(3, asks_beside_it - 2);
		expected_steps.insert(expected_steps.end(), { 1, 2 });
		CHECK(sent[0].to == 5 && sent[0].datagram.kept_ask_refresh == refresh &&
			steps(sent[0].datagram) == expected_steps &&
			datagram_bytes(sent[0].datagram) <= max_datagram_bytes);
		CHECK(sent[1].to == 5 && !sent[1].datagram.kept_ask_refresh &&
			sent[1].datagram.asks == std::vector<Ask>{ ask(3) });
		CHECK(sent[2].to == 6 && steps(sent[2].datagram) == std::vector<int32_t>{ 0 } &&
			!sent[2].datagram.kept_ask_refresh);
	}
}

// As many asks as fit without the refresh, behind headers of every length modulo that of an ask.
TEST(fetcher_leaves_room_for_the_refresh_in_a_full_datagram)
{
	const RequestId request{ 9, 1 };
	const KeptAskRefresh refresh{ 1, 77 };
	for (size_t padding = 1; padding <= ask_bytes; padding++) {
		const auto start_datagram = [&](int32_t) {
			Datagram datagram;
			datagram.liveness_ages.assign(padding, 0);
			return datagram;
		};
		const size_t ask_count = (max_datagram_bytes - datagram_bytes(start_datagram(5))) / ask_bytes;
		OutgoingAsks asks;
		for (size_t step = 0; step < ask_count; step++)
			asks.add(5, Ask{ stage_output_name(request, 0, static_cast<int32_t>(step)), 0, 100 });
		// It names an ask that is not repeated now, so it replaces none of these.
		asks.refreshes[5] = FetchHook::CombinedRefresh{ refresh, { stage_output_name(request, 1, 0) } };
		std::vector<Datagram> sent;
		pack_asks(std::move(asks), start_datagram,
			[&](int32_t, Datagram &&datagram) { sent.push_back(std::move(datagram)); });
		size_t sent_count = 0;
		for (const Datagram &datagram : sent) {
			CHECK(datagram_bytes(datagram) <= max_datagram_bytes,
				std::format("{} bytes, {} of padding", datagram_bytes(datagram), padding));
			sent_count += datagram.asks.size();
		}
		CHECK(sent_count == ask_count && sent.front().kept_ask_refresh == refresh);
	}
}

// At least one node is asked, even before any says it stores the weights, and at most Link::max_providers are.
TEST(fetcher_pulls_from_as_many_nodes_as_store_the_weights)
{
	const Layout layout = make_block_layout(2, 1, 40, 1);
	GroupConfig group_config = OneLane::make_group_config(layout);
	for (ModelShape::StageShape &stage_shape : group_config.model.stages)
		stage_shape.weights_bytes = 64 * group_config.range_bytes;
	OneFetcher asker(0, layout, group_config);
	CHECK(asker.hosted_shard.start_pull() && asker.hosted_shard.is_pulling_own_shard());
	const int max_providers = group_config.link.max_providers();
	const auto count_providers = [&] {
		asker.prepare_asks();
		return static_cast<int>(std::as_const(asker.fetcher).find_table(LocalPlace::stored_objects)->size()) /
			StoredObjects::ranges_per_provider;
	};
	CHECK(count_providers() == 1);
	int storing_count = 0;
	for (int32_t node = 1; node < layout.N; node++) {
		if (layout.home_shard(node) != 0)
			continue;
		asker.receive_record(node, before_first_step);
		storing_count++;
		CHECK(count_providers() == std::min(storing_count, max_providers),
			std::format("{} store it, {} at most", storing_count, max_providers));
	}
	CHECK(storing_count > max_providers, std::format("{} store it, {} at most", storing_count, max_providers));
}

// The hook asks for ten refresh intervals, and the fetcher allows one, so that a failed node is noticed.
TEST(fetcher_looks_at_a_kept_ask_once_per_refresh_interval)
{
	OneFetcher asker;
	Attached hook;
	asker.fetcher.attach(&hook);
	asker.start_run();
	const ValueName name = stage_output_name(asker.request, 0, 0);
	hook.choice = { .node = 0, .is_soon = true };
	CHECK(nodes_asked_for(asker.prepare_asks(), name) == std::vector<int32_t>{ 0 });
	asker.now += asker.retry_interval;
	const uint64_t start = asker.now;
	hook.choice = { .node = 0,
		.is_soon = true,
		.is_ask_kept = true,
		.suspended_until = at(start) + 10 * asker.timing.refresh_interval };
	hook.choice_counts.clear();
	CHECK(nodes_asked_for(asker.prepare_asks(), name).empty() && hook.choice_counts[name] == 1);
	for (; at(asker.now + asker.retry_interval) < at(start) + asker.timing.refresh_interval;
		asker.now += asker.retry_interval)
		CHECK(nodes_asked_for(asker.prepare_asks(), name).empty() && hook.choice_counts[name] == 1,
			std::format("{} ms after", (asker.now - start) / 1000000));
	asker.now = (at(start) + asker.timing.refresh_interval).ns();
	hook.choice.is_ask_kept = false;
	CHECK(nodes_asked_for(asker.prepare_asks(), name) == std::vector<int32_t>{ 0 } &&
		hook.choice_counts[name] == 2);
}

// The priority is what the node has not been told. Stage 0's output of step 2 is first asked from node 3 for the log,
// and node 3 does not hold it. Once step 0 is computed, a coming step needs it.
TEST(fetcher_sends_an_ask_at_a_new_priority_at_once)
{
	OneFetcher asker;
	Attached hook;
	asker.fetcher.attach(&hook);
	asker.start_run();
	const ValueName name = stage_output_name(asker.request, 0, 2);
	const auto listed_priority = [&] {
		const FetchTable &table = *std::as_const(asker.fetcher).find_table(LocalPlace::run);
		const FetchState *fetch = table.find(name);
		return fetch ? std::optional(table.missing_value(*fetch).priority) : std::nullopt;
	};
	asker.receive_record(3, 2, 2);
	CHECK(nodes_asked_for(asker.prepare_asks(), name) == std::vector<int32_t>{ 3 } &&
		listed_priority() == Priority::background);
	asker.receive_answer(3, name, false);
	hook.choice = { .node = 0, .is_soon = true, .is_ask_kept = true };
	asker.lane.run()->put_value(
		stage_output_name(asker.request, 0, 0), encode_stage_output({ 11 }, std::vector<char>(8, 'h')));
	asker.advance();
	asker.lane.run()->on_step_done(0, StepResult{ true, 33 });
	asker.advance();
	asker.now += asker.retry_interval;
	CHECK(nodes_asked_for(asker.prepare_asks(), name) == std::vector<int32_t>{ 0 } &&
		listed_priority() == Priority::step);
	asker.now += asker.retry_interval;
	CHECK(nodes_asked_for(asker.prepare_asks(), name).empty());  // nothing new to say
}

// The request takes memory from its first piece on, although the node computes nothing yet. The budget has room for one
// request from every requester at once.
TEST(fetcher_counts_the_memory_of_an_arriving_request)
{
	OneFetcher asker;
	const int32_t requester = asker.request.requester;
	asker.receive_record(requester, before_first_step);
	const RequestReport reports[] = { { asker.request, 0 } };
	asker.headers.merge_reports(requester, reports, 0, true, [](int32_t) { return true; });
	asker.fetcher.record_report(requester, reports[0]);
	CHECK(nodes_asked_for(asker.prepare_asks(), request_name(asker.request)) == std::vector<int32_t>{ requester } &&
		asker.fetcher.memory_bytes() == 0);
	const uint32_t request_bytes = static_cast<uint32_t>(max_request_bytes(asker.env.config.n_ctx));
	asker.receive_piece(requester, request_name(asker.request),
		std::max(request_bytes, 3 * static_cast<uint32_t>(piece_bytes)));
	CHECK(asker.fetcher.memory_bytes() == std::max<uint64_t>(request_bytes, 3 * piece_bytes));
	GroupConfig one_requester = asker.env.config, two_requesters = asker.env.config;
	one_requester.max_requesters = 1;
	two_requesters.max_requesters = 2;
	const auto budget = [&](const GroupConfig &config) {
		return Fetcher::max_memory_bytes(asker.layout, config, 1, 0);
	};
	CHECK(budget(two_requesters) - budget(one_requester) >= request_bytes + piece_bytes);
}

// A request that no run needs is asked only from the node that reported it. That node says that it does not hold it, or
// that it does and then sends nothing.
TEST(fetcher_asks_the_only_node_that_reported_a_value_again_a_retry_interval_after_it_gave_none)
{
	for (const bool says_it_holds : { false, true }) {
		OneFetcher asker;
		const ValueName name = request_name(asker.request);
		const int32_t requester = asker.request.requester;
		const RequestReport reports[] = { { asker.request, 0 } };
		asker.headers.merge_reports(requester, reports, 0, true, [](int32_t) { return true; });
		asker.fetcher.record_report(requester, reports[0]);
		const auto ask = [&] {
			asker.receive_record(requester, before_first_step);
			return nodes_asked_for(asker.prepare_asks(), name);
		};
		for (int round = 0; round < 3; round++) {
			CHECK(ask() == std::vector<int32_t>{ requester },
				std::format("round {}, it says it holds the value: {}", round, says_it_holds));
			asker.receive_answer(requester, name, says_it_holds);
			CHECK(ask().empty());
			asker.now += asker.retry_interval;
		}
	}
}

// What it asked for may have come, and wait behind the datagrams that it has yet to read.
TEST(fetcher_asks_again_later_by_as_long_as_datagrams_wait_to_be_read)
{
	OneFetcher asker;
	const ValueName name = request_name(asker.request);
	const RequestReport report{ asker.request, 0 };
	asker.headers.merge_reports(asker.request.requester, { &report, 1 }, 0, true, [](int32_t) { return true; });
	asker.fetcher.record_report(asker.request.requester, report);
	const auto is_asked = [&] {
		asker.receive_record(asker.request.requester, before_first_step);
		return !nodes_asked_for(asker.prepare_asks(), name).empty();
	};
	CHECK(is_asked());
	asker.membership.set_reading_lag(Duration::from_ns(asker.retry_interval));
	asker.now += asker.retry_interval;
	CHECK(!is_asked());
	asker.now += asker.retry_interval;
	CHECK(is_asked());
	asker.membership.set_reading_lag({});
	asker.now += asker.retry_interval;
	CHECK(is_asked(), "it has read all that came");
}

// An answer is recorded as often when it comes with others in one datagram as when it comes alone: a second time would
// count as the node saying the same again.
TEST(fetcher_records_each_answer_of_a_datagram_once)
{
	OneFetcher asker;
	Attached hook;
	asker.fetcher.attach(&hook);
	asker.start_run();
	const ValueName first = stage_output_name(asker.request, 0, 0), second = stage_output_name(asker.request, 0, 1);
	const auto hear_answers = [&](const std::vector<ValueName> &names) {
		Datagram datagram = asker.make_datagram(0);
		for (const ValueName &name : names)
			datagram.answers.push_back(Answer{ .name = name, .kind = Answer::Kind::ask_kept });
		asker.fetcher.record_answers(datagram);
	};
	hear_answers({ first });
	const int alone = hook.answer_counts[first];
	hear_answers({ first, second });
	CHECK(alone > 0 && hook.answer_counts[first] == 2 * alone && hook.answer_counts[second] == alone,
		std::format("alone {}, then {} and {}", alone, hook.answer_counts[first], hook.answer_counts[second]));
}

// It is told at the next asks, and of no other value.
TEST(fetcher_tells_the_hook_which_fetches_ended)
{
	OneFetcher asker;
	Attached hook;
	asker.fetcher.attach(&hook);
	asker.start_run();
	const ValueName name = stage_output_name(asker.request, 0, 0);
	hook.choice = { .node = 0, .is_soon = true };
	CHECK(nodes_asked_for(asker.prepare_asks(), name).size() == 1);
	hook.ended_values.clear();
	asker.lane.run()->put_value(name, encode_stage_output({ 11 }, std::vector<char>(8, 'h')));
	asker.prepare_asks();
	CHECK(hook.ended_values == std::set<ValueName>{ name });
}

// What the node is to pull into its storage besides the weights comes behind them. One that only adds a copy is not
// begun while a range of weights is to be fetched; one that is being fetched goes on, and one that something waits for
// is begun.
TEST(fetcher_begins_no_extra_copy_for_the_storage_while_weights_are_fetched)
{
	const Layout layout = make_block_layout(2, 1, 8, 1);
	GroupConfig group_config = OneLane::make_group_config(layout);
	for (ModelShape::StageShape &stage_shape : group_config.model.stages)
		stage_shape.weights_bytes = 64 * group_config.range_bytes;
	OneFetcher asker(0, layout, group_config);
	const auto value = [&](int32_t shard, int32_t range, Priority priority) {
		return MissingValue{ .name = snapshot_name(asker.request, shard, 1, range), .priority = priority };
	};
	const MissingValue begun = value(1, 0, Priority::extra_copy), later = value(1, 1, Priority::extra_copy),
			   waited_for = value(0, 0, Priority::step);
	const FetchTable &table = *std::as_const(asker.fetcher).find_table(LocalPlace::stored_objects);
	asker.prepare_asks({}, { .missing_values = { begun } });
	CHECK(table.find(begun.name), "nothing more urgent is fetched: it is begun");
	CHECK(asker.hosted_shard.start_pull());
	asker.prepare_asks({}, { .missing_values = { begun, later } });
	CHECK(table.find(weights_name(0, 0)) && table.find(begun.name) && !table.find(later.name));
	asker.prepare_asks({}, { .missing_values = { waited_for }, .priority = Priority::step });
	CHECK(table.find(waited_for.name));
}

// The log's backfill is asked for as what a step waits for while the request waits for this node: its stage has gone
// on, and everybody on its shard says that they are no farther than it. It takes provider slots all the same. While
// another on the shard is farther, or has not said how far it is since the stage's logs last grew, or its own next step
// is the stage's last, it holds up nothing. The one that has not said it is asked.
TEST(fetcher_backfills_as_for_a_step_while_the_request_waits_for_this_node)
{
	const Layout layout = lane_fixture::two_by_two();
	const auto backfill_priorities = [&](OneFetcher &asker) {
		asker.prepare_asks();
		std::set<Priority> priorities;
		for (const MissingValue &missing_value :
			std::as_const(asker.fetcher).find_table(LocalPlace::run)->missing_values())
			if (missing_value.is_for_log()) {
				CHECK(needs_slot(missing_value));
				priorities.insert(missing_value.priority);
			}
		return priorities;
	};
	OneFetcher asker(2, layout, OneLane::make_group_config(layout));  // node 6 is on its shard, node 3 on its stage
	asker.start_run();
	asker.receive_record(3, 3, 3);
	const std::vector<OutgoingAsks::OutgoingAsk> sent = asker.prepare_asks().all;
	CHECK(std::ranges::any_of(sent, [](const auto &outgoing) { return outgoing.node == 6; }));
	CHECK(backfill_priorities(asker) == std::set<Priority>{ Priority::background });
	asker.now += asker.retry_interval;
	asker.receive_record(6, before_first_step);
	asker.receive_record(3, 3, 3);
	CHECK(backfill_priorities(asker) == std::set<Priority>{ Priority::step });
	asker.now += asker.retry_interval;
	asker.receive_record(6, 3, 3);
	CHECK(backfill_priorities(asker) == std::set<Priority>{ Priority::background });
	asker.now += asker.retry_interval;
	asker.receive_record(6, before_first_step);
	CHECK(backfill_priorities(asker) == std::set<Priority>{ Priority::step }, "the one farther was wiped");
	asker.now += asker.retry_interval;
	peers_fixture::receive_record(asker.membership, RequestId{ asker.request.requester, asker.request.number + 1 },
		3, 6, layout.home_shard(6), 3, asker.now, asker.now, -1);
	CHECK(backfill_priorities(asker) == std::set<Priority>{ Priority::step }, "its KV cache is of another request");
	OneFetcher at_the_end(2, layout, OneLane::make_group_config(layout));
	at_the_end.start_run();
	at_the_end.receive_record(3, 0, 0);
	CHECK(backfill_priorities(at_the_end).empty() && !at_the_end.fetcher.catch_up().is_holding_up());
}

// A node is asked for no more of the backfill at once than it keeps asks for. What is beyond waits for it, and is not
// asked of nodes that are not known to hold it.
TEST(fetcher_asks_a_holder_for_no_more_of_the_backfill_than_it_keeps_asks_for)
{
	const Layout layout = lane_fixture::two_by_two();
	GroupConfig group_config = OneLane::make_group_config(layout);
	group_config.link.up_mbit = 0.5;
	group_config.link.down_mbit = 2.5;
	OneFetcher asker(2, layout, group_config);
	const size_t most = asker.env.timing.max_kept_asks(group_config.link)[Priority::step];
	asker.start_run();
	asker.receive_record(6, before_first_step);
	asker.receive_record(3, 3, 3);
	std::set<ValueName> of_the_holder, of_others;
	for (int i = 0; i < 3; i++, asker.now += asker.retry_interval) {
		const OutgoingAsks outgoing = asker.prepare_asks();
		const FetchTable &table = *std::as_const(asker.fetcher).find_table(LocalPlace::run);
		for (const OutgoingAsks::OutgoingAsk &outgoing_ask : outgoing.all)
			if (outgoing_ask.ask && table.missing_value(*table.find(outgoing_ask.ask->name)).is_for_log())
				(outgoing_ask.node == 3 ? of_the_holder : of_others).insert(outgoing_ask.ask->name);
	}
	const auto backfill =
		std::ranges::count_if(std::as_const(asker.fetcher).find_table(LocalPlace::run)->missing_values(),
			[](const MissingValue &missing_value) { return missing_value.is_for_log(); });
	CHECK(of_the_holder.size() == most && backfill > static_cast<std::ptrdiff_t>(most) && of_others.empty(),
		std::format("{} of {}, {} of others", of_the_holder.size(), backfill, of_others.size()));
}

// What is pulled with a snapshot goes into the log that it was asked for. The value's name does not say which: the
// output of stage 0 is in the log of stage 1 too. No step waits for its write.
TEST(fetcher_puts_a_value_pulled_with_a_snapshot_in_the_log_it_is_for)
{
	OneFetcher asker(0);
	asker.stored_objects.restore({ 0 }, {});
	asker.start_run();
	const ValueName output = stage_output_name(asker.request, 0, 3);
	asker.prepare_asks({},
		{ .missing_values = { { .name = output, .log_stage = 1, .priority = Priority::extra_copy } },
			.priority = Priority::extra_copy });
	asker.receive_piece(1, output, piece_bytes);
	const Log *log = asker.logs.find(LogId{ asker.request, 1 });
	CHECK(log && log->contains(output) && log->unwritten_values(LoggedFor::snapshot).size() == 1);
	CHECK(asker.logs.all().size() == 1 && asker.logs.count_unwritten_steps() == 0);
}

// An extra copy of weights waits for a snapshot that a step waits for, also while nothing of that can be asked for
// because what came is still to be written. Once every candidate has said that it does not hold it, the copy is begun.
TEST(fetcher_begins_no_extra_copy_before_an_urgent_pull_unless_nobody_holds_that)
{
	const Layout layout = make_block_layout(2, 1, 8, 1);
	GroupConfig group_config = OneLane::make_group_config(layout);
	for (ModelShape::StageShape &stage_shape : group_config.model.stages)
		stage_shape.weights_bytes = 64 * group_config.range_bytes;
	OneFetcher asker(0, layout, group_config);
	CHECK(asker.hosted_shard.start_pull());
	const FetchTable &table = *std::as_const(asker.fetcher).find_table(LocalPlace::stored_objects);
	const ValueName snapshot = snapshot_name(asker.request, 0, 1, 0);
	const MoreForStorage urgent{ .missing_values = { { .name = snapshot, .priority = Priority::step } },
		.priority = Priority::step };
	const ShardPeers with_a_first{ .lowest_alive_below_self = 1 };  // that one pulls the shard first
	const auto is_copy_begun = [&] { return table.find(weights_name(0, 0)) != nullptr; };
	asker.prepare_asks(with_a_first, { .missing_values = {}, .priority = Priority::step });
	CHECK(!is_copy_begun());
	int asked = 0;
	for (int i = 0; i < 40 && !is_copy_begun(); i++, asker.now += asker.retry_interval) {
		for (int32_t node = 1; node < 8; node++)
			asker.receive_record(node, before_first_step);
		for (int32_t node : nodes_asked_for(asker.prepare_asks(with_a_first, urgent), snapshot)) {
			asker.receive_answer(node, snapshot, false);
			asked++;
		}
	}
	CHECK(is_copy_begun() && asked >= 3);
}
