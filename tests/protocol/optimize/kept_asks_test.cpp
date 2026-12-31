// Tests of kept asks (protocol/optimize/kept_asks.h): the fetching side, then the providing side on a node with a lane,
// a storage and an uplink of its own.
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/optimize/kept_asks.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetcher_fixture.h"
#include "tests/protocol/exchange/provider_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using namespace provider_fixture;
using namespace fetcher_fixture;

namespace {

// Whether the node confirms this refresh.
bool is_refresh_confirmed(OneProvider &fixture, int32_t node, const KeptAskRefresh &refresh)
{
	Datagram datagram;
	datagram.sender = node;
	datagram.kept_ask_refresh = refresh;
	return fixture.provider.answer_asks(datagram, fixture.node_record, at(fixture.now)).refresh_answer->matches;
}

}  // namespace

// ---- the fetching side

// Node 1 asks for the output of stage 0 for step 3, and no node is known to hold it. By the layout its counterpart is
// node 0, which was never heard from. When node 0 has failed, node 2 stands in for it. Once a stand-in answers it is
// judged by its record like any other node, and of two equal ones the counterpart is taken.
TEST(kept_asks_a_stand_in_comes_after_any_answering_producer_until_it_answers)
{
	// Node 4 will produce step 3 next, or as its fourth step.
	for (int32_t kv_cache_step : { 2, -1 }) {
		OneFetcher fixture;
		fixture.start_run();
		const MissingValue missing_value{ stage_output_name(fixture.request, 0, 3) };
		FetchState fetch;
		const auto choose = [&] {
			fixture.prepare_asks();
			fetch.start_attempt(fixture.fetcher.holders().counterpart(missing_value),
				fixture.fetcher.holders().pairing(missing_value), false, at(fixture.now));
			const FetchHook::ProducerChoice choice = fixture.kept_ask_fetcher.choose_producer(
				LocalPlace::run, missing_value, fetch, at(fixture.now));
			return std::pair{ choice.node, choice.is_soon };
		};
		CHECK(choose() == std::pair(0, true));
		fixture.receive_record(4, kv_cache_step);
		CHECK(choose() == std::pair(0, true));  // the layout's own counterpart
		// Node 0 fails: nothing is heard of it for a failure timeout. Node 2 stands in for it; node 4 says that
		// node 2 is alive.
		for (const uint64_t failed_at =
				(at(fixture.now) + fixture.timing.failure_timeout + ns(common::ms_to_ns(100))).ns();
			fixture.now < failed_at; fixture.now += common::ms_to_ns(50))
			fixture.receive_record(4, kv_cache_step, before_first_step, 2);
		fixture.receive_record(4, kv_cache_step, before_first_step, 2);
		CHECK(choose() == std::pair(4, kv_cache_step == 2) &&
			fixture.membership.liveness().is_failed(0, at(fixture.now)) && fetch.counterpart() == 2 &&
			fixture.fetcher.holders().is_stand_in(missing_value, 2, at(fixture.now)));
		Datagram datagram = fixture.make_datagram(2);  // it computes no request yet
		datagram.node_record.shard = 0;
		datagram.node_record.is_loaded = true;
		fixture.membership.record_datagram(datagram, at(fixture.now));
		CHECK(choose() == (kv_cache_step == 2 ? std::pair(4, true) : std::pair(2, false)));
		fixture.receive_record(2, -1);  // it says where it is: far behind
		CHECK(choose() == (kv_cache_step == 2 ? std::pair(4, true) : std::pair(2, false)));
	}
}

// By then every asker has taken the node as failed and pairs as this one does. Node 4 is far from producing the value.
TEST(kept_asks_a_stand_in_counts_as_the_counterpart_a_failure_timeout_after_the_failure)
{
	OneFetcher fixture;
	fixture.start_run();
	const MissingValue missing_value{ stage_output_name(fixture.request, 0, 3) };
	FetchState fetch;
	const auto choose = [&] {
		fixture.prepare_asks();
		fetch.start_attempt(fixture.fetcher.holders().counterpart(missing_value),
			fixture.fetcher.holders().pairing(missing_value), false, at(fixture.now));
		const FetchHook::ProducerChoice choice = fixture.kept_ask_fetcher.choose_producer(
			LocalPlace::run, missing_value, fetch, at(fixture.now));
		return std::pair{ choice.node, choice.is_soon };
	};
	const auto is_stand_in = [&] {
		return fixture.fetcher.holders().is_stand_in(missing_value, 2, at(fixture.now));
	};
	// It says each time that node 2 is alive, and nothing of node 0.
	const auto hear_node_4_for = [&](Duration time) {
		for (const uint64_t until = (at(fixture.now) + time).ns(); fixture.now < until;
			fixture.now += common::ms_to_ns(50))
			fixture.receive_record(4, -1, before_first_step, 2);
		fixture.receive_record(4, -1, before_first_step, 2);
	};
	hear_node_4_for(fixture.timing.failure_timeout + ns(common::ms_to_ns(100)));
	CHECK(choose() == std::pair(4, false));
	CHECK(fixture.membership.liveness().is_failed(0, at(fixture.now)) && is_stand_in());
	hear_node_4_for(fixture.timing.failure_timeout);
	CHECK(choose() == std::pair(2, true));
	CHECK(fixture.membership.liveness().is_failed(0, at(fixture.now)) && !is_stand_in());
}

// As a request starts the nodes have just loaded their weights, and what was last heard of some of them is that they
// had not. All the values of the prompt are asked for at once: were they left with whoever was heard later, the askers
// of a shard would share one node. A counterpart that says since then that it is not loaded is passed over.
TEST(kept_asks_what_the_counterpart_said_before_the_value_went_missing_is_not_held_against_it)
{
	OneFetcher fixture;
	fixture.start_run();
	const MissingValue missing_value{ stage_output_name(fixture.request, 0, 0) };
	const auto receive_from = [&](int32_t node, bool is_loaded) {
		Datagram datagram = fixture.make_datagram(node);
		datagram.node_record.shard = 0;
		datagram.node_record.is_loaded = is_loaded;
		fixture.membership.record_datagram(datagram, at(fixture.now));
	};
	receive_from(0, false);
	fixture.now += common::ms_to_ns(1);
	receive_from(2, true);
	fixture.now += common::ms_to_ns(1);
	FetchState fetch;
	fetch.start_attempt(
		0, Pairing::counterpart, false, at(fixture.now));  // the value counts as missing since this moment
	const auto choose = [&] {
		fixture.prepare_asks();
		const FetchHook::ProducerChoice choice = fixture.kept_ask_fetcher.choose_producer(
			LocalPlace::run, missing_value, fetch, at(fixture.now));
		return std::pair{ choice.node, choice.is_soon };
	};
	CHECK(fixture.fetcher.holders().counterpart(missing_value) == 0 && choose() == std::pair(0, true));
	fixture.now += common::ms_to_ns(1);
	receive_from(0, false);
	CHECK(choose() == std::pair(2, true));
}

// Node 0, its counterpart, has not loaded its weights when it is first asked, so the ask goes to node 2. Whoever waits
// for this node would wait for node 2 as well, step after step, if the ask stayed there.
TEST(kept_asks_an_ask_goes_back_to_the_counterpart_once_that_will_produce_the_value_soon)
{
	OneFetcher fixture;
	fixture.start_run();
	const MissingValue missing_value{ stage_output_name(fixture.request, 0, 0) };
	FetchTable table;
	table.replace_all({ missing_value });
	FetchState &fetch = *table.find(missing_value.name);
	fetch.start_attempt(0, Pairing::counterpart, false, at(fixture.now));
	const auto choose_when_loaded = [&](const std::map<int32_t, bool> &is_loaded) {
		fixture.now += common::ms_to_ns(1);
		for (const auto &[node, loaded] : is_loaded) {
			Datagram datagram = fixture.make_datagram(node);
			datagram.node_record.shard = 0;
			datagram.node_record.is_loaded = loaded;
			fixture.membership.record_datagram(datagram, at(fixture.now));
		}
		fixture.prepare_asks();
		return fixture.kept_ask_fetcher.choose_producer(LocalPlace::run, missing_value, fetch, at(fixture.now))
			.node;
	};
	CHECK(choose_when_loaded({ { 0, false }, { 2, true } }) == 2);
	table.set_asked_node(fetch, 2, TargetRole::soon_producer, at(fixture.now));
	CHECK(choose_when_loaded({ { 0, false }, { 2, true } }) == 2);
	CHECK(choose_when_loaded({ { 0, true }, { 2, true } }) == 0);
}

// What a node computes counts for the head's partial sum and for table rows. Only what a node said since the value went
// missing counts: it may have switched since an earlier record. A node that computes nothing may still take the request
// up. A stage's output is different: whatever request the node computes, it will produce that when it comes to this
// one.
TEST(kept_asks_what_a_node_provides_for_its_own_request_alone_is_not_left_with_one_computing_another)
{
	const RequestId other_request{ 6, 1 };
	enum class Record { before, since, none_since };
	for (const Record record : { Record::before, Record::since, Record::none_since })
		for (const ValueKind kind :
			{ ValueKind::partial_sum, ValueKind::table_rows, ValueKind::stage_output }) {
			OneFetcher fixture;
			fixture.start_run();
			const RequestId &request = fixture.request;
			const std::map<ValueKind, ValueName> names{
				{ ValueKind::partial_sum, partial_sum_name(request, 0, head_allreduce, 0) },
				{ ValueKind::table_rows, table_rows_name(request, 0, 1) },
				{ ValueKind::stage_output, stage_output_name(request, 0, 0) },
			};
			const MissingValue missing_value{ names.at(kind) };
			FetchState fetch;
			const auto receive_from_0 = [&](const RequestId &computes) {
				peers_fixture::receive_record(fixture.membership, computes, before_first_step, 0, 0,
					before_first_step, fixture.now, fixture.now);
			};
			receive_from_0(other_request);
			fixture.receive_record(2, before_first_step);
			fixture.now += common::ms_to_ns(1);
			// table rows have no counterpart: node 0 comes first among the nodes that store the tables
			CHECK(fixture.fetcher.holders().counterpart(missing_value) ==
				(kind == ValueKind::table_rows ? no_node : 0));
			fetch.start_attempt(0, Pairing::counterpart, false,
				at(fixture.now));  // the value counts as missing since this moment
			fixture.now += common::ms_to_ns(1);
			if (record != Record::before)
				receive_from_0(record == Record::since ? other_request : RequestId{});
			fixture.prepare_asks();
			const FetchHook::ProducerChoice choice = fixture.kept_ask_fetcher.choose_producer(
				LocalPlace::run, missing_value, fetch, at(fixture.now));
			const bool is_for_its_request_alone = kind != ValueKind::stage_output;
			CHECK(choice.node == (is_for_its_request_alone && record == Record::since ? 2 : 0),
				std::format(
					"{} {}: {}", static_cast<int>(record), static_cast<int>(kind), choice.node));
		}
}

// If the node confirms a refresh, the next one is a refresh too; if not, the asks are repeated by name. So are all of
// them once the node has restarted.
TEST(kept_asks_are_repeated_together_once_per_refresh_interval)
{
	OneFetcher fixture;
	fixture.start_run();
	const ValueName first = stage_output_name(fixture.request, 0, 0),
			next = stage_output_name(fixture.request, 0, 1);
	const std::set<ValueName> names{ first, next };
	const KeptAskRefresh refresh{ 2, name_digest(first) ^ name_digest(next) };
	const auto advance = [&](uint64_t duration) {  // node 0 is at its start, as this node is
		fixture.now += duration;
		fixture.receive_record(0, before_first_step);
		return fixture.prepare_asks();
	};
	CHECK(names_asked_of(advance(0), 0) == names);
	for (const ValueName &name : names)
		fixture.receive_answer(0, name, false, name == first);
	CHECK(names_asked_of(advance(fixture.retry_interval), 0) == std::set<ValueName>{ next });
	for (const ValueName &name : names)
		fixture.receive_answer(0, name, false, true);
	const uint64_t kept_at = fixture.now;
	while (at(fixture.now + 2 * fixture.retry_interval) < at(kept_at) + fixture.timing.refresh_interval) {
		const OutgoingAsks outgoing = advance(fixture.retry_interval);
		CHECK(names_asked_of(outgoing, 0).empty() && outgoing.refreshes.empty(),
			std::format("{} ms after", (fixture.now - kept_at) / 1000000));
	}
	const auto advance_to = [&](uint64_t time) { return advance(time - fixture.now); };
	const auto is_refresh = [&](const OutgoingAsks &outgoing) {
		return outgoing.refreshes.contains(0) && outgoing.refreshes.at(0).refresh == refresh &&
			outgoing.refreshes.at(0).names.size() == 2;
	};
	OutgoingAsks outgoing = advance_to(kept_at + fixture.timing.refresh_interval.ns());
	CHECK(names_asked_of(outgoing, 0) == names && is_refresh(outgoing));
	Datagram datagram = fixture.make_datagram(0);
	datagram.kept_ask_refresh_answer = KeptAskRefresh::Answer{ true, refresh.digest };
	fixture.fetcher.record_answers(datagram);
	outgoing = advance_to(kept_at + 2 * fixture.timing.refresh_interval.ns());
	CHECK(names_asked_of(outgoing, 0) == names && is_refresh(outgoing));
	outgoing =
		advance_to(kept_at + 3 * fixture.timing.refresh_interval.ns());  // the last refresh was not confirmed
	CHECK(names_asked_of(outgoing, 0) == names && outgoing.refreshes.empty());
	outgoing = advance_to(kept_at + 4 * fixture.timing.refresh_interval.ns());
	CHECK(names_asked_of(outgoing, 0) == names && is_refresh(outgoing));
	// After its restart the node keeps none of them.
	datagram = fixture.make_datagram(0);
	datagram.stamp.incarnation.number++;
	datagram.node_record.shard = 0;
	datagram.node_record.is_loaded = true;
	fixture.membership.record_datagram(datagram, at(fixture.now));
	fixture.now += fixture.retry_interval;
	outgoing = fixture.prepare_asks();
	CHECK(names_asked_of(outgoing, 0) == names && outgoing.refreshes.empty());
}

// The node sent the earlier value first, so what is still missing of it a max jitter later was lost. A parity as the
// first piece shows the same about the other values, but nothing about its own.
TEST(kept_asks_a_value_produced_before_one_that_arrived_is_asked_for_as_lost)
{
	for (const uint8_t parity : std::initializer_list<uint8_t>{ 0, 2 }) {
		OneFetcher fixture;
		fixture.start_run();
		const ValueName first = stage_output_name(fixture.request, 0, 0),
				next = stage_output_name(fixture.request, 0, 1);
		fixture.receive_record(0, before_first_step);
		fixture.prepare_asks();
		for (const ValueName &name : { first, next })
			fixture.receive_answer(0, name, false, true);
		fixture.now += fixture.retry_interval;
		CHECK(fixture.prepare_asks().all.empty());
		fixture.receive_piece(0, next, 4 * piece_bytes, 0, parity);
		CHECK(fixture.prepare_asks().all.empty());
		fixture.now += fixture.env.config.link.max_jitter.ns();
		bool is_asked_as_lost = false;
		const OutgoingAsks outgoing = fixture.prepare_asks();
		for (const OutgoingAsks::OutgoingAsk &outgoing_ask : outgoing.all)
			is_asked_as_lost |= outgoing_ask.ask && outgoing_ask.node == 0 &&
				outgoing_ask.ask->name == first && outgoing_ask.ask->is_for_lost_bytes;
		CHECK(is_asked_as_lost && nodes_asked_for(outgoing, first) == std::vector<int32_t>{ 0 });
	}
}

// It is late a retry interval after the other is here, and is asked for at every retry interval from then on, kept or
// not. Node 2 takes the output of stage 0 and that stage's partial sums of the handoff, which are produced together.
TEST(kept_asks_a_value_produced_together_with_one_that_is_here_is_late)
{
	OneFetcher fixture(2, make_block_layout(2, 2, 8, 1));
	fixture.start_run();
	const ValueName stage_output = stage_output_name(fixture.request, 0, 0);
	std::vector<ValueName> partial_sums;
	const auto advance = [&](uint64_t duration) {
		fixture.now += duration;
		for (int32_t node : { 0, 1 })
			fixture.receive_record(node, before_first_step);
		return fixture.prepare_asks();
	};
	const OutgoingAsks outgoing = advance(0);
	for (const OutgoingAsks::OutgoingAsk &outgoing_ask : outgoing.all)
		if (outgoing_ask.ask) {
			fixture.receive_answer(outgoing_ask.node, outgoing_ask.ask->name, false, true);
			if (fixture.env.graph.are_produced_at_same_point(stage_output, outgoing_ask.ask->name) &&
				outgoing_ask.ask->name != stage_output)
				partial_sums.push_back(outgoing_ask.ask->name);
		}
	CHECK(!partial_sums.empty() && nodes_asked_for(outgoing, stage_output).size() == 1);
	CHECK(nodes_asked_for(advance(fixture.retry_interval), stage_output).empty());
	fixture.lane.run()->put_value(partial_sums[0], std::vector<char>(8, 'p'));
	CHECK(nodes_asked_for(advance(1), stage_output).empty());
	CHECK(nodes_asked_for(advance(fixture.retry_interval - 1), stage_output).empty());
	for (int k = 0; k < 3; k++)
		CHECK(nodes_asked_for(advance(fixture.retry_interval), stage_output).size() == 1);
}

// As long as no node is known to be further than node 0, which keeps the ask, one other node is asked per refresh
// interval whether it holds the value. When a node of node 0's stage or of a later one says it is further, the next
// candidate is asked at once and at every retry interval, whatever is said later. Never two nodes at one moment.
TEST(kept_asks_other_holders_are_looked_for_while_a_step_waits)
{
	for (const int32_t ahead_node : { 2, 3 }) {
		OneFetcher fixture;
		fixture.start_run();
		const ValueName awaited = stage_output_name(fixture.request, 0, 0),
				next = stage_output_name(fixture.request, 0, 1);
		// `ahead_node` is after `ahead_step`.
		const auto advance = [&](uint64_t duration, int32_t ahead_step) {
			fixture.now += duration;
			fixture.receive_record(0, before_first_step);
			fixture.receive_record(ahead_node, ahead_step);
			return fixture.prepare_asks();
		};
		const auto nodes_searched = [&](const OutgoingAsks &outgoing) {
			std::set<int32_t> nodes;
			for (const OutgoingAsks::OutgoingAsk &outgoing_ask : outgoing.all)
				if (outgoing_ask.ask && outgoing_ask.node != 0) {
					CHECK(outgoing_ask.ask->only_if_held && outgoing_ask.ask->name == awaited);
					nodes.insert(outgoing_ask.node);
				}
			return nodes;
		};
		const uint64_t start = fixture.now;
		CHECK(nodes_searched(advance(0, before_first_step)).empty());
		for (const ValueName &name : { awaited, next })
			fixture.receive_answer(0, name, false, true);
		while (at(fixture.now + fixture.retry_interval) < at(start) + fixture.timing.refresh_interval)
			CHECK(nodes_searched(advance(fixture.retry_interval, before_first_step)).empty());
		const std::set<int32_t> searched =
			nodes_searched(advance(2 * fixture.retry_interval, before_first_step));
		CHECK(searched.size() == 1, std::to_string(searched.size()));
		CHECK(nodes_searched(advance(fixture.retry_interval, before_first_step)).empty());
		std::set<int32_t> others = searched;
		for (int attempt = 0; attempt < 3; attempt++) {
			const std::set<int32_t> searched_now =
				nodes_searched(advance(fixture.retry_interval, attempt == 0 ? 2 : before_first_step));
			CHECK(searched_now.size() == 1, std::to_string(searched_now.size()));
			others.insert(searched_now.begin(), searched_now.end());
		}
		CHECK(others.size() == 4);  // each time the next of the round
	}
}

// Node 2 holds the value by its record, and has no place for the ask. What is waited for is a place: the ask is not
// left with node 0, which would produce the value. The round goes on, and each of the other candidates is asked only
// for what it holds, so none keeps the ask. Once the round is over node 2 is asked again.
TEST(kept_asks_a_holder_without_a_place_is_waited_for_and_no_other_node_keeps_the_ask)
{
	OneFetcher fixture;
	fixture.start_run();
	const ValueName awaited = stage_output_name(fixture.request, 0, 0);
	const auto asks_for_it = [&] {
		fixture.receive_record(2, 1, 0);
		std::vector<OutgoingAsks::OutgoingAsk> asks;
		for (const OutgoingAsks::OutgoingAsk &outgoing_ask : fixture.prepare_asks().all)
			if (outgoing_ask.ask && outgoing_ask.ask->name == awaited)
				asks.push_back(outgoing_ask);
		return asks;
	};
	std::vector<OutgoingAsks::OutgoingAsk> asks = asks_for_it();
	CHECK(asks.size() == 1 && asks[0].node == 2 && !asks[0].ask->only_if_held);
	Datagram datagram = fixture.make_datagram(2);
	datagram.answers = { Answer{ .name = awaited, .is_held = true, .has_no_place = true } };
	fixture.fetcher.record_answers(datagram);
	std::set<int32_t> others;
	bool is_holder_asked_again = false;
	for (int attempt = 0; attempt < 40 && !is_holder_asked_again; attempt++) {
		for (const OutgoingAsks::OutgoingAsk &outgoing_ask : asks_for_it()) {
			if (outgoing_ask.node == 2) {
				is_holder_asked_again = true;
				continue;
			}
			CHECK(outgoing_ask.ask->only_if_held, std::format("node {}", outgoing_ask.node));
			others.insert(outgoing_ask.node);
			fixture.receive_answer(outgoing_ask.node, awaited, false);
		}
		fixture.now += fixture.retry_interval;
	}
	CHECK(is_holder_asked_again && !others.empty(), std::format("{} others asked", others.size()));
}

// Node 2 is asked first, because its record says that it holds the value. The round skips it: it says that it does not,
// or that it does and then sends nothing. The ask is left with node 0, which keeps it and is behind, so at every retry
// interval the next candidate of the round is asked. After all the others node 2 is asked again. If it said that it
// does not hold the value, its later record lets it be asked once more before the others; it says the same.
TEST(kept_asks_a_node_that_the_round_skips_is_asked_again_once_the_search_has_gone_round)
{
	for (const bool says_it_holds : { false, true }) {
		OneFetcher fixture;
		fixture.start_run();
		const ValueName awaited = stage_output_name(fixture.request, 0, 0);
		const auto ask = [&] {
			fixture.receive_record(2, 1, 0);
			return nodes_asked_for(fixture.prepare_asks(), awaited);
		};
		CHECK(ask() == std::vector<int32_t>{ 2 });
		fixture.receive_answer(2, awaited, says_it_holds);
		fixture.now += fixture.retry_interval;
		if (says_it_holds)
			fixture.receive_answer(2, awaited, true);

		std::vector<int32_t> asked;
		for (int attempt = 0; attempt < 9; attempt++) {
			fixture.receive_record(0, before_first_step);
			for (int32_t node : ask()) {
				asked.push_back(node);
				if (node == 2 && !says_it_holds)
					fixture.receive_answer(2, awaited, false);
			}
			fixture.receive_answer(0, awaited, false, true);
			fixture.now += fixture.retry_interval;
		}
		std::string order;
		for (int32_t node : asked)
			order += std::format(" {}", node);
		const auto others = asked.begin() + (says_it_holds ? 0 : 1);
		const auto again = std::find(others, asked.end(), 2);
		CHECK((says_it_holds || asked.front() == 2) && again != asked.end() &&
				std::set<int32_t>(others, again) == (std::set<int32_t>{ 0, 3, 4, 5, 6, 7 }),
			std::format("it says it holds the value: {}; asked:{}", says_it_holds, order));
	}
}

// Each time it is the next candidate, while none is known to hold the value. The ask is not left with a producer. This
// is tested with ranges of weights, and with a sum for the log backfill, for which there are producers that could be
// asked.
TEST(kept_asks_a_value_that_needs_a_slot_is_asked_of_one_node_at_a_time)
{
	const Layout layout = make_block_layout(2, 2, 16, 1);
	GroupConfig group_config = OneFetcher::make_group_config(layout);
	for (auto &stage_shape : group_config.model.stages)
		stage_shape.weights_bytes = 2 * group_config.range_bytes;
	for (const bool is_weights : { true, false }) {
		// Its shard has nodes 2, 6, 10 and 14, and the other shard of its stage has 3, 7, 11 and 15.
		OneFetcher fixture(2, layout, group_config);
		if (is_weights)
			CHECK(fixture.hosted_shard.start_pull());
		else
			fixture.start_run();
		std::map<ValueName, std::set<int32_t>> nodes_by_name;
		for (const uint64_t until = (at(fixture.now) + 3 * fixture.timing.refresh_interval).ns();
			fixture.now < until; fixture.now += fixture.retry_interval) {
			for (int32_t node : { 3, 6, 7, 10 })
				fixture.receive_record(node, before_first_step);
			// Its log is further, so there is something to backfill. When asked, it says that it has
			// nothing.
			fixture.receive_record(15, 2, 2);
			std::map<ValueName, int> ask_counts;
			for (const OutgoingAsks::OutgoingAsk &outgoing_ask : fixture.prepare_asks().all)
				if (outgoing_ask.ask && outgoing_ask.ask->only_if_held) {
					ask_counts[outgoing_ask.ask->name]++;
					nodes_by_name[outgoing_ask.ask->name].insert(outgoing_ask.node);
					fixture.receive_answer(outgoing_ask.node, outgoing_ask.ask->name, false);
				}
			for (const auto &[name, count] : ask_counts)
				CHECK(count == 1, std::format("{} asked of {} at once", name.str(), count));
		}
		CHECK(!nodes_by_name.empty());
		for (const auto &[name, nodes] : nodes_by_name)
			CHECK(nodes.size() >= 3, std::format("{} asked of {}", name.str(), nodes.size()));
	}
}

// While the node that keeps the ask will produce the value soon, a node whose log should have the value is not asked
// at once: the value is on its way. The search made once per refresh interval finds it, and the next one asks it too:
// by then its record has shown the value for a refresh interval. It is asked once more by a record later than its
// answer; then the round is done with it. Once nothing fresh is known of the first node, the ask moves to the other,
// and so
// does the one for the next value, which the other will produce. Once the first is heard again, both go back to it, its
// asker's counterpart, and are repeated there until it says again that it keeps them.
TEST(kept_asks_an_ask_moved_to_another_node_is_not_kept_by_the_first)
{
	OneFetcher fixture;
	fixture.start_run();
	const ValueName first = stage_output_name(fixture.request, 0, 0),
			next = stage_output_name(fixture.request, 0, 1);
	const auto advance = [&](bool is_first_heard = true) {
		fixture.now += fixture.retry_interval;
		if (is_first_heard)
			fixture.receive_record(0, before_first_step);
		fixture.receive_record(2, 0, 0);  // its log should have the value, but when asked it says it does not
		return fixture.prepare_asks();
	};
	advance();
	for (const ValueName &name : { first, next })
		fixture.receive_answer(0, name, false, true);
	// For a few retry intervals nobody is asked again: neither node 0, which keeps the asks, nor node 2.
	for (int k = 0; k < 3; k++) {
		const auto asks = advance();
		CHECK(names_asked_of(asks, 0).empty() && nodes_asked_for(asks, first).empty(), std::to_string(k));
	}
	// Node 2's record goes on showing the value. The first search, once the value has blocked the step for a
	// refresh interval, finds node 2 and asks nobody. The next asks it too, and the one after once more, by a
	// record later than its answer. No other node is asked meanwhile.
	const int most = static_cast<int>(4 * fixture.timing.refresh_interval.ns() / fixture.retry_interval);
	int asked_of_other = 0;
	for (int k = 0; k < most && asked_of_other < 2; k++) {
		const std::vector<int32_t> nodes = nodes_asked_for(advance(), first);
		CHECK(std::ranges::all_of(nodes, [](int32_t node) { return node == 0 || node == 2; }),
			std::to_string(k));
		if (!std::ranges::contains(nodes, 2))
			continue;
		asked_of_other++;
		fixture.receive_answer(2, first, false);
	}
	CHECK(asked_of_other == 2, std::to_string(asked_of_other));
	int intervals = 0;
	while (intervals < 100 && nodes_asked_for(advance(false), first) != std::vector<int32_t>{ 2 })
		intervals++;
	CHECK(intervals > 0 && intervals < 100, std::format("node 2 asked after {} retry intervals", intervals));
	// As before: by a record later than its answer node 2 is asked once more, and says the same.
	fixture.receive_answer(2, first, false);
	CHECK(std::ranges::contains(nodes_asked_for(advance(), first), 2));
	fixture.receive_answer(2, first, false);
	for (int k = 0; k < 3; k++)
		CHECK((names_asked_of(advance(), 0) == std::set<ValueName>{ first, next }), std::to_string(k));
	for (const ValueName &name : { first, next })
		fixture.receive_answer(0, name, false, true);
	CHECK(names_asked_of(advance(), 0).empty());
}

// An ask for lost pieces is new, so no refresh is sent with it. An ask whose value has begun to arrive is not a kept
// one, so the refresh is for the others.
TEST(kept_asks_a_refresh_covers_only_kept_asks_with_nothing_new)
{
	for (const bool is_lost : { true, false }) {
		OneFetcher fixture;
		fixture.start_run();
		const ValueName first = stage_output_name(fixture.request, 0, 0),
				next = stage_output_name(fixture.request, 0, 1);
		fixture.receive_record(0, before_first_step);
		fixture.prepare_asks();
		for (const ValueName &name : { first, next })
			fixture.receive_answer(0, name, false, true);
		const uint64_t refresh_at = (at(fixture.now) + fixture.timing.refresh_interval).ns();
		fixture.now += fixture.retry_interval;
		CHECK(names_asked_of(fixture.prepare_asks(), 0).empty());
		fixture.now = (at(refresh_at) - fixture.env.config.link.max_jitter).ns();
		fixture.receive_record(0, before_first_step);
		CHECK(names_asked_of(fixture.prepare_asks(), 0).empty());
		// `next` is produced after `first`: when a piece of it comes, what is missing of `first` was lost.
		fixture.receive_piece(0, is_lost ? next : first, 4 * piece_bytes);
		fixture.now = refresh_at;
		const OutgoingAsks outgoing = fixture.prepare_asks();
		bool has_lost_ask = false;
		for (const OutgoingAsks::OutgoingAsk &outgoing_ask : outgoing.all)
			has_lost_ask |=
				outgoing_ask.ask && outgoing_ask.node == 0 && outgoing_ask.ask->is_for_lost_bytes;
		CHECK(has_lost_ask == is_lost);
		if (is_lost)
			CHECK(outgoing.refreshes.empty());
		else
			CHECK(outgoing.refreshes.contains(0) &&
				outgoing.refreshes.at(0).refresh == (KeptAskRefresh{ 1, name_digest(next) }));
	}
}

TEST(kept_asks_a_piece_of_another_priority_does_not_prove_a_loss)
{
	OneFetcher fixture;
	fixture.start_run();
	const ValueName first = stage_output_name(fixture.request, 0, 0),
			next = stage_output_name(fixture.request, 0, 1);
	fixture.receive_record(0, before_first_step);
	fixture.prepare_asks();
	fixture.receive_answer(0, first, false, true);
	const auto find_lost = [&](Priority priority) {
		std::vector<ValueName> names;
		for (const FetchHook::Deadline &deadline : fixture.kept_ask_fetcher.on_piece(LocalPlace::run, next,
			     FetchTable::PieceResult{
				     .is_used = true, .is_first = true, .priority = priority, .whole = {} },
			     0, at(fixture.now)))
			names.push_back(deadline.name);
		return names;
	};
	CHECK(find_lost(Priority::background).empty() && find_lost(Priority::step) == std::vector<ValueName>{ first });
}

// Node 2 was further in the request before. In the next one node 0 is behind nobody, so other holders are looked for
// after a refresh interval, not at once.
TEST(kept_asks_a_new_request_starts_with_nothing_computed)
{
	OneFetcher fixture;
	fixture.start_run();
	fixture.receive_record(0, before_first_step);
	fixture.receive_record(2, 2);
	fixture.prepare_asks();
	const RequestId next_request{ 6, 1 };
	fixture.switch_request(next_request);
	const ValueName awaited = stage_output_name(next_request, 0, 0);
	const uint64_t start = fixture.now;
	const auto advance = [&] {
		for (int32_t node : { 0, 2 })
			fixture.receive_record(node, before_first_step);
		return nodes_asked_for(fixture.prepare_asks(), awaited);
	};
	CHECK(advance() == std::vector<int32_t>{ 0 });
	for (const ValueName &name : { awaited, stage_output_name(next_request, 0, 1) })
		fixture.receive_answer(0, name, false, true);
	for (fixture.now += fixture.retry_interval;
		at(fixture.now + fixture.retry_interval) < at(start) + fixture.timing.refresh_interval;
		fixture.now += fixture.retry_interval)
		CHECK(advance().empty(), std::format("{} ms after", (fixture.now - start) / 1000000));
	fixture.now = (at(start) + fixture.timing.refresh_interval + ns(fixture.retry_interval)).ns();
	CHECK(advance().size() > 1);
}

// ---- the providing side

// The quotas for what the run will produce are KeptAskProvider::max_counts. These asks do not crowd out the asks for
// table rows, nor the other way round, and for an ask beyond its quota nothing is read.
TEST(kept_ask_provider_has_its_own_quota_and_says_which_asks_it_keeps)
{
	OneProvider fixture(make_config(GroupConfig{}.range_bytes, 0, 0.5));
	fixture.start_run();
	fixture.stored_objects.restore({}, { 0, 1 });
	const KeptAskTable &stored_asks = fixture.provider.promised_asks(LocalPlace::run);
	const Env &env = fixture.env;
	const int32_t max_run_asks =
		static_cast<int32_t>(KeptAskProvider::max_counts(env.layout, env.config)[Priority::step]);
	const int32_t max_stored_asks = static_cast<int32_t>(env.timing.max_kept_asks(env.own_link)[Priority::step]);
	CHECK(max_run_asks >= 3 && max_run_asks <= 12 && max_stored_asks >= 1 && max_stored_asks <= 15,
		std::format("{} {}", max_run_asks, max_stored_asks));
	const ValueName produced = stage_output_name(fixture.request, 0, 3),
			next = stage_output_name(fixture.request, 0, 4),
			stored_rows = table_rows_name(fixture.request, 0, 0),
			other_rows = table_rows_name(fixture.request, 1, 0);
	const auto is_ask_kept = [&](int32_t node, const ValueName &name) {
		const Answer answer = fixture.receive_ask(node, name);
		CHECK(!answer.is_held);
		return answer.is_ask_kept;
	};
	for (int32_t node = 1; node <= max_run_asks; node++)
		CHECK(is_ask_kept(node, produced));
	CHECK(!is_ask_kept(max_run_asks + 1, produced) && !is_ask_kept(max_run_asks + 2, produced) &&
		is_ask_kept(2, produced) && fixture.count_kept_by_hook() == static_cast<size_t>(max_run_asks));
	for (int32_t node = 1; node <= max_stored_asks; node++)
		CHECK(fixture.receive_ask(30 + node, stored_rows).is_held);
	CHECK(fixture.receive_ask(30, other_rows).has_no_place &&
		fixture.count_kept_by_hook() == static_cast<size_t>(max_run_asks) &&
		fixture.count_kept(stored_asks) == static_cast<size_t>(max_stored_asks) &&
		fixture.on_demand_values->all().empty());
	CHECK(!fixture.receive_ask(1, produced, Priority::step, true).is_ask_kept);
	fixture.lane.run()->put_value(produced, encode_stage_output({ 7 }, std::vector<char>(2 * piece_size, 'p')));
	fixture.local_values.start_reads(at(fixture.now));
	CHECK(fixture.storage.rows.size() == 1 && fixture.storage.rows[0].first == stored_rows);
	std::map<int32_t, std::set<ValueName>> received;
	for (int ticks = 0; ticks < 400 && (ticks == 0 || fixture.uplink.next_wakeup_at()); ticks++) {
		fixture.run_tick(received);
		fixture.now += fixture.timing.tick_interval.ns();
	}
	for (int32_t node = 1; node <= max_run_asks; node++)
		CHECK(received[node] == std::set<ValueName>{ produced }, std::to_string(node));
	for (int32_t node = 1; node <= max_stored_asks; node++)
		CHECK(received[30 + node] == std::set<ValueName>{ stored_rows }, std::to_string(node));
	CHECK(received.size() == static_cast<size_t>(max_run_asks + max_stored_asks) &&
		fixture.count_kept_by_hook() == 0 && fixture.count_kept(stored_asks) == 0);
	CHECK(is_ask_kept(4, next));
	// It will not produce the value: the ask is dropped, and its room is free.
	fixture.node_record.is_loaded = false;
	CHECK(!is_ask_kept(5, next) && fixture.answer_kept_asks() == std::set<int32_t>{ 4 } &&
		fixture.count_kept_by_hook() == 0);
}

// A value produced on demand is started all the same, though the answer for it is "not held".
TEST(kept_ask_provider_not_attached_keeps_nothing)
{
	OneProvider fixture;
	fixture.provider.attach(nullptr);
	fixture.start_run();
	const ValueName produced = stage_output_name(fixture.request, 0, 3),
			head_partial_sum = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	CHECK(fixture.receive_ask(1, produced) == Answer{ produced } &&
		fixture.receive_ask(1, head_partial_sum) == Answer{ head_partial_sum } &&
		fixture.on_demand_values->all().contains(head_partial_sum));
	CHECK(fixture.count_kept(fixture.provider.promised_asks(LocalPlace::run)) == 0 &&
		fixture.count_kept_by_hook() == 0);
	Datagram datagram;
	datagram.sender = 1;
	datagram.kept_ask_refresh = KeptAskRefresh{ 1, name_digest(produced) };
	CHECK(!fixture.provider.answer_asks(datagram, fixture.node_record, at(fixture.now)).refresh_answer);
	fixture.lane.run()->put_value(produced, encode_stage_output({ 7 }, std::vector<char>(piece_size, 'p')));
	CHECK(fixture.answer_kept_asks().empty() && !fixture.uplink.next_wakeup_at());
}

// Table rows whose tokens are missing are yet to be produced, and the hook keeps the ask. When the tokens are here the
// rows can be read, and Provider keeps it. The other way round, the head's partial sum counts as held while the weights
// are loaded, and as yet to be produced while they are being loaded again.
TEST(kept_ask_provider_an_ask_is_kept_in_one_table_only)
{
	OneProvider fixture;
	fixture.start_run();
	fixture.stored_objects.restore({}, { 0 });
	const ValueName rows = table_rows_name(fixture.request, 0, 1);  // of the first token generated
	const KeptAskTable &stored_asks = fixture.provider.promised_asks(LocalPlace::run);
	CHECK(fixture.receive_ask(1, rows).is_ask_kept && !stored_asks.find(rows, 1) &&
		fixture.kept_ask_provider.expected_refresh_from(1) == (KeptAskRefresh{ 1, name_digest(rows) }));
	fixture.headers.put_value(token_name(fixture.request, 0), encode_token(5));
	fixture.answer_kept_asks();
	CHECK(fixture.receive_ask(1, rows).is_held && stored_asks.find(rows, 1) &&
		fixture.kept_ask_provider.expected_refresh_from(1) == KeptAskRefresh{});
	const ValueName head_partial_sum = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	fixture.load_weights();
	CHECK(fixture.receive_ask(1, head_partial_sum).is_held && stored_asks.find(head_partial_sum, 1) &&
		fixture.kept_ask_provider.expected_refresh_from(1) == KeptAskRefresh{});
	fixture.hosted_shard.start_load(fixture.compute);
	CHECK(fixture.receive_ask(1, head_partial_sum).is_ask_kept && !stored_asks.find(head_partial_sum, 1) &&
		fixture.kept_ask_provider.expected_refresh_from(1) ==
			(KeptAskRefresh{ 1, name_digest(head_partial_sum) }));
}

// It does so as if each had been repeated by name, but extends no ask for a stored value. If its count or its digest is
// not that of the asks kept for its sender, it is refused and extends nothing.
TEST(kept_ask_provider_a_refresh_extends_all_asks_of_its_sender)
{
	OneProvider fixture;
	fixture.start_run();
	fixture.stored_objects.restore({}, { 0 });
	const ValueName first = stage_output_name(fixture.request, 0, 3),
			second = stage_output_name(fixture.request, 0, 4),
			third = stage_output_name(fixture.request, 0, 5),
			stored_rows = table_rows_name(fixture.request, 0, 0);
	const KeptAskTable &stored_asks = fixture.provider.promised_asks(LocalPlace::run);
	CHECK(fixture.receive_ask(1, first).is_ask_kept && fixture.receive_ask(1, second).is_ask_kept &&
		fixture.receive_ask(2, first).is_ask_kept && fixture.receive_ask(1, stored_rows).is_held);
	CHECK(fixture.kept_ask_provider.expected_refresh_from(1) ==
			(KeptAskRefresh{ 2, name_digest(first) ^ name_digest(second) }) &&
		fixture.kept_ask_provider.expected_refresh_from(2) == (KeptAskRefresh{ 1, name_digest(first) }) &&
		fixture.kept_ask_provider.expected_refresh_from(3) == KeptAskRefresh{});
	fixture.lane.run()->put_value(first, encode_stage_output({ 7 }, std::vector<char>(piece_size, 'p')));
	fixture.answer_kept_asks();
	CHECK(fixture.kept_ask_provider.expected_refresh_from(1) == (KeptAskRefresh{ 1, name_digest(second) }) &&
		fixture.kept_ask_provider.expected_refresh_from(2) == KeptAskRefresh{});
	CHECK(fixture.receive_ask(1, third).is_ask_kept && fixture.receive_ask(2, third).is_ask_kept &&
		fixture.count_kept_by_hook() == 3 && fixture.count_kept(stored_asks) == 1);
	const uint64_t expires_after = fixture.timing.kept_ask_expires_after().ns(),
		       tick = fixture.timing.tick_interval.ns();
	fixture.now += expires_after - tick;
	CHECK(!is_refresh_confirmed(fixture, 2, KeptAskRefresh{ 1, name_digest(second) }) &&
		!is_refresh_confirmed(fixture, 2, KeptAskRefresh{ 2, name_digest(third) }));
	CHECK(is_refresh_confirmed(fixture, 1, fixture.kept_ask_provider.expected_refresh_from(1)));
	// The ask of node 2 has expired, and so has the one for the stored rows. Those of node 1 were refreshed.
	fixture.now += 2 * tick;
	fixture.answer_kept_asks();
	CHECK(fixture.kept_ask_provider.expected_refresh_from(1).count == 2 &&
			fixture.kept_ask_provider.expected_refresh_from(2) == KeptAskRefresh{} &&
			fixture.count_kept(stored_asks) == 0,
		std::to_string(fixture.count_kept_by_hook()));
	fixture.now += expires_after - 2 * tick;
	fixture.answer_kept_asks();
	CHECK(fixture.count_kept_by_hook() == 2);
	fixture.now += 2 * tick;
	fixture.answer_kept_asks();
	CHECK(fixture.count_kept_by_hook() == 0);
}

// When the refreshes stop, the ask expires, and the job ends a failure timeout after the last one.
TEST(kept_ask_provider_a_refresh_keeps_an_on_demand_job_alive)
{
	OneProvider fixture;
	fixture.start_run();
	const ValueName head_partial_sum = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	CHECK(fixture.receive_ask(1, head_partial_sum).is_ask_kept &&
		fixture.on_demand_values->all().contains(head_partial_sum));
	const auto advance = [&] {
		fixture.answer_kept_asks();
		fixture.on_demand_values->take_expired(at(fixture.now), fixture.timing.failure_timeout, fixture.verify);
	};
	for (const uint64_t until = (at(fixture.now) + 2 * fixture.timing.failure_timeout).ns(); fixture.now < until;
		advance()) {
		fixture.now += fixture.timing.refresh_interval.ns();
		CHECK(is_refresh_confirmed(fixture, 1, fixture.kept_ask_provider.expected_refresh_from(1)));
	}
	CHECK(fixture.on_demand_values->all().contains(head_partial_sum) &&
		fixture.kept_ask_provider.expected_refresh_from(1) ==
			(KeptAskRefresh{ 1, name_digest(head_partial_sum) }));
	fixture.now += (fixture.timing.kept_ask_expires_after() + fixture.timing.tick_interval).ns();
	advance();
	CHECK(fixture.kept_ask_provider.expected_refresh_from(1) == KeptAskRefresh{} &&
		fixture.on_demand_values->all().contains(head_partial_sum));
	fixture.now += fixture.timing.failure_timeout.ns();
	advance();
	CHECK(fixture.on_demand_values->all().empty());
}

// Nobody is told, and the refresh for the asks before does not match.
TEST(kept_ask_provider_drops_all_asks_when_the_request_changes)
{
	OneProvider fixture;
	fixture.start_run();
	const ValueName produced = stage_output_name(fixture.request, 0, 3);
	CHECK(fixture.receive_ask(1, produced).is_ask_kept && fixture.receive_ask(2, produced).is_ask_kept);
	const KeptAskRefresh refresh = fixture.kept_ask_provider.expected_refresh_from(1);
	fixture.switch_request(RequestId{ 6, 1 });
	CHECK(fixture.count_kept_by_hook() == 0 && !is_refresh_confirmed(fixture, 1, refresh) &&
		fixture.answer_kept_asks().empty());
}

// An asker that has stopped asks elsewhere. An ask the hook keeps is repeated only once per refresh interval, and is
// answered as long as it is kept.
TEST(kept_ask_provider_a_stored_value_goes_only_to_an_asker_that_repeats_its_ask)
{
	for (const bool is_late : { false, true }) {
		OneProvider fixture;
		fixture.start_run();
		const ValueName stored_value = stage_output_name(other_request, 0, 0),
				produced = stage_output_name(fixture.request, 0, 3);
		fixture.put_in_log(LogId{ other_request, 0 }, stored_value, std::vector<char>(piece_size, 'x'));
		CHECK(fixture.receive_ask(1, stored_value).is_held && fixture.receive_ask(2, produced).is_ask_kept);
		std::map<int32_t, std::set<ValueName>> received;
		fixture.run_tick(received);
		CHECK(received.empty() && fixture.storage.log_reads.size() == 1);
		fixture.now += fixture.timing.ask_expires_after(fixture.link).ns() + is_late;
		CHECK(fixture.timing.ask_expires_after(fixture.link) + ns(1) < fixture.timing.kept_ask_expires_after());
		fixture.lane.run()->put_value(produced, encode_stage_output({ 7 }, std::vector<char>(piece_size, 'p')));
		for (int k = 0; k < 10; k++) {
			fixture.run_tick(received);
			fixture.now += fixture.timing.tick_interval.ns();
		}
		CHECK(received.count(1) == !is_late && received[2] == std::set<ValueName>{ produced },
			std::to_string(is_late));
	}
}
