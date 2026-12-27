// Tests of the fetching side (protocol/exchange/fetcher.h): which local store takes a piece, how asks are packed into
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

using namespace protocol;
using namespace fetcher_fixture;
using lane_fixture::OneLane;

namespace {

// A hook that leaves every ask where the test says, and records what it is asked and told.
struct Attached : FetchHook {
	ProducerChoice choice;
	std::map<ValueName, int> choice_counts;  // how often it was asked for a producer, by value
	std::set<ValueName> ended_values;        // the values whose fetch ended
	ProducerChoice choose_producer(
		LocalStore, const MissingValue &missing_value, const FetchState &, uint64_t) override
	{
		choice_counts[missing_value.name]++;
		return choice;
	}
	ExtraSearch choose_extra_search(LocalStore, const MissingValue &, const FetchState &, uint64_t) override
	{
		return {};
	}
	std::vector<Ask> take_asks_to_repeat(
		LocalStore, const MissingValue &, const FetchState &, bool, uint64_t) override
	{
		return {};
	}
	std::map<int32_t, CombinedRefresh> take_refreshes() override { return {}; }
	void on_answer(LocalStore, const Answer &, const AnswerSource &) override {}
	void on_answer(const KeptAskRefresh::Answer &, const AnswerSource &) override {}
	std::vector<Deadline> on_piece(
		LocalStore, const ValueName &, const FetchTable::PieceResult &, int32_t, uint64_t) override
	{
		return {};
	}
	std::vector<Deadline> on_value_stored(const ValueName &, uint64_t) override { return {}; }
	void on_nodes_changed(const std::vector<int32_t> &) override {}
	void on_fetch_ended(LocalStore, const ValueName &name) override { ended_values.insert(name); }
	void on_run_changed() override {}
};

}  // namespace

// Which local store takes a piece depends on its name. Weights and tables, which belong to no request, go to the
// weights. A request or a token that the headers lack goes to the headers. A value of the lane's request that neither
// the run nor its header has goes to the run. A token the run waits for goes to both.
TEST(fetcher_gives_a_piece_to_the_local_stores_that_lack_it)
{
	OneLane node;
	const RequestId other{ 6, 1 };  // a request this lane does not compute
	const auto accepting_stores = [&](const ValueName &name) {
		std::vector<LocalStore> out;
		for (LocalStore store : all_local_stores)
			if (accepts_name(store, name, node.lane, node.headers))
				out.push_back(store);
		return out;
	};
	const ValueName output = stage_output_name(node.request, 0, 1), token = token_name(node.request, 1);
	CHECK(accepting_stores(weights_name(0, 0)) == std::vector<LocalStore>{ LocalStore::weights } &&
		accepting_stores(tables_name(0, 0)) == std::vector<LocalStore>{ LocalStore::weights });
	// there is no run yet
	CHECK(accepting_stores(output).empty() &&
		accepting_stores(request_name(node.request)) == std::vector<LocalStore>{ LocalStore::logs });
	node.begin_request();
	CHECK(accepting_stores(output) == std::vector<LocalStore>{ LocalStore::run } &&
		accepting_stores(stage_output_name(other, 0, 1)).empty());
	CHECK(accepting_stores(request_name(node.request)) ==
			(std::vector<LocalStore>{ LocalStore::logs, LocalStore::run }) &&
		accepting_stores(token) == (std::vector<LocalStore>{ LocalStore::logs, LocalStore::run }));
	CHECK(accepting_stores(token_name(other, 1)) == std::vector<LocalStore>{ LocalStore::logs });
	node.store_request();
	CHECK(accepting_stores(request_name(node.request)).empty());  // its header has it
	node.lane.store_value(output, encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
	CHECK(accepting_stores(output).empty());
}

// Asks are packed into datagrams for each node (pack_asks). A full datagram is sent at once and another is begun; the
// last one for each node is sent at the end, by ascending node id. Each has the node's header and wants an answer, also
// one without asks. A refresh goes into the last datagram for its node and replaces the asks it names there, except
// those with only_if_held or is_for_lost_bytes. Asks in a datagram already sent are not affected.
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
	// how many asks fit one datagram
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
			out.push_back(first + (int32_t)i);
		return out;
	};
	{
		// two full datagrams of asks and one more for node 5, one ask for node 3, and an answer wanted from
		// node 4
		OutgoingAsks asks;
		asks.add_probe(4);
		for (size_t index = 0; index < 2 * asks_per_datagram + 1; index++) {
			asks.add(5, ask((int32_t)index));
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
			steps(sent[1].datagram) == consecutive((int32_t)asks_per_datagram, asks_per_datagram) &&
			steps(sent[4].datagram) == consecutive((int32_t)(2 * asks_per_datagram), 1));
		CHECK(steps(sent[2].datagram) == std::vector<int32_t>{ 9000 } && sent[3].datagram.asks.empty());
	}
	{
		// a refresh of steps 0 to 2: one ask for step 0 is in a full datagram, another in the last one
		sent.clear();
		OutgoingAsks asks;
		for (size_t i = 0; i < asks_per_datagram; i++)
			asks.add(5, ask((int32_t)i));
		for (const Ask &ask_said : { ask(0), ask(1, true), ask(2, false, true), ask(3) })
			asks.add(5, ask_said);
		asks.add(6, ask(0));
		const KeptAskRefresh refresh{ 3, 77 };
		asks.refreshes[5] = FetchHook::CombinedRefresh{ refresh, { ask(0).name, ask(1).name, ask(2).name } };
		pack_asks(std::move(asks), start_datagram, send);
		CHECK(sent.size() == 3);
		if (sent.size() != 3)
			return;
		CHECK(sent[0].to == 5 && steps(sent[0].datagram) == consecutive(0, asks_per_datagram) &&
			!sent[0].datagram.kept_ask_refresh);
		CHECK(sent[1].to == 5 && sent[1].datagram.kept_ask_refresh == refresh &&
			sent[1].datagram.asks == (std::vector<Ask>{ ask(1, true), ask(2, false, true), ask(3) }));
		CHECK(sent[2].to == 6 && steps(sent[2].datagram) == std::vector<int32_t>{ 0 } &&
			!sent[2].datagram.kept_ask_refresh);
	}
}

// The weights of the node's shard are pulled from as many nodes at once as say they store them, two ranges from each:
// from at least one node, even before any says so, and from at most Link::max_providers.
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
		asker.make_asks();
		return (int)std::as_const(asker.fetcher).find_table(LocalStore::weights)->size() /
			HostedShard::ranges_per_provider;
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

// An ask left with a node is not looked at before the time the hook says, but after one refresh interval at the latest,
// whatever the hook says. So a failed node is noticed. The ask is sent to that node again only when the hook says so.
TEST(fetcher_looks_at_a_kept_ask_once_per_refresh_interval)
{
	OneFetcher asker;
	Attached hook;
	asker.fetcher.attach(&hook);
	asker.start_run();
	const ValueName name = stage_output_name(asker.request, 0, 0);
	hook.choice = { .node = 0, .is_soon = true };
	CHECK(nodes_asked_for(asker.make_asks(), name) == std::vector<int32_t>{ 0 });
	asker.now += asker.retry_interval;
	const uint64_t start = asker.now;
	hook.choice = { .node = 0,
		.is_soon = true,
		.is_ask_kept = true,
		.suspended_until = start + 10 * asker.timing.refresh_interval };
	hook.choice_counts.clear();
	CHECK(nodes_asked_for(asker.make_asks(), name).empty() && hook.choice_counts[name] == 1);
	for (; asker.now + asker.retry_interval < start + asker.timing.refresh_interval;
		asker.now += asker.retry_interval)
		CHECK(nodes_asked_for(asker.make_asks(), name).empty() && hook.choice_counts[name] == 1,
			std::format("{} ms after", (asker.now - start) / 1000000));
	asker.now = start + asker.timing.refresh_interval;
	hook.choice.is_ask_kept = false;
	CHECK(nodes_asked_for(asker.make_asks(), name) == std::vector<int32_t>{ 0 } && hook.choice_counts[name] == 2);
}

// An ask that says something new is sent, even if the hook says that its node has it already. Here the priority is new.
// Stage 0's output of step 2 is first asked from node 3 for the log, and node 3 does not hold it. Once step 0 is
// computed, a coming step needs it.
TEST(fetcher_sends_an_ask_at_a_new_priority_at_once)
{
	OneFetcher asker;
	Attached hook;
	asker.fetcher.attach(&hook);
	asker.start_run();
	const ValueName name = stage_output_name(asker.request, 0, 2);
	const auto listed_priority = [&] {
		const FetchTable &table = *std::as_const(asker.fetcher).find_table(LocalStore::run);
		const FetchState *fetch = table.find(name);
		return fetch ? std::optional(table.missing_value(*fetch).priority) : std::nullopt;
	};
	asker.receive_record(3, 2, 2);
	CHECK(nodes_asked_for(asker.make_asks(), name) == std::vector<int32_t>{ 3 } &&
		listed_priority() == Priority::background);
	asker.receive_answer(3, name, false);
	hook.choice = { .node = 0, .is_soon = true, .is_ask_kept = true };
	asker.lane.store_value(
		stage_output_name(asker.request, 0, 0), encode_stage_output({ 11 }, std::vector<char>(8, 'h')));
	asker.advance();
	asker.lane.on_step_done(0, StepResult{ true, 33 });
	asker.advance();
	asker.now += asker.retry_interval;
	CHECK(nodes_asked_for(asker.make_asks(), name) == std::vector<int32_t>{ 0 } &&
		listed_priority() == Priority::step);
	asker.now += asker.retry_interval;
	CHECK(nodes_asked_for(asker.make_asks(), name).empty());  // nothing new to say
}

// A request arriving in pieces takes memory from its first piece on, although the node computes nothing yet. The budget
// has room for one request from every requester at once.
TEST(fetcher_counts_the_memory_of_an_arriving_request)
{
	OneFetcher asker;
	const int32_t requester = asker.request.requester;
	asker.receive_record(requester, before_first_step);
	const RequestReport reports[] = { { asker.request, 0 } };
	asker.headers.merge_reports(requester, reports, asker.now, [](int32_t) { return true; });
	asker.fetcher.record_report(requester, reports[0]);
	CHECK(nodes_asked_for(asker.make_asks(), request_name(asker.request)) == std::vector<int32_t>{ requester } &&
		asker.fetcher.memory_bytes() == 0);
	const uint32_t request_bytes = (uint32_t)max_request_bytes(asker.env.config.n_ctx);
	asker.receive_piece(requester, request_name(asker.request), std::max(request_bytes, 3 * (uint32_t)piece_bytes));
	CHECK(asker.fetcher.memory_bytes() == std::max<uint64_t>(request_bytes, 3 * piece_bytes));
	GroupConfig one_requester = asker.env.config, two_requesters = asker.env.config;
	one_requester.max_requesters = 1;
	two_requesters.max_requesters = 2;
	const auto budget = [&](const GroupConfig &config) {
		return Fetcher::max_memory_bytes(asker.layout, config, 1);
	};
	CHECK(budget(two_requesters) - budget(one_requester) >= request_bytes + piece_bytes);
}

// At the next asks the hook is told which values are no longer fetched, and of no others, so that it can drop what it
// keeps about them.
TEST(fetcher_tells_the_hook_which_fetches_ended)
{
	OneFetcher asker;
	Attached hook;
	asker.fetcher.attach(&hook);
	asker.start_run();
	const ValueName name = stage_output_name(asker.request, 0, 0);
	hook.choice = { .node = 0, .is_soon = true };
	CHECK(nodes_asked_for(asker.make_asks(), name).size() == 1);
	hook.ended_values.clear();
	asker.lane.store_value(name, encode_stage_output({ 11 }, std::vector<char>(8, 'h')));
	asker.make_asks();
	CHECK(hook.ended_values == std::set<ValueName>{ name });
}
