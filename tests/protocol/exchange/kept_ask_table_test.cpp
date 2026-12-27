// Tests of the table of kept asks (protocol/exchange/kept_ask_table.h).
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/exchange/kept_ask_table.h"
#include "tests/check.h"
#include "tests/protocol/exchange/provider_fixture.h"

using namespace protocol;
using namespace provider_fixture;

namespace {

// The name, asker and outcome of each finished ask.
using Outcomes = std::vector<std::tuple<ValueName, int32_t, KeptAskTable::Outcome>>;
Outcomes outcomes(const std::vector<KeptAskTable::FinishedAsk> &finished)
{
	Outcomes result;
	for (const KeptAskTable::FinishedAsk &one : finished)
		result.emplace_back(one.name, one.asker, one.outcome);
	return result;
}

}  // namespace

// The table has room for three of five asks. Repeating a kept ask takes no more room. Dropping one makes room for
// another.
TEST(kept_ask_table_keeps_no_more_asks_than_its_limit)
{
	OneProvider fixture;
	fixture.start_run();
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalStore::run, 3);
	const ValueName name = stage_output_name(fixture.request, 0, 3);
	const auto add_ask = [&](int32_t node) { return table.add(Ask{ name }, node, 100); };
	CHECK(add_ask(1) && add_ask(2) && add_ask(3) && !add_ask(4) && !add_ask(5) && table.max_count() == 3);
	CHECK(add_ask(2) && table.count() == 3);
	table.drop_ask(name, 1);
	table.drop_ask(name, 5);  // it was not kept
	CHECK(table.count() == 2 && !table.find(name, 1) && add_ask(4) && !add_ask(5) && table.count() == 3);
}

// The ranges asked for in one datagram are kept side by side. A later ask replaces them, and its priority counts.
TEST(kept_ask_table_a_later_ask_replaces_the_ranges_and_the_priority)
{
	OneProvider fixture;
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalStore::run, 1);
	const ValueName name = stage_output_name(other_request, 0, 1);
	CHECK(table.add(Ask{ name, 0, 10, false, Priority::step }, 1, 300) &&
		table.add(Ask{ name, 20, 5, false, Priority::step }, 1, 300));
	const KeptAsk *kept_ask = table.find(name, 1);
	CHECK(kept_ask && kept_ask->ranges.size() == 2 && kept_ask->ranges[1].offset == 20 &&
		kept_ask->last_asked_at == 300 && kept_ask->priority == Priority::step);
	CHECK(table.add(Ask{ name, 0, 4, false, Priority::background }, 1, 400) && table.find(name, 1) == kept_ask &&
		table.count() == 1);
	CHECK(kept_ask->ranges.size() == 1 && kept_ask->ranges[0].length == 4 && kept_ask->last_asked_at == 400 &&
		kept_ask->priority == Priority::background);
}

// Asks finish by name and then by asker: available when the value is here, expired when they were not repeated for too
// long, unavailable when the value will not come. A finished ask is not kept. As long as nothing changes, the others
// wait.
TEST(kept_ask_table_an_ask_finishes_as_available_expired_or_unavailable)
{
	OneProvider fixture;
	fixture.start_run();
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalStore::run, 10);
	const ValueName one = stage_output_name(fixture.request, 0, 3), two = stage_output_name(fixture.request, 0, 4),
			three = stage_output_name(fixture.request, 0, 5);
	const uint64_t start = fixture.now, expires_after = fixture.timing.kept_ask_expires_after();
	for (const auto &[name, asker, asked_at] : { std::tuple(three, 3, start + 2), std::tuple(one, 2, start),
		     std::tuple(two, 1, start + 1), std::tuple(one, 1, start), std::tuple(two, 4, start) })
		table.add(Ask{ name, 0, 8 }, asker, asked_at);
	CHECK(table.take_finished(fixture.take_held_changes(), fixture.node_record, start + expires_after).empty() &&
		table.count() == 5);
	fixture.lane.store_value(two, encode_stage_output({ 7 }, std::vector<char>(piece_size, 'p')));
	const std::vector<KeptAskTable::FinishedAsk> available =
		table.take_finished(fixture.take_held_changes(), fixture.node_record, start + expires_after);
	CHECK(outcomes(available) ==
			(Outcomes{ { two, 1, KeptAskTable::Outcome::available },
				{ two, 4, KeptAskTable::Outcome::available } }) &&
		available[0].kept_ask.last_asked_at == start + 1 && available[0].kept_ask.ranges.size() == 1);
	CHECK(table.count() == 3 && !table.find(two, 1) && !table.find(two, 4));
	CHECK(outcomes(table.take_finished({}, fixture.node_record, start + expires_after + 1)) ==
		(Outcomes{ { one, 1, KeptAskTable::Outcome::expired }, { one, 2, KeptAskTable::Outcome::expired } }));
	CHECK(table.take_finished({}, fixture.node_record, start + expires_after + 2).empty() && table.count() == 1);
	fixture.node_record.is_loaded = false;
	CHECK(outcomes(table.take_finished({}, fixture.node_record, start + expires_after + 2)) ==
			(Outcomes{ { three, 3, KeptAskTable::Outcome::unavailable } }) &&
		table.count() == 0);
}

// drop_step_asks drops what this asker asked about the steps of this request, and nothing else: not its ask for a
// token, not an ask about another request, not another node's ask. clear drops everything.
TEST(kept_ask_table_drops_an_askers_step_asks_when_it_leaves_the_request)
{
	OneProvider fixture;
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalStore::logs, 10);
	const ValueName step = stage_output_name(fixture.request, 0, 3), token = token_name(fixture.request, 2),
			other = stage_output_name(other_request, 0, 3);
	for (const auto &[name, asker] :
		{ std::pair(step, 1), std::pair(token, 1), std::pair(other, 1), std::pair(step, 2) })
		table.add(Ask{ name }, asker, 100);
	CHECK(table.drop_step_asks(1, fixture.request) == std::vector<ValueName>{ step } &&
		table.drop_step_asks(1, fixture.request).empty() && table.count() == 3 && table.find(step, 2) &&
		table.find(token, 1));
	CHECK(table.clear().size() == 3 && table.count() == 0 && !table.find(step, 2));
}
