// Tests of the table of kept asks (protocol/exchange/kept_ask_table.h).
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/exchange/kept_ask_table.h"
#include "tests/check.h"
#include "tests/protocol/exchange/provider_fixture.h"
#include "tests/protocol/times.h"

using namespace protocol;
using namespace provider_fixture;

namespace {

// The name, asker and outcome of each finished ask.
using Outcomes = std::vector<std::tuple<ValueName, int32_t, KeptAskTable::Outcome>>;
Outcomes outcomes(const std::vector<KeptAskTable::EndedAsk> &ended)
{
	Outcomes result;
	for (const KeptAskTable::EndedAsk &one : ended)
		result.emplace_back(one.name, one.asker, one.outcome);
	return result;
}

}  // namespace

// Repeating a kept ask takes no more room, and dropping one makes room for another. Each priority has its own room: a
// full one turns no ask of another away, and an ask that is kept stays kept when its priority changes.
TEST(kept_ask_table_keeps_no_more_asks_than_its_limit)
{
	OneProvider fixture;
	fixture.start_run();
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalPlace::run, { { 3, 1, 0, 0 } });
	const ValueName name = stage_output_name(fixture.request, 0, 3);
	const auto add_ask = [&](int32_t node) {
		return table.add(Ask{ name }, node, { .came_at = at(100), .read_through = {} });
	};
	CHECK(add_ask(1) && add_ask(2) && add_ask(3) && !add_ask(4) && !add_ask(5));
	CHECK(add_ask(2));
	table.drop_ask(name, 1);
	table.drop_ask(name, 5);  // it was not kept
	CHECK(!table.find(name, 1) && add_ask(4) && !add_ask(5));
	const auto add_unpaired = [&](int32_t node) {
		return table.add(Ask{ .name = name, .priority = Priority::unpaired_step }, node,
			{ .came_at = at(200), .read_through = {} });
	};
	CHECK(add_unpaired(6) && !add_unpaired(7) && !add_ask(5));
	CHECK(add_unpaired(4) && table.find(name, 4)->priority == Priority::unpaired_step && add_ask(5));
	table.drop_ask(name, 6);
	CHECK(!add_unpaired(7) && !add_ask(8));
	table.drop_ask(name, 4);
	CHECK(add_unpaired(7) && !add_ask(8));
}

// The ranges asked for in one datagram are kept side by side.
TEST(kept_ask_table_a_later_ask_replaces_the_ranges_and_the_priority)
{
	OneProvider fixture;
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalPlace::run, { { 1, 0, 1, 0 } });
	const ValueName name = stage_output_name(other_request, 0, 1);
	CHECK(table.add(Ask{ name, 0, 10, false, Priority::step }, 1, { .came_at = at(300), .read_through = {} }) &&
		table.add(Ask{ name, 20, 5, false, Priority::step }, 1, { .came_at = at(300), .read_through = {} }));
	const KeptAsk *kept_ask = table.find(name, 1);
	CHECK(kept_ask && kept_ask->ranges.size() == 2 && kept_ask->ranges[1].offset == 20 &&
		kept_ask->last_asked_at == at(300) && kept_ask->priority == Priority::step);
	CHECK(table.add(
		      Ask{ name, 0, 4, false, Priority::background }, 1, { .came_at = at(400), .read_through = {} }) &&
		table.find(name, 1) == kept_ask);
	CHECK(kept_ask->ranges.size() == 1 && kept_ask->ranges[0].length == 4 && kept_ask->last_asked_at == at(400) &&
		kept_ask->priority == Priority::background);
}

// Asks finish by name and then by asker, in whatever order they were added. The table has room for five.
TEST(kept_ask_table_an_ask_ends_as_available_expired_or_unavailable)
{
	OneProvider fixture;
	fixture.start_run();
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalPlace::run, { { 5, 0, 0, 0 } });
	const ValueName one = stage_output_name(fixture.request, 0, 3), two = stage_output_name(fixture.request, 0, 4),
			three = stage_output_name(fixture.request, 0, 5);
	const uint64_t start = fixture.now, expires_after = fixture.timing.kept_ask_expires_after().ns();
	for (const auto &[name, asker, asked_at] : { std::tuple(three, 3, start + 2), std::tuple(one, 2, start),
		     std::tuple(two, 1, start + 1), std::tuple(one, 1, start), std::tuple(two, 4, start) })
		table.add(Ask{ name, 0, 8 }, asker, { .came_at = at(asked_at), .read_through = {} });
	CHECK(table.take_ended(fixture.take_held_changes(), fixture.node_record, at(start + expires_after)).empty());
	fixture.lane.run()->put_value(two, encode_stage_output({ 7 }, std::vector<char>(piece_size, 'p')));
	const std::vector<KeptAskTable::EndedAsk> available =
		table.take_ended(fixture.take_held_changes(), fixture.node_record, at(start + expires_after));
	CHECK(outcomes(available) ==
			(Outcomes{ { two, 1, KeptAskTable::Outcome::available },
				{ two, 4, KeptAskTable::Outcome::available } }) &&
		available[0].kept_ask.last_asked_at == at(start + 1) && available[0].kept_ask.ranges.size() == 1);
	CHECK(!table.find(two, 1) && !table.find(two, 4) && table.find(one, 1) && table.find(one, 2));
	CHECK(outcomes(table.take_ended({}, fixture.node_record, at(start + expires_after + 1))) ==
		(Outcomes{ { one, 1, KeptAskTable::Outcome::expired }, { one, 2, KeptAskTable::Outcome::expired } }));
	CHECK(table.take_ended({}, fixture.node_record, at(start + expires_after + 2)).empty() && table.find(three, 3));
	fixture.node_record.is_loaded = false;
	CHECK(outcomes(table.take_ended({}, fixture.node_record, at(start + expires_after + 2))) ==
			(Outcomes{ { three, 3, KeptAskTable::Outcome::unavailable } }) &&
		!table.find(three, 3));
	// None of the five takes room any more.
	for (int32_t asker = 1; asker <= 5; asker++)
		CHECK(table.add(Ask{ one }, asker, { .came_at = at(start), .read_through = {} }));
	CHECK(!table.add(Ask{ one }, 6, { .came_at = at(start), .read_through = {} }));
}

// Its ask for a token, its ask about another request and the ask of another node stay.
TEST(kept_ask_table_drops_an_askers_step_asks_when_it_switches_requests)
{
	OneProvider fixture;
	KeptAskTable table(fixture.env, fixture.verify, fixture.local_values, LocalPlace::logs, { { 10, 0, 0, 0 } });
	const ValueName step = stage_output_name(fixture.request, 0, 3), token = token_name(fixture.request, 2),
			other = stage_output_name(other_request, 0, 3);
	for (const auto &[name, asker] :
		{ std::pair(step, 1), std::pair(token, 1), std::pair(other, 1), std::pair(step, 2) })
		table.add(Ask{ name }, asker, { .came_at = at(100), .read_through = {} });
	CHECK(table.drop_step_asks(1, fixture.request) == std::vector<ValueName>{ step } &&
		table.drop_step_asks(1, fixture.request).empty() && table.find(step, 2) && table.find(token, 1) &&
		table.find(other, 1));
	CHECK(table.clear().size() == 3 && table.clear().empty() && !table.find(step, 2));
}
