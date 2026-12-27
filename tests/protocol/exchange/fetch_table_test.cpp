// Tests of the fetches of missing values (protocol/exchange/fetch_table.h): when a provider is skipped, when a fetch is
// due, what is asked for, and what switching between providers costs.
#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/exchange/fetch_table.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetch_table_fixture.h"

using namespace protocol;
using namespace fetch_table_fixture;

// Whether a fetch stays with a node depends on what the node answers (FetchTable::record_answer), in the same way at
// every priority. A node that does not hold the value is skipped only if it was asked as a holder. A node that holds it
// is kept while, from one answer to the next, fewer bytes are queued ahead of the value or a piece came from it, even a
// duplicate. Otherwise the next attempt skips it, unless a piece comes first. Answers are not compared if they are too
// close together, or differ in priority or incarnation. An answer that says the node is reading is not compared either,
// and the next one starts afresh.
TEST(fetch_table_skips_a_node_that_does_not_send)
{
	const RequestId request{ 9, 1 };
	const uint64_t min_gap = 50;
	for (const auto &[name, priority] :
		std::vector<std::pair<ValueName, Priority>>{ { stage_output_name(request, 0, 3), Priority::step },
			{ sum_name(request, 1, 0, 3), Priority::background },
			{ weights_name(1, 0), Priority::extra_copy } }) {
		FetchTable table;
		table.replace_all({ with_priority(priority, name) });
		FetchState &fetch = *table.find(name);
		const std::array<uint64_t, priority_count> min_gaps{ priority == Priority::step ? min_gap : 1,
			priority == Priority::background ? min_gap : 1,
			priority == Priority::extra_copy ? min_gap : 1 };
		const auto answers = [&](int32_t node, uint64_t time, bool is_held, uint32_t bytes_ahead = 0,
					     uint32_t incarnation = 1) {
			table.record_answer(Answer{ name, is_held, bytes_ahead }, node,
				Stamp{ Incarnation{ incarnation, (uint32_t)node }, time }, min_gaps);
		};
		const auto receive = [&](int32_t node, uint32_t index, uint32_t incarnation, uint64_t now) {
			return table.take_piece(
				make_piece(name, std::vector<char>(3 * piece_bytes, 'x'), index * piece_bytes), node,
				Incarnation{ incarnation, (uint32_t)node }, now, ms_to_ns(4));
		};
		// it does not hold the value
		ask_node(table, fetch, 4, 100);
		answers(5, 10, false);
		CHECK(skipped_nodes(fetch).empty() && fetch.asked_at() == 100);
		answers(4, 10, false);
		CHECK(skipped_nodes(fetch) == (std::vector<int32_t>{ 4 }) && fetch.asked_at() == 0, name.str());
		ask_node(table, fetch, 3, 150, TargetRole::soon_producer);
		answers(3, 10, false);
		CHECK(skipped_nodes(fetch) == (std::vector<int32_t>{ 4 }) && fetch.asked_at() == 150, name.str());
		// it holds the value: fewer bytes are queued ahead of it, then no fewer
		ask_node(table, fetch, 6, 200);
		answers(6, 1000, true, 3000);
		answers(6, 1000 + min_gap, true, 2000);
		CHECK(!skips_known_holder(fetch) && fetch.known_holder() == 6);
		answers(6, 1000 + 2 * min_gap - 1, true, 2000);
		CHECK(!skips_known_holder(fetch));
		answers(6, 1000 + 2 * min_gap, true, 2000);
		CHECK(skips_known_holder(fetch) && fetch.asked_at() == 200 && !fetch.is_skipped(6), name.str());
		// a piece of the value comes after that answer
		const FetchTable::PieceResult first = receive(6, 0, 1, 550);
		CHECK(first.is_accepted && first.is_first && !first.whole && !skips_known_holder(fetch));
		answers(6, 1000 + 3 * min_gap, true, 2000);
		CHECK(!skips_known_holder(fetch));
		// asked at another priority, and at this one again
		const Priority other_priority = priority == Priority::step ? Priority::background : Priority::step;
		table.replace_all({ with_priority(other_priority, name) });
		ask_node(table, fetch, 6, 551);
		answers(6, 1000 + 4 * min_gap, true, 2000);
		CHECK(fetch.priority() == other_priority && !skips_known_holder(fetch));
		table.replace_all({ with_priority(priority, name) });
		ask_node(table, fetch, 6, 552);
		answers(6, 1000 + 5 * min_gap, true, 2000);
		CHECK(fetch.priority() == priority && !skips_known_holder(fetch));
		answers(6, 10, true, 2000, 2);
		CHECK(!skips_known_holder(fetch));
		answers(6, 10 + min_gap, true, 2000, 2);
		CHECK(skips_known_holder(fetch));
		// it is reading: it is kept, and the next answer is compared with none before
		table.record_answer(
			Answer{ name, true, 0, true }, 6, Stamp{ Incarnation{ 2, 6 }, 10 + 2 * min_gap }, min_gaps);
		CHECK(!skips_known_holder(fetch) && fetch.known_holder() == 6);
		answers(6, 10 + 3 * min_gap, true, 2000, 2);
		CHECK(!skips_known_holder(fetch));
		// nothing is queued ahead of the value and still nothing came: no reason to stay
		answers(6, 10 + 4 * min_gap, true, 0, 2);
		CHECK(!skips_known_holder(fetch));
		answers(6, 10 + 5 * min_gap, true, 0, 2);
		CHECK(skips_known_holder(fetch));
		// a duplicate shows that the node is sending
		CHECK(!receive(6, 0, 2, 555).is_accepted && !skips_known_holder(fetch));
		answers(6, 10 + 6 * min_gap, true, 0, 2);
		CHECK(!skips_known_holder(fetch));
		answers(6, 10 + 7 * min_gap, true, 0, 2);
		CHECK(skips_known_holder(fetch));
		// a skipped node that sends is no longer skipped; a piece from another node does not replace the
		// provider
		CHECK(skipped_nodes(fetch) == (std::vector<int32_t>{ 4 }));
		CHECK(receive(4, 1, 1, 560).is_accepted && skipped_nodes(fetch).empty() && fetch.known_holder() == 6);
	}
}

// The first place that lists a value decides its priority. A value asked for the log that a step now waits for is due
// at once, at the step's priority. When no step waits for it any more and only the log wants it, it stays as it was
// asked.
TEST(fetch_table_asks_again_at_once_at_a_higher_priority)
{
	const RequestId request{ 9, 1 };
	const ValueName name = sum_name(request, 1, 0, 3), other_name = sum_name(request, 1, 1, 3);
	const auto for_log = [](const ValueName &value) {
		MissingValue missing_value = with_priority(Priority::background, value);
		missing_value.is_for_log = true;
		return missing_value;
	};
	FetchTable table;
	table.resize_groups(2);
	table.resize_group(0, 1);
	table.set_missing(1, { for_log(name), for_log(other_name) });
	table.commit();
	for (const ValueName &value : { name, other_name })
		ask_node(table, *table.find(value), 3, 100);
	CHECK(table.collect_due({}, 110, 50).empty() && table.is_fetching(Priority::background) &&
		!table.is_fetching(Priority::extra_copy));
	table.set_missing(0, 0, MissingValue{ name });
	table.commit();
	const std::vector<FetchState *> due = table.collect_due({}, 110, 50);
	CHECK(due.size() == 1 && due[0] == table.find(name) &&
		table.missing_value(*due[0]).priority == Priority::step && !table.missing_value(*due[0]).is_for_log);
	ask_node(table, *due[0], 3, 110);
	table.set_missing(0, 0, std::nullopt);
	table.commit();
	CHECK(table.missing_value(*table.find(name)).priority == Priority::background &&
		table.collect_due({}, 120, 50).empty() &&
		table.collect_due({}, 150, 50) == (std::vector<FetchState *>{ table.find(other_name) }) &&
		table.collect_due({}, 160, 50).size() == 2);
}

// A suspended fetch (FetchTable::suspend_until) is not due before its suspension ends, however long ago it was asked;
// the earliest end given counts. It is due sooner if something heard from its provider changes or its entry in the list
// does. A value that is no longer listed is not suspended either.
TEST(fetch_table_looks_at_a_suspended_fetch_only_when_its_suspension_ends)
{
	const RequestId request{ 9, 1 };
	const ValueName first = sum_name(request, 1, 0, 3), second = sum_name(request, 1, 1, 3),
			third = sum_name(request, 1, 2, 3);
	FetchTable table;
	table.resize_groups(1);
	table.set_missing(0, { MissingValue{ first }, MissingValue{ second }, MissingValue{ third } });
	table.commit();
	FetchState &first_fetch = *table.find(first), &second_fetch = *table.find(second),
		   &third_fetch = *table.find(third);
	ask_node(table, first_fetch, 3, 100);
	ask_node(table, second_fetch, 4, 100);
	ask_node(table, third_fetch, 3, 100);
	table.suspend_until(first_fetch, 1000);
	table.suspend_until(second_fetch, 1000);
	CHECK(table.collect_due({}, 150, 50) == std::vector<FetchState *>{ &third_fetch });
	CHECK(table.verify_due({ &third_fetch }, 150, 50) &&
		!table.verify_due({ &first_fetch, &third_fetch }, 150, 50) && !table.verify_due({}, 150, 50) &&
		table.verify_due({ &third_fetch }, 999, 50) && !table.verify_due({ &third_fetch }, 1000, 50));
	// something heard from node 3 changed: only the fetch suspended there is due
	CHECK(table.collect_due({ 3 }, 151, 50) == (std::vector<FetchState *>{ &first_fetch, &third_fetch }) &&
		first_fetch.asked_at() == 0 && are_suspended_until(table, 1000, { &first_fetch }));
	table.restart_retry_interval(first_fetch, 151);
	table.restart_retry_interval(third_fetch, 151);
	// the earliest end counts
	table.suspend_until(first_fetch, 900);
	table.suspend_until(first_fetch, 950);
	table.limit_suspension(first_fetch, 500);
	table.limit_suspension(second_fetch, 2000);
	table.limit_suspension(third_fetch, 300);
	CHECK(table.collect_due({}, 499, 1000).empty() &&
		table.collect_due({}, 500, 1000) == std::vector<FetchState *>{ &first_fetch });
	table.restart_retry_interval(first_fetch, 500);
	CHECK(are_suspended_until(table, 1000));  // the other one
	// listed as before: still suspended; listed differently (a step waits for it now): due
	table.set_missing(0, { MissingValue{ first }, MissingValue{ second }, MissingValue{ third } });
	table.commit();
	CHECK(table.collect_due({}, 501, 1000).empty() && are_suspended_until(table, 1000));
	MissingValue changed_value{ second };
	changed_value.blocked_since = BlockedSince::compute_stopped;
	table.set_missing(0, 1, changed_value);
	table.commit();
	CHECK(table.collect_due({}, 501, 1000) == std::vector<FetchState *>{ &second_fetch } &&
		table.verify_due({ &second_fetch }, 5000, 5000));
	// no longer listed
	table.restart_retry_interval(second_fetch, 501);
	table.suspend_until(second_fetch, 3000);
	table.set_missing(0, 1, std::nullopt);
	table.commit();
	CHECK(!table.find(second) && table.verify_due({}, 3000, 5000) && table.collect_due({}, 3000, 5000).empty());
}

// A value listed at two places is fetched once, as the first place has it, and its fetch goes on when it moves from one
// place to another. Listed nowhere, it is dropped with its pieces. If it arrived whole and is still listed, it is
// fetched anew.
TEST(fetch_table_fetches_a_value_listed_at_two_places_once)
{
	const RequestId request{ 9, 1 };
	const ValueName first = token_name(request, 1), second = token_name(request, 2), third = token_name(request, 3);
	std::vector<ValueName> arriving_changed;
	FetchTable table(nullptr, &arriving_changed);
	table.resize_groups(2);
	table.set_missing(0, { MissingValue{ first }, MissingValue{ second } });
	table.set_missing(1, { MissingValue{ second, 7 }, MissingValue{ third } });
	table.commit();
	CHECK(table.missing_values() ==
			(std::vector<MissingValue>{
				MissingValue{ first }, MissingValue{ second }, MissingValue{ third } }) &&
		table.size() == 3 && table.missing_value(*table.find(second)).likely_holder == -1);
	ask_node(table, *table.find(second), 5, 5);
	table.set_missing(0, 1, std::nullopt);
	table.commit();
	// as the second place has it
	CHECK(table.missing_values() ==
			(std::vector<MissingValue>{
				MissingValue{ first }, MissingValue{ second, 7 }, MissingValue{ third } }) &&
		table.find(second)->asked_node() == 5);
	table.set_missing(0, 0, MissingValue{ third });
	table.set_missing(1, 1, MissingValue{ first });
	table.commit();
	CHECK(table.missing_values() ==
			(std::vector<MissingValue>{
				MissingValue{ third }, MissingValue{ second, 7 }, MissingValue{ first } }) &&
		table.find(second)->asked_node() == 5);
	CHECK(!table.take_piece(make_piece(second, std::vector<char>(2 * piece_bytes, 'x'), 0), 5, Incarnation{ 1, 5 },
			    10, ms_to_ns(4))
			.whole &&
		table.find_assembly(second));
	table.set_missing(1, 0, std::nullopt);
	table.commit();
	CHECK(table.missing_values() == (std::vector<MissingValue>{ MissingValue{ third }, MissingValue{ first } }) &&
		table.memory_bytes() == 0 && !table.find_assembly(second) && !table.find(second) &&
		arriving_changed == (std::vector<ValueName>{ second, second }));
	CHECK(table.take_piece(make_piece(first, std::vector<char>(4, 'y'), 0), 5, Incarnation{ 1, 5 }, 20, ms_to_ns(4))
			.whole &&
		!table.find(first));
	table.commit();
	CHECK(table.find(first) &&
		table.missing_values() == (std::vector<MissingValue>{ MissingValue{ third }, MissingValue{ first } }));
	table.resize_groups(1);
	table.commit();
	CHECK(table.missing_values() == (std::vector<MissingValue>{ MissingValue{ third } }) && table.size() == 1);
}

// A value is due again one retry interval after it was last asked, at any priority, because a piece may have been lost.
// Values that are due come in list order, whichever was due first.
TEST(fetch_table_asks_again_after_a_retry_interval_at_any_priority)
{
	const RequestId request{ 9, 1 };
	const MissingValue log_value = with_priority(Priority::background, sum_name(request, 1, 0, 3)),
			   extra_copy = with_priority(Priority::extra_copy, weights_name(1, 0));
	const ValueName output_name = stage_output_name(request, 0, 3);
	FetchTable table;
	table.replace_all({ log_value, MissingValue{ output_name }, extra_copy });
	const auto due = [&](uint64_t now) {
		std::vector<ValueName> out;
		for (const FetchState *fetch : table.collect_due({}, now, 70))
			out.push_back(table.missing_value(*fetch).name);
		return out;
	};
	CHECK(due(100) == (std::vector<ValueName>{ log_value.name, output_name, extra_copy.name }));
	table.restart_retry_interval(*table.find(extra_copy.name), 100);
	table.restart_retry_interval(*table.find(output_name), 110);
	table.restart_retry_interval(*table.find(log_value.name), 110);
	CHECK(due(169).empty() && due(170) == (std::vector<ValueName>{ extra_copy.name }) &&
		due(180) == (std::vector<ValueName>{ log_value.name, output_name, extra_copy.name }));
}

// A value is due one retry interval after its last ask, whether pieces arrive meanwhile or not: its provider sends only
// while it is asked. Once half of the window has arrived, it is due at once.
TEST(fetch_table_asks_again_while_pieces_arrive)
{
	const ValueName name = weights_name(1, 0);
	const uint32_t one_piece = piece_bytes;
	FetchTable table;
	table.replace_all({ with_priority(Priority::background, name) });
	FetchState &fetch = *table.find(name);
	ask_node(table, fetch, 7, 100, TargetRole::holder, 8 * one_piece);
	const auto receive = [&](uint32_t index, uint64_t now) {
		return table.take_piece(
			Piece{ name, index * one_piece, 16 * one_piece, std::vector<char>(one_piece, 'x') }, 7,
			Incarnation{ 1, 7 }, now, 0);
	};
	const FetchTable::PieceResult first = receive(0, 140);
	CHECK(first.is_accepted && first.is_first && first.is_stored && first.priority == Priority::background &&
		!first.whole && fetch.asked_at() == 100);
	CHECK(table.collect_due({}, 149, 50).empty() &&
		table.collect_due({}, 150, 50) == std::vector<FetchState *>{ &fetch });
	table.restart_retry_interval(fetch, 150);
	CHECK(receive(1, 160).is_accepted && receive(2, 170).is_accepted && fetch.asked_at() == 150 &&
		table.collect_due({}, 199, 50).empty());
	CHECK(receive(3, 180).is_accepted && fetch.asked_at() == 0 &&
		table.collect_due({}, 181, 50) == std::vector<FetchState *>{ &fetch });
}

// A piece of a value ends the suspension of its fetch. The rest is asked for one retry interval after that piece.
TEST(fetch_table_ends_a_suspension_when_a_piece_arrives)
{
	const ValueName name = sum_name(RequestId{ 9, 1 }, 1, 0, 3);
	const uint32_t one_piece = piece_bytes;
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	ask_node(table, fetch, 3, 100, TargetRole::soon_producer);
	table.suspend_until(fetch, 1100);
	CHECK(table.collect_due({}, 139, 50).empty() && are_suspended_until(table, 1100));
	CHECK(table.take_piece(Piece{ name, 0, 4 * one_piece, std::vector<char>(one_piece, 'x') }, 3,
			   Incarnation{ 1, 7 }, 140, 0)
			.is_accepted);
	CHECK(fetch.asked_at() == 140 && table.collect_due({}, 189, 50).empty() &&
		table.collect_due({}, 190, 50) == std::vector<FetchState *>{ &fetch });
}

// A value that waits only for a provider slot counts as being fetched, at the priority it is listed with.
TEST(fetch_table_counts_a_value_waiting_for_a_slot_as_being_fetched)
{
	const MissingValue missing_value = with_priority(Priority::background, weights_name(1, 0));
	FetchTable table;
	table.replace_all({ missing_value });
	FetchState &fetch = *table.find(missing_value.name);
	CHECK(!table.is_fetching(Priority::background));
	fetch.set_waits_for_slot(true);
	CHECK(table.is_fetching(Priority::background) && !table.is_fetching(Priority::extra_copy) &&
		!table.is_fetching(Priority::step));
	fetch.set_waits_for_slot(false);
	CHECK(!table.is_fetching(Priority::background));
	ask_node(table, fetch, 7, 100);
	CHECK(table.is_fetching(Priority::background));
}

// An attempt to ask: the value counts as missing from then on, and a stalled node is skipped. A counterpart that did
// not answer an ask left with it is unresponsive until another node is the counterpart or a new round begins.
TEST(fetch_table_starts_an_attempt_by_skipping_a_stalled_node)
{
	const ValueName name = stage_output_name(RequestId{ 9, 1 }, 0, 3);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	ask_node(table, fetch, 3, 50);
	for (uint64_t time : { 10, 20 })
		table.record_answer(Answer{ name, true, 5 }, 3, Stamp{ Incarnation{ 1, 3 }, time }, { 1, 1, 1 });
	fetch.start_attempt(5, false, 100);
	CHECK(fetch.take_lost_pieces(100).sender == no_node && fetch.missing_since() == 100 && fetch.is_skipped(3) &&
		fetch.counterpart() == 5 && !fetch.is_counterpart_unresponsive());
	fetch.start_attempt(5, true, 200);
	CHECK(fetch.missing_since() == 100 && fetch.is_counterpart_unresponsive());
	fetch.start_attempt(5, false, 300);
	CHECK(fetch.is_counterpart_unresponsive());
	fetch.start_attempt(6, true, 400);  // the counterpart before it did not answer
	CHECK(!fetch.is_counterpart_unresponsive() && fetch.counterpart() == 6);
	fetch.start_attempt(6, true, 500);
	fetch.set_cursor(Placement::CandidateCursor{ true, false, 2, 4 });
	CHECK(fetch.is_counterpart_unresponsive() && fetch.cursor().is_started);
	fetch.start_new_round();
	CHECK(skipped_nodes(fetch).empty() && !fetch.cursor().is_started && !fetch.is_counterpart_unresponsive());
	fetch.start_attempt(6, false, 600);
	CHECK(skipped_nodes(fetch).empty());  // it was skipped once for those answers
}

// Only the last max_remembered_nodes skipped nodes are remembered; an older one counts as not skipped. So the size of a
// fetch does not grow with the number of nodes that may be asked.
TEST(fetch_table_remembers_only_the_last_skipped_nodes)
{
	const ValueName name = stage_output_name(RequestId{ 9, 1 }, 0, 3);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	const int max_nodes = (int)FetchState::max_remembered_nodes;
	for (int i = 0; i < max_nodes; i++) {  // each is asked as a holder and says it does not hold the value
		ask_node(table, fetch, 100 + i, 10 + (uint64_t)i, TargetRole::holder, 100);
		table.record_answer(Answer{ name, false }, 100 + i, Stamp{ Incarnation{ 1, 3 }, 500 }, { 1, 1, 1 });
	}
	CHECK(skipped_nodes(fetch).size() == (size_t)max_nodes && fetch.is_skipped(100) &&
		fetch.is_skipped(100 + max_nodes - 1));
	ask_node(table, fetch, 7, 90, TargetRole::holder, 100);
	table.record_answer(Answer{ name, false }, 7, Stamp{ Incarnation{ 1, 3 }, 500 }, { 1, 1, 1 });
	CHECK(skipped_nodes(fetch).size() == (size_t)max_nodes && !fetch.is_skipped(100) && fetch.is_skipped(101) &&
		fetch.is_skipped(7));
	// skipped already: no other node is dropped for it
	table.record_answer(Answer{ name, false }, 7, Stamp{ Incarnation{ 1, 3 }, 600 }, { 1, 1, 1 });
	CHECK(fetch.is_skipped(101));
}

// As many of the nodes a fetch switched away from are remembered (FetchTable::DuplicateCounts). With one more, the
// lowest id is dropped, and a duplicate from that node counts as from a node never switched from.
TEST(fetch_table_remembers_only_so_many_nodes_switched_from)
{
	const ValueName name = stage_output_name(RequestId{ 9, 1 }, 0, 3);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	const int max_nodes = (int)FetchState::max_remembered_nodes;
	for (int i = 0; i <= max_nodes; i++)
		ask_node(table, fetch, 100 + i, 10 + (uint64_t)i);
	ask_node(table, fetch, 7, 90);
	const auto receive = [&](int32_t node) {
		return table
			.take_piece(make_piece(name, std::vector<char>(3 * piece_bytes, 'x'), 0), node,
				Incarnation{ 1, (uint32_t)node }, 100, 0)
			.is_accepted;
	};
	CHECK(receive(7) && table.duplicate_counts().switches == (uint64_t)max_nodes + 1);
	CHECK(!receive(100) && table.duplicate_counts().after_switch == 0 && table.duplicate_counts().from_search == 1);
	for (int i = 1; i <= max_nodes; i++)
		CHECK(!receive(100 + i) && table.duplicate_counts().after_switch == (uint64_t)i &&
			table.duplicate_counts().from_search == 1);
}

// A node is asked as a holder, as a producer, or as the next candidate. The value counts as on its way from a holder
// and from a producer that is to have it soon. A fetch suspended at a producer stays so while that node keeps the ask,
// and is due at once when it does not. Two answers of a node are compared only if no other node was asked in between.
TEST(fetch_table_records_the_role_of_the_node_asked)
{
	const ValueName name = stage_output_name(RequestId{ 9, 1 }, 0, 3);
	FetchTable table;
	table.replace_all({ MissingValue{ name } });
	FetchState &fetch = *table.find(name);
	const auto answers_not_held = [&](bool is_ask_kept) {
		table.record_answer(Answer{ name, false, 0, false, is_ask_kept }, 3, Stamp{ Incarnation{ 1, 3 }, 500 },
			{ 1, 1, 1 });
	};
	const auto answers_held = [&](uint64_t time) {
		table.record_answer(Answer{ name, true, 5 }, 3, Stamp{ Incarnation{ 1, 3 }, time }, { 1, 1, 1 });
	};
	CHECK(ask_node(table, fetch, 3, 600, TargetRole::soon_producer, 100) ==
		(std::vector<Ask>{ Ask{ name, 0, 100 } }));
	CHECK(fetch.asked_node() == 3 && !fetch.is_from_holder() && fetch.is_ask_left_with_producer() &&
		fetch.last_asked_at() == 600 && fetch.asked_at() == 600 && fetch.window_length() == 100 &&
		fetch.is_expected_soon());
	table.suspend_until(fetch, 2000);
	answers_not_held(true);
	CHECK(are_suspended_until(table, 2000));
	answers_not_held(false);
	CHECK(table.verify_due({ &fetch }, 2000, 5000) && fetch.asked_at() == 0 && fetch.asked_node() == 3 &&
		skipped_nodes(fetch).empty());
	ask_node(table, fetch, 3, 610, TargetRole::producer);
	CHECK(fetch.is_ask_left_with_producer() && !fetch.is_expected_soon());
	ask_node(table, fetch, 3, 620);
	CHECK(fetch.is_from_holder() && !fetch.is_ask_left_with_producer() && fetch.is_expected_soon());
	ask_node(table, fetch, 4, 640, TargetRole::candidate);
	CHECK(fetch.asked_node() == 4 && !fetch.is_from_holder() && !fetch.is_ask_left_with_producer() &&
		!fetch.is_expected_soon());
	// nobody is asked: the fetch is due again one retry interval later, and the last provider stays recorded
	table.set_asked_node(fetch, -1, TargetRole::candidate, 650);
	CHECK(fetch.asked_at() == 650 && fetch.last_asked_at() == 640 && fetch.asked_node() == 4);
	// the answers of node 3
	ask_node(table, fetch, 3, 660);
	answers_held(1000);
	ask_node(table, fetch, 3, 670);
	answers_held(1001);
	CHECK(skips_known_holder(fetch));
	ask_node(table, fetch, 4, 680);
	ask_node(table, fetch, 3, 690);
	answers_held(1002);
	CHECK(!skips_known_holder(fetch));
}

// What is still missing at the loss deadline (FetchTable::set_loss_deadline) was lost on the way from a node: an
// attempt then returns it, once. A deadline for a value that is not being fetched has no effect. take_ended returns
// each ended fetch once.
TEST(fetch_table_counts_pieces_missing_at_the_deadline_as_lost)
{
	const RequestId request{ 9, 1 };
	const ValueName name = stage_output_name(request, 0, 3), second_name = stage_output_name(request, 0, 4),
			other_name = stage_output_name(request, 0, 5);
	FetchTable table;
	table.replace_all({ MissingValue{ name }, MissingValue{ second_name } });
	FetchState &fetch = *table.find(name), &second_fetch = *table.find(second_name);
	table.set_loss_deadline(other_name, 800, 3);
	table.set_loss_deadline(second_name, 900, 3);
	CHECK(!table.is_loss_due(899) && table.is_loss_due(900) && fetch.take_lost_pieces(900).sender == no_node &&
		second_fetch.take_lost_pieces(899).sender == no_node);
	const FetchState::LostPieces lost = second_fetch.take_lost_pieces(900);
	CHECK(lost.sender == 3 && lost.covers_all_missing && second_fetch.take_lost_pieces(901).sender == no_node);
	CHECK(table.take_ended().empty());
	table.replace_all({ MissingValue{ name } });
	CHECK(table.take_ended() == std::vector<ValueName>{ second_name } && table.take_ended().empty());
	CHECK(table.take_piece(make_piece(name, std::vector<char>(4, 'y'), 0), 3, Incarnation{ 1, 3 }, 910, 0).whole &&
		table.take_ended() == std::vector<ValueName>{ name });
}

// What is asked for (FetchTable::make_asks): the missing pieces within the window that starts at the first missing
// piece. Lost pieces are asked for as lost only from the node that sent them: all of them, or only those in the kept
// parity's group. A value that needs a slot is asked for only if it is held.
TEST(fetch_table_asks_only_for_the_missing_pieces)
{
	const uint32_t one_piece = piece_bytes;
	const ValueName name = weights_name(1, 0);
	for (const Priority priority : { Priority::step, Priority::background }) {
		const bool only_if_held = priority == Priority::background;
		FetchTable table;
		table.replace_all({ with_priority(priority, name) });
		FetchState &fetch = *table.find(name);
		const auto make_asks = [&](int32_t node, const FetchState::LostPieces &lost = {}) {
			table.set_asked_node(fetch, node, TargetRole::holder, 100);
			return table.make_asks(fetch, 4 * one_piece, lost);
		};
		const auto receive = [&](uint32_t index, uint8_t parity_count = 0) {
			table.take_piece(Piece{ name, index * one_piece, 8 * one_piece,
						 std::vector<char>(one_piece, 'x'), parity_count },
				3, Incarnation{ 1, 3 }, 200, 10);
		};
		const auto expected_ask = [&](uint32_t index, uint32_t count, bool lost = false) {
			return Ask{ name, index * one_piece, count * one_piece, only_if_held, priority, lost };
		};
		CHECK(make_asks(3) == (std::vector<Ask>{ expected_ask(0, 4) }) && fetch.window_offset() == 0 &&
			fetch.window_length() == 4 * one_piece);
		receive(0);
		receive(2);
		CHECK(make_asks(3) == (std::vector<Ask>{ expected_ask(1, 1), expected_ask(3, 2) }) &&
			fetch.window_offset() == one_piece && fetch.window_length() == 4 * one_piece);
		CHECK(make_asks(3, { 3, true }) ==
			(std::vector<Ask>{ expected_ask(1, 1, true), expected_ask(3, 2, true) }));
		CHECK(make_asks(4, { 3, true }) == (std::vector<Ask>{ expected_ask(1, 1), expected_ask(3, 2) }));
		receive(3, 3);  // a parity of pieces 3 to 5
		CHECK(table.is_loss_due(210) && !table.is_loss_due(209));
		const FetchState::LostPieces lost = fetch.take_lost_pieces(210);
		CHECK(lost.sender == 3 && !lost.covers_all_missing);
		CHECK(make_asks(3, lost) == (std::vector<Ask>{ expected_ask(3, 3, true) }) &&
			fetch.window_offset() == one_piece && fetch.window_length() == 4 * one_piece);
		CHECK(make_asks(4, lost) == (std::vector<Ask>{ expected_ask(1, 1), expected_ask(3, 2) }));
	}
}

// What switching between providers costs (FetchTable::DuplicateCounts). Each switch away from a node that may still
// send its window counts, with the pieces of that window that lie within the value. If no piece came before the switch,
// they are counted once the size is known. Each duplicate counts too, unless it comes from the provider. Leaving a node
// that neither holds the value nor keeps the ask costs nothing. Parities do not count, nor do pieces of a value no
// longer fetched.
TEST(fetch_table_counts_the_duplicates_from_switching_providers)
{
	const ValueName name = weights_name(1, 0), second_name = weights_name(1, 1);
	const uint32_t one_piece = piece_bytes;
	const std::array<uint64_t, priority_count> min_gaps{ 1, 1, 1 };
	FetchTable table;
	table.replace_all(
		{ with_priority(Priority::background, name), with_priority(Priority::background, second_name) });
	FetchState &fetch = *table.find(name);
	const auto receive = [&](int32_t node, uint32_t index, uint8_t parity_count = 0,
				     const ValueName &name = weights_name(1, 0)) {
		return table
			.take_piece(Piece{ name, index * one_piece, 4 * one_piece,
					    std::vector<char>(one_piece, (char)index), parity_count },
				node, Incarnation{ 1, (uint32_t)node }, 100, 0)
			.is_accepted;
	};
	const auto has_counts = [&](uint64_t switches, uint64_t left_in_flight, uint64_t after_switch,
					uint64_t from_search) {
		const FetchTable::DuplicateCounts &counts = table.duplicate_counts();
		return counts.switches == switches && counts.left_in_flight == left_in_flight &&
			counts.after_switch == after_switch && counts.from_search == from_search;
	};
	// node 3 is asked for a window of three pieces, and may send them
	ask_node(table, fetch, 3, 10, TargetRole::holder, 3 * one_piece);
	CHECK(receive(3, 0) && !receive(3, 0) &&
		has_counts(0, 0, 0, 0));  // a duplicate from the provider does not count
	// the same node is asked again: no switch
	ask_node(table, fetch, 3, 20, TargetRole::holder, 3 * one_piece);
	CHECK(has_counts(0, 0, 0, 0));
	// switched to node 4: node 3 may still send its window
	ask_node(table, fetch, 4, 30, TargetRole::holder, 2 * one_piece);
	CHECK(has_counts(1, 3, 0, 0));
	CHECK(receive(4, 1) && !receive(3, 1) && has_counts(1, 3, 1, 0));  // node 3 sends again what node 4 sent
	CHECK(!receive(5, 1) && has_counts(1, 3, 1, 1));                   // so does a node that was never the provider
	CHECK(!receive(4, 1) && has_counts(1, 3, 1, 1));
	CHECK(!receive(3, 0, 2) && has_counts(1, 3, 1, 1));  // a parity with no piece of its group missing
	// node 4 neither holds the value nor keeps the ask: leaving it costs nothing, and node 3 is the provider again
	table.record_answer(Answer{ name }, 4, Stamp{ Incarnation{ 1, 4 }, 150 }, min_gaps);
	ask_node(table, fetch, 3, 40, TargetRole::soon_producer, 2 * one_piece);
	CHECK(fetch.window_offset() == 2 * one_piece && has_counts(1, 3, 1, 1));
	// node 3 does not hold the value but keeps the ask: it sends the value once it has it
	table.record_answer(Answer{ name, false, 0, false, true }, 3, Stamp{ Incarnation{ 1, 3 }, 200 }, min_gaps);
	ask_node(table, fetch, 6, 50);
	CHECK(has_counts(2, 5, 1, 1));
	// the value is complete: what comes after does not count
	CHECK(receive(6, 2) && receive(6, 3) && !table.find(name) && !receive(3, 2) && has_counts(2, 5, 1, 1));
	// two switches before any piece came: the windows asked were eight pieces long, the value has four
	FetchState &second_fetch = *table.find(second_name);
	for (int32_t node : { 3, 4, 5 })
		ask_node(table, second_fetch, node, 60, TargetRole::holder, 8 * one_piece);
	CHECK(has_counts(4, 5, 1, 1));
	CHECK(receive(5, 0, 0, second_name) && has_counts(4, 13, 1, 1));
	CHECK(!receive(3, 0, 0, second_name) && !receive(4, 0, 0, second_name) && has_counts(4, 13, 3, 1));
}
