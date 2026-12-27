// Tests of the providing side (protocol/exchange/provider.h), on a node with a lane, a storage and an uplink of its
// own.
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/exchange/provider.h"
#include "tests/check.h"
#include "tests/protocol/exchange/provider_fixture.h"

using namespace protocol;
using namespace provider_fixture;

// Twenty nodes each ask for four of ten stored ranges. The node keeps at most KeptAskTable::max_count_for_uplink of
// these asks. Every asker is told that the range is held. One whose ask is not kept is told how many bytes are ahead,
// never that the range is being read, so it goes elsewhere if that number does not shrink. All repeat their asks and
// get every range.
TEST(provider_keeps_a_bounded_number_of_asks_and_serves_every_asker)
{
	OneProvider fixture(make_config(3 * piece_size, 10 * 3 * piece_size, 1));
	fixture.hosted_shard.restore({ 0 }, {});
	const KeptAskTable &table = fixture.provider.promised_asks(LocalStore::weights);
	const size_t max_count = table.max_count();
	CHECK(max_count >= 2 && max_count <= 20, std::to_string(max_count));
	std::vector<ValueName> names;
	for (int32_t k = 0; k < 10; k++)
		names.push_back(weights_name(0, k));
	std::map<int32_t, std::set<ValueName>> asked_for, received;
	for (int32_t node = 1; node <= 20; node++)
		for (int32_t k = 0; k < 4; k++)
			asked_for[node].insert(names[(size_t)((node + 3 * k) % 10)]);
	size_t max_kept = 0, turned_away = 0;
	int rounds = 0;
	for (; rounds < 1000 && received != asked_for; rounds++) {
		for (const auto &[asker, names_asked_for] : asked_for)
			for (const ValueName &name : names_asked_for)
				if (!received[asker].count(name)) {
					const size_t before = fixture.count_kept(table);
					const Answer answer = fixture.receive_ask(asker, name);
					CHECK(answer.is_held && !answer.is_ask_kept);
					if (!fixture.local_values.weight_reads().find_bytes(name, Priority::step) &&
						!table.find(name, asker)) {
						turned_away++;
						CHECK(before == max_count && !answer.is_reading &&
							answer.bytes_ahead > 0);
					}
					max_kept = std::max(max_kept, fixture.count_kept(table));
				}
		for (uint64_t until = fixture.now + fixture.timing.retry_interval(fixture.link); fixture.now < until;
			fixture.now += fixture.timing.tick_interval)
			fixture.run_tick(received);
	}
	CHECK(received == asked_for, std::format("after {} rounds", rounds));
	CHECK(max_kept == max_count && turned_away > 20 && table.count() == fixture.count_kept(table),
		std::format("{} kept, {} turned away", max_kept, turned_away));
}

// For a stored range the answer is "reading" while what leaves next at the ask's priority is still being read. After
// that it says how many bytes are ahead. Reads for another priority do not matter: the ask gives the priority, not the
// name.
TEST(provider_answers_reading_until_what_leaves_next_is_read)
{
	OneProvider fixture(make_config(100 * piece_size, 101 * piece_size));
	fixture.start_run();
	fixture.hosted_shard.restore({ 0 }, {});
	// `one` has a hundred pieces and `two` has one. `in_memory` is in memory.
	const ValueName one = weights_name(0, 0), two = weights_name(0, 1),
			in_memory = stage_output_name(fixture.request, 0, 5);
	fixture.lane.store_on_demand_value(in_memory, std::vector<char>(100 * piece_size, 'h'));
	std::map<int32_t, std::set<ValueName>> received;
	CHECK(fixture.receive_ask(1, one, Priority::background).is_reading &&
		fixture.receive_ask(2, two, Priority::background).is_reading);
	CHECK(!fixture.receive_ask(3, in_memory).is_reading && !fixture.receive_ask(4, in_memory).is_reading);
	// A step waits for this one, so it is behind the values of that priority already given.
	const Answer step_answer = fixture.receive_ask(5, two);
	CHECK(step_answer.is_held && !step_answer.is_reading && step_answer.bytes_ahead > 100 * piece_size);
	fixture.run_tick(received);  // the read starts
	CHECK(fixture.receive_ask(2, two, Priority::background).is_reading);
	fixture.run_tick(received);
	// `one` was read, and its pieces are ahead of `two`.
	const Answer later_answer = fixture.receive_ask(2, two, Priority::background);
	CHECK(later_answer.is_held && !later_answer.is_reading && later_answer.bytes_ahead > 0,
		std::format("{} {} {}", later_answer.is_held, later_answer.is_reading, later_answer.bytes_ahead));
}

// The head's partial sum is produced on demand. With the weights loaded, the node answers that it is held and being
// read, and starts a job for the asker. Before that it answers "not held", since it could not produce it. An ask with
// only_if_held is answered "not held" too, and starts nothing.
TEST(provider_answers_that_the_head_partial_sum_is_held_and_being_produced)
{
	OneProvider fixture(make_config(100 * piece_size, 101 * piece_size));
	fixture.start_run();
	const ValueName head_partial_sum = partial_sum_name(fixture.request, 0, head_allreduce, 1);
	CHECK(!fixture.receive_ask(3, head_partial_sum).is_held);  // the weights are not loaded
	fixture.load_weights();
	// The job of that ask expires.
	fixture.on_demand_values.take_expired(
		fixture.now + 2 * fixture.timing.failure_timeout, fixture.timing.failure_timeout, fixture.verify);
	CHECK(!fixture.receive_ask(3, head_partial_sum, Priority::step, true).is_held &&
		!fixture.on_demand_values.has_job(head_partial_sum));
	const Answer answer = fixture.receive_ask(4, head_partial_sum);
	CHECK(answer.is_held && answer.is_reading && fixture.on_demand_values.has_job(head_partial_sum) &&
			fixture.on_demand_values.all().at(head_partial_sum).last_asker == 4,
		std::format("{} {} {}", answer.is_held, answer.is_reading,
			fixture.on_demand_values.has_job(head_partial_sum)));
}

// The head's partial sum counts as held only for this node's own shard and for the request it computes. For another
// shard or another request the answer is "not held", and nothing starts. Table rows whose tokens are missing are "not
// held" either, though a job starts: the tokens come from other nodes and may take long.
TEST(provider_produces_the_head_partial_sum_only_for_its_shard_and_request)
{
	const Layout layout = make_block_layout(2, 2, 9, 1);
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	OneProvider fixture(group_config, 100 * piece_size, layout);
	fixture.start_run();
	fixture.load_weights();
	const RequestId next_request{ 6, 1 };
	const ValueName own_partial_sum = partial_sum_name(fixture.request, 0, head_allreduce, 1),
			next_partial_sum = partial_sum_name(next_request, 0, head_allreduce, 1);
	for (const ValueName &name : { partial_sum_name(fixture.request, 1, head_allreduce, 1), next_partial_sum })
		CHECK(!fixture.receive_ask(3, name).is_held && fixture.on_demand_values.all().empty(), name.str());
	CHECK(fixture.receive_ask(3, own_partial_sum).is_held && fixture.on_demand_values.has_job(own_partial_sum));
	fixture.hosted_shard.restore({}, { 0 });
	const ValueName rows = table_rows_name(fixture.request, 0, 2);
	CHECK(!fixture.receive_ask(3, rows).is_held && fixture.on_demand_values.has_job(rows));
	fixture.switch_request(next_request);
	CHECK(!fixture.receive_ask(3, own_partial_sum).is_held && fixture.receive_ask(3, next_partial_sum).is_held);
}

// The ask for a value produced on demand is kept by Provider itself, with or without the hook. When the value is
// produced, each asker is sent it without asking again. An ask with only_if_held is sent nothing.
TEST(provider_sends_the_head_partial_sum_to_every_asker_once_it_is_produced)
{
	for (const bool is_attached : { true, false }) {
		OneProvider fixture;
		if (!is_attached)
			fixture.provider.attach(nullptr);
		fixture.start_run();
		fixture.load_weights();
		const ValueName head_partial_sum = partial_sum_name(fixture.request, 0, head_allreduce, 1);
		const KeptAskTable &table = fixture.provider.promised_asks(LocalStore::run);
		CHECK(fixture.receive_ask(3, head_partial_sum).is_held &&
			fixture.receive_ask(4, head_partial_sum).is_held &&
			!fixture.receive_ask(2, head_partial_sum, Priority::step, true).is_held);
		CHECK(table.find(head_partial_sum, 3) && table.find(head_partial_sum, 4) && table.count() == 2 &&
			fixture.kept_ask_provider.kept_asks().count() == 0);
		std::map<int32_t, std::set<ValueName>> received;
		fixture.lane.store_value(
			stage_output_name(fixture.request, 1, 1), encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
		fixture.run_tick(received);
		CHECK(fixture.compute.heads == std::vector<int32_t>{ 1 } && received.empty() && table.count() == 2);
		fixture.now += fixture.timing.tick_interval;
		CHECK(fixture.on_demand_values.finish_head(1, fixture.now) == head_partial_sum);
		fixture.lane.store_on_demand_value(head_partial_sum, std::vector<char>(8, 'm'));
		for (int k = 0; k < 3; k++, fixture.now += fixture.timing.tick_interval)
			fixture.run_tick(received);
		CHECK(received ==
				(std::map<int32_t, std::set<ValueName>>{
					{ 3, { head_partial_sum } }, { 4, { head_partial_sum } } }) &&
			table.count() == 0);
	}
}

// Slices asked for of a value that a log holds whole: the whole is read once, and each asker is sent its slice, cut
// from it (Graph::cut_slice). Together the slices give the whole. Stage 0 has three shards and an all-reduce of 8 bytes
// a token.
TEST(provider_cuts_slices_from_the_whole_value_in_its_log)
{
	const Layout layout = make_block_layout(3, 3, 22, 3);
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	group_config.model.stages[0].allreduces = { AllreduceBytes{ 0, 8 }, AllreduceBytes{} };
	group_config.model.stages[1].allreduces.resize(1);
	OneProvider fixture(group_config, 100 * piece_size, layout);
	const ValueName whole = sum_name(other_request, 0, 0, 1);
	const std::vector<char> sum{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
	fixture.store_in_log(LogId{ other_request, 0 }, whole, sum);
	for (int k = 0; k < 3; k++)
		CHECK(fixture.receive_ask(1 + k, slice_name(whole, k)).is_held);
	// Its log does not have this step.
	CHECK(!fixture.receive_ask(4, slice_name(sum_name(other_request, 0, 0, 2), 1)).is_held);
	std::map<int32_t, std::set<ValueName>> received;
	fixture.run_tick(received);
	CHECK(fixture.store.log_reads ==
		(std::vector<std::pair<LogId, ValueName>>{ { LogId{ other_request, 0 }, whole } }));
	fixture.run_tick(received);
	fixture.run_tick(received);
	CHECK(fixture.store.log_reads.empty() && received.size() == 3);
	std::vector<char> all;
	for (int rank = 0; rank < 3; rank++) {
		const std::vector<char> &slice = fixture.sent_bytes[{ 1 + rank, slice_name(whole, rank) }];
		CHECK(slice == *fixture.env.graph.cut_slice(slice_name(whole, rank), sum), std::to_string(rank));
		all.insert(all.end(), slice.begin(), slice.end());
	}
	CHECK(all == sum);
}

// What is read from the logs for others is bounded, however many values are asked for: per priority, the bytes of three
// ranges of weights. The other reads wait, first asked first, whatever their names.
TEST(provider_reads_a_bounded_number_of_bytes_from_its_logs_at_once)
{
	OneProvider fixture;
	const auto name = [](int32_t i) { return stage_output_name(other_request, 0, i); };
	const size_t value_bytes = fixture.timing.window_bytes(fixture.link);  // as large as one window
	for (int32_t i = 0; i < 12; i++)
		fixture.store_in_log(LogId{ other_request, 0 }, name(i), std::vector<char>(value_bytes, 'x'));
	const std::vector<int32_t> asked{ 9, 2, 11, 5, 0, 8, 1, 3, 10, 4 };
	uint64_t max_held = 0;
	size_t started = 0;
	std::map<int32_t, std::set<ValueName>> received;
	for (int k = 0; k < 100 && started < asked.size(); k++, fixture.now += fixture.timing.tick_interval) {
		// Each value is asked for until its read has started.
		for (size_t i = started; i < asked.size(); i++)
			CHECK(fixture.receive_ask(1, name(asked[i]), Priority::background).is_held);
		fixture.run_tick(received);
		for (const auto &[id, n] : fixture.store.log_reads)
			CHECK(started < asked.size() && n == name(asked[started++]));
		max_held = std::max(max_held, fixture.local_values.memory_bytes());
	}
	CHECK(started == asked.size() && max_held >= 4 * value_bytes &&
			max_held <= 3 * (fixture.env.config.range_bytes + value_overhead_bytes),
		std::format("{} came, {} held", started, max_held));
}

// Two nodes each pull four ranges of a shard from this node, one range after another, a window at a time. From the
// first piece to the last the uplink always has something to send: while one range is being sent, the next one is read.
TEST(provider_reads_the_next_range_while_one_is_being_sent)
{
	const Timing timing;
	const uint32_t window_bytes = count_pieces(timing.window_bytes({})) * piece_size,
		       range_bytes = 4 * window_bytes;
	OneProvider fixture(make_config(range_bytes, 8 * (uint64_t)range_bytes), range_bytes);
	fixture.hosted_shard.restore({ 0 }, {});
	struct Puller {
		std::vector<ValueName> asked_for;
		uint32_t received_bytes = 0, asked_bytes = 0;  // of the first range it wants
		uint64_t last_active_at = 0;                   // when it last asked, or a piece came
	};
	std::map<int32_t, Puller> pullers;
	for (int32_t k = 0; k < 8; k++)
		pullers[1 + k % 2].asked_for.push_back(weights_name(0, k));
	// The reads in progress, and when each finishes: 100 ms after it started.
	std::vector<std::pair<uint64_t, ValueName>> reads;
	uint64_t first_sent_at = 0, idle_time = 0;
	std::vector<int32_t> completed;  // who completed a range, in order
	for (const uint64_t until = fixture.now + s_to_ns(10); fixture.now < until && completed.size() < 8;
		fixture.now += ms_to_ns(1)) {
		for (auto &[node, puller] : pullers)
			if (!puller.asked_for.empty() &&
				((puller.asked_bytes < range_bytes &&
					 puller.received_bytes + window_bytes / 2 >= puller.asked_bytes) ||
					fixture.now - puller.last_active_at >=
						fixture.timing.retry_interval(fixture.link))) {
				Datagram datagram;
				datagram.sender = node;
				datagram.asks = { Ask{ puller.asked_for[0], puller.received_bytes, window_bytes, false,
					Priority::background } };
				fixture.provider.answer_asks(datagram, fixture.node_record, fixture.now);
				puller.asked_bytes = std::min(puller.received_bytes + window_bytes, range_bytes);
				puller.last_active_at = fixture.now;
			}
		while (!reads.empty() && reads[0].first <= fixture.now) {
			fixture.local_values.finish_weights_read(
				reads[0].second, true, std::vector<char>(range_bytes, 'w'), fixture.now);
			reads.erase(reads.begin());
		}
		fixture.answer_kept_asks();
		if (first_sent_at != 0 && fixture.uplink.link_free_at() < fixture.now)
			idle_time += ms_to_ns(1);
		fixture.uplink.send_ready_pieces(
			fixture.now, [](int32_t) { return false; }, [&](int32_t node, const Piece &piece) {
			fixture.uplink.occupy_link(piece.bytes.size(), fixture.now);
			Puller &puller = pullers.at(node);
			CHECK(!puller.asked_for.empty() && piece.name == puller.asked_for[0]);
			first_sent_at = first_sent_at ? first_sent_at : fixture.now;
			puller.last_active_at = fixture.now;
			if ((puller.received_bytes += (uint32_t)piece.bytes.size()) == range_bytes) {
				completed.push_back(node);
				puller.asked_for.erase(puller.asked_for.begin());
				puller.received_bytes = puller.asked_bytes = 0;
			}
		});
		if (fixture.now % fixture.timing.tick_interval == 0)
			fixture.uplink.expire_records(fixture.now, fixture.timing.failure_timeout);
		fixture.local_values.start_reads(fixture.now);
		for (const ValueName &name : std::exchange(fixture.store.ranges, {}))
			reads.emplace_back(fixture.now + ms_to_ns(100), name);
	}
	CHECK(completed == (std::vector<int32_t>{ 1, 2, 1, 2, 1, 2, 1, 2 }), std::format("{} whole", completed.size()));
	CHECK(idle_time <= ms_to_ns(5), std::format("the link had nothing to send for {} ms", idle_time / 1000000));
}
