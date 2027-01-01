// Tests of the made-up storage (simulator/node/storage.h).
#include <algorithm>
#include <format>
#include <memory>
#include <set>

#include "common/numbers.h"
#include "common/time.h"
#include "simulator/run/build.h"
#include "tests/check.h"
#include "tests/simulator/harness.h"

using namespace protocol;
using namespace simulator;

namespace {

SharedBytes value(size_t size, char byte) { return share(std::vector<char>(size, byte)); }

// Two stages of one shard. Without requests the nodes put nothing in their storages but what a test asks for.
SimulateOptions without_requests()
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;
	return options;
}

// The storage of node 0 of such a cluster, from 1 s on.
struct DrivenStorage {
	DrivenStorage() { wait(Duration::from_s(1)); }
	void wait(Duration length) { cluster->run_until(cluster->env.queue.now + length); }
	// The log's written values are these.
	bool holds(const std::vector<ValueName> &names) const
	{
		for (const StoredLog &stored : storage.stored_logs())
			if (stored.id == log)
				return stored.names == names;
		return names.empty();
	}

	const std::unique_ptr<SimulatedCluster> cluster = build(without_requests(), 1);
	SimulatedNode &node = cluster->nodes[0];
	FakeStorage &storage = node.storage;
	// A request that no requester asks, its log at stage 0, and two values of that log.
	const RequestId request{ 77, 1 };
	const LogId log{ request, 0 };
	const ValueName output = stage_output_name(request, 0, 0);
	const ValueName sum = sum_name(request, 0, 1, 0);
};

}  // namespace

// A write of 100 KB takes 5.5 ms (20 MB/s and 0.5 ms).
TEST(storage_keeps_the_logged_values_it_has_written_until_a_wipe)
{
	DrivenStorage driven;
	FakeStorage &storage = driven.storage;
	const LogId &log = driven.log;
	const ValueName &output = driven.output;
	CHECK_EQ(driven.node.device.spec.storage.rate_mbs, 20);
	CHECK_EQ(driven.node.device.spec.storage.latency_ms, 0.5);
	storage.append_log(log, output, value(100000, 'a'), log_write_priority);
	CHECK(!storage.written_value(log, output));
	CHECK(storage.any_value(log, output));
	CHECK_EQ(*storage.any_value(log, output), std::vector<char>(100000, 'a'));
	CHECK(driven.holds({}));
	driven.wait(Duration::from_ms(5.4));
	CHECK(!storage.written_value(log, output));
	driven.wait(Duration::from_s(1));
	CHECK(storage.written_value(log, output));
	CHECK(driven.holds({ output }));
	CHECK_EQ(storage.written_value(log, output)->size(), 100000);

	// A name that is appended again is told, and not written. The sum is not written yet when the process goes.
	storage.append_log(log, output, value(100000, 'x'), log_write_priority);
	CHECK_EQ(driven.cluster->env.record.failed_checks.size(), 1);
	storage.append_log(log, driven.sum, value(10, 'b'), log_write_priority);
	driven.node.power_off();
	driven.wait(Duration::from_s(1));
	CHECK(driven.holds({ output }));
	CHECK(!storage.any_value(log, driven.sum));
	CHECK_EQ((*storage.written_value(log, output))[0], 'a');

	driven.node.wipe();
	CHECK(driven.holds({}));
}

// The next process drops the log as it starts, because it has no header of the request.
TEST(storage_has_a_dropped_log_again_if_the_process_goes_before_the_delete)
{
	DrivenStorage driven;
	FakeStorage &storage = driven.storage;
	storage.append_log(driven.log, driven.output, value(100000, 'a'), log_write_priority);
	driven.wait(Duration::from_s(1));
	CHECK(driven.holds({ driven.output }));
	storage.drop_log(driven.log);
	CHECK(!storage.any_value(driven.log, driven.output));
	CHECK(driven.holds({}));
	driven.node.power_off();
	CHECK(driven.holds({ driven.output }));

	driven.node.start();
	CHECK(driven.holds({}));
	CHECK(!storage.dropping_logs.empty());
	driven.wait(Duration::from_ms(30));
	CHECK(storage.dropping_logs.empty());
	driven.node.power_off();
	CHECK(driven.holds({}));
}

// A write or a delete waits at most one turn (26 ms) for the shard that a process loads as it starts (1.5 s).
TEST(storage_writes_and_deletes_a_log_while_a_shard_loads)
{
	DrivenStorage driven;
	FakeStorage &storage = driven.storage;
	driven.node.power_off();
	driven.node.start();
	storage.append_log(driven.log, driven.sum, value(10, 'b'), log_write_priority);
	driven.wait(Duration::from_ms(30));
	CHECK(driven.holds({ driven.sum }));
	storage.drop_log(driven.log);
	CHECK(!storage.dropping_logs.empty());
	driven.wait(Duration::from_ms(30));
	CHECK(storage.dropping_logs.empty());
	CHECK(driven.node.compute.weights == FakeCompute::Weights::loading);
	driven.node.power_off();
	CHECK(driven.holds({}));
}

TEST(storage_keeps_the_last_written_mark_of_each_requester)
{
	DrivenStorage driven;
	SimulatedNode &node = driven.node;
	FakeStorage &storage = driven.storage;
	const RequestId &request = driven.request;
	const RequestId other_request{ 78, 4 };
	// 5.5 ms; then 0.5 ms a mark.
	storage.append_log(header_log_id(request), request_name(request), value(100000, 'r'), log_write_priority);
	storage.write_mark({ request, 0, 4 });
	storage.write_mark({ other_request, 0, 0 });
	driven.wait(Duration::from_ms(5.6));
	CHECK(storage.written_value(header_log_id(request), request_name(request)));
	CHECK(storage.stored_marks().empty());
	driven.wait(Duration::from_ms(0.5));
	CHECK_EQ(storage.stored_marks(), std::vector<RequestMark>({ { request, 0, 4 } }));
	node.power_off();  // the other mark is not written yet
	CHECK_EQ(storage.stored_marks().size(), 1);
	node.start();
	CHECK_EQ(storage.stored_logs().size(), 1);
	CHECK_EQ(storage.stored_logs()[0].names, std::vector<ValueName>{ request_name(request) });
	for (uint32_t number = 1; number <= 100; number++)
		storage.write_mark({ { 78, 4 + number }, 0, 0 });
	storage.write_mark({ { 79, 1 }, 0, 0 });
	driven.wait(Duration::from_s(30));
	CHECK_EQ(storage.stored_marks(),
		std::vector<RequestMark>({ { request, 0, 4 }, { { 78, 104 }, 0, 0 }, { { 79, 1 }, 0, 0 } }));
	// 102 marks were written. The file was made anew at 64 lines, or the next mark would do it.
	CHECK(!storage.marks.should_compact());
	node.power_off();
	node.wipe();
	CHECK(storage.stored_marks().empty());
}

// Except for the turn under way (512 KiB at 20 MB/s: 26 ms). So does a mark, after what was put before it.
TEST(storage_writes_logged_values_before_weights)
{
	DrivenStorage driven;
	SimulatedCluster &cluster = *driven.cluster;
	FakeStorage &storage = driven.storage;
	const auto is_output_written = [&] { return storage.written_value(driven.log, driven.output) != nullptr; };
	for (int32_t range = 0; range < 4; range++)
		storage.write_range(weights_name(1, range), 0, std::vector<char>(1 << 20), 0, Priority::background);
	driven.wait(Duration::from_ms(1));
	const Time put_at = cluster.env.queue.now;
	storage.append_log(driven.log, driven.output, value(1000, 'a'), log_write_priority);
	storage.write_mark({ driven.request, 0, 1 });
	cluster.run_until(put_at + Duration::from_ms(60), is_output_written);
	CHECK(is_output_written());
	CHECK(storage.stored_marks().empty());
	CHECK(cluster.env.queue.now - put_at < Duration::from_ms(28));
	driven.wait(Duration::from_ms(1));
	// A range takes 52 ms, so none is written yet.
	CHECK_EQ(storage.stored_marks().size(), 1);
}

// What waits to be written of a pull that was given up takes no time of the storage from what is written next, and the
// node is told of each range, so that it counts none as in memory.
TEST(storage_writes_no_range_of_a_pull_given_up)
{
	DrivenStorage driven;
	FakeStorage &storage = driven.storage;
	for (int32_t range = 0; range < 8; range++)
		storage.write_range(weights_name(1, range), 0, std::vector<char>(1 << 20), 1, Priority::extra_copy);
	driven.wait(Duration::from_ms(1));
	storage.drop_written_ranges(weights_name(1, 0));
	bool is_written = false;
	const Time asked_at = driven.cluster->env.queue.now;
	driven.node.device.add_storage_job(
		Priority::extra_copy, [] { return common::ms_to_ns(1); }, [&] { is_written = true; });
	driven.cluster->run_until(asked_at + Duration::from_ms(500), [&] { return is_written; });
	// the turn under way ends first: 26 ms
	CHECK(is_written && driven.cluster->env.queue.now - asked_at < Duration::from_ms(28));
}

// On a storage that takes no time, too: the node takes as many inputs as for a range that is written.
TEST(storage_answers_a_range_of_a_pull_given_up_once)
{
	SimulateOptions options = without_requests();
	options.device.storage = {};
	const auto charged_ns = [&](bool is_given_up) {
		const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
		cluster->run_until(Time::from_s(1));
		SimulatedNode &node = cluster->nodes[0];
		node.storage.write_range(weights_name(1, 0), 0, std::vector<char>(1 << 10), 1, Priority::extra_copy);
		if (is_given_up)
			node.storage.drop_written_ranges(weights_name(1, 0));
		cluster->run_until(Time::from_s(2));
		return node.device.core_charged_ns;
	};
	CHECK_EQ(charged_ns(true), charged_ns(false));
}

// But a job is done only when the node runs again.
TEST(storage_goes_on_while_its_node_is_stopped)
{
	DrivenStorage driven;
	SimulatedCluster &cluster = *driven.cluster;
	Time done_at;
	driven.node.device.add_storage_job(
		Priority::background, [] { return common::ms_to_ns(200); }, [&] { done_at = cluster.env.queue.now; });
	cluster.run_until(Time::from_s(1.05));
	cluster.stop(0);
	cluster.run_until(Time::from_s(2));
	CHECK_EQ(done_at, no_time);
	cluster.resume(0);
	cluster.run_until(Time::from_s(3));
	CHECK_EQ(done_at, Time::from_s(2));
}

// The load takes 1.5 s by itself (30 MB). The range is two turns of 26 ms (1 MiB), each after one of the load's.
TEST(storage_takes_turns_between_a_load_and_a_read_for_another_node)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	const auto sim = build(options, 1);
	SimulatedNode &node = sim->nodes[0];
	sim->run_until(Time::from_s(1));
	node.power_off();
	node.start();
	const Time started_at = sim->env.queue.now;
	sim->run_until(started_at + Duration::from_s(0.5));
	CHECK(node.compute.weights == FakeCompute::Weights::loading);
	Time read_at;
	const Time asked_at = sim->env.queue.now;
	node.device.add_storage_job(Priority::background,
		[&] { return options.device.storage.duration_ns(1, 1 << 20); }, [&] { read_at = sim->env.queue.now; });
	sim->run_until(started_at + Duration::from_s(30),
		[&] { return node.compute.weights != FakeCompute::Weights::loading; });
	CHECK(read_at > asked_at + Duration::from_ms(52) && read_at < asked_at + Duration::from_ms(160),
		std::format("{:.1f} ms", common::ns_to_ms((read_at - asked_at).ns())));
	CHECK(sim->env.queue.now - started_at > Duration::from_s(1.55) &&
			sim->env.queue.now - started_at < Duration::from_s(1.7),
		std::format("{:.3f} s", common::ns_to_s((sim->env.queue.now - started_at).ns())));
}

// A wiped node has loaded its shard and computes while it pulls the other shard that its storage is to hold. A range is
// written in two turns (52 ms). A logged value waits for at most one of them, and for the few values before it.
TEST(storage_writes_logged_values_soon_while_weights_are_pulled)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.replication = 2;
	options.extra_nodes = 1;
	options.shards_per_node = 2;
	options.n_gen = 200;
	options.faults = { "wipe:0@5-5.1" };
	const auto sim = build(options, 1);
	const FakeStorage &storage = sim->nodes[0].storage;
	FakeStorage::Counts &counts = sim->nodes[0].storage.counts;
	const auto computes = [&] {
		const std::unique_ptr<protocol::Node> &node = sim->nodes[0].device.node;
		return node && node->node_record().is_loaded && !storage.shards.empty();
	};
	sim->run_until(Time::from_s(5.05));
	CHECK(storage.shards.empty());
	sim->run_until(Time::from_s(60), computes);
	const int own_shard = sim->nodes[0].device.node->current_shard();
	CHECK(computes());
	CHECK_EQ(storage.shards, std::set<int>{ own_shard });
	counts.max_log_unwritten_ns = 0;
	sim->run_until(Time::from_s(120), [&] { return storage.shards.size() == 2; });
	CHECK_EQ(storage.shards.size(), 2);
	CHECK(counts.max_log_unwritten_ns > 0);
	CHECK(counts.max_log_unwritten_ns < common::ms_to_ns(52),
		std::format("{:.1f} ms", common::ns_to_ms(counts.max_log_unwritten_ns)));
}

// While the request goes on, every node has its header with all tokens but at most the latest, and the log of its
// stage. Once every node hears that the request has ended, the headers go too.
TEST(storage_drops_a_requests_log_once_all_its_tokens_are_written)
{
	const SimulateOptions options = small_layout(16);
	const auto sim = build(options, 1);
	const int32_t prompt_step_count = 3;  // a prompt of 20 tokens in chunks of 8: 3 steps
	const auto token_count = [&] {
		return sim->process_of_request(1) ? sim->process_of_request(1)->tokens().tokens.size() : 0;
	};
	sim->run_until(Time::from_s(120), [&] { return token_count() == options.n_gen - 2; });
	CHECK_EQ(token_count(), options.n_gen - 2);
	const int32_t step = prompt_step_count - 1 + token_count() - 1;  // the last step whose token the requester has
	int node_count = 0;
	for (const SimulatedNode &node : sim->nodes) {
		const Node *protocol_node = node.device.node.get();
		if (!protocol_node)
			continue;
		const RequestId &request = protocol_node->lane().request();
		CHECK(node.storage.written_value(header_log_id(request), request_name(request)) &&
				node.storage.written_value(
					header_log_id(request), token_name(request, prompt_step_count - 1)) &&
				protocol_node->lane().record().has_request &&
				protocol_node->lane().record().first_missing_token_step >= step - 1,
			std::format("node {}: tokens to step {}", node.device.id,
				protocol_node->lane().record().first_missing_token_step));
		node_count++;
		CHECK(protocol_node->lane().run_number() &&
				protocol_node->lane().record().log_progress.shared_through >= step - 2,
			std::format("node {}: put through {}", node.device.id,
				protocol_node->lane().record().log_progress.shared_through));
		CHECK_EQ(node.storage.stored_logs().size(), 2);
	}
	CHECK_EQ(node_count, sim->nodes.size());  // an extra node has a home shard too
	const auto every = [&](auto &&matches) { return std::all_of(sim->nodes.begin(), sim->nodes.end(), matches); };
	const auto keeps_only_headers = [](const SimulatedNode &node) {
		const auto header = [](const auto &log) { return is_header_log(log.first); };
		return node.device.node && !node.device.node->lane().run_number() &&
			std::all_of(node.storage.logs.begin(), node.storage.logs.end(), header) &&
			std::all_of(node.storage.unwritten_logs.begin(), node.storage.unwritten_logs.end(), header);
	};
	const auto keeps_no_log = [](const SimulatedNode &node) {
		return node.storage.logs.empty() && node.storage.unwritten_logs.empty() &&
			node.storage.dropping_logs.empty();
	};
	sim->run_until(sim->env.queue.now + Duration::from_s(10), [&] { return every(keeps_only_headers); });
	CHECK(every(keeps_only_headers));
	sim->run_until(sim->env.queue.now + Duration::from_s(60), [&] { return every(keeps_no_log); });
	CHECK(every(keeps_no_log));
}

// 100 KB take 5.5 ms at 20 MB/s and 0.5 ms, and 11 ms at 10 MB/s and 1 ms.
TEST(storage_has_the_speed_of_its_own_device)
{
	SimulateOptions options = without_requests();
	options.kinds = { "old:1:storage-mbs=10,storage-ms=1" };
	const auto sim = build(options, 1);
	sim->run_until(sim->env.queue.now + Duration::from_s(1));
	const RequestId request{ 77, 1 };
	const LogId id{ request, 0 };
	const ValueName output = stage_output_name(request, 0, 0);
	const auto held = [&](int node) { return sim->nodes[node].storage.written_value(id, output) != nullptr; };
	for (int node : { 0, 1 })
		sim->nodes[node].storage.append_log(id, output, value(100000, 'a'), log_write_priority);
	sim->run_until(sim->env.queue.now + Duration::from_ms(5.6));
	CHECK(held(0));
	CHECK(!held(1));
	sim->run_until(sim->env.queue.now + Duration::from_ms(5.3));
	CHECK(!held(1));
	sim->run_until(sim->env.queue.now + Duration::from_ms(0.3));
	CHECK(held(1));
}

TEST(storage_shares_logged_values_of_the_same_bytes)
{
	LogValuePool logged;
	const RequestId request{ 77, 1 };
	const LogId id{ request, 0 };
	const ValueName output = stage_output_name(request, 0, 0);
	const LogValuePool::Bytes first = logged.share(id, output, value(10, 'a')), other = value(10, 'b');
	CHECK_EQ(logged.share(id, output, value(10, 'a')), first);
	CHECK_EQ(logged.share(id, output, other), other);
	CHECK_EQ((*first)[0], 'a');
}

// A fetched snapshot is whole with every range of it written, each of that snapshot. If the node says that one is whole
// and a range is missing, the storage tells, and does not hold it.
TEST(storage_tells_a_snapshot_said_to_be_whole_with_a_range_missing)
{
	DrivenStorage driven;
	FakeStorage &storage = driven.storage;
	const Graph &graph = driven.cluster->env.graph;
	const std::vector<std::string> &failed_checks = driven.cluster->env.record.failed_checks;
	const ValueName held = snapshot_name(driven.request, 0, 3, 0), fetched = snapshot_name(driven.request, 0, 7, 0);
	const FakeStorage::FakeSnapshot snapshot{
		.bytes = graph.snapshot_bytes(0, 400), .position_count = 400, .hash = 0x1234567890abcdef
	};
	const uint64_t range_bytes = graph.config().range_bytes;
	const int32_t range_count = graph.config().count_ranges(snapshot.bytes);
	CHECK(range_count >= 2);
	storage.snapshots[held] = snapshot;
	const auto fetch = [&](int32_t range) {  // the range as a node that holds the snapshot gives it
		const uint64_t offset = common::narrow<uint64_t>(range) * range_bytes;
		storage.write_range(range_name(fetched, range), offset,
			storage.make_snapshot_range(
				range_name(held, range), std::min(range_bytes, snapshot.bytes - offset)),
			1, Priority::background);
	};
	fetch(0);
	storage.record_object_stored(fetched);
	CHECK(failed_checks.size() == 1 && !storage.snapshots.contains(fetched));
	for (int32_t range = 0; range < range_count; range++)
		fetch(range);
	storage.record_object_stored(fetched);
	CHECK(failed_checks.size() == 1 && storage.snapshots.contains(fetched));
	const FakeStorage::FakeSnapshot &got = storage.snapshots.at(fetched);
	CHECK(got.bytes == snapshot.bytes && got.position_count == 400 && got.hash == snapshot.hash);
}
