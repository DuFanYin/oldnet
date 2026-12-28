// Tests of the made-up storage (simulator/node/storage.h): the requests' logs, headers and marks, the order of its
// requests, and the time they take.
#include <algorithm>
#include <format>
#include <memory>
#include <set>

#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

namespace {

std::shared_ptr<const std::vector<char>> value(size_t size, char byte)
{
	return std::make_shared<const std::vector<char>>(size, byte);
}

bool holds(const FakeStorage &storage, const LogId &id, const std::vector<ValueName> &names)
{
	for (const StoredLog &log : storage.stored_logs())
		if (log.id == id)
			return log.names == names;
	return names.empty();
}

}  // namespace

// What becomes of a logged value. Writing it takes one access and its bytes at the storage's rate (100 KB at 20 MB/s
// and 0.5 ms: 5.5 ms), and until then it is read from memory. A name that is put again is not written again. What is
// written outlives the process, and what is not goes with it.
// A dropped log can no longer be read. It leaves the storage only once it is deleted. If the process goes before that,
// the log is back, and the next process drops it as it starts, because it has no header of the request.
// A write or a delete waits at most one piece (26 ms) for the shard that a process loads as it starts (1.5 s). A wipe
// leaves no log.
TEST(storage_keeps_the_logged_values_it_has_written)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;  // so that the node puts no headers
	const auto sim = build(options, 1);
	SimulatedNode &node = sim->nodes[0];
	FakeStorage &storage = node.storage;
	CHECK(options.device.storage.rate_mbs == 20 && options.device.storage.latency_ms == 0.5);
	const RequestId request{ 77, 1 };
	const LogId id{ request, 0 };
	const ValueName output = stage_output_name(request, 0, 0), sum = sum_name(request, 0, 1, 0);
	sim->run_until(sim->env.queue.now + s_to_ns(1));
	storage.append_log(id, output, value(100000, 'a'));
	CHECK(!storage.written_value(id, output) && storage.any_value(id, output) &&
		*storage.any_value(id, output) == std::vector<char>(100000, 'a'));
	CHECK(holds(storage, id, {}));
	sim->run_until(sim->env.queue.now + 5400000);
	CHECK(!storage.written_value(id, output));
	sim->run_until(sim->env.queue.now + s_to_ns(1));
	CHECK(storage.written_value(id, output) && holds(storage, id, { output }) &&
		storage.written_value(id, output)->size() == 100000);
	storage.append_log(id, output, value(100000, 'x'));
	storage.append_log(id, sum, value(10, 'b'));
	node.power_off();  // b is not written yet
	sim->run_until(sim->env.queue.now + s_to_ns(1));
	CHECK(holds(storage, id, { output }) && !storage.any_value(id, sum) &&
		(*storage.written_value(id, output))[0] == 'a');
	node.start();
	storage.drop_log(id);
	CHECK(!storage.any_value(id, output) && holds(storage, id, {}));
	node.power_off();  // before the delete
	CHECK(holds(storage, id, { output }));
	node.start();
	CHECK(holds(storage, id, {}) && !storage.dropping_logs.empty());
	sim->run_until(sim->env.queue.now + ms_to_ns(30));
	CHECK(storage.dropping_logs.empty() && node.compute.is_loading);  // it loads its shard
	storage.append_log(id, sum, value(10, 'b'));
	sim->run_until(sim->env.queue.now + ms_to_ns(30));
	CHECK(holds(storage, id, { sum }));
	storage.drop_log(id);
	CHECK(!storage.dropping_logs.empty());
	sim->run_until(sim->env.queue.now + ms_to_ns(30));
	CHECK(storage.dropping_logs.empty() && node.compute.is_loading);
	node.power_off();
	CHECK(holds(storage, id, {}));
	node.start();
	storage.append_log(id, sum, value(10, 'b'));
	sim->run_until(sim->env.queue.now + s_to_ns(30));
	CHECK(holds(storage, id, { sum }));
	node.power_off();
	node.wipe();
	CHECK(holds(storage, id, {}));
}

// The marks are written in their turn, one line each, after what was put before them. What is written outlives the
// process: the last mark of each requester. Once the file has twice as many lines as requesters, and at least 64, it is
// written anew with only the last marks.
TEST(storage_keeps_the_last_written_mark_of_each_requester)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;  // so that the node puts no marks
	const auto sim = build(options, 1);
	SimulatedNode &node = sim->nodes[0];
	FakeStorage &storage = node.storage;
	const RequestId request{ 77, 1 }, other_request{ 78, 4 };
	const auto wait = [&](uint64_t ns) { sim->run_until(sim->env.queue.now + ns); };
	wait(s_to_ns(1));
	// 5.5 ms; then 0.5 ms a mark.
	storage.append_log(header_log_id(request), request_name(request), value(100000, 'r'));
	storage.write_mark({ request, 0, 4 });
	storage.write_mark({ other_request, 0, 0 });
	wait(5600000);
	CHECK(storage.written_value(header_log_id(request), request_name(request)) && storage.stored_marks().empty());
	wait(500000);
	CHECK(storage.stored_marks() == std::vector<RequestMark>({ { request, 0, 4 } }));
	node.power_off();  // q's is not written yet
	CHECK(storage.stored_marks().size() == 1 && storage.marks.lines() == 1);
	node.start();
	CHECK(storage.stored_logs().size() == 1 &&
		storage.stored_logs()[0].names == std::vector<ValueName>{ request_name(request) });
	for (uint32_t number = 1; number <= 100; number++)
		storage.write_mark({ { 78, 4 + number }, 0, 0 });
	storage.write_mark({ { 79, 1 }, 0, 0 });
	wait(s_to_ns(30));
	CHECK(storage.stored_marks() ==
		std::vector<RequestMark>({ { request, 0, 4 }, { { 78, 104 }, 0, 0 }, { { 79, 1 }, 0, 0 } }));
	// The file reached 64 lines. The next mark, q's 64th, made it anew with 2 lines. Then came q's 36 others and
	// the last mark.
	CHECK(storage.marks.lines() == 39, std::format("{} lines", storage.marks.lines()));
	node.power_off();
	node.wipe();
	CHECK(storage.stored_marks().empty() && storage.marks.lines() == 0);
}

// A logged value goes before the ranges of weights that wait to be written, except for the piece under way (512 KiB at
// 20 MB/s: 26 ms). So does a mark. Among themselves they are written in the order they were put.
TEST(storage_writes_logged_values_before_weights)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;
	const auto sim = build(options, 1);
	FakeStorage &storage = sim->nodes[0].storage;
	const LogId id{ { 77, 1 }, 0 };
	const ValueName output = stage_output_name(id.request, 0, 0);
	sim->run_until(s_to_ns(1));
	for (int32_t range = 0; range < 4; range++)
		storage.write_range(weights_name(1, range), 0, std::vector<char>(1 << 20));
	sim->run_until(sim->env.queue.now + ms_to_ns(1));
	const uint64_t put_at = sim->env.queue.now;
	storage.append_log(id, output, value(1000, 'a'));
	storage.write_mark({ id.request, 0, 1 });
	sim->run_until(sim->env.queue.now + ms_to_ns(60), [&] { return storage.written_value(id, output) != nullptr; });
	CHECK(storage.written_value(id, output) && storage.marks.lines() == 0 &&
		sim->env.queue.now - put_at < ms_to_ns(28));
	sim->run_until(sim->env.queue.now + ms_to_ns(1));
	// A range takes 52 ms, so none is written yet.
	CHECK(storage.marks.lines() == 1);
}

// The storage goes on with a request while its node is stopped, but the request is done only when the node runs again.
TEST(storage_goes_on_while_its_node_is_stopped)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;
	const auto sim = build(options, 1);
	sim->run_until(s_to_ns(1));
	uint64_t done_at = 0;
	sim->nodes[0].device.request_storage(
		StorageTier::others, [] { return ms_to_ns(200); }, [&] { done_at = sim->env.queue.now; });
	sim->run_until(s_to_ns(1.05));
	sim->stop(0);
	sim->run_until(s_to_ns(2));
	CHECK(done_at == 0);
	sim->resume(0);
	sim->run_until(s_to_ns(3));
	CHECK(done_at == s_to_ns(2), std::format("{:.3f} s", done_at / 1e9));
}

// A node loads its shard (30 MB: 1.5 s), and a range is read for another node meanwhile. The two have one piece each in
// turn. The range is two pieces (1 MB: 26 ms each, and the access), each after one of the load's. The load takes longer
// by the time of that read.
TEST(storage_takes_turns_between_a_load_and_a_read_for_another_node)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	const auto sim = build(options, 1);
	SimulatedNode &node = sim->nodes[0];
	sim->run_until(s_to_ns(1));
	node.power_off();
	node.start();
	const uint64_t started_at = sim->env.queue.now;
	sim->run_until(started_at + s_to_ns(0.5));
	CHECK(node.compute.is_loading);
	uint64_t read_at = 0;
	const uint64_t asked_at = sim->env.queue.now;
	node.device.request_storage(StorageTier::others, [&] { return options.device.storage.duration_ns(1, 1 << 20); },
		[&] { read_at = sim->env.queue.now; });
	sim->run_until(started_at + s_to_ns(30), [&] { return !node.compute.is_loading; });
	CHECK(read_at > asked_at + ms_to_ns(52) && read_at < asked_at + ms_to_ns(160),
		std::format("{:.1f} ms", (read_at - asked_at) / 1e6));
	CHECK(sim->env.queue.now - started_at > s_to_ns(1.55) && sim->env.queue.now - started_at < s_to_ns(1.7),
		std::format("{:.3f} s", (sim->env.queue.now - started_at) / 1e9));
}

// A wiped node has loaded its shard and computes while it pulls the other shard that its storage is to hold. A range is
// written in two pieces (52 ms). A logged value waits for at most one of them, and for the few values before it.
TEST(storage_writes_logged_values_soon_while_weights_are_pulled)
{
	SimulateOptions options;
	options.G = 2, options.P = 1, options.replication = 2, options.extra_nodes = 1, options.shards_per_node = 2,
	options.n_gen = 200;
	options.faults = { "wipe:0@5-5.1" };
	const auto sim = build(options, 1);
	const FakeStorage &storage = sim->nodes[0].storage;
	FakeStorage::Counts &counts = sim->nodes[0].storage.counts;
	const auto computes = [&] {
		const std::unique_ptr<protocol::Node> &node = sim->nodes[0].device.node;
		return node && node->node_record().is_loaded && !storage.shards.empty();
	};
	sim->run_until(s_to_ns(5.05));
	CHECK(storage.shards.empty());
	sim->run_until(s_to_ns(60), computes);
	const int own_shard = sim->nodes[0].device.node->current_shard();
	CHECK(computes() && storage.shards == std::set<int>{ own_shard });
	counts.max_log_unwritten_ns = 0;
	sim->run_until(s_to_ns(120), [&] { return storage.shards.size() == 2; });
	CHECK(storage.shards.size() == 2 && counts.max_log_unwritten_ns > 0);
	CHECK(counts.max_log_unwritten_ns < ms_to_ns(52), std::format("{:.1f} ms", counts.max_log_unwritten_ns / 1e6));
}

// One request on the small layout, without a fault. While it goes on, every node has its header with the request and
// all tokens but at most the latest, and also the log of the stage it is on. Once a storage has the whole header, the
// log goes and the node computes nothing. Once every node hears that the request has ended, the headers go too.
TEST(storage_drops_a_requests_log_once_all_its_tokens_are_written)
{
	const SimulateOptions options = small_layout(16);
	const auto sim = build(options, 1);
	const int32_t prompt_step_count = 3;  // a prompt of 20 tokens in chunks of 8: 3 steps
	const auto token_count = [&] {
		return sim->process_of_request(1) ? (int)sim->process_of_request(1)->tokens().tokens.size() : 0;
	};
	sim->run_until(s_to_ns(120), [&] { return token_count() == options.n_gen - 2; });
	CHECK(token_count() == options.n_gen - 2);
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
				protocol_node->lane().log_progress().shared_through >= step - 2,
			std::format("node {}: put through {}", node.device.id,
				protocol_node->lane().log_progress().shared_through));
		CHECK(node.storage.stored_logs().size() == 2);
	}
	CHECK(node_count == (int)sim->nodes.size(),
		std::format("{} nodes", node_count));  // an extra node has a home shard too
	const auto every = [&](auto &&matches) { return std::all_of(sim->nodes.begin(), sim->nodes.end(), matches); };
	const auto no_step = [](const SimulatedNode &node) {
		const auto header = [](const auto &log) { return is_header_log(log.first); };
		return node.device.node && !node.device.node->lane().run_number() &&
			std::all_of(node.storage.logs.begin(), node.storage.logs.end(), header) &&
			std::all_of(node.storage.unwritten_logs.begin(), node.storage.unwritten_logs.end(), header);
	};
	const auto empty = [](const SimulatedNode &node) {
		return node.storage.logs.empty() && node.storage.unwritten_logs.empty() &&
			node.storage.dropping_logs.empty();
	};
	sim->run_until(sim->env.queue.now + s_to_ns(10), [&] { return every(no_step); });
	CHECK(every(no_step));
	sim->run_until(sim->env.queue.now + s_to_ns(60), [&] { return every(empty); });
	CHECK(every(empty));
}

// Each node has the storage of its own device. One that is half as fast writes a value in twice the time (100 KB at 10
// MB/s and 1 ms: 11 ms).
TEST(storage_has_the_speed_of_its_own_device)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;
	options.kinds = { "old:1:storage-mbs=10,storage-ms=1" };
	const auto sim = build(options, 1);
	sim->run_until(sim->env.queue.now + s_to_ns(1));
	const RequestId request{ 77, 1 };
	const LogId id{ request, 0 };
	const ValueName output = stage_output_name(request, 0, 0);
	const auto held = [&](int node) {
		return sim->nodes[(size_t)node].storage.written_value(id, output) != nullptr;
	};
	for (int node : { 0, 1 })
		sim->nodes[(size_t)node].storage.append_log(id, output, value(100000, 'a'));
	sim->run_until(sim->env.queue.now + 5600000);
	CHECK(held(0) && !held(1));
	sim->run_until(sim->env.queue.now + 5300000);
	CHECK(!held(1));
	sim->run_until(sim->env.queue.now + 300000);
	CHECK(held(1));
}

// The nodes' logs hold the same bytes under one name only once. Other bytes under the same name are kept apart.
TEST(storage_shares_logged_values_of_the_same_bytes)
{
	LogValuePool logged;
	const RequestId request{ 77, 1 };
	const LogId id{ request, 0 };
	const ValueName output = stage_output_name(request, 0, 0);
	const LogValuePool::Bytes first = logged.share(id, output, value(10, 'a')), other = value(10, 'b');
	CHECK(logged.share(id, output, value(10, 'a')) == first);
	CHECK(logged.share(id, output, other) == other && (*first)[0] == 'a');
}
