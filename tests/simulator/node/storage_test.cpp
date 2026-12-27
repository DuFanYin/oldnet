// Tests of the made-up storage (simulator/node/storage.h): a request's log at a stage, its header, the requests' marks.
#include <algorithm>
#include <format>
#include <memory>
#include <set>

#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

namespace {

std::shared_ptr<const std::vector<char>> value(size_t n, char c) { return std::make_shared<const std::vector<char>>(n, c); }

bool holds(const FakeStorage &s, const LogId &id, const std::vector<Name> &names)
{
	for (const StoredLog &l : s.logs_held())
		if (l.id == id)
			return l.names == names;
	return names.empty();
}

}	// namespace

// A value of a log is written in its turn, a storage access and its bytes at the storage's rate (100 KB at 20 MB/s and
// 0.5 ms: 5.5 ms), read of memory meanwhile; a name put again is not written again. What is written outlives the
// process, what is not goes with it; the storage reports the logs it holds as the next process starts. A log dropped goes
// at once from what is read, from the storage once deleted: a process that goes before brings it back, and the next
// drops it as it starts, for it holds no header of the request. A write or a delete waits at most a piece for the shard a
// process loads as it starts (15 s, 26 ms a piece). A wipe leaves none
TEST(storage_keeps_a_log)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 1;
	o.requests = 0;			// (whose headers the node would put)
	const auto sim = build(o, 1);
	SimulatedNode &node = sim->nodes[0];
	FakeStorage &s = node.store;
	CHECK(o.device.storage.mbs == 20 && o.device.storage.ms == 0.5);
	const RequestId r{ 77, 1 };
	const LogId id{ r, 0 };
	const Name a = handed_name(r, 0, 0), b = sum_name(r, 0, 1, 0);
	sim->run_until(sim->env.queue.now + s_ns(1));
	s.log_put(id, a, value(100000, 'a'));
	CHECK(!s.log_value(id, a, false) && s.log_value(id, a, true) && *s.log_value(id, a, true) == std::vector<char>(100000, 'a'));
	CHECK(holds(s, id, {}));
	sim->run_until(sim->env.queue.now + 5400000);	// not yet
	CHECK(!s.log_value(id, a, false));
	sim->run_until(sim->env.queue.now + s_ns(1));
	CHECK(s.log_value(id, a, false) && holds(s, id, { a }) && s.log_bytes() == 100000);
	s.log_put(id, a, value(100000, 'x'));
	s.log_put(id, b, value(10, 'b'));
	node.power_off();				// b not written yet
	sim->run_until(sim->env.queue.now + s_ns(1));
	CHECK(holds(s, id, { a }) && !s.log_value(id, b, true) && (*s.log_value(id, a, false))[0] == 'a');
	node.start();
	s.log_drop(id);
	CHECK(!s.log_value(id, a, true) && holds(s, id, {}));
	node.power_off();				// before the delete
	CHECK(holds(s, id, { a }));
	node.start();
	CHECK(holds(s, id, {}) && !s.logs_dropping.empty());
	sim->run_until(sim->env.queue.now + ms_ns(30));
	CHECK(s.logs_dropping.empty() && node.compute.loading);	// (it loads its shard)
	s.log_put(id, b, value(10, 'b'));
	sim->run_until(sim->env.queue.now + ms_ns(30));
	CHECK(holds(s, id, { b }));
	s.log_drop(id);
	CHECK(!s.logs_dropping.empty());
	sim->run_until(sim->env.queue.now + ms_ns(30));
	CHECK(s.logs_dropping.empty() && node.compute.loading);
	node.power_off();
	CHECK(holds(s, id, {}));
	node.start();
	s.log_put(id, b, value(10, 'b'));
	sim->run_until(sim->env.queue.now + s_ns(30));
	CHECK(holds(s, id, { b }));
	node.power_off();
	node.wipe();
	CHECK(holds(s, id, {}));
}

// The marks are written in their turn, a line each, after what was put before
// them; what is written outlives the process, each requester's last; twice as many lines as requesters, 64 at least, and
// the file is written again with those alone
TEST(storage_keeps_the_marks)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 1;
	o.requests = 0;			// (whose marks the node would put)
	const auto sim = build(o, 1);
	SimulatedNode &node = sim->nodes[0];
	FakeStorage &s = node.store;
	const RequestId r{ 77, 1 }, q{ 78, 4 };
	const auto wait = [&](uint64_t ns) { sim->run_until(sim->env.queue.now + ns); };
	wait(s_ns(1));
	s.log_put(header_log(r), request_name(r), value(100000, 'r'));	// 5.5 ms; then 0.5 ms a mark
	s.mark_put({ r, 0, 4 });
	s.mark_put({ q, 0, 0 });
	wait(5600000);
	CHECK(s.log_value(header_log(r), request_name(r), false) && s.marks_held().empty());
	wait(500000);
	CHECK(s.marks_held() == std::vector<RequestMark>({ { r, 0, 4 } }));
	node.power_off();				// q's not written yet
	CHECK(s.marks_held().size() == 1 && s.marks.lines() == 1);
	node.start();
	CHECK(s.logs_held().size() == 1 && s.logs_held()[0].names == std::vector<Name>{ request_name(r) });
	for (uint32_t i = 1; i <= 100; i++)
		s.mark_put({ { 78, 4 + i }, 0, 0 });
	s.mark_put({ { 79, 1 }, 0, 0 });
	wait(s_ns(30));
	CHECK(s.marks_held() == std::vector<RequestMark>({ { r, 0, 4 }, { { 78, 104 }, 0, 0 }, { { 79, 1 }, 0, 0 } }));
	// 64; 2, r's and q's 64th; q's 36 after; the last
	CHECK(s.marks.lines() == 39, std::format("{} lines", s.marks.lines()));
	node.power_off();
	node.wipe();
	CHECK(s.marks_held().empty() && s.marks.lines() == 0);
}

// A log's value put while ranges of weights wait to be written goes before them, but for the piece under way (512 KiB at
// 20 MB/s: 26 ms); so does a mark, and what is put for one after another is written so
TEST(storage_writes_a_log_before_weights)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 1;
	o.requests = 0;
	const auto sim = build(o, 1);
	FakeStorage &s = sim->nodes[0].store;
	const LogId id{ { 77, 1 }, 0 };
	const Name a = handed_name(id.request, 0, 0);
	sim->run_until(s_ns(1));
	for (int32_t r = 0; r < 4; r++)
		s.range_write(weights_name(1, r), 0, std::vector<char>(1 << 20));
	sim->run_until(sim->env.queue.now + ms_ns(1));
	const uint64_t t = sim->env.queue.now;
	s.log_put(id, a, value(1000, 'a'));
	s.mark_put({ id.request, 0, 1 });
	sim->run_until(sim->env.queue.now + ms_ns(60), [&] { return s.log_value(id, a, false) != nullptr; });
	CHECK(s.log_value(id, a, false) && s.marks.lines() == 0 && sim->env.queue.now - t < ms_ns(28));
	sim->run_until(sim->env.queue.now + ms_ns(1));
	CHECK(s.marks.lines() == 1);	// (a range takes 52 ms: none is written yet)
}

// What a node asks of its storage goes on while the node is stopped, and is done as it runs again: no piece of it before
TEST(storage_goes_on_while_its_node_is_stopped)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 1;
	o.requests = 0;
	const auto sim = build(o, 1);
	sim->run_until(s_ns(1));
	uint64_t done = 0;
	sim->nodes[0].machine.storage_ask(device::StorageTier::others, [] { return ms_ns(200); }, [&] { done = sim->env.queue.now; });
	sim->run_until(s_ns(1.05));
	sim->stop(0, false);
	sim->run_until(s_ns(2));
	CHECK(done == 0);
	sim->resume(0);
	sim->run_until(s_ns(3));
	CHECK(done == s_ns(2), std::format("{:.3f} s", done / 1e9));
}

// A range asked of a node that loads its shard (30 MB: 1.5 s) is read beside it, a piece of each in turn (1 MB: two pieces of 26 ms
// and what the access takes, the load's before each), and the load takes as much longer as that read took
TEST(storage_reads_for_others_beside_a_load)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 1;
	const auto sim = build(o, 1);
	SimulatedNode &node = sim->nodes[0];
	sim->run_until(s_ns(1));
	node.power_off();
	node.start();
	const uint64_t t = sim->env.queue.now;
	sim->run_until(t + s_ns(0.5));
	CHECK(node.compute.loading);
	uint64_t read = 0;
	const uint64_t asked = sim->env.queue.now;
	node.machine.storage_ask(device::StorageTier::others, [&] { return o.device.storage.ns(1, 1 << 20); }, [&] { read = sim->env.queue.now; });
	sim->run_until(t + s_ns(30), [&] { return !node.compute.loading; });
	CHECK(read > asked + ms_ns(52) && read < asked + ms_ns(160), std::format("{:.1f} ms", (read - asked) / 1e6));
	CHECK(sim->env.queue.now - t > s_ns(1.55) && sim->env.queue.now - t < s_ns(1.7), std::format("{:.3f} s", (sim->env.queue.now - t) / 1e9));
}

// A node wiped has loaded its shard, and computes while it pulls the other shard its storage is to hold: no value of its
// logs waits for a second piece of a range's write (a range is two, 52 ms), but for one and the few values before it
TEST(storage_keeps_up_with_logs_while_weights_come)
{
	SimulateOptions o;
	o.G = 2, o.P = 1, o.replication = 2, o.spares = 1, o.store = 2, o.n_gen = 200;
	o.faults = { "wipe:0@5-5.1" };
	const auto sim = build(o, 1);
	const FakeStorage &s = sim->nodes[0].store;
	FakeStorage::Counts &counts = sim->nodes[0].store.counts;
	const auto computes = [&] {
		const std::unique_ptr<protocol::Node> &n = sim->nodes[0].machine.node;
		return n && n->shard_loaded() && !s.shards.empty();
	};
	sim->run_until(s_ns(5.05));
	CHECK(s.shards.empty());
	sim->run_until(s_ns(60), computes);
	const int own = sim->nodes[0].machine.node->shard();
	CHECK(computes() && s.shards == std::set<int>{ own });
	counts.log_unwritten_most_ns = 0;
	sim->run_until(s_ns(120), [&] { return s.shards.size() == 2; });
	CHECK(s.shards.size() == 2 && counts.log_unwritten_most_ns > 0);
	CHECK(counts.log_unwritten_most_ns < ms_ns(52), std::format("{:.1f} ms", counts.log_unwritten_most_ns / 1e6));
}

// A request alone on the small layout, no fault. While it goes on each node has its header, the request itself and all
// tokens but the latest at the least, whatever its stage, and one on a shard its stage's log; as the header is whole in
// a storage the log goes, and no node computes; once every node hears that the request ended the headers go
TEST(storage_holds_a_requests_logs_until_its_tokens_are_there)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3;
	const auto sim = build(o, 1);
	const int32_t M = 3;	// a prompt of 20 tokens in chunks of 8: 3 steps
	const auto had = [&] { return sim->requester_of(1) ? (int)sim->requester_of(1)->tokens().out().size() : 0; };
	sim->run_until(s_ns(120), [&] { return had() == o.n_gen - 2; });
	CHECK(had() == o.n_gen - 2);
	const int32_t step = M - 1 + had() - 1;	// the last the requester has the token of
	int on = 0;
	for (const SimulatedNode &n : sim->nodes) {
		const Node *node = n.machine.node.get();
		if (!node)
			continue;
		const RequestId &r = node->request();
		CHECK(n.store.log_value(header_log(r), request_name(r), false) && n.store.log_value(header_log(r), token_name(r, M - 1), false) &&
			      node->record().prompt && node->record().tokens >= step - 1,
		      std::format("node {}: tokens to step {}", n.machine.id, node->record().tokens));
		on++;
		CHECK(node->run_no() && node->log_to().shared >= step - 2, std::format("node {}: put through {}", n.machine.id, node->log_to().shared));
		CHECK(n.store.logs_held().size() == 2);
	}
	CHECK(on == (int)sim->nodes.size(), std::format("{} nodes", on));	// (a spare's home is a shard too)
	const auto every = [&](auto &&is) { return std::all_of(sim->nodes.begin(), sim->nodes.end(), is); };
	const auto no_step = [](const SimulatedNode &n) {
		const auto header = [](const auto &l) { return of_header(l.first); };
		return n.machine.node && !n.machine.node->run_no() && std::all_of(n.store.logs.begin(), n.store.logs.end(), header) &&
		       std::all_of(n.store.logs_unwritten.begin(), n.store.logs_unwritten.end(), header);
	};
	const auto empty = [](const SimulatedNode &n) { return n.store.logs.empty() && n.store.logs_unwritten.empty() && n.store.logs_dropping.empty(); };
	sim->run_until(sim->env.queue.now + s_ns(10), [&] { return every(no_step); });
	CHECK(every(no_step));
	sim->run_until(sim->env.queue.now + s_ns(60), [&] { return every(empty); });
	CHECK(every(empty));
}

// A node's storage is its own device's: one half as fast writes a value in twice the time (100 KB at 10 MB/s and 1 ms: 11 ms)
TEST(storage_is_its_nodes_own)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 1;
	o.requests = 0;
	o.kinds = { "old:1:storage-mbs=10,storage-ms=1" };
	const auto sim = build(o, 1);
	sim->run_until(sim->env.queue.now + s_ns(1));
	const RequestId r{ 77, 1 };
	const LogId id{ r, 0 };
	const Name a = handed_name(r, 0, 0);
	const auto held = [&](int node) { return sim->nodes[(size_t)node].store.log_value(id, a, false) != nullptr; };
	for (int node : { 0, 1 })
		sim->nodes[(size_t)node].store.log_put(id, a, value(100000, 'a'));
	sim->run_until(sim->env.queue.now + 5600000);
	CHECK(held(0) && !held(1));
	sim->run_until(sim->env.queue.now + 5300000);
	CHECK(!held(1));
	sim->run_until(sim->env.queue.now + 300000);
	CHECK(held(1));
}

// The nodes' logs hold a value of the same bytes once; of other bytes, though of the same name, each its own
TEST(logged_values_of_the_same_bytes_are_one)
{
	LoggedValues logged;
	const RequestId r{ 77, 1 };
	const LogId id{ r, 0 };
	const Name a = handed_name(r, 0, 0);
	const LoggedValues::Bytes first = logged.one(id, a, value(10, 'a')), other = value(10, 'b');
	CHECK(logged.one(id, a, value(10, 'a')) == first);
	CHECK(logged.one(id, a, other) == other && (*first)[0] == 'a');
}
