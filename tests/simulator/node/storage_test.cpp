// Tests of the made-up storage (simulator/node/storage.h): a request's log at a stage.
#include <format>
#include <memory>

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
// at once from what is read, from the storage once deleted: a process that goes before brings it back. A write or a
// delete waits for the shard a process loads as it starts (15 s). A wipe leaves none
TEST(storage_keeps_a_log)
{
	SimulateOptions o;
	o.G = 2;
	o.P = 1;
	const auto sim = build(o, 1);
	SimulatedNode &node = sim->nodes[0];
	FakeStorage &s = node.store;
	CHECK(o.config.device.storage.mbs == 20 && o.config.device.storage.ms == 0.5);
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
	node.start();					// it loads its shard: the storage's, ahead of the delete
	s.log_drop(id);
	sim->run_until(sim->env.queue.now + s_ns(1));
	CHECK(!s.logs_dropping.empty());
	sim->run_until(sim->env.queue.now + s_ns(30));
	node.power_off();
	CHECK(holds(s, id, {}) && s.logs_dropping.empty());
	node.start();
	s.log_put(id, b, value(10, 'b'));
	sim->run_until(sim->env.queue.now + s_ns(30));
	CHECK(holds(s, id, { b }));
	node.power_off();
	node.wipe();
	CHECK(holds(s, id, {}));
}

	CHECK(s.log_value(id, a, false) && s.marks.lines() == 0 && sim->env.queue.now - t < ms_ns(28));
	CHECK(s.marks.lines() == 1);	// (a range takes 52 ms: none is written yet)
// A request alone on the small layout, no fault: as its requester has every token, each node on a shard has its stage's
// log written whole through the last step but one at least (the last step's values may wait to be written yet); once
// every node is told the request is over and the storage has deleted them, no storage holds a log
TEST(storage_holds_a_requests_logs_until_it_is_over)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3;
	const auto sim = build(o, 1);
	const int32_t L = 3 + o.n_gen - 1;	// a prompt of 20 tokens in chunks of 8: 3 steps
	sim->run_until(s_ns(120), [&] { return sim->requester_of(1) && sim->requester_of(1)->done(); });
	CHECK(sim->requester_of(1) && sim->requester_of(1)->done());
	int on = 0;
	for (const SimulatedNode &n : sim->nodes) {
		const Node *node = n.machine.node.get();
		if (!node || node->role() || node->shard() < 0 || !node->run_no(0))
			continue;
		on++;
		CHECK(node->log_to(0).shared >= L - 2, std::format("node {}: put through {}", n.machine.id, node->log_to(0).shared));
		CHECK(n.store.logs_held().size() == 1);
	}
	CHECK(on == (int)sim->nodes.size() - 1, std::format("{} nodes", on));	// all but the coordinator: a spare's home is a shard too
	sim->run_until(sim->env.queue.now + s_ns(60), [&] {
		for (const SimulatedNode &n : sim->nodes)
			if (!n.store.logs.empty() || !n.store.logs_unwritten.empty() || !n.store.logs_dropping.empty())
				return false;
		return true;
	});
	for (const SimulatedNode &n : sim->nodes)
		CHECK(n.store.logs_held().empty() && n.store.logs_dropping.empty() && n.store.logs_unwritten.empty(), std::format("node {}", n.machine.id));
}
