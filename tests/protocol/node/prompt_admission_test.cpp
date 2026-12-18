// Tests of requests in their prompt at once (protocol/node/prompt_admission.h).
#include "tests/protocol/harness.h"

using namespace protocol;

// prompts_at_once: a node of stage 0 has at most prompts_at_once requests in their prompt at once; in the order of the
// requests' keys; it gives one back to an earlier one, unless that one is through step 0 somewhere;
// one heard to be through step 0 is taken up again whatever the limit.
TEST(admit)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.prompts_at_once = 1;
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0, stage 0
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().ready() && n.assignment().shard() == 0 && layout.stage(0) == 0 && layout.last_stage(2));
	const uint64_t r1 = make_attempt(1, -1);
	auto request = [&](uint64_t t, uint32_t request_id, uint64_t key) {
		Request q;
		q.key = key;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		Msg m = request_msg(q, r1, 8, request_id);
		n.message(t, std::move(m));
	};
	std::map<int, uint32_t> counter;
	auto record = [&](uint64_t t, int from, int32_t shard, uint32_t request_id, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter[from];
		r.requests = { RequestStatus{ request_id, r1, done, true } };
		Msg m = record_msg(r, from);
		n.message(t, std::move(m));
	};
	auto ticks = [&](uint64_t from, uint64_t to) {
		for (uint64_t t = from; t < to; t += n.tick_ns())
			n.tick(t);
	};
	auto started = [&](uint32_t request_id) {
		int k = 0;
		for (const auto &[c, i] : io.jobs)
			k += c == request_id && i == 0;
		return k;
	};
	request(2 * S, 2, 200);
	CHECK(started(2) == 1 && n.admission().holds(n.requests().at(2)));
	request(2 * S + 1, 3, 300);		// full
	ticks(2 * S + 2, 3 * S);
	CHECK(started(3) == 0 && n.admission().waits(n.requests().at(3)));
	// an earlier one: request 2 is given back (its step 0 is not done, and not heard done)
	request(3 * S, 1, 100);
	ticks(3 * S + 1, 4 * S);
	const NodeRequest &c1 = n.requests().at(1), &c2 = n.requests().at(2);
	CHECK(started(1) == 1 && io.logged("gives back request 2 for 1"));
	CHECK(!c2.computing.on() && c2.kv_cache.held() && c2.kv_cache.done() == -1 && n.admission().waits(c2) && started(3) == 0);
	// node 5, of shard 1, has done step 0 of request 2 with this shard's partial sum: it is taken up again
	record(4 * S, 5, 1, 2, 0);
	ticks(4 * S + 1, 5 * S);
	CHECK(n.admission().passed(c2) && started(2) == 2 && n.admission().holds(c1) && n.admission().holds(c2) && started(3) == 0);
	// an earlier one again: it holds two, so giving one back makes no room; it waits
	request(5 * S, 0, 50);
	ticks(5 * S + 1, 6 * S);
	CHECK(started(0) == 0 && n.admission().holds(c1) && n.admission().holds(c2) && n.admission().waits(n.requests().at(0)));
	// node 6, of the last stage, has done the prompt's last step (step 0) of 2: not through its prompt
	// yet, the values of that step are still kept
	record(6 * S - S / 2, 6, 2, 2, 0);
	ticks(6 * S - S / 2 + 1, 6 * S);
	CHECK(!n.admission().finished(c2) && started(0) == 0);
	// it has done step 1: through; now this node holds one, and gives back 1 (not through step 0), not 2
	record(6 * S, 6, 2, 2, 1);
	ticks(6 * S + 1, 7 * S);
	CHECK(n.admission().finished(c2) && io.logged("gives back request 1 for 0") && started(0) == 1 && started(3) == 0);
	record(7 * S, 6, 2, 0, 1);	// 0 through its prompt: 1 again, 3 after it
	ticks(7 * S + 1, 8 * S);
	CHECK(started(1) == 2 && started(3) == 0);
	record(8 * S, 6, 2, 1, 1);
	ticks(8 * S + 1, 9 * S);
	CHECK(started(3) == 1);
}
