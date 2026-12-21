// Tests of a lost value (protocol/node/values/lost.h): a value nobody has and nobody will make again.
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// Pull: a node that does not give a value pulled from it answers with its record and what its "no" means.
// The value is lost when every node there that can have it has answered, each that makes
// such values has no KV cache that can progress or is beyond it, and one is beyond it; with none beyond, it is
// not (a shard without a KV cache that can progress: the coordinator's to recompute). Node 4 on shard 0 waits at all-reduce 0
// of step 0 for shard 1's partial sum; node 0 is on shard 0 too, nodes 1 and 5 on shard 1. A maker near by that
// answers no pull (silent) is not relied on: everyone is pulled from, but its silence makes no lost value. A node whose
// record says it keeps values it made on stage 0 (kept: node 6, on shard 2 now) is pulled from too, and the lost value
// waits for its answer.
TEST(lost)
{
	for (int mode = 0; mode < 4; mode++) {
		const bool kept = mode == 3, beyond = mode == 1 || kept, silent = mode == 2;
		Layout layout = ring_layout(2, 2, 8, 2);
		Settings set = settings_for_tests();
		FakeIo io;
		TestNode n(layout, default_link, set, 4, io);
		n.start(1 * S, 1, layout.stores[4]);
		n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
		uint64_t t = 2 * S;
		const ValueName want{ v_partial, 0, 1, 0 };
		std::map<int, uint32_t> counter;
		// how each node answers: 0 not yet, 1 no KV cache that can progress, 2 beyond it
		std::map<int, int> says{ { 0, 0 }, { 1, 1 }, { 5, 0 } };
		if (kept)
			says[6] = 0;
		bool six_answers = false;
		std::set<int> pulled;	// the nodes the value was pulled from
		auto told = [&](int x, bool no) {
			NodeRecord r;
			r.shard = layout.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter[x];
			r.requests = { RequestStatus{ 1, make_attempt(1, -1), says[x] == 1 ? no_step : says[x] == 2 ? 2 : -1, says[x] != 1 } };
			if (x == 6)
				r.requests[0].retained_stages = { 0 };
			std::vector<ValueName> names;
			if (no) {
				names.push_back(want);
				if (says[x] == 2)
					names.back().kind |= name_beyond;
			}
			Msg m = record_msg(r, x, no ? rec_no : rec_periodic);
			m.h.request_id = 1;
			m.data = record_data(r, names);
			n.message(std::max(t, io.now), std::move(m));	// as it comes: the device's time, once what it answers has left
		};
		for (const auto &[x, a] : says)
			told(x, false);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		n.message(++t, request_msg(q, make_attempt(1, -1), 8));
		const RequestDelivery &d = n.requests().at(1);
		const NodeRequest &c = d.request;
		CHECK(c.computing().on() && c.computing().step() == 0);
		n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
		CHECK(c.computing().allreduce() == 0);
		const std::vector<ValueName> wanted = c.wait().values();	// the partial sums of all-reduce 0
		// every node the partial sum (or a slice of it) is pulled from says no at once (but node 5 when silent), a pull
		// sent as it takes an answer too; every node tells its record every second
		auto run = [&](uint64_t until) {
			for (; t < until; t += n.tick_ns()) {
				if (t % S < n.tick_ns())	// its coordinator polls every period: the node does not take its role over
					n.message(t, poll_msg(1, make_attempt(1, -1)));
				n.tick(t);
				io.deliver([&](int x, const Msg &m) {
					std::vector<ValueName> names;
					auto of_want = [&](const ValueName &w) {
						return w.kind == want.kind && w.allreduce == want.allreduce && w.at == want.at && w.step == want.step;
					};
					if (m.h.type != MsgKind::pull || !pulled_names(m, names) || !std::any_of(names.begin(), names.end(), of_want))
						return;
					pulled.insert(x);
					if (says.count(x) && !(silent && x == 5) && (x != 6 || six_answers))
						told(x, true);
				}, t + n.tick_ns() - 1);	// what leaves before the next tick
				if (t % S < n.tick_ns())
					for (const auto &[x, a] : says)
						told(x, false);
			}
		};
		run(6 * S);
		if (silent) {	// node 5 is alive (its records come) and has said nothing of the value: no lost value
			CHECK(c.heard.answers.reply(want, 1) == PullReply::no_hope && c.heard.answers.reply(want, 5) == PullReply::none);
			CHECK(d.asked.wide() && !c.wait().lost() && can_progress(n, c) && !io.logged("a lost value"));
			continue;
		}
		CHECK(c.heard.answers.reply(want, 1) == PullReply::no_hope && c.heard.answers.reply(want, 5) == PullReply::not_yet && c.heard.answers.reply(want, 0) == PullReply::not_yet);
		CHECK(!d.asked.wide() && !c.wait().lost() && can_progress(n, c));	// node 5 can still make it
		says[5] = beyond ? 2 : 1;
		run(12 * S);
		CHECK(c.heard.answers.reply(want, 5) == (beyond ? PullReply::passed : PullReply::no_hope) && d.asked.wide());	// no hope near by: everyone is pulled from
		if (kept) {	// node 6 too, which has not answered: no lost value yet; once it says it has not, a lost value
			CHECK(pulled.count(6) && !c.wait().lost() && can_progress(n, c) && !io.logged("a lost value"));
			six_answers = true;
			run(18 * S);
		}
		if (beyond) {
			CHECK(c.wait().lost() && !can_progress(n, c) && io.logged("a lost value at step 0"));
			// it stays at it, waiting for the same (wait_for), and takes nothing: the coordinator recomputes the
			// request (Recompute)
			CHECK(!fetching(n, c) && c.wait().values() == wanted);
		} else
			CHECK(!c.wait().lost() && can_progress(n, c) && !io.logged("a lost value"));
		CHECK(!io.logged("WRONG"));
	}
}

// A value partly in that no node can give the rest of: its pieces are pulled from every node that can have it, none
// of them coming; then it is asked about as a value of which nothing came, of everyone, and their answers show it at
// a lost value (shard 1's nodes both beyond it, node 0 without it): the KV cache cannot progress. Pulled by piece round and
// round alone, never asked about, it would be waited for for ever (a node stopped in the middle of an all-reduce, run
// again once its stage has gone on).
TEST(lost_partly_in)
{
	const ValueName a1{ v_partial, 0, 1, 0 };
	TestBed b;
	const RequestDelivery &d = b.d();
	const NodeRequest &c = d.request;
	b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
	const std::vector<Msg> vs = datagrams(value_from(a1, { 4, 1, 1 }, 5), 2);
	b.n->message(++b.t, Msg(vs[0]));	// its first piece, from node 5; the second lost
	CHECK(d.receiving.incoming(a1));
	b.fresh();
	bool asked = false;
	const uint64_t t0 = b.t;
	for (uint64_t t = t0 + ns_per_ms; t < t0 + 3 * S && !c.wait().lost(); t += 5 * ns_per_ms) {
		b.n->tick(t);
		const auto p = pulls_of(b.io);
		b.fresh();
		b.t = t;
		for (const auto &[x, w] : p) {
			asked = asked || std::any_of(w.begin(), w.end(), [&](const PullItem &o) { return o.name == a1 && o.how != PullMode::these; });
			b.said(x, { a1 }, x % b.layout.S == 1 ? name_beyond : 0, 1);	// the makers beyond it, the others without it
		}
	}
	CHECK(asked);			// asked about, not only pulled by piece
	CHECK(c.wait().lost());		// at a lost value
	CHECK(d.receiving.incoming(a1));
}
