// Tests of a dead end (protocol/node/values/dead_end.h): a value nobody has and nobody will make again.
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// Pull: a node that does not give a value pulled from it answers with its record and what its "no" means.
// The value is at a dead end when every node there that can have it has answered, each that makes
// such values has no usable state or is beyond it, and one is beyond it; with none beyond, it is
// not (a shard without a usable state: the client's to recompute). Node 4 on shard 0 waits at all-reduce 0
// of step 0 for shard 1's partial sum; node 0 is on shard 0 too, nodes 1 and 5 on shard 1. A maker near by that
// answers no pull (silent) is not relied on: everyone is pulled from, but its silence makes no dead end. A node whose
// record says it keeps values it made on stage 0 (kept: node 6, on shard 2 now) is pulled from too, and the dead end
// waits for its answer.
void test_dead_end()
{
	for (int mode = 0; mode < 4; mode++) {
		const bool kept = mode == 3, beyond = mode == 1 || kept, silent = mode == 2;
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.assign_guard = false;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		uint64_t t = 2 * S;
		const ValueName want{ V_PARTIAL, 0, 1, 0 };
		std::map<int, uint32_t> counter;
		// how each node answers: 0 not yet, 1 no usable state, 2 beyond it
		std::map<int, int> says{ { 0, 0 }, { 1, 1 }, { 5, 0 } };
		if (kept)
			says[6] = 0;
		bool six_answers = false;
		std::set<int> pulled;	// the nodes the value was pulled from
		auto told = [&](int x, bool no) {
			NodeRecord r;
			r.shard = lay.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter[x];
			r.requests = { RequestStatus{ 1, make_attempt(1, -1), says[x] == 1 ? NO_STATE : says[x] == 2 ? 2 : -1, says[x] != 1 } };
			if (x == 6)
				r.requests[0].kept_stages = { 0 };
			std::vector<ValueName> names;
			if (no) {
				names.push_back(want);
				if (says[x] == 2)
					names.back().kind |= NAME_BEYOND;
			}
			Msg m = record_msg(r, x, no ? REC_NO : REC_PERIODIC);
			m.h.req_id = 1;
			m.data = record_data(r, names);
			n.message(t, std::move(m));
		};
		for (const auto &[x, a] : says)
			told(x, false);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		n.message(++t, request_msg(q, make_attempt(1, -1), 8));
		const NodeRequest &c = n.requests().at(1);
		CHECK(c.computing.on() && c.computing.step() == 0);
		n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
		CHECK(c.computing.allreduce() == 0);
		// every node the partial sum (or a slice of it) is pulled from says no at once (but node 5 when silent), a pull
		// sent as it takes an answer too; every node tells its record every second
		auto run = [&](uint64_t until) {
			for (; t < until; t += n.tick_ns()) {
				io.out.clear();
				ProtocolTest::client_heard(n, 1, t);
				n.tick(t);
				for (size_t i = 0; i < io.out.size(); i++) {
					const int x = io.out[i].first;
					const Msg m = io.out[i].second;
					std::vector<ValueName> names;
					auto of_want = [&](const ValueName &w) {
						return w.kind == want.kind && w.allreduce == want.allreduce && w.at == want.at && w.step == want.step;
					};
					if (m.h.type != K_PULL || !pulled_names(m, names) || !std::any_of(names.begin(), names.end(), of_want))
						continue;
					pulled.insert(x);
					if (says.count(x) && !(silent && x == 5) && (x != 6 || six_answers))
						told(x, true);
				}
				if (t % S < n.tick_ns())
					for (const auto &[x, a] : says)
						told(x, false);
			}
		};
		run(6 * S);
		if (silent) {	// node 5 is there (its records come) and has said nothing of the value: no dead end
			CHECK(c.values.reply(want, 1) == NO_HOPE && !c.values.reply(want, 5));
			CHECK(c.asked.wide() && !c.wait.stuck() && usable(n, c) && !io.logged("a dead end"));
			continue;
		}
		CHECK(c.values.reply(want, 1) == NO_HOPE && c.values.reply(want, 5) == NOT_YET && c.values.reply(want, 0) == NOT_YET);
		CHECK(!c.asked.wide() && !c.wait.stuck() && usable(n, c));	// node 5 can still make it
		says[5] = beyond ? 2 : 1;
		run(12 * S);
		CHECK(c.values.reply(want, 5) == (beyond ? PASSED : NO_HOPE) && c.asked.wide());	// no hope near by: everyone is pulled from
		if (kept) {	// node 6 too, which has not answered: no dead end yet; once it says it has not, a dead end
			CHECK(pulled.count(6) && !c.wait.stuck() && usable(n, c) && !io.logged("a dead end"));
			six_answers = true;
			run(18 * S);
		}
		if (beyond)
			CHECK(c.wait.stuck() && !usable(n, c) && io.logged("a dead end at step 0"));
		else
			CHECK(!c.wait.stuck() && usable(n, c) && !io.logged("a dead end"));
		CHECK(!io.logged("WRONG"));
	}
}

// A value partly in that no node can give the rest of: its pieces are pulled from every node that can have it, none
// of them coming; then it is asked about as a value of which nothing came, of everyone, and their answers show it at
// a dead end (shard 1's nodes both beyond it, node 0 without it): the state cannot go on. Pulled by piece round and
// round alone, never asked about, it would be waited for for ever (a node stopped in the middle of an all-reduce, run
// again once its stage has gone on).
void test_dead_end_partly_in()
{
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	TestBed b;
	const NodeRequest &c = b.c();
	b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
	const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1 }, 5), 2);
	b.n->message(++b.t, Msg(vs[0]));	// its first piece, from node 5; the second lost
	CHECK(c.values.coming(a1));
	b.io.out.clear();
	bool asked = false;
	const uint64_t t0 = b.t;
	for (uint64_t t = t0 + MS; t < t0 + 3 * S && !c.wait.stuck(); t += 5 * MS) {
		b.n->tick(t);
		const auto p = pulls_of(b.io);
		b.io.out.clear();
		b.t = t;
		for (const auto &[x, w] : p) {
			asked = asked || std::any_of(w.begin(), w.end(), [&](const PullItem &o) { return o.name == a1 && o.how != WANT_THESE; });
			b.said(x, { a1 }, x % b.lay.S == 1 ? NAME_BEYOND : 0, 1);	// the makers beyond it, the others without it
		}
	}
	CHECK(asked);			// asked about, not only pulled by piece
	CHECK(c.wait.stuck());		// at a dead end
	CHECK(c.values.coming(a1));
}
