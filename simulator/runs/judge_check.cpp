// simulate --check-judge: the judge's times (Facts::times, judge/facts.cpp) on simulations built and not run, each
// against what it is made of: a storage that is not there, or no checkpoints, costs nothing, a slower one
// costs in proportion, its time an operation once for each operation a read waits for, more requests more
// reads before it; a question lost more often is asked more times, and a step's values are pulled; slower
// links take a checkpoint's bytes and the copies ahead of it longer. The other checks' times: a datagram's trip,
// its four links and the bursts ahead of it; a client's picture after a heal and of a node it assigns, the
// protocol's periods, ticks and trips; a request computed once; all-reduces in slices where they save time. Then
// runs: the largest checkpoint a run's storage holds is within the judge's; a checkpoint a node not a giver of its
// shard stores counts for the shard's nodes as any_holder says, and one past Get's bound only for the fixed point
// (Facts::held); a counterfactual (WorldEnvironment::frozen) ends no shard load; and across one-way faults a question
// and its answer get where the relay settings let them (FakeNetwork::reach).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "protocol/succession.h"
#include "simulator/runs/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

namespace {

// the random sets' shape (random.cpp), one request of the long set's length, its checkpoints every 8 tokens
SimulateOptions base()
{
	SimulateOptions o;
	o.G = 3;
	o.P = 3;
	o.R = 2;
	o.spares = 4;
	o.n_gen = 160;
	o.set.checkpoint_every = 8;
	o.host.storage.mbs = 0.02;
	return o;
}

Facts::JudgeTimes times(const SimulateOptions &o)
{
	return Facts(*build(o, 1)).times();
}

}	// namespace

int check_judge()
{
	int bad = 0;
	auto check = [&](bool ok, const std::string &what) {
		printf("%s %s\n", ok ? "  as predicted:" : "  NOT AS PREDICTED:", what.c_str());
		bad += !ok;
	};
	char buf[400];
	const SimulateOptions o = base();
	const Facts::JudgeTimes t = times(o);
	const double ms = 1e6;
	snprintf(buf, sizeof(buf), "at 0.02 MB/s: a checkpoint of %zu bytes, %d storage operations a read, read %.1f s, got %.1f s, find %.1f s, "
		 "pulls %.2f s, a chunk's step %.2f s, a token's %.2f s, go on %.1f s, broken %.1f s", t.checkpoint, t.ops, t.read / 1e9, t.get / 1e9,
		 t.find / 1e9, t.pulls / 1e9, t.step / 1e9, t.decode / 1e9, t.go_on / 1e9, t.broken / 1e9);
	check(t.read > 0 && t.decode < t.step &&
		      t.go_on == t.find + t.get + t.pulls + (uint64_t)(o.set.chunks_kept + o.G) * t.step + (uint64_t)o.set.steps_kept * t.decode &&
		      t.broken == t.find + (uint64_t)(std::max(o.host.fetch_ms, o.host.load_ms) * ms) + t.get, buf);
	// a question answered the first time: found within gone_ms, two poll periods and one more, a wait
	// and a value's trip
	check(t.tries == 1 && t.find == (uint64_t)((o.set.gone_ms + 3 * o.set.poll_ms + o.set.ask_after_ms + o.set.trip_ms) * ms),
	      "no loss: a question asked once; found within gone_ms, three poll periods, ask_after_ms and trip_ms");
	{	// no storage, or no checkpoints: no read, and a state got as from a node (a snapshot)
		SimulateOptions a = o, b = o;
		a.host.storage.mbs = 0;
		b.set.checkpoint_every = 0;
		const Facts::JudgeTimes u = times(a), v = times(b);
		snprintf(buf, sizeof(buf), "no storage: no read, and got %.3f s sooner, the checkpoint's way the read less; a node's state "
			 "the same, its snapshot twice the largest state's bytes at the device's memory; no checkpoints: the same", (t.get - u.get) / 1e9);
		check(u.read == 0 && t.get_read - u.get_read == t.read && t.get_node == u.get_node && u.get_node >= u.get_read &&
			      t.snapshot == (uint64_t)(2.0 * (double)t.checkpoint / o.host.mem_gbs) && v.read == 0 && v.get == u.get, buf);
	}
	{	// half the rate: twice the read; the default, 20 MB/s, a thousandth of it
		SimulateOptions a = o, b = o;
		a.host.storage.mbs = 0.01;
		b.host.storage.mbs = WorldConfig{}.storage.mbs;
		const Facts::JudgeTimes u = times(a), v = times(b);
		snprintf(buf, sizeof(buf), "0.01 MB/s: read %.1f s, twice 0.02's; 20 MB/s: read %.3f s, a thousandth (go on %.1f s, broken %.1f s)", u.read / 1e9,
			 v.read / 1e9, v.go_on / 1e9, v.broken / 1e9);
		check(std::llabs((long long)u.read - 2 * (long long)t.read) <= t.ops && std::llabs(1000 * (long long)v.read - (long long)t.read) <= 1000 * t.ops,
		      buf);
	}
	{	// a storage's time an operation: once for each operation
		SimulateOptions a = o;
		a.host.storage.ms = 5;
		const Facts::JudgeTimes u = times(a);
		snprintf(buf, sizeof(buf), "5 ms an operation: read %.3f s longer, %d operations", (u.read - t.read) / 1e9, t.ops);
		check(std::llabs((long long)(u.read - t.read) - (long long)t.ops * (long long)(5 * ms)) <= t.ops, buf);
	}
	{	// the reads before: a request's for each shard a storage gives (those stored and the one it is on);
		// three requests, three times as many
		SimulateOptions a = o;
		a.requests = 3;
		const Facts::JudgeTimes u = times(a);
		snprintf(buf, sizeof(buf), "a write and the reads before: %d with one request (store %d), %d with three", t.ops, o.store, u.ops);
		check(t.ops == 1 + (o.store + 1) && u.ops - 1 == 3 * (t.ops - 1), buf);
	}
	// a question asked until it and its answer come but for a chance in a million: datagrams lost at 5%,
	// and as many late as well
	for (const double late : { 0.0, 0.05 }) {
		SimulateOptions a = o;
		a.net.loss = 0.05;
		a.net.late = late;
		const Facts::JudgeTimes u = times(a);
		const double fail = 1 - std::pow(0.95, late > 0 ? 4 : 2);
		snprintf(buf, sizeof(buf), "loss 0.05 late %g: asked %d times (%.2g of a question lost, %.2g of %d lost)", late, u.tries, fail,
			 std::pow(fail, u.tries), u.tries);
		check(u.tries == (late > 0 ? 9 : 6) && std::pow(fail, u.tries) <= 1e-6 && std::pow(fail, u.tries - 1) > 1e-6 &&
			      u.find == t.find + (uint64_t)(u.tries - 1) * (uint64_t)((o.set.poll_ms + o.set.ask_after_ms + o.set.trip_ms) * ms) &&
			      u.step == t.step + t.pulls,
		      buf);
	}
	{	// links of 10 Mbit: a checkpoint's bytes over four links, and the copies the other nodes want of its giver
		// ahead of it on the giver's link up and on the receiver's link down (one for each node of the shards a
		// node gives checkpoints of), at least 9 times longer
		SimulateOptions a = o;
		a.net.rate_mbit = 10;
		const Facts::JudgeTimes u = times(a);
		std::unique_ptr<World> sim = build(o, 1);
		const double k = (o.store + 1.0) * ((sim->lay.N + sim->lay.S - 1) / sim->lay.S);
		const double more = (4 + 2 * (k - 1)) * t.checkpoint * 8 * (1 / 10e6 - 1 / 100e6);
		snprintf(buf, sizeof(buf), "10 Mbit links: got %.2f s later (its bytes and %.0f copies ahead of it: %.2f s more at least)",
			 (u.get - t.get) / 1e9, k - 1, more);
		check(u.get - t.get >= s_ns(more) && u.step > t.step && u.decode > t.decode, buf);
	}
	{	// a datagram: four links at the slower rate, each its delay, behind a bundle of a value's pieces on its
		// path (60000 bytes, fifty pieces' headers), and behind two bursts (a checkpoint for each node of the
		// shards a node gives checkpoints of, each request's step's values for each node of a stage), the one on
		// the sender's link up, the other on the receiver's link down; the sender's core's first datagram out, the
		// receiver's last in (the cores keep up with the links at these rates)
		const double bits = (FakeNetwork::BUNDLE + 50.0 * sizeof(MsgHeader)) * 8;
		auto four_links = [&](double mbit) { return (uint64_t)(4 * (o.net.delay_ms / 1e3 + bits / (std::min(mbit, o.net.core_mbit) * 1e6)) * 1e9); };
		SimulateOptions b = o;
		b.net.rate_mbit = 2;
		const Facts::JudgeTimes v = times(b);
		std::unique_ptr<World> sim = build(o, 1);
		const int per_shard = (sim->lay.N + sim->lay.S - 1) / sim->lay.S, per_stage = (sim->lay.N + sim->lay.G - 1) / sim->lay.G;
		// a chunk of 8 tokens: its input, and the partial sums of its all-reduces, the head's included
		const double values = ((double)o.host.hidden_bytes + (o.host.allreduces + 1.0) * (o.P - 1) * o.host.partial_bytes) * 8;
		const double burst = ((o.store + 1.0) * per_shard * (t.checkpoint + sizeof(MsgHeader)) + per_stage * (values + sizeof(MsgHeader))) * 8;
		auto trip = [&](double mbit) {
			return four_links(mbit) + sim->core_cost.out + sim->core_cost.in + (uint64_t)(2 * burst / (mbit * 1e6) * 1e9);
		};
		snprintf(buf, sizeof(buf), "a datagram's trip: %.3f s, four links behind a bundle of pieces and %.1f MB on each of two links; "
			 "at 2 Mbit %.2f s", t.trip / 1e9, burst / 8e6, v.trip / 1e9);
		check(t.trip == trip(o.net.rate_mbit) && v.trip == trip(2), buf);
		// a heal, followed: a record within a period, a question again after ask_after_ms, a client's poll a
		// period before its decision, each up to a tick late, and three trips; a client's picture of a node:
		// a period, a tick and four trips (the old fixed windows: 2.6 s and 1.1 s)
		snprintf(buf, sizeof(buf), "a heal followed within %.4f s (%.4f s at 2 Mbit), a picture out of date by %.4f s at most "
			 "(%.4f s)", t.heal / 1e9, v.heal / 1e9, t.picture / 1e9, v.picture / 1e9);
		check(t.heal == (uint64_t)((2 * o.set.poll_ms + o.set.ask_after_ms + 3 * o.set.tick_ms) * ms) + 3 * t.trip &&
			      t.picture == (uint64_t)((o.set.poll_ms + o.set.tick_ms) * ms) + 4 * t.trip && v.heal - t.heal == 3 * (v.trip - t.trip) &&
			      v.picture - t.picture == 4 * (v.trip - t.trip),
		      buf);
		// a request once: its prompt's three chunks of 8 and the stages, each a chunk's step; each token
		// through every stage; behind its 21 checkpoints' copies on two links (none in the prompt before its last
		// step: chunks_kept 16; with 1, two more)
		const int M = (o.prompt + o.set.chunk_len - 1) / o.set.chunk_len;
		const double copies = (o.store + 1.0) * per_shard * (t.checkpoint + sizeof(MsgHeader)) * 8;
		const uint64_t ckpts = (M - 1) / o.set.chunks_kept + 1 + o.n_gen / o.set.checkpoint_every;
		snprintf(buf, sizeof(buf), "a request computed once: %.1f s (%d chunks, %d tokens, %d stages), %llu checkpoints' copies %.2f s each",
			 t.pass / 1e9, M, o.n_gen, o.G, (unsigned long long)ckpts, 2 * copies / (o.net.rate_mbit * 1e6));
		check(t.pass == (uint64_t)(M + o.G) * t.step + (uint64_t)o.n_gen * o.G * t.decode +
					ckpts * (uint64_t)(2 * copies / (o.net.rate_mbit * 1e6) * 1e9),
		      buf);
	}
	{	// all-reduces in slices where they save time (allreduce_in_slices): with three shards a stage and three nodes
		// on some, none (a pusher's link up would take more than a node's link down saves), so the times are those of
		// the partial sums whole; with sixteen, a token's step and a chunk's are shorter in slices (a partial sum's
		// 46/16 on a pusher's link up, not 15 on a node's link down), though each all-reduce takes a trip more
		SimulateOptions a = o, c = o, d = o;
		a.set.slices_save_ms = d.set.slices_save_ms = 1e9;	// whole: no saving reaches it
		c.P = d.P = 16;
		const Facts::JudgeTimes ta = times(a), tc = times(c), td = times(d);
		snprintf(buf, sizeof(buf), "all-reduces in slices: with 3 shards a stage none (a token's step %.3f s, whole %.3f s); with 16, a token's "
			 "step %.3f s (whole %.3f s), a chunk's %.3f s (%.3f s)", t.decode / 1e9, ta.decode / 1e9, tc.decode / 1e9, td.decode / 1e9,
			 tc.step / 1e9, td.step / 1e9);
		check(t.decode == ta.decode && t.step == ta.step && t.pulls == ta.pulls && tc.decode < td.decode && tc.step < td.step, buf);
	}
	{	// one-way faults: node 0's datagrams get only to node 1, node 1's get to every node but 0, and the
		// client's to node 2 only, node 2's not to the client. The client is request 1's, on its device (a cut is of
		// devices: that device's node is cut as its client is). Node 0's question comes to node 1 directly and
		// the answer through a node 1 hears; node 1's comes to node 0 only through a node, and the answer back
		// that way is lost. The client's poll comes to node 2 and the answer through others; what node 2 asks
		// the client comes through a node, and the answer back that way is lost, as are the client's polls of
		// the other nodes. Without direct_both_ways, or without the relay feature, none of them; a connection both
		// ways, or both ways through a node (the judge's before), none of them either
		int bad_reach = 0;
		std::string got;
		for (int k = 0; k < 3; k++) {
			SimulateOptions a = o;
			a.set.direct_both_ways = k != 1;
			a.set.relay = k != 2;
			std::unique_ptr<World> sim = build(a, 1);
			sim->run_until(s_ns(2));	// every node up, request 1's client on its device
			const int N = sim->lay.N, d = protocol::layout_first_client(sim->lay, 1), c = sim->lay.client_of(d);
			const int far = d == 3 ? 4 : 3;	// a node neither 0, 1, 2 nor the client's
			std::set<int> rest, others;
			for (int x = 0; x < N; x++) {
				if (x > 1)
					rest.insert(x);
				if (x != 2 && x != d)
					others.insert(x);
			}
			sim->add_cut({ 0 }, rest, true);
			sim->add_cut({ 1 }, { 0 }, true);
			sim->add_cut({ d }, others, true);	// cuts are given by device
			sim->add_cut({ 2 }, { d }, true);
			const bool heard = k == 0;
			bad_reach += sim->net.reach(0, 1) != heard || sim->net.reach(1, 0) || sim->net.reach(c, 2) != heard || sim->net.reach(2, c) || sim->net.reach(c, far);
			const std::vector<std::vector<uint64_t>> sets = sim->net.reach_sets();
			for (int x = 0; x < N; x++)
				for (int y = 0; y < N; y++)
					bad_reach += sim->net.reach(x, y) != ((sets[x][y / 64] >> (y % 64) & 1) != 0);
			bool old = sim->net.conn(0, 1) || sim->net.conn(c, 2);
			for (int x = 0; x < N; x++)
				old = old || (sim->running(x) && ((sim->net.conn(0, x) && sim->net.conn(x, 1)) || (sim->net.conn(c, x) && sim->net.conn(x, 2))));
			bad_reach += old;
			got += std::string(k ? ", " : "") + (k == 0 ? "relayed" : k == 1 ? "no direct_both_ways" : "no relay") + ": node 0 to 1 " +
			       (sim->net.reach(0, 1) ? "yes" : "no") + ", 1 to 0 " + (sim->net.reach(1, 0) ? "yes" : "no") + ", the client to node 2 " +
			       (sim->net.reach(c, 2) ? "yes" : "no") + ", node 2 to the client " + (sim->net.reach(2, c) ? "yes" : "no");
		}
		snprintf(buf, sizeof(buf), "across one-way faults: %s; every two nodes as reach_sets", got.c_str());
		check(bad_reach == 0, buf);
	}
	{	// the checkpoints a run's storage holds, written or not: none larger than the judge's, the
		// largest close to it. On the default storage, which keeps up (619619 bytes of 628574, the newest
		// checkpoint): at 0.02 MB/s it refuses nearly every one (a write takes 30 s, one comes every 12), and
		// which it took last is the queue's timing (with one chunk kept 619619, with 16 558297; first written
		// for 0.02)
		SimulateOptions q = o;
		q.host.storage.mbs = WorldConfig{}.storage.mbs;
		std::unique_ptr<World> sim = build(q, 1);
		size_t largest = 0;
		sim->run_until(s_ns(600), [&] {	// its 160 tokens are done long before
			for (int n = 0; n < sim->lay.N; n++) {
				for (const auto &[k, f] : sim->nodes[n].store.flash)
					largest = std::max(largest, f.first.size());
				for (const auto &[k, u] : sim->nodes[n].store.unwritten)
					largest = std::max(largest, u.data.size());
			}
			return false;
		});
		snprintf(buf, sizeof(buf), "a run's largest checkpoint, %zu bytes, within the judge's %zu and over 90%% of it", largest, t.checkpoint);
		check(largest <= t.checkpoint && largest > t.checkpoint * 0.9, buf);
	}
	{	// who holds a usable state (Facts::held): a checkpoint stored by a node that is not a giver of its shard by the
		// layout counts for the shard's nodes with any_holder, not without; one past Get's bound (Facts::bound)
		// does not count, though the fixed point's (unbounded) does. Every value kept past the request's last step:
		// the kept line (kept_from) not past the checkpoint, the run's first, long behind the last stage at 120 s
		std::string got;
		int bad_held = 0;
		for (bool give : { true, false }) {
			SimulateOptions a = o;
			a.set.any_holder = give;
			a.set.chunks_kept = a.set.steps_kept = 1000;
			std::unique_ptr<World> sim = build(a, 1);
			sim->run_until(s_ns(120));	// checkpoints taken, the request not done
			const int N = sim->lay.N;
			const Facts f(*sim);
			int x = -1, y = -1;
			const CheckpointKey *key = nullptr;
			for (int n = 0; n < N && !key; n++)
				for (const auto &[k, f] : sim->nodes[n].store.flash)
					if (std::get<0>(k) == 1 && !sim->lay.last_stage(std::get<1>(k)) && std::get<2>(k) >= 0) {
						key = &k;
						break;
					}
			if (!key) {
				bad_held++;
				got += "no checkpoint written; ";
				continue;
			}
			const int q = std::get<1>(*key);
			for (int n = 0; n < N; n++)
				if (f.on_shard(n) == q && x < 0)
					x = n;
				else if (sim->running(n) && f.on_shard(n) >= 0 && !sim->lay.gives_checkpoint(n, f.on_shard(n), q) && y < 0)
					y = n;
			auto r = sim->nodes[x].protocol->requests().find(1);
			if (x < 0 || y < 0 || r == sim->nodes[x].protocol->requests().end()) {
				bad_held++;
				got += "no node to try; ";
				continue;
			}
			const uint64_t attempt = r->second.attempt;
			const int32_t step = std::get<2>(*key), past = f.bound(1, attempt) + 8;
			std::vector<char> bytes;
			for (int n = 0; n < N; n++)
				if (auto f = sim->nodes[n].store.flash.find(*key); f != sim->nodes[n].store.flash.end()) {
					bytes = f->second.first;
					break;
				}
			const CheckpointKey at{ 1, q, step }, beyond{ 1, q, past };
			sim->nodes[y].store.flash[at] = { bytes, 0 };
			sim->nodes[y].store.flash[beyond] = { bytes, 0 };
			auto has = [&](bool bounded, int32_t s) {
				for (const Facts::UsableHolders &h : f.held(1, attempt, bounded))
					if (h.kind == Facts::UsableHolders::GIVEN && h.node == x && h.from == y && h.step == s)
						return true;
				return false;
			};
			const bool off = has(true, step), past_b = has(true, past), past_u = has(false, past);
			bad_held += off != give || past_b || past_u != give;
			got += std::string(give ? "any_holder" : "without it") + ": node " + std::to_string(y) + "'s X(" + std::to_string(q) + ", " +
			       std::to_string(step) + ") " + (off ? "counts" : "does not") + ", past the bound " + (past_b ? "counts" : "does not") +
			       ", unbounded " + (past_u ? "counts" : "does not") + (give ? "; " : "");
		}
		check(bad_held == 0, "who holds a usable state: " + got);
	}
	{	// a counterfactual: the loads begun end in none (every node's home shard, read at once
		// at the start), in the run itself in all
		int loading[2] = { 0, 0 }, loads = 0;
		for (int frozen = 0; frozen < 2; frozen++) {
			std::unique_ptr<World> sim = build(o, 1);
			sim->frozen = frozen;
			sim->run_until(30000000000ULL);
			loads = 0;
			for (int n = 0; n < sim->lay.N; n++) {
				loads += sim->nodes[n].compute.shard >= 0;
				loading[frozen] += sim->nodes[n].compute.shard >= 0 && sim->nodes[n].compute.loading;
			}
		}
		snprintf(buf, sizeof(buf), "a frozen run ends no load: %d of %d still loading after 30 s (the run: %d)", loading[1], loads, loading[0]);
		check(loads > 0 && loading[1] == loads && loading[0] == 0, buf);
	}
	printf("the judge's times: %s\n", bad ? "NOT as predicted" : "as predicted");
	return bad ? 1 : 0;
}

}	// namespace simulator
