// Tests of the oracle's times (simulator/oracle/ground_truth.h, GroundTruth::times) on simulations built and not run,
// each against what it is made of (storage, checkpoints, lost questions, links, the other checks' times); then runs:
// a run's checkpoints within the oracle's, which checkpoints count for a shard (GroundTruth::held), a counterfactual
// (World::frozen) ending no shard load, and questions across one-way faults (Network::reach).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>

#include "protocol/succession.h"
#include "tests/simulator/harness.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/run.h"

using namespace protocol;

namespace simulator {

namespace {

// the random sets' shape (random.cpp), one request of the long set's length, its checkpoints every 8 tokens; a storage
// of a rate and no latency, so that a read is its bytes at that rate
SimulateOptions base()
{
	SimulateOptions o;
	o.G = 3;
	o.P = 3;
	o.replication = 2;
	o.spares = 4;
	o.n_gen = 160;
	o.set.checkpoint_every = 8;
	o.host.device.storage.mbs = 0.02;
	o.host.device.storage.ms = 0;
	return o;
}

GroundTruth::OracleTimes times(const SimulateOptions &o)
{
	return GroundTruth(*build(o, 1)).times();
}

}	// namespace

TEST(oracle_times)
{
	const SimulateOptions o = base();
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	const GroundTruth::OracleTimes t = GroundTruth(*sim).times();
	const protocol::Settings &s = sim->world.set;	// the run's: the times that follow from the link among them (derive_times)
	const double ms = 1e6;
	CHECK(t.read > 0 && t.decode < t.step &&
		      t.can_progress == t.find + t.get + t.pulls + (uint64_t)(o.set.retention_chunks + o.G) * t.step + (uint64_t)o.set.retention_steps * t.decode &&
		      t.broken == t.find + sim->world.link.pulled_ns((uint64_t)(o.host.model.shard_mb * 1e6), 1) + (uint64_t)(o.host.model.load_ms * ms) + t.get,
	      std::format("at 0.02 MB/s: a checkpoint of {} bytes, {} storage operations a read, read {:.1f} s, got {:.1f} s, find {:.1f} s, "
		 "pulls {:.2f} s, a chunk's step {:.2f} s, a token's {:.2f} s, can progress {:.1f} s, broken {:.1f} s", t.checkpoint, t.ops, t.read / 1e9, t.get / 1e9,
		 t.find / 1e9, t.pulls / 1e9, t.step / 1e9, t.decode / 1e9, t.can_progress / 1e9, t.broken / 1e9));
	// a question answered the first time: found within failure_timeout_ms, two poll periods and one more, a wait
	// and a value's trip
	CHECK(t.tries == 1 && t.find == (uint64_t)((s.failure_timeout_ms + 3 * s.poll_ms + s.ask_after_ms + s.trip_ms) * ms),
	      "no loss: a question asked once; found within failure_timeout_ms, three poll periods, ask_after_ms and trip_ms");
	{	// no storage, or no checkpoints: no read, and a KV cache got as from a node (a snapshot)
		SimulateOptions a = o, b = o;
		a.host.device.storage.mbs = 0;
		b.set.checkpoint_every = 0;
		const GroundTruth::OracleTimes u = times(a), v = times(b);
		CHECK(u.read == 0 && t.get_read - u.get_read == t.read && t.get_node == u.get_node && u.get_node >= u.get_read &&
			      t.snapshot == (uint64_t)(2.0 * (double)t.checkpoint / o.host.device.gbs) && v.read == 0 && v.get == u.get, std::format("no storage: no read, and got {:.3f} s sooner, the checkpoint's way the read less; a node's KV cache "
			 "the same, its snapshot twice the largest KV cache's bytes at the device's memory; no checkpoints: the same", (t.get - u.get) / 1e9));
	}
	{	// half the rate: twice the read; the default, 20 MB/s, a thousandth of it
		SimulateOptions a = o, b = o;
		a.host.device.storage.mbs = 0.01;
		b.host.device.storage.mbs = SimulationConfig{}.device.storage.mbs;
		const GroundTruth::OracleTimes u = times(a), v = times(b);
		CHECK(std::llabs((long long)u.read - 2 * (long long)t.read) <= t.ops && std::llabs(1000 * (long long)v.read - (long long)t.read) <= 1000 * t.ops,
		      std::format("0.01 MB/s: read {:.1f} s, twice 0.02's; 20 MB/s: read {:.3f} s, a thousandth (can progress {:.1f} s, broken {:.1f} s)", u.read / 1e9,
			 v.read / 1e9, v.can_progress / 1e9, v.broken / 1e9));
	}
	{	// a storage's time an operation: once for each operation
		SimulateOptions a = o;
		a.host.device.storage.ms = 5;
		const GroundTruth::OracleTimes u = times(a);
		CHECK(std::llabs((long long)(u.read - t.read) - (long long)t.ops * (long long)(5 * ms)) <= t.ops, std::format("5 ms an operation: read {:.3f} s longer, {} operations", (u.read - t.read) / 1e9, t.ops));
	}
	{	// the reads before: a request's for each shard a storage gives (those stored and the one it is on);
		// three requests, three times as many
		SimulateOptions a = o;
		a.requests = 3;
		const GroundTruth::OracleTimes u = times(a);
		CHECK(t.ops == 1 + (o.store + 1) && u.ops - 1 == 3 * (t.ops - 1), std::format("a write and the reads before: {} with one request (store {}), {} with three", t.ops, o.store, u.ops));
	}
	// a question asked until it and its answer come but for a chance in a million: datagrams lost at 5%,
	// and as many late as well
	for (const double late : { 0.0, 0.05 }) {
		SimulateOptions a = o;
		a.net.loss = 0.05;
		a.net.late = late;
		const GroundTruth::OracleTimes u = times(a);
		const double fail = 1 - std::pow(0.95, late > 0 ? 4 : 2);
		CHECK(u.tries == (late > 0 ? 9 : 6) && std::pow(fail, u.tries) <= 1e-6 && std::pow(fail, u.tries - 1) > 1e-6 &&
			      u.find == t.find + (uint64_t)(u.tries - 1) * (uint64_t)((s.poll_ms + s.ask_after_ms + s.trip_ms) * ms) &&
			      u.step == t.step + t.pulls,
		      std::format("loss 0.05 late {:g}: asked {} times ({:.2g} of a question lost, {:.2g} of {} lost)", late, u.tries, fail,
			 std::pow(fail, u.tries), u.tries));
	}
	{	// links up of half the rate: a checkpoint's bytes on the giver's link up, and the copies the other nodes want
		// of its giver ahead of it (one for each node of the shards a node gives checkpoints of), each twice as long
		SimulateOptions a = o;
		a.net.up_mbit = o.net.up_mbit / 2;
		const GroundTruth::OracleTimes u = times(a);
		std::unique_ptr<SimulatedCluster> sim = build(o, 1);
		const double k = (o.store + 1.0) * ((sim->world.layout.N + sim->world.layout.S - 1) / sim->world.layout.S);
		const double more = k * t.checkpoint * 8 / (o.net.up_mbit * 1e6);
		CHECK(u.get - t.get >= s_ns(more) && u.step > t.step && u.decode > t.decode, std::format("links up of {:g} Mbit: got {:.2f} s later (its bytes and {:.0f} copies ahead of it: {:.2f} s more at least)",
			 a.net.up_mbit, (u.get - t.get) / 1e9, k - 1, more));
	}
	{	// a datagram: the sender's link up, the delay and the most jitter, the receiver's link down, behind the packet
		// sent before it on its path (a piece: piece_max bytes and its headers), behind each request's step's values for each
		// node of a stage on both links, and behind the bulk pieces the protocol lets be on them: on the link up a
		// millisecond of it and a piece, on the link down a window (a round trip of a piece with nothing queued, and a
		// millisecond); the sender's core's first datagram out, the receiver's last in (the cores keep up with the links
		// at these rates). The all-reduces whole (in slices, a step's values are another sum: the slices' check below)
		const double down = o.net.down_mbit * 1e6;
		SimulateOptions w = o, b = o;
		w.set.slices_save_ms = b.set.slices_save_ms = 1e9;
		b.net.up_mbit = 2;
		const GroundTruth::OracleTimes tw = times(w), v = times(b);
		std::unique_ptr<SimulatedCluster> sim = build(o, 1);
		const int per_shard = (sim->world.layout.N + sim->world.layout.S - 1) / sim->world.layout.S, per_stage = (sim->world.layout.N + sim->world.layout.G - 1) / sim->world.layout.G;
		// a chunk of 8 tokens on the last stage: its input (what the stage before hands on, with a handoff: several
		// shards a stage), the partial sums of its all-reduces, the head's included, and the handoff's partial sums of
		// each of the stage before's shards
		const double values = ((double)o.host.model.handed_bytes + (o.host.model.allreduces + 1.0) * (o.P - 1) * o.host.model.partial_bytes +
				       (double)o.P * o.host.model.partial_bytes) * 8;
		const double header = (double)sim->world.link.wire_bytes(0);	// a datagram's bytes besides its data
		const double step_values = per_stage * (values + header), piece = sim->world.link.piece_max() + header;
		auto trip = [&](double mbit) {
			const double up = mbit * 1e6;
			const uint64_t cores = sim->world.host.device.core.out + sim->world.host.message_in_ns();
			auto cross = [&](double b) { return s_ns((o.net.delay_ms + 2 * o.net.jitter_ms) / 1e3 + (b / up + b / down)) + cores; };
			Link l = sim->world.link;
			l.up_mbit = mbit;
			const double bulk_up = up / 8e3 + piece;
			const double bulk_down = std::max<double>(l.burst_pieces(), (double)(2 * cross(piece * 8) + ms_ns(1)) / (double)l.down_ns((uint64_t)l.piece_max())) * piece;
			return cross(piece * 8) + s_ns((step_values + bulk_up) * 8 / up + (step_values + bulk_down) * 8 / down);
		};
		CHECK(tw.trip == trip(o.net.up_mbit) && v.trip == trip(2), std::format("a datagram's trip: {:.3f} s ({:.3f} s expected), the links up and down behind a piece, "
			 "a step's values and the bulk pieces let go; at 2 Mbit up {:.3f} s ({:.3f})", tw.trip / 1e9, trip(o.net.up_mbit) / 1e9, v.trip / 1e9, trip(2) / 1e9));
		// a heal, followed: a record within a period, a question again after ask_after_ms, a coordinator's poll a
		// period before its decision, each up to a tick late, and three trips; a coordinator's picture of a node:
		// a period, a tick and four trips (the old fixed windows: 2.6 s and 1.1 s)
		CHECK(t.heal == (uint64_t)((2 * o.set.poll_ms + o.set.ask_after_ms + 3 * o.set.tick_ms) * ms) + 3 * t.trip &&
			      t.picture == (uint64_t)((o.set.poll_ms + o.set.tick_ms) * ms) + 4 * t.trip && v.heal - tw.heal == 3 * (v.trip - tw.trip) &&
			      v.picture - tw.picture == 4 * (v.trip - tw.trip),
		      std::format("a heal followed within {:.4f} s ({:.4f} s at 2 Mbit up), a picture out of date by {:.4f} s at most "
			 "({:.4f} s)", t.heal / 1e9, v.heal / 1e9, t.picture / 1e9, v.picture / 1e9));
		// a request once: its prompt's three chunks of 8 and the stages, each a chunk's step; each token
		// through every stage; behind its 21 checkpoints' copies on a link up and a link down (none in the prompt before
		// its last step: one every checkpoint_every chunks, 8)
		const int M = (o.prompt + o.set.chunk_len - 1) / o.set.chunk_len;
		const double copies = (o.store + 1.0) * per_shard * (t.checkpoint + sim->world.link.wire_bytes(0)) * 8;
		const uint64_t ckpts = (M - 1) / o.set.checkpoint_every + 1 + o.n_gen / o.set.checkpoint_every;
		CHECK(t.pass == (uint64_t)(M + o.G) * t.step + (uint64_t)o.n_gen * o.G * t.decode +
					ckpts * s_ns(copies / (o.net.up_mbit * 1e6) + copies / down),
		      std::format("a request computed once: {:.1f} s ({} chunks, {} tokens, {} stages), {} checkpoints' copies {:.2f} s each",
			 t.pass / 1e9, M, o.n_gen, o.G, ckpts, copies / (o.net.up_mbit * 1e6) + copies / down));
	}
	{	// all-reduces in slices where they save time (device::allreduce_in_slices): with three shards a stage, a node's partial
		// sums go whole to its group's two other nodes, a token's (8 KB: 28 ms, in slices 47 ms) and a chunk's of 8
		// tokens (64 KB: 76 ms, in slices 79 ms: what slices save on its link up is less than the trip more), so a
		// token's step is as whole; of a chunk the handoff goes in slices (its adders have no bytes of their own: whole,
		// each takes all three partial sums), and its step is shorter; with sixteen, a token's step and a chunk's are
		// shorter in slices, though each all-reduce takes a trip more
		SimulateOptions a = o, c = o, d = o;
		a.set.slices_save_ms = d.set.slices_save_ms = 1e9;	// whole: no saving reaches it
		c.P = d.P = 16;
		const GroundTruth::OracleTimes ta = times(a), tc = times(c), td = times(d);
		CHECK(t.decode == ta.decode && t.step < ta.step && tc.decode < td.decode && tc.step < td.step, std::format("all-reduces in slices: with 3 shards a stage a token's "
			 "step {:.3f} s (whole {:.3f} s), a chunk's {:.3f} s ({:.3f} s); with 16, a token's step {:.3f} s (whole {:.3f} s), a chunk's {:.3f} s ({:.3f} s)",
			 t.decode / 1e9, ta.decode / 1e9, t.step / 1e9, ta.step / 1e9, tc.decode / 1e9, td.decode / 1e9, tc.step / 1e9, td.step / 1e9));
	}
	{	// one-way faults: node 0's datagrams get only to node 1, node 1's get to every node but 0, and the
		// coordinator's to node 2 only, node 2's not to the coordinator. The coordinator is request 1's, on its device (a cut is of
		// devices: that device's node is cut as its coordinator is). Node 0's question comes to node 1 directly and
		// the answer through a node 1 hears; node 1's comes to node 0 only through a node, and the answer back
		// that way is lost. The coordinator's poll comes to node 2 and the answer through others; what node 2 asks
		// the coordinator comes through a node, and the answer back that way is lost, as are the coordinator's polls of
		// the other nodes. Without the relay feature, none of them; a connection both
		// ways, or both ways through a node (the oracle's before), none of them either
		int bad_reach = 0;
		std::string got;
		for (int k = 0; k < 2; k++) {
			SimulateOptions a = o;
			a.set.relay = k != 1;
			std::unique_ptr<SimulatedCluster> sim = build(a, 1);
			sim->run_until(s_ns(2));	// every node up, request 1's coordinator on its device
			const int N = sim->world.layout.N, d = protocol::layout_first_coordinator(sim->world.layout, 1), c = sim->world.layout.coordinator_of(d);
			const int far = d == 3 ? 4 : 3;	// a node neither 0, 1, 2 nor the coordinator's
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
			got += std::string(k ? ", " : "") + (k == 0 ? "relayed" : "no relay") + ": node 0 to 1 " +
			       (sim->net.reach(0, 1) ? "yes" : "no") + ", 1 to 0 " + (sim->net.reach(1, 0) ? "yes" : "no") + ", the coordinator to node 2 " +
			       (sim->net.reach(c, 2) ? "yes" : "no") + ", node 2 to the coordinator " + (sim->net.reach(2, c) ? "yes" : "no");
		}
		CHECK(bad_reach == 0, std::format("across one-way faults: {}; every two nodes as reach_sets", got));
	}
	{	// the checkpoints a run's storage holds, written or not: none larger than the oracle's, the
		// largest close to it, on the default storage, which keeps up
		SimulateOptions q = o;
		q.host.device.storage.mbs = SimulationConfig{}.device.storage.mbs;
		std::unique_ptr<SimulatedCluster> sim = build(q, 1);
		size_t largest = 0;
		sim->run_until(s_ns(600), [&] {	// its 160 tokens are done long before
			for (int n = 0; n < sim->world.layout.N; n++) {
				for (const auto &[k, f] : sim->nodes[n].store.flash)
					largest = std::max(largest, f.first.size());
				for (const auto &[k, u] : sim->nodes[n].store.unwritten)
					largest = std::max(largest, u.data.size());
			}
			return false;
		});
		CHECK(largest <= t.checkpoint && largest > t.checkpoint * 0.9, std::format("a run's largest checkpoint, {} bytes, within the oracle's {} and over 90% of it", largest, t.checkpoint));
	}
	{	// who holds a KV cache that can progress (GroundTruth::held): in an attempt from a checkpoint, a node of the shard with no KV cache of
		// the attempt takes the start's checkpoint from any node that runs, a giver of its shard by the layout or not,
		// and none of another step
		std::string got = "no checkpoint written";
		bool ok = false;
		std::unique_ptr<SimulatedCluster> sim = build(o, 1);
		sim->run_until(s_ns(120));	// checkpoints taken, the request not done
		const int N = sim->world.layout.N;
		const GroundTruth f(*sim);
		const CheckpointKey *key = nullptr;
		for (int n = 0; n < N && !key; n++)
			for (const auto &[k, c] : sim->nodes[n].store.flash)
				if (std::get<0>(k) == 1 && !sim->world.layout.last_stage(std::get<1>(k)) && std::get<2>(k) >= 0) {
					key = &k;
					break;
				}
		if (key) {
			const int q = std::get<1>(*key);
			const int32_t step = std::get<2>(*key), other = step + 8;
			int x = -1, y = -1;
			for (int n = 0; n < N; n++)
				if (f.on_shard(n) == q && x < 0)
					x = n;
				else if (sim->running(n) && f.on_shard(n) >= 0 && f.on_shard(n) != q && !sim->world.layout.stores[n].count(q) && y < 0)
					y = n;
			auto r = x >= 0 ? sim->nodes[x].machine.device->node.requests().find(1) : sim->nodes[0].machine.device->node.requests().end();
			got = "no node to try";
			if (y >= 0 && x >= 0 && r != sim->nodes[x].machine.device->node.requests().end()) {
				const uint64_t attempt = make_attempt(attempt_count(r->second.request.attempt()) + 1, step);
				std::vector<char> bytes;
				for (int n = 0; n < N && bytes.empty(); n++)
					if (auto c = sim->nodes[n].store.flash.find(*key); c != sim->nodes[n].store.flash.end())
						bytes = c->second.first;
				sim->nodes[y].store.flash[CheckpointKey{ 1, q, step }] = { bytes, 0 };
				sim->nodes[y].store.flash[CheckpointKey{ 1, q, other }] = { bytes, 0 };
				auto has = [&](int32_t at) {
					for (const GroundTruth::KvCacheSource &h : f.held(1, attempt))
						if (h.kind == GroundTruth::KvCacheSource::Kind::given && h.node == x && h.from == y && h.step == at)
							return true;
					return false;
				};
				const bool start = has(step), past = has(other);
				ok = start && !past;
				got = "in an attempt from step " + std::to_string(step) + ", node " + std::to_string(y) + "'s X(" + std::to_string(q) + ", " +
				      std::to_string(step) + ") " + (start ? "counts" : "does not") + " for node " + std::to_string(x) + ", its X(" +
				      std::to_string(q) + ", " + std::to_string(other) + ") " + (past ? "counts" : "does not");
			}
		}
		CHECK(ok, "who holds a KV cache that can progress: " + got);
	}
	{	// a counterfactual: the loads begun end in none (every node's home shard, read at once
		// at the start), in the run itself in all
		int loading[2] = { 0, 0 }, loads = 0;
		for (int frozen = 0; frozen < 2; frozen++) {
			std::unique_ptr<SimulatedCluster> sim = build(o, 1);
			sim->world.frozen = frozen;
			sim->run_until(30000000000ULL);
			loads = 0;
			for (int n = 0; n < sim->world.layout.N; n++) {
				loads += sim->nodes[n].compute.shard >= 0;
				loading[frozen] += sim->nodes[n].compute.shard >= 0 && sim->nodes[n].compute.loading;
			}
		}
		CHECK(loads > 0 && loading[1] == loads && loading[0] == 0, std::format("a frozen run ends no load: {} of {} still loading after 30 s (the run: {})", loading[1], loads, loading[0]));
	}
}

}	// namespace simulator
