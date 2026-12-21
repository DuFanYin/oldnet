// The oracle as the run goes (oracle.h): each recomputation's verdict, each assignment that takes a shard's farthest
// KV cache that can progress away, and every second, a chain broken without a recomputation or whole without progress.
#include "simulator/oracle/oracle.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <set>

using namespace protocol;

namespace simulator {

Oracle::Oracle(const SimulatedCluster &sim, bool oracle_, std::function<std::unique_ptr<SimulatedCluster>()> rebuild_)
	: truth(sim), oracle(oracle_), rebuild(std::move(rebuild_))
{
}

// Of each node a coordinator of the request takes as failed, when it took it so: failure_timeout_ms after it last heard of it (from the
// node's neighbours too), or after it began; with two coordinators, when the later began
uint64_t Oracle::fault_of(uint32_t request_id)
{
	uint64_t &j = judged[request_id];
	const std::vector<const Coordinator *> cs = truth.sim.coordinators_of(request_id);
	for (const Coordinator *c : cs) {
		if (cs.size() > 1)
			j = std::max(j, c->started());
		const NodeView &v = c->nodes();
		for (int n = 0; n < truth.layout.N; n++)
			if (v.failed(n, truth.sim.world.queue.now))
				j = std::max(j, std::max({ v.contact(n).heard, truth.set.ask_neighbours ? v.heard_by_neighbours(n) : 0, v.since() }) +
							ms_ns(truth.set.failure_timeout_ms));
	}
	return std::max(truth.sim.last_fault, j);
}

void Oracle::recomputing(const Coordinator &c, const Coordinator::Counts::Recomputation &r, int k)
{
	const uint32_t request_id = c.request_id;
	const uint64_t attempt = r.begins;
	if (!begun[request_id].insert(attempt).second)
		return;		// another coordinator began it: the same recomputation
	const uint64_t fault = fault_of(request_id);
	auto &[since, counts] = since_fault[request_id];
	if (fault > since) {
		since = fault;
		counts.clear();
	}
	if (counts.insert(attempt_count(attempt)).second && counts.size() > 1) {
		again.push_back(Again{ truth.sim.world.queue.now, fault, request_id, attempt_count(attempt) });
		truth.sim.world.note("the recomputation is not the first since the last fault");
	}
	if (!rebuild)
		return;
	const int endpoint = c.id;
	const int32_t last = truth.refs.at(request_id).last();
	// who holds a KV cache that can progress of the request in this attempt (GroundTruth::held, as the oracle has it); the
	// coordinator's side: a node on the shard that it reaches, holding the KV cache or reaching the checkpoint's location
	const std::vector<GroundTruth::KvCacheSource> hs = truth.held(request_id, r.ends);
	auto reached = [&](const GroundTruth::KvCacheSource &h) { return truth.net.reach(endpoint, h.node) && (h.from < 0 || h.from == h.node || truth.net.reach(h.node, h.from)); };
	// Two endpoints that could not talk came to within the time the picture takes to follow (GroundTruth::OracleTimes::heal):
	// the node's own (it hears the record of a node it can reach again within a period, then asks again
	// after a wait), then the coordinator's. Any such heal: whether a shard's locations can progress depends on
	// every stage of the chain.
	const uint64_t window = truth.times().heal;
	bool reconnected = false;
	for (uint64_t t : truth.net.heals)
		reconnected = reconnected || truth.sim.world.queue.now - t < window;
	std::unique_ptr<SimulatedCluster> cf;
	std::vector<GroundTruth::KvCacheSource> went;	// what is held there (GroundTruth::held)
	GroundTruth::ChainReach fp;
	if (oracle) {
		fp = truth.fixed_point(request_id, r.ends);
		// the oracle's fixed point has the request finish in this attempt: what it needs is there (the information
		// the recomputation throws away), whatever the coordinator could tell of it
		bool finish = true;
		for (int q = 0; q < truth.layout.S; q++)
			if (truth.layout.last_stage(q))
				finish = finish && fp.to[q] == last;
		if (finish)
			verdicts.push_back(Verdict{ truth.sim.world.queue.now, endpoint, request_id, attempt_count(attempt), -1, "information there" });
	}
	for (int q : r.shards) {
		// the farthest KV cache that can progress on the coordinator's side (-1 at least), and anywhere: farther on a node the coordinator
		// does not reach, the locations it goes by are on the other side (in an attempt from -1 every node of the shard
		// holds the empty KV cache, the coordinator's side too)
		bool have = false, reach = false;
		int32_t d0 = -1, far = -1;
		for (const GroundTruth::KvCacheSource &h : hs)
			if (h.shard == q) {
				have = true;
				far = std::max(far, h.step);
				if (reached(h)) {
					reach = true;
					d0 = std::max(d0, h.step);
				}
			}
		std::string why;
		if (!have)
			why = "no location";
		else if (!reach || d0 < far)
			why = "locations on the other side";
		else {
			if (!cf) {	// this run again, to this moment and the oracle's time for a chain that can progress
				cf = rebuild();
				cf->coordinator_simulation.recomputations = k;
				cf->stop_before = (int64_t)truth.sim.world.queue.handling;
				cf->expect_hash = truth.sim.event_hash;
				cf->run_until(truth.sim.world.queue.now + truth.times().can_progress);
				if (!cf->replayed) {
					problems.push_back(std::format("at {:.3f} the counterfactual of recomputation {} is not this run again ({})", truth.sim.world.queue.now / 1e9, k,
						 cf->world.frozen ? "other events before it" : "it never came to it"));
				}
				went = GroundTruth(*cf).held(request_id, r.ends);
			}
			// prompts_at_once: a request still waiting its turn at stage 0 does not move however its locations
			// stand; a location whose KV cache can progress goes on when its turn comes
			bool queued = false;
			for (int x = 0; x < truth.layout.N && !queued; x++) {
				if (!cf->alive(x) || !cf->nodes[x].machine.device->node.assignment().ready() || !truth.layout.first_stage(cf->nodes[x].machine.device->node.assignment().shard()))
					continue;
				const Node &k = cf->nodes[x].machine.device->node;
				const NodeRequest *c = k.request(request_id);
				queued = c && c->attempt() == r.ends && k.policies().waits(*c) && !k.policies().admitted(*c);
			}
			// a node on the shard that the coordinator reaches got beyond that KV cache (or holds the last), or can when
			// its turn comes
			bool progressed = false;
			for (const GroundTruth::KvCacheSource &h : went) {
				if (h.shard != q || (h.kind != GroundTruth::KvCacheSource::Kind::memory && h.kind != GroundTruth::KvCacheSource::Kind::empty) || !truth.net.reach(endpoint, h.node))
					continue;
				const Node &k = cf->nodes[h.node].machine.device->node;
				const NodeRequest *c = k.request(request_id);
				const bool lost = c && c->attempt() == r.ends && c->wait().lost();
				progressed = progressed || h.step > d0 || h.step == last || (queued && !lost);
			}
			why = !progressed ? "locations cannot progress" : reconnected ? "just reconnected" : "should not";
		}
		verdicts.push_back(Verdict{ truth.sim.world.queue.now, endpoint, request_id, attempt_count(attempt), q, why });
		// the simulation's own oracle, where the counterfactual judged whether the locations could progress, and
		// where nobody holds a KV cache that can progress: whether a node on the shard gets beyond the farthest KV cache held
		if (oracle && why != "locations on the other side") {
			const bool can = fp.to[q] > fp.farthest[q] || fp.to[q] == last;
			const bool cf_can = why == "should not" || why == "just reconnected";
			if (can != cf_can) {
				const std::string buf = std::format("at {:.3f} request {} shard {}: the oracle says {} (step {} held, to {}), the counterfactual \"{}\"; "
					 "held of step {}{}", truth.sim.world.queue.now / 1e9, request_id, q, can ? "it can progress" : "it cannot", fp.farthest[q], fp.to[q], why,
					 fp.farthest[q] + 1, truth.holders(request_id, truth.layout.stage(q), fp.farthest[q] + 1));
				disagree.push_back(buf);
				truth.sim.world.note(buf);
			}
		}
		truth.sim.world.note("the recomputation, shard " + std::to_string(q) + ": " + why);
	}
}

void Oracle::assigning(int node, const Msg *assign)
{
	last_of.clear();
	if (assign)
		before_assign(node, *assign, last_of);
}

void Oracle::assigned(int node, int was_on, int by)
{
	after_assign(node, was_on, by, last_of);
}

// The requests of which `node` alone has its shard's farthest KV cache that can progress (in the request's
// top attempt), each with how many steps behind it the best KV cache that can progress left on the shard is (-1: none
// is left). A KV cache farther on is all that one less far could become; a KV cache less far may be one
// that cannot progress and has not found it out yet.
void Oracle::before_assign(int node, const Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const
{
	const Node &me = truth.nodes[node].machine.device->node;
	AssignMsg a;
	decode(m, a);
	if (a.shard == me.assignment().shard())
		return;
	for (const auto &[k, d] : me.requests()) {
		const NodeRequest &c = d.request;
		uint64_t top = 0;
		for (int x = 0; x < truth.layout.N; x++)
			if (truth.sim.alive(x)) {
				if (const NodeRequest *o = truth.nodes[x].machine.device->node.request(k))
					top = std::max(top, o->attempt());
			}
		if (!truth.kv_cache_that_can_progress(node, k, top))
			continue;
		bool other = false;
		int gap = -1;
		for (int x = 0; x < truth.layout.N; x++)
			if (x != node && truth.sim.alive(x) && truth.nodes[x].machine.device->node.assignment().shard() == me.assignment().shard() && truth.kv_cache_that_can_progress(x, k, top)) {
				const int32_t d = truth.nodes[x].machine.device->node.request(k)->kv_cache().done();
				other = other || d >= c.kv_cache().done();
				gap = gap < 0 ? c.kv_cache().done() - d : std::min(gap, (int)(c.kv_cache().done() - d));
			}
		if (!other)
			last_of.push_back({ k, gap });
	}
}

// It took the assignment. "Just": the assigner's picture of another node of the shard (by the
// shard it was on, a dead one by the shard it died on) was only just out of date (GroundTruth::OracleTimes::picture: a
// poll period and the trips): that node lost its KV cache that can progress within it, or it and the assigner
// stopped talking within it and the time a node is taken as failed (it went off, was stopped or cut
// from it), or started again within it. Faults elsewhere are no excuse.
void Oracle::after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of)
{
	const uint64_t w = truth.times().picture, failed_within = w + ms_ns(truth.set.failure_timeout_ms);
	for (const auto &[k, gap] : last_of) {
		bool just = false;
		for (int x = 0; x < truth.layout.N && !just; x++) {
			if (x == node || !truth.nodes[x].machine.incarnation || (truth.sim.alive(x) ? truth.nodes[x].machine.device->node.assignment().shard() : truth.sim.shard_at_death[x]) != was_on)
				continue;
			const uint64_t t = truth.net.changed(by, x);
			if (t)
				just = truth.sim.world.queue.now - t <= (truth.net.talks(by, x) ? w : failed_within);
			if (truth.sim.alive(x)) {
				const NodeRequest *o = truth.nodes[x].machine.device->node.request(k);
				just = just || (o && o->wait().cannot_progress_since() && truth.sim.world.queue.now - o->wait().cannot_progress_since() <= w);
			}
		}
		moved.push_back(HarmfulAssignment{ truth.sim.world.queue.now, node, was_on, truth.nodes[node].machine.device->node.assignment().shard(), by, k, just, gap });
		truth.sim.world.note("the assignment took shard " + std::to_string(was_on) + "'s farthest KV cache that can progress of request " + std::to_string(k) +
		     (gap < 0 ? ", none that can progress is left" : ", the best left is " + std::to_string(gap) + " steps behind") +
		     (just ? " (the others had only just failed)" : " (should not)"));
	}
}

// Every second (the oracle's times are seconds and more: a second later says the same). A request whose
// chain the fixed point cannot take to its last step on every shard is broken: its coordinator must recompute
// it within GroundTruth::OracleTimes::broken, counted from when the last fault began or ended, or a node last loaded a shard
// it is short of, unless it reaches no node.
// One whose chain is whole must go on: its progress (the farthest step of the last stage's shards)
// must move within GroundTruth::OracleTimes::can_progress of when it moved or the chain became whole, unless a fault began or ended
// in that time, or it is at the request's last step (nothing is left to do).
void Oracle::second()
{
	if (truth.sim.world.frozen || truth.sim.stop_before >= 0)
		return;
	for (const auto &[request_id, ref] : truth.refs)	// the judgements a coordinator makes that count as faults (again)
		fault_of(request_id);
	if (!oracle)
		return;
	const GroundTruth::OracleTimes tm = truth.times();
	// each request a coordinator holds now (while none does, one is taking its role over: nothing is judged until one does)
	for (const auto &[request_id, ref] : truth.refs) {
		const std::vector<const Coordinator *> cs = truth.sim.coordinators_of(request_id);
		const Requester *rq = truth.sim.requester_of(request_id);
		if (cs.empty() || !rq || std::any_of(cs.begin(), cs.end(), [](const Coordinator *c) { return c->done(); }))
			continue;
		const uint64_t attempt = truth.greatest_attempt(request_id);
		const int32_t last = ref.last();
		const GroundTruth::ChainReach fp = truth.fixed_point(request_id, attempt);
		bool whole = true;
		int64_t progress = -1;
		for (int q = 0; q < truth.layout.S; q++) {
			whole = whole && fp.to[q] == last;
			if (truth.layout.last_stage(q))
				progress = std::max<int64_t>(progress, fp.from[q]);
		}
		RequestWatch &w = watch[request_id];
		if (attempt != w.attempt) {
			w = RequestWatch{};
			w.attempt = attempt;
			w.moved_at = truth.sim.world.queue.now;
		}
		// with prompts_at_once a request not yet given its first token may wait while one before it (by key,
		// then id) is unfinished; the first of them all never may, so all go on in turn
		bool may_wait = false;
		for (size_t j = 0; j < truth.sim.requesters.size() && truth.set.prompts_at_once > 0 && rq->tokens().out().empty() && !may_wait; j++) {
			const Requester *o = truth.sim.requesters[j].r.get();
			may_wait = o && o->on() && !o->done() && o->request_id != request_id &&
				   (o->request().key != rq->request().key ? o->request().key < rq->request().key : o->request_id < request_id);
		}
		if (progress != w.progress || may_wait) {
			w.progress = progress;
			w.moved_at = truth.sim.world.queue.now;
		}
		bool reaches = false;
		for (const Coordinator *c : cs)
			for (int x = 0; x < truth.layout.N && !reaches; x++)
				reaches = x != c->node && truth.net.reachable(c->id, x);
		if (whole && (w.broken_since || !w.whole_since))
			w.whole_since = truth.sim.world.queue.now;
		if (whole)
			w.broken_since = 0;
		else if (!w.broken_since)
			w.broken_since = truth.sim.world.queue.now;
		// a shard it is short of coming to a node: the time runs from when the last read of it ends, its load's, or of a
		// pull, a range's write (a pull that stops, or fails and is tried again, lets it run meanwhile)
		for (int x = 0; x < truth.layout.N && !whole; x++) {
			const SimulatedCluster::SimulatedNode &k = truth.nodes[x];
			if (!truth.sim.running(x))
				continue;
			if (k.compute.loading && fp.to[k.compute.shard] != last)
				w.assigning = truth.sim.world.queue.now;
			else if (k.store.written_shard >= 0 && fp.to[k.store.written_shard] != last)
				w.assigning = std::max(w.assigning, k.store.written_at);
		}
		const uint64_t since = std::max({ w.broken_since, truth.sim.last_fault, w.assigning });	// broken, and the run as it is
		if (!whole && reaches && truth.sim.world.queue.now - since >= tm.broken && !w.told) {
			std::string short_of;
			for (int q = 0; q < truth.layout.S; q++)
				if (fp.to[q] != last)
					short_of += " " + std::to_string(q) + ":" + std::to_string(fp.from[q]) + "->" + std::to_string(fp.to[q]);
			stalls.push_back(std::format("at {:.3f} request {}: its chain broken for {:.0f} s (the simulation's oracle), no recomputation;{}",
				 truth.sim.world.queue.now / 1e9, request_id, (truth.sim.world.queue.now - since) / 1e9, short_of));
			truth.sim.world.note(stalls.back());
			w.told = true;
		}
		if (whole && progress < last && truth.sim.world.queue.now - std::max(w.moved_at, w.whole_since) >= tm.can_progress && truth.sim.world.queue.now - truth.sim.last_fault >= tm.can_progress &&
		    !w.told) {
			stalls.push_back(std::format("at {:.3f} request {}: its chain whole (the simulation's oracle), no progress for {:.0f} s",
				 truth.sim.world.queue.now / 1e9, request_id, (truth.sim.world.queue.now - std::max(w.moved_at, w.whole_since)) / 1e9));
			truth.sim.world.note(stalls.back());
			w.told = true;
		}
	}
}

}	// namespace simulator
