// The judge as the run goes (judge.h): each recomputation's verdict, each assignment that takes a shard's farthest
// usable state away, and every second, a chain broken without a recomputation or whole without progress.
#include "simulator/judge/judge.h"

#include <algorithm>
#include <cstdio>
#include <set>

using namespace base;
using namespace protocol;

namespace simulator {

Judge::Judge(const World &sim, bool judge_, std::function<std::unique_ptr<World>()> rebuild_)
	: Facts(sim), judge(judge_), rebuild(std::move(rebuild_))
{
}

// Of each node a client of the request takes for gone, when it took it so: gone_ms after it last heard of it (from the
// node's neighbours too), or after it began; with two clients, when the later began
uint64_t Judge::fault_of(uint32_t req_id)
{
	uint64_t &j = judged[req_id];
	const std::vector<const Client *> cs = sim.clients_of(req_id);
	for (const Client *c : cs) {
		if (cs.size() > 1)
			j = std::max(j, c->started());
		const NodeView &v = c->nodes();
		for (int n = 0; n < lay.N; n++)
			if (v.gone(n, sim.now))
				j = std::max(j, std::max({ v.contact(n).heard, set.ask_neighbours ? v.heard_by_neighbours(n) : 0, v.since() }) +
							ms_ns(set.gone_ms));
	}
	return std::max(sim.last_fault, j);
}

void Judge::recomputing(const Client &c, const std::vector<int> &shards, int k, uint64_t attempt)
{
	const uint32_t req_id = c.req_id;
	if (!begun[req_id].insert(attempt).second)
		return;		// another client began it: the same recomputation
	const uint64_t fault = fault_of(req_id);
	auto &[since, count] = since_fault[req_id];
	if (fault > since) {
		since = fault;
		count = 0;
	}
	if (++count > 1) {
		again.push_back(Again{ sim.now, fault, req_id, attempt_count(attempt) });
		sim.note("the recomputation is not the first since the last fault");
	}
	if (!rebuild)
		return;
	const int endpoint = c.id;
	const int32_t last = refs.at(req_id).last();
	// who holds a usable state of the request in this attempt (Facts::held, as the judge has it); the
	// client's side: a node on the shard that it reaches, holding the state or reaching the checkpoint's holder
	const std::vector<UsableHolders> hs = held(req_id, c.attempt());
	auto reached = [&](const UsableHolders &h) { return net.reach(endpoint, h.node) && (h.from < 0 || h.from == h.node || net.reach(h.node, h.from)); };
	// Two endpoints that could not talk came to within the time the picture takes to follow (JudgeTimes::heal):
	// the node's own (it hears the record of a node it can reach again within a period, then asks again
	// after a wait), then the client's. Any such heal: whether a shard's holders can go on depends on
	// every stage of the chain.
	const uint64_t window = times().heal;
	bool reconnected = false;
	for (uint64_t t : net.heals)
		reconnected = reconnected || sim.now - t < window;
	std::unique_ptr<World> cf;
	std::vector<UsableHolders> went;	// what is held there (Facts::held)
	ChainReach fp;
	if (judge) {
		fp = fixed_point(req_id, c.attempt());
		// the judge's fixed point has the request finish in this attempt: what it needs is there (the information
		// the recomputation throws away), whatever the client could tell of it
		bool finish = true;
		for (int q = 0; q < lay.S; q++)
			if (lay.last_stage(q))
				finish = finish && fp.to[q] == last;
		if (finish)
			verdicts.push_back(Verdict{ sim.now, endpoint, req_id, attempt_count(attempt), -1, "information there" });
	}
	for (int q : shards) {
		// the farthest usable state on the client's side (-1 at least), and anywhere: farther on a node the client
		// does not reach, the holders it goes by are on the other side (in an attempt from -1 every node of the shard
		// holds the empty state, the client's side too)
		bool have = false, reach = false;
		int32_t d0 = -1, far = -1;
		for (const UsableHolders &h : hs)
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
			why = "no holder";
		else if (!reach || d0 < far)
			why = "holders on the other side";
		else {
			if (!cf) {	// this run again, to this moment and the judge's time for a chain that can go on
				cf = rebuild();
				cf->stop_at = k;
				cf->expect_hash = sim.hash;
				cf->run_until(sim.now + times().go_on);
				if (!cf->replayed) {
					char buf[160];
					snprintf(buf, sizeof(buf), "at %.3f the counterfactual of recomputation %d is not this run again (%s)", sim.now / 1e9, k,
						 cf->frozen ? "other events before it" : "it never came to it");
					problems.push_back(buf);
				}
				went = Facts(*cf).held(req_id, c.attempt());
			}
			// prompts_at_once: a request still waiting its turn at stage 0 does not move however its holders
			// stand; a holder whose state can go on goes on when its turn comes
			bool queued = false;
			for (int x = 0; x < lay.N && !queued; x++) {
				if (!cf->alive(x) || !cf->nodes[x].protocol->membership().ready() || !lay.first_stage(cf->nodes[x].protocol->membership().shard()))
					continue;
				const Node &k = *cf->nodes[x].protocol;
				auto it = k.requests().find(req_id);
				queued = it != k.requests().end() && it->second.attempt == c.attempt() && k.admission().waits(it->second) && !k.admission().admitted(it->second);
			}
			// a node on the shard that the client reaches got beyond that state (or holds the last), or can when
			// its turn comes
			bool went_on = false;
			for (const UsableHolders &h : went) {
				if (h.shard != q || (h.kind != UsableHolders::MEMORY && h.kind != UsableHolders::EMPTY) || !net.reach(endpoint, h.node))
					continue;
				const Node &k = *cf->nodes[h.node].protocol;
				auto it = k.requests().find(req_id);
				const bool stuck = it != k.requests().end() && it->second.attempt == c.attempt() && it->second.wait.stuck();
				went_on = went_on || h.step > d0 || h.step == last || (queued && !stuck);
			}
			why = !went_on ? "holders cannot go on" : reconnected ? "just reconnected" : "should not";
		}
		verdicts.push_back(Verdict{ sim.now, endpoint, req_id, attempt_count(attempt), q, why });
		// the simulation's own judge, where the counterfactual judged whether the holders could go on, and
		// where nobody holds a usable state: whether a node on the shard gets beyond the farthest state held
		if (judge && why != "holders on the other side") {
			const bool can = fp.to[q] > fp.best[q] || fp.to[q] == last;
			const bool cf_can = why == "should not" || why == "just reconnected";
			if (can != cf_can) {
				char buf[200];
				snprintf(buf, sizeof(buf), "at %.3f request %u shard %d: the judge says %s (step %d held, to %d), the counterfactual \"%s\"",
					 sim.now / 1e9, req_id, q, can ? "it can go on" : "it cannot", fp.best[q], fp.to[q], why.c_str());
				disagree.push_back(buf);
				sim.note(buf);
			}
		}
		sim.note("the recomputation, shard " + std::to_string(q) + ": " + why);
	}
}

void Judge::assigning(int node, const Msg *assign)
{
	last_of.clear();
	if (assign)
		before_assign(node, *assign, last_of);
}

void Judge::assigned(int node, int was_on, int by)
{
	after_assign(node, was_on, by, last_of);
}

// The requests of which `node` alone has its shard's farthest usable state (in the request's
// top attempt), each with how many steps behind it the best usable state left on the shard is (-1: none
// is left). A state farther on is all that one less far could become; a state less far may be one
// that cannot go on and has not found it out yet.
void Judge::before_assign(int node, const Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const
{
	const Node &me = *nodes[node].protocol;
	AssignMsg a;
	decode(m, a);
	if (a.shard == me.membership().shard())
		return;
	for (const auto &[k, c] : me.requests()) {
		uint64_t top = 0;
		for (int x = 0; x < lay.N; x++)
			if (sim.alive(x)) {
				auto it = nodes[x].protocol->requests().find(k);
				if (it != nodes[x].protocol->requests().end())
					top = std::max(top, it->second.attempt);
			}
		if (!usable_state(node, k, top))
			continue;
		bool other = false;
		int gap = -1;
		for (int x = 0; x < lay.N; x++)
			if (x != node && sim.alive(x) && nodes[x].protocol->membership().shard() == me.membership().shard() && usable_state(x, k, top)) {
				const int32_t d = nodes[x].protocol->requests().at(k).state.done();
				other = other || d >= c.state.done();
				gap = gap < 0 ? c.state.done() - d : std::min(gap, (int)(c.state.done() - d));
			}
		if (!other)
			last_of.push_back({ k, gap });
	}
}

// It took the assignment. "Just": the assigner's picture of another node of the shard (by the
// shard it was on, a dead one by the shard it died on) was only just out of date (JudgeTimes::picture: a
// poll period and the trips): that node lost its usable state within it, or it and the assigner
// stopped talking within it and the time a node is taken for gone (it went off, was stopped or cut
// from it), or started again within it. Faults elsewhere are no excuse.
void Judge::after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of)
{
	const uint64_t w = times().picture, gone = w + ms_ns(set.gone_ms);
	for (const auto &[k, gap] : last_of) {
		bool just = false;
		for (int x = 0; x < lay.N && !just; x++) {
			if (x == node || !nodes[x].incarnation || (sim.alive(x) ? nodes[x].protocol->membership().shard() : sim.shard_at_death[x]) != was_on)
				continue;
			const uint64_t t = net.changed(by, x);
			if (t)
				just = sim.now - t <= (net.talks(by, x) ? w : gone);
			if (sim.alive(x)) {
				auto it = nodes[x].protocol->requests().find(k);
				just = just || (it != nodes[x].protocol->requests().end() && it->second.wait.unusable_since() && sim.now - it->second.wait.unusable_since() <= w);
			}
		}
		moved.push_back(HarmfulAssignment{ sim.now, node, was_on, nodes[node].protocol->membership().shard(), by, k, just, gap });
		sim.note("the assignment took shard " + std::to_string(was_on) + "'s farthest usable state of request " + std::to_string(k) +
		     (gap < 0 ? ", no usable one is left" : ", the best left is " + std::to_string(gap) + " steps behind") +
		     (just ? " (the others had only just gone)" : " (should not)"));
	}
}

// Every second (the judge's times are seconds and more: a second later says the same). A request whose
// chain the fixed point cannot take to its last step on every shard is broken: its client must recompute
// it within JudgeTimes::broken, counted from when the last fault began or ended, or a node last loaded a shard
// it is short of, unless it reaches no node.
// One whose chain is whole must go on: its progress (the farthest step of the last stage's shards)
// must move within JudgeTimes::go_on of when it moved or the chain became whole, unless a fault began or ended
// in that time, or it is at the request's last step (nothing is left to do).
void Judge::second()
{
	if (sim.frozen || sim.stop_at >= 0)
		return;
	for (const auto &[req_id, ref] : refs)	// the judgements a client makes that count as faults (again)
		fault_of(req_id);
	if (!judge)
		return;
	const JudgeTimes tm = times();
	// each request a client holds now (while none does, one is taking its role over: nothing is judged until one does)
	for (const auto &[req_id, ref] : refs) {
		const std::vector<const Client *> cs = sim.clients_of(req_id);
		const Requester *rq = sim.requester_of(req_id);
		if (cs.empty() || !rq || std::any_of(cs.begin(), cs.end(), [](const Client *c) { return c->done(); }))
			continue;
		const uint64_t attempt = top_attempt(req_id);
		const int32_t last = ref.last();
		const ChainReach fp = fixed_point(req_id, attempt);
		bool whole = true;
		int64_t progress = -1;
		for (int q = 0; q < lay.S; q++) {
			whole = whole && fp.to[q] == last;
			if (lay.last_stage(q))
				progress = std::max<int64_t>(progress, fp.from[q]);
		}
		RequestWatch &w = watch[req_id];
		if (attempt != w.attempt) {
			w = RequestWatch{};
			w.attempt = attempt;
			w.moved_at = sim.now;
		}
		// with prompts_at_once a request not yet given its first token may wait while one before it (by key,
		// then id) is unfinished; the first of them all never may, so all go on in turn
		bool may_wait = false;
		for (size_t j = 0; j < sim.requesters.size() && set.prompts_at_once > 0 && rq->tokens().out().empty() && !may_wait; j++) {
			const Requester *o = sim.requesters[j].r.get();
			may_wait = o && o->on() && !o->done() && o->req_id != req_id &&
				   (o->request().key != rq->request().key ? o->request().key < rq->request().key : o->req_id < req_id);
		}
		if (progress != w.progress || may_wait) {
			w.progress = progress;
			w.moved_at = sim.now;
		}
		bool reaches = false;
		for (const Client *c : cs)
			for (int x = 0; x < lay.N && !reaches; x++)
				reaches = x != c->node && net.reachable(c->id, x);
		char buf[200];
		if (whole && (w.broken_since || !w.whole_since))
			w.whole_since = sim.now;
		if (whole)
			w.broken_since = 0;
		else if (!w.broken_since)
			w.broken_since = sim.now;
		for (int x = 0; x < lay.N && !whole; x++)	// a shard it is short of being assigned: the time runs
			if (sim.running(x) && nodes[x].compute.loading && fp.to[nodes[x].compute.shard] != last)
				w.assigning = sim.now;		// from when the last read ends (a failed fetch is tried again)
		const uint64_t since = std::max({ w.broken_since, sim.last_fault, w.assigning });	// broken, and the run as it is
		if (!whole && reaches && sim.now - since >= tm.broken && !w.told) {
			std::string short_of;
			for (int q = 0; q < lay.S; q++)
				if (fp.to[q] != last)
					short_of += " " + std::to_string(q) + ":" + std::to_string(fp.from[q]) + "->" + std::to_string(fp.to[q]);
			snprintf(buf, sizeof(buf), "at %.3f request %u: its chain broken for %.0f s (the simulation's judge), no recomputation;%s",
				 sim.now / 1e9, req_id, (sim.now - since) / 1e9, short_of.c_str());
			stalls.push_back(buf);
			sim.note(buf);
			w.told = true;
		}
		if (whole && progress < last && sim.now - std::max(w.moved_at, w.whole_since) >= tm.go_on && sim.now - sim.last_fault >= tm.go_on &&
		    !w.told) {
			snprintf(buf, sizeof(buf), "at %.3f request %u: its chain whole (the simulation's judge), no progress for %.0f s",
				 sim.now / 1e9, req_id, (sim.now - std::max(w.moved_at, w.whole_since)) / 1e9);
			stalls.push_back(buf);
			sim.note(buf);
			w.told = true;
		}
	}
}

}	// namespace simulator
