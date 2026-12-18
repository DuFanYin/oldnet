// The judge's checks at a run's end (judge.h), and where a run that did not finish waits.
#include <algorithm>
#include <cstdio>

#include "simulator/judge/judge.h"

using namespace base;
using namespace protocol;

namespace simulator {

std::vector<std::string> Judge::verify() const
{
	std::vector<std::string> bad;
	char buf[900];
	for (size_t i = 0; i < sim.wrong.size() && i < 5; i++)
		bad.push_back(sim.wrong[i]);
	if (sim.wrong.size() > 5)
		bad.push_back("... " + std::to_string(sim.wrong.size()) + " lines logged WRONG");
	for (const std::string &p : problems)
		bad.push_back(p);
	// AtMostOneRecomputeAfterLastFault
	for (size_t i = 0; i < again.size() && i < 5; i++) {
		snprintf(buf, sizeof(buf), "request %u: recomputed again at %.3f (attempt %llu), the last fault at %.3f", again[i].req_id,
			 again[i].t / 1e9, (unsigned long long)again[i].attempt, again[i].fault / 1e9);
		bad.push_back(buf);
	}
	if (again.size() > 5)
		bad.push_back("... " + std::to_string(again.size()) + " recomputations again");
	// every node's invariants, after each event (World::after_event)
	for (size_t i = 0; i < sim.broken.size() && i < 5; i++)
		bad.push_back(sim.broken[i]);
	if (sim.n_broken > 5)
		bad.push_back("... " + std::to_string(sim.n_broken) + " invariants broken");
	// every request: its requester has all its tokens, the reference's; every client's are the reference's
	std::map<uint32_t, uint64_t> attempt;
	auto same = [&](uint32_t k, const std::vector<int32_t> &out, const char *whose, int e) {
		const std::vector<int32_t> &ref = refs.at(k).tokens;
		for (size_t t = 0; t < out.size(); t++)
			if (t >= ref.size() || out[t] != ref[t]) {
				snprintf(buf, sizeof(buf), "request %u: %s %d's token %zu is %d, the reference's is %d", k, whose, e, t, out[t],
					 t < ref.size() ? ref[t] : -1);
				bad.push_back(buf);
				return;
			}
	};
	for (const auto &[k, ref] : refs) {
		attempt[k] = top_attempt(k);
		const Requester *q = sim.requester_of(k);
		if (!q || !q->on()) {
			bad.push_back("request " + std::to_string(k) + ": no requester started");
			continue;
		}
		if (!q->done()) {
			snprintf(buf, sizeof(buf), "request %u: %zu of %d tokens", k, q->tokens().out().size(), ref.n_gen);
			bad.push_back(buf);
		}
		same(k, q->tokens().out(), "requester", q->id);
		for (const Client *c : sim.clients_of(k))
			same(k, c->tokens().out(), "client", c->id);
	}
	// every shard has a ready node
	std::vector<int> on(lay.S, 0);
	for (int n = 0; n < lay.N; n++)
		if (sim.takes_part(n) && nodes[n].protocol->membership().ready())
			on[nodes[n].protocol->membership().shard()]++;
	for (int q = 0; q < lay.S; q++)
		if (!on[q])
			bad.push_back("shard " + std::to_string(q) + ": no ready node");
	// no recomputation that was not needed; no assignment that took a shard's last usable state away
	for (const Verdict &v : verdicts)
		if (v.why == "should not") {
			snprintf(buf, sizeof(buf), "at %.3f client %d started request %u over for shard %d, whose nodes could go on",
				 v.t / 1e9, v.client, v.req_id, v.shard);
			bad.push_back(buf);
		}
	for (const std::string &d : disagree)
		bad.push_back("the judges disagree: " + d);
	for (const std::string &d : sim.mem_over)
		bad.push_back(d);
	for (const std::string &d : stalls)
		bad.push_back(d);
	for (const HarmfulAssignment &m : moved)
		if (!m.just) {
			snprintf(buf, sizeof(buf), "at %.3f %d's assignment of node %d took shard %d's farthest usable state of request %u (%s)",
				 m.t / 1e9, m.by, m.node, m.from, m.req_id,
				 m.gap < 0 ? "no usable one is left" : (std::to_string(m.gap) + " steps ahead of the best left").c_str());
			bad.push_back(buf);
		}
	// Every node ready for a while has every request's state where its shard's best is, in the
	// request's last attempt: at the end, bit for bit the reference's. (A request that ended
	// with a shard without a usable state is not computed again: there each node is with its shard's
	// best.) With the judge, the shard's best and whether the chain is broken are the judge's. A while:
	// the judge's time for a chain that can go on (a node just ready hears of the request, gets its
	// state and computes the steps since)
	const uint64_t ready_for = times().go_on;
	size_t behind = 0;
	for (const auto &[k, ref] : refs) {
		const int32_t last = ref.last();
		std::map<int, int32_t> best;
		for (int n = 0; n < lay.N; n++)
			if (const NodeRequest *c = sim.takes_part(n) ? usable_state(n, k, attempt[k]) : nullptr) {
				auto [b, fresh] = best.try_emplace(nodes[n].protocol->membership().shard(), c->state.done());
				b->second = std::max(b->second, c->state.done());
			}
		bool broken = (int)best.size() < lay.S;
		if (judge) {	// the simulation's own judge in place of the protocols' word
			const ChainReach fp = fixed_point(k, attempt[k]);
			best.clear();
			broken = false;
			for (int q = 0; q < lay.S; q++) {
				broken = broken || fp.to[q] != last;
				if (fp.from[q] >= -1)
					best[q] = fp.from[q];
			}
		}
		for (int n = 0; n < lay.N; n++) {
			const World::WorldNode &nd = nodes[n];
			if (!sim.takes_part(n) || !nd.protocol->membership().ready() || sim.now - nd.t_ready < ready_for ||
			    !best.count(nd.protocol->membership().shard()))
				continue;
			auto it = nd.protocol->requests().find(k);
			const NodeRequest *c = it == nd.protocol->requests().end() ? nullptr : &it->second;
			// without that feature, one without a state, or whose state cannot go on, waits for the next attempt
			if (!set.state_transfer && (!c || !c->state.held() || c->wait.stuck()))
				continue;
			if (c && c->over)	// let go, a client having every token (--done-at-once)
				continue;
			const int32_t want = broken ? best[nd.protocol->membership().shard()] : last;
			if (!c || c->attempt != attempt[k] || !c->state.held() || c->state.done() != want) {
				if (behind++ < 8) {
					if (c)	// what it waits for, and who said what: a node left behind is one that
						// neither went on nor found its dead end
						snprintf(buf, sizeof(buf), "node %d (shard %d): request %u not at attempt %llu step %d but at %s", n,
							 nd.protocol->membership().shard(), k, (unsigned long long)attempt_count(attempt[k]), want,
							 nd.protocol->describe_wait(*c).c_str());
					else
						snprintf(buf, sizeof(buf), "node %d (shard %d): has not heard of request %u", n, nd.protocol->membership().shard(), k);
					bad.push_back(buf);
				}
				continue;
			}
			if (want < 0)
				continue;
			auto st = nd.compute.states.find(k);
			if (st == nd.compute.states.end() || st->second.hash != ref.state[want][nd.protocol->membership().shard()]) {
				snprintf(buf, sizeof(buf), "node %d (shard %d): request %u: its state at step %d is not the reference's", n,
					 nd.protocol->membership().shard(), k, want);
				bad.push_back(buf);
			}
		}
	}
	if (behind > 8)
		bad.push_back("... " + std::to_string(behind) + " nodes not where their shard's best is");
	return bad;
}

// Every node that runs and that a client with every token of a request reaches (its polls say so) has let
// the request go: nothing of it kept but its tokens, on the protocol's side or the compute's
std::vector<std::string> Judge::let_go() const
{
	std::vector<std::string> bad;
	char buf[200];
	for (int n = 0; n < lay.N; n++) {
		const World::WorldNode &nd = nodes[n];
		if (!sim.running(n) || !nd.protocol)
			continue;
		for (const auto &[k, c] : nd.protocol->requests()) {
			const char *what = nullptr;
			bool told = false;
			for (const Client *cl : sim.clients_of(k))
				told = told || (cl->done() && net.reach(cl->id, n));
			if (!c.over) {
				if (told)
					what = "not let go";
			} else if (c.state.held() || c.computing.on())
				what = "let go, a state still held";
			else if (c.kept.size() != 0)
				what = "let go, values still kept";
			else if (nd.protocol->checkpoints().of(k))
				what = "let go, checkpoints still kept";
			else if (nd.compute.states.count(k) || nd.compute.steps.count(k))
				what = "let go, the compute side still has it";
			if (what && bad.size() < 8) {
				snprintf(buf, sizeof(buf), "node %d: request %u %s after a client had every token", n, k, what);
				bad.push_back(buf);
			}
		}
	}
	return bad;
}

static const char *kind_name(uint8_t k)
{
	switch (k) {
	case V_TOKEN: return "Y";
	case V_HIDDEN: return "H";
	case V_PARTIAL: return "A";
	case V_SUM: return "S";
	case V_REQ: return "request";
	default: return "?";
	}
}

// by request and stage: how far its nodes are and what they wait for
std::vector<std::string> Judge::waiting(size_t most) const
{
	std::vector<std::string> out;
	char buf[300];
	for (const auto &[k, ref] : refs) {
		for (int g = 0; g < lay.G && out.size() < most; g++) {
			int32_t lo = INT32_MAX, hi = INT32_MIN;
			int nodes_ = 0, nostate = 0, stuck = 0, computing = 0;
			std::map<std::string, int> blocks;
			for (int n = 0; n < lay.N; n++) {
				const World::WorldNode &nd = nodes[n];
				if (!sim.alive(n) || !nd.protocol->membership().ready() || lay.stage(nd.protocol->membership().shard()) != g)
					continue;
				nodes_++;
				auto it = nd.protocol->requests().find(k);
				if (it == nd.protocol->requests().end() || !it->second.state.held()) {
					nostate++;
					continue;
				}
				const NodeRequest &c = it->second;
				lo = std::min(lo, c.state.done());
				hi = std::max(hi, c.state.done());
				stuck += c.wait.stuck();
				computing += c.computing.on();
				if (!c.wait.values().empty()) {
					const ValueName &b = c.wait.values()[0];
					snprintf(buf, sizeof(buf), "%s(%d,%d,%d)", kind_name(b.kind), b.at, (int)b.allreduce, b.step);
					blocks[buf]++;
				}
			}
			std::string bl;
			for (const auto &[name, cnt] : blocks)
				if (bl.size() < 120)
					bl += " " + name + "x" + std::to_string(cnt);
			snprintf(buf, sizeof(buf), "request %u stage %d: %d nodes, steps %d..%d, %d computing, %d without state, %d cannot go on; wait for:%s",
				 k, g, nodes_, lo == INT32_MAX ? -1 : lo, hi == INT32_MIN ? -1 : hi, computing, nostate, stuck, bl.c_str());
			out.push_back(buf);
		}
	}
	return out;
}

// at the end: the shards on which no node has a usable state of a request in its last attempt
std::vector<int> Judge::ended_broken() const
{
	std::vector<int> out;
	for (const auto &[k, ref] : refs) {
		const uint64_t top = top_attempt(k);
		std::vector<bool> ok(lay.S, false);
		for (int n = 0; n < lay.N; n++)
			if (usable_state(n, k, top))
				ok[nodes[n].protocol->membership().shard()] = true;
		for (int q = 0; q < lay.S; q++)
			if (!ok[q])
				out.push_back(q);
	}
	return out;
}

}	// namespace simulator
