// The oracle's checks at a run's end (oracle.h), and where a run that did not finish waits.
#include <algorithm>
#include <cstdio>
#include <format>

#include "simulator/oracle/oracle.h"

using namespace protocol;

namespace simulator {

std::vector<std::string> Oracle::verify() const
{
	std::vector<std::string> bad;
	for (size_t i = 0; i < truth.sim.world.wrong.size() && i < 5; i++)
		bad.push_back(truth.sim.world.wrong[i]);
	if (truth.sim.world.wrong.size() > 5)
		bad.push_back("... " + std::to_string(truth.sim.world.wrong.size()) + " lines logged WRONG");
	for (const std::string &p : problems)
		bad.push_back(p);
	// AtMostOneRecomputeAfterLastFault
	for (size_t i = 0; i < again.size() && i < 5; i++) {
		bad.push_back(std::format("request {}: recomputed again at {:.3f} (attempt {}), the last fault at {:.3f}", again[i].request_id,
			 again[i].t / 1e9, again[i].attempt, again[i].fault / 1e9));
	}
	if (again.size() > 5)
		bad.push_back("... " + std::to_string(again.size()) + " recomputations again");
	// every node's invariants, after each event (SimulatedCluster::after_event)
	for (size_t i = 0; i < truth.sim.broken.size() && i < 5; i++)
		bad.push_back(truth.sim.broken[i]);
	if (truth.sim.n_broken > 5)
		bad.push_back("... " + std::to_string(truth.sim.n_broken) + " invariants broken");
	// every request: its requester has all its tokens, the reference's; every coordinator's are the reference's
	auto same = [&](uint32_t k, const std::vector<int32_t> &out, const char *whose, int e) {
		const std::vector<int32_t> &ref = truth.refs.at(k).tokens;
		for (size_t t = 0; t < out.size(); t++)
			if (t >= ref.size() || out[t] != ref[t]) {
				bad.push_back(std::format("request {}: {} {}'s token {} is {}, the reference's is {}", k, whose, e, t, out[t],
					 t < ref.size() ? ref[t] : -1));
				return;
			}
	};
	for (const auto &[k, ref] : truth.refs) {
		const Requester *q = truth.sim.requester_of(k);
		if (!q || !q->on()) {
			bad.push_back("request " + std::to_string(k) + ": no requester started");
			continue;
		}
		if (!q->done()) {
			bad.push_back(std::format("request {}: {} of {} tokens", k, q->tokens().out().size(), ref.n_gen));
		}
		same(k, q->tokens().out(), "requester", q->id);
		for (const Coordinator *c : truth.sim.coordinators_of(k))
			same(k, c->tokens().out(), "coordinator", c->id);
	}
	// every shard has a ready node
	std::vector<int> on(truth.layout.S, 0);
	for (int n = 0; n < truth.layout.N; n++)
		if (truth.sim.takes_part(n) && truth.nodes[n].machine.device->node.assignment().ready())
			on[truth.nodes[n].machine.device->node.assignment().shard()]++;
	for (int q = 0; q < truth.layout.S; q++)
		if (!on[q])
			bad.push_back("shard " + std::to_string(q) + ": no ready node");
	// no recomputation that was not needed; no assignment that took a shard's last KV cache that can progress away
	for (const Verdict &v : verdicts)
		if (v.why == "should not") {
			bad.push_back(std::format("at {:.3f} coordinator {} started request {} over for shard {}, whose nodes could progress",
				 v.t / 1e9, v.coordinator, v.request_id, v.shard));
		}
	for (const std::string &d : disagree)
		bad.push_back("the oracles disagree: " + d);
	for (const std::string &d : truth.sim.mem_over)
		bad.push_back(d);
	for (const std::string &d : stalls)
		bad.push_back(d);
	for (const HarmfulAssignment &m : moved)
		if (!m.just) {
			bad.push_back(std::format("at {:.3f} {}'s assignment of node {} took shard {}'s farthest KV cache that can progress of request {} ({})",
				 m.t / 1e9, m.by, m.node, m.from, m.request_id,
				 m.gap < 0 ? "none that can progress is left" : (std::to_string(m.gap) + " steps ahead of the best left").c_str()));
		}
	const size_t behind = ends(bad, truth.times().can_progress);
	if (behind > 8)
		bad.push_back("... " + std::to_string(behind) + " nodes not where their shard's best is");
	// no node has a record of another of an earlier life of it (its storage wiped since: its records would not be
	// taken): newer than its own, or of its version and not the same (another shard or readiness, or told more times
	// than it has told it); and a node learns its incarnation from others only after a wipe
	for (int y = 0, k = 0; y < truth.layout.N && k < 8; y++)
		for (int x = 0; x < truth.layout.N && k < 8; x++) {
			if (x == y || !truth.sim.running(x) || !truth.sim.running(y) || !truth.nodes[x].machine.device || !truth.nodes[y].machine.device)
				continue;
			const DirectoryEntry &e = truth.nodes[y].machine.device->node.directory()[x];
			const Node &p = truth.nodes[x].machine.device->node;
			if (e.version > p.assignment().version() ||
			    (e.version == p.assignment().version() && (e.shard != p.assignment().shard() || e.ready != p.assignment().ready() ||
								       e.counter > p.own_record().counter()))) {
				bad.push_back(std::format("node {} has a record of node {} of an earlier life ({:x}, told {} times; its own {:x}, {})",
					 y, x, e.version, e.counter, p.assignment().version(), p.own_record().counter()));
				k++;
			}
		}
	if (truth.sim.world.incarnations_learnt && !truth.sim.storages_wiped)
		bad.push_back("a node learnt its incarnation from others, no storage having been wiped");
	return bad;
}

// Every node ready for ready_for has every request's KV cache where its shard's best is, in the request's last
// attempt, bit for bit the reference's: what is not goes in bad; the nodes behind, counted. (A request that ended with a
// shard without a KV cache that can progress is not computed again: there each node is with its shard's best.) With the
// oracle, the shard's best and whether the chain is broken are the oracle's
size_t Oracle::ends(std::vector<std::string> &bad, uint64_t ready_for) const
{
	size_t behind = 0;
	for (const auto &[k, ref] : truth.refs) {
		const uint64_t attempt = truth.greatest_attempt(k);
		const int32_t last = ref.last();
		std::map<int, int32_t> best;
		for (int n = 0; n < truth.layout.N; n++)
			if (const NodeRequest *c = truth.sim.takes_part(n) ? truth.kv_cache_that_can_progress(n, k, attempt) : nullptr) {
				auto [b, fresh] = best.try_emplace(truth.nodes[n].machine.device->node.assignment().shard(), c->kv_cache().done());
				b->second = std::max(b->second, c->kv_cache().done());
			}
		bool broken = (int)best.size() < truth.layout.S;
		if (oracle) {	// the simulation's own oracle in place of the protocols' word
			const GroundTruth::ChainReach fp = truth.fixed_point(k, attempt);
			best.clear();
			broken = false;
			for (int q = 0; q < truth.layout.S; q++) {
				broken = broken || fp.to[q] != last;
				if (fp.from[q] >= -1)
					best[q] = fp.from[q];
			}
		}
		for (int n = 0; n < truth.layout.N; n++) {
			const SimulatedCluster::SimulatedNode &nd = truth.nodes[n];
			if (!truth.sim.takes_part(n) || !nd.machine.device->node.assignment().ready() || truth.sim.world.queue.now - nd.machine.t_ready < ready_for ||
			    !best.count(nd.machine.device->node.assignment().shard()))
				continue;
			auto it = nd.machine.device->node.requests().find(k);
			const RequestDelivery *d = it == nd.machine.device->node.requests().end() ? nullptr : &it->second;
			const NodeRequest *c = d ? &d->request : nullptr;
			// without that feature, one without a KV cache, or whose KV cache cannot progress, waits for the next attempt
			if (!truth.set.kv_cache_transfer && (!c || !c->kv_cache().held() || c->wait().lost()))
				continue;
			if (c && c->over())	// let go, a coordinator having every token (--done-at-once)
				continue;
			const int32_t want = broken ? best[nd.machine.device->node.assignment().shard()] : last;
			if (!c || c->attempt() != attempt || !c->kv_cache().held() || c->kv_cache().done() != want) {
				if (behind++ < 8) {
					if (c)	// what it waits for, and who said what: a node left behind is one that
						// neither went on nor found its lost value
						bad.push_back(std::format("node {} (shard {}): request {} not at attempt {} step {} but at {}", n,
							 nd.machine.device->node.assignment().shard(), k, attempt_count(attempt), want, protocol::describe_wait(*d)));
					else
						bad.push_back(std::format("node {} (shard {}): has not heard of request {}", n, nd.machine.device->node.assignment().shard(), k));
				}
				continue;
			}
			if (want < 0)
				continue;
			auto kv = nd.compute.kv_caches.find(k);
			if (kv == nd.compute.kv_caches.end() || kv->second.hash != ref.kv_cache_hash[want][nd.machine.device->node.assignment().shard()]) {
				bad.push_back(std::format("node {} (shard {}): request {}: its KV cache at step {} is not the reference's", n,
					 nd.machine.device->node.assignment().shard(), k, want));
			}
		}
	}
	return behind;
}

// Nothing left that would change the checks: no node computes or loads, every ready node is where its shard's best is
bool Oracle::settled() const
{
	for (int n = 0; n < truth.layout.N; n++) {
		const FakeCompute &c = truth.nodes[n].compute;
		if (truth.sim.alive(n) && (c.loading || c.busy || !c.steps.empty() || !c.heads.empty() || !c.copies.empty()))
			return false;
	}
	std::vector<std::string> bad;
	return ends(bad, 0) == 0 && bad.empty();
}

// Every node that runs and that a coordinator with every token of a request reaches (its polls say so) has let
// the request go: nothing of it kept but its tokens, on the protocol's side or the compute's
std::vector<std::string> Oracle::let_go() const
{
	std::vector<std::string> bad;
	for (int n = 0; n < truth.layout.N; n++) {
		const SimulatedCluster::SimulatedNode &nd = truth.nodes[n];
		if (!truth.sim.running(n) || !nd.machine.device)
			continue;
		for (const auto &[k, d] : nd.machine.device->node.requests()) {
			const NodeRequest &c = d.request;
			const char *what = nullptr;
			bool told = false;
			for (const Coordinator *cl : truth.sim.coordinators_of(k))
				told = told || (cl->done() && truth.net.reach(cl->id, n));
			if (!c.over()) {
				if (told)
					what = "not let go";
			} else if (c.kv_cache().held() || c.computing().on())
				what = "let go, a KV cache still held";
			else if (c.values().size() != 0)
				what = "let go, values still kept";
			else if (nd.machine.device->node.checkpoints().of(k))
				what = "let go, checkpoints still kept";
			else if (nd.compute.kv_caches.count(k) || nd.compute.steps.count(k))
				what = "let go, the compute side still has it";
			if (what && bad.size() < 8) {
				bad.push_back(std::format("node {}: request {} {} after a coordinator had every token", n, k, what));
			}
		}
	}
	return bad;
}

static const char *kind_name(uint8_t k)
{
	switch (k) {
	case v_token: return "Y";
	case v_hidden: return "H";
	case v_partial: return "A";
	case v_sum: return "S";
	case v_request: return "request";
	default: return "?";
	}
}

// by request and stage: how far its nodes are and what they wait for
std::vector<std::string> Oracle::waiting(size_t most) const
{
	std::vector<std::string> out;
	for (const auto &[k, ref] : truth.refs) {
		for (int g = 0; g < truth.layout.G && out.size() < most; g++) {
			int32_t lo = INT32_MAX, hi = INT32_MIN;
			int nodes_ = 0, nostate = 0, lost = 0, computing = 0;
			std::map<std::string, int> blocks;
			for (int n = 0; n < truth.layout.N; n++) {
				const SimulatedCluster::SimulatedNode &nd = truth.nodes[n];
				if (!truth.sim.alive(n) || !nd.machine.device->node.assignment().ready() || truth.layout.stage(nd.machine.device->node.assignment().shard()) != g)
					continue;
				nodes_++;
				const NodeRequest *held = nd.machine.device->node.request(k);
				if (!held || !held->kv_cache().held()) {
					nostate++;
					continue;
				}
				const NodeRequest &c = *held;
				lo = std::min(lo, c.kv_cache().done());
				hi = std::max(hi, c.kv_cache().done());
				lost += c.wait().lost();
				computing += c.computing().on();
				if (!c.wait().values().empty()) {
					const ValueName &b = c.wait().values()[0];
					blocks[std::format("{}({},{},{})", kind_name(b.kind), b.at, b.allreduce, b.step)]++;
				}
			}
			std::string bl;
			for (const auto &[name, cnt] : blocks)
				if (bl.size() < 120)
					bl += " " + name + "x" + std::to_string(cnt);
			out.push_back(std::format("request {} stage {}: {} nodes, steps {}..{}, {} computing, {} without a KV cache, {} cannot progress; wait for:{}",
				 k, g, nodes_, lo == INT32_MAX ? -1 : lo, hi == INT32_MIN ? -1 : hi, computing, nostate, lost, bl));
			// each node waiting: what it waits for first, and what the nodes asked answered of it (by PullReply: none,
			// not yet, passed, no hope, has, in flight)
			static const char *replies[] = { "none", "not-yet", "passed", "no-hope", "has", "in-flight" };
			for (int n = 0; n < truth.layout.N && out.size() < most; n++) {
				const SimulatedCluster::SimulatedNode &nd = truth.nodes[n];
				if (!truth.sim.alive(n) || !nd.machine.device->node.assignment().ready() || truth.layout.stage(nd.machine.device->node.assignment().shard()) != g)
					continue;
				const NodeRequest *held = nd.machine.device->node.request(k);
				if (!held || !held->kv_cache().held() || held->wait().values().empty())
					continue;
				const ValueName &b = held->wait().values()[0];
				std::string said;
				if (const MissingValue *m = held->heard.answers.missing(b))
					for (const auto &[x, a] : m->answers)
						said += std::format(" {}:{}", x, replies[(int)a]);
				out.push_back(std::format("  node {} (shard {}, attempt {}, step {}{}): {}({},{},{}){} answered:{}", n,
					 nd.machine.device->node.assignment().shard(), attempt_count(held->attempt()), held->kv_cache().done(),
					 held->computing().on() ? ", computing" : "", kind_name(b.kind), b.at, b.allreduce, b.step,
					 b.slice ? std::format(" slice {}", b.slice - 1) : "", said.empty() ? " none yet" : said));
			}
		}
	}
	return out;
}

// at the end: the shards on which no node has a KV cache that can progress of a request in its last attempt
std::vector<int> Oracle::ended_broken() const
{
	std::vector<int> out;
	for (const auto &[k, ref] : truth.refs) {
		const uint64_t top = truth.greatest_attempt(k);
		std::vector<bool> ok(truth.layout.S, false);
		for (int n = 0; n < truth.layout.N; n++)
			if (truth.kv_cache_that_can_progress(n, k, top))
				ok[truth.nodes[n].machine.device->node.assignment().shard()] = true;
		for (int q = 0; q < truth.layout.S; q++)
			if (!ok[q])
				out.push_back(q);
	}
	return out;
}

}	// namespace simulator
