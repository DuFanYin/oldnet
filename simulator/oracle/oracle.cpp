// The oracle (oracle.h): as the run goes, each node that leaves its shard and each attempt begun; at its end, the checks,
// and where a run that did not finish waits.
#include "simulator/oracle/oracle.h"

#include <algorithm>
#include <format>

using namespace protocol;

namespace simulator {

namespace {

// node k's lane l is told of request `request` (its number in the run)
bool lane_of(const Node &k, int l, uint32_t request)
{
	return k.told(l).admission.epoch != 0 && (uint32_t)(k.told(l).request().requester - k.layout.N) + 1 == request;
}

}	// namespace

// The last fault as coordinator c begins an attempt: the run's; each node c takes as absent, from when
// it took it so (a timeout after it first asked it since it last heard it); with two coordinators, the later's taking
// over
uint64_t Oracle::fault_of(int c) const
{
	uint64_t f = sim.last_fault;
	const Machine &m = sim.nodes[(size_t)c].machine;
	const Evidence &ev = m.node->evidence();
	const uint64_t now = m.clock();	// the node's clock, as its evidence is of
	for (const auto &[x, e] : ev.seen)
		if (sim.net.is_node(x) && ev.absent(x, now))
			f = std::max(f, m.world_time(e.asked + ev.timeout));
	if (const std::vector<int> cs = sim.coordinators(); cs.size() > 1)
		for (int x : cs)
			if (auto it = role_since.find(x); it != role_since.end())
				f = std::max(f, it->second);
	return f;
}

void Oracle::attempt_begun(int c, uint32_t request, uint32_t attempt)
{
	uint32_t &b = begun[request];
	if (attempt <= b)
		return;
	b = attempt;
	const uint64_t fault = fault_of(c);
	auto &[since, attempts] = since_fault[request];
	if (fault > since) {
		since = fault;
		attempts.clear();
	}
	attempts.insert(b);
	if (attempts.size() > 1) {
		again.push_back(Again{ sim.world.queue.now, fault, request, b });
		sim.world.note("the recomputation is not the first since the last fault");
	}
}

void Oracle::after(int n, const NodeSays &before)
{
	const SimulatedCluster::SimulatedNode &nd = sim.nodes[(size_t)n];
	const Node &k = *nd.machine.node;
	const Self &self = k.self();
	if (self.role && !before.self.role)
		role_since[n] = sim.world.queue.now;
	else if (!self.role)
		role_since.erase(n);
	if (nd.compute.kv_caches.size() > (size_t)k.lanes())
		wrong.push_back(std::format("at {:.3f} node {}: {} KV caches on its compute side", sim.world.queue.now / 1e9, n, nd.compute.kv_caches.size()));
	for (int l = 0; l < k.lanes() && (size_t)l < before.told.size(); l++) {
		const Told &t = k.told(l), &t0 = before.told[(size_t)l];
		const LaneRecord &r = k.record(l), &r0 = before.rec[(size_t)l];
		if (t.admission < t0.admission)
			wrong.push_back(std::format("at {:.3f} node {}: lane {} went back from epoch {} to {}", sim.world.queue.now / 1e9, n, l,
						    t0.admission.epoch, t.admission.epoch));
		// an attempt begun: by a coordinator, the first to begin it
		if (self.role && t0.admission.epoch != 0 && t.admission == t0.admission && t.attempt.number > t0.attempt.number)
			attempt_begun(n, sim.world.request_no(t.request()), t.attempt.number);
		// a node left its shard holding a KV cache (a coordinator keeps the one it had, until it drops it)
		if (t0.live() && r0.cache != NONE && t.admission == t0.admission && !t.done && r.attempt == r0.attempt &&
		    (self.shard != before.self.shard || (self.role && r.cache == NONE)))
			left(n, before, l);
	}
}

// Is what is left of the shard behind it (Moves), every node believed on it up (one off or stopped for less than a timeout
// is believed)
void Oracle::left(int n, const NodeSays &before, int lane)
{
	const int q = before.self.shard;
	const LaneRecord &rec = before.rec[(size_t)lane];
	const Admission &admission = before.told[(size_t)lane].admission;
	const uint64_t now = sim.world.queue.now;
	int32_t left = NONE;
	for (const SimulatedCluster::SimulatedNode &nd : sim.nodes) {
		const int m = nd.machine.id;
		if (m == n || !nd.machine.node)
			continue;
		const Node &k = *nd.machine.node;
		if (k.told(lane).admission != admission || k.self().role || k.self().shard != q)
			continue;
		if (nd.machine.power != Power::up) {
			const uint64_t gone = nd.machine.power == Power::off ? sim.deaths_at[(size_t)m] : sim.stopped_at[(size_t)m];
			if (now - gone <= ms_ns(sim.world.set.failure_timeout_ms))
				return;
			continue;
		}
		if (const LaneRecord &r = k.record(lane); r.attempt == rec.attempt && r.cache != NONE)
			left = std::max(left, r.cache);
	}
	for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
		if (nd.machine.power == Power::up && nd.machine.incarnation > 0)
			for (const auto &[c, v] : nd.store.flash)
				if (c.admission == admission && c.shard == q)
					left = std::max(left, c.step);
	if (left < rec.cache)
		moved.push_back(Move{ now, n, q, sim.world.request_no(admission.request), rec.cache, left });
}

std::vector<std::string> Oracle::verify() const
{
	std::vector<std::string> bad;
	auto some = [&](size_t count, auto line) {
		for (size_t i = 0; i < count && i < 5; i++)
			bad.push_back(line(i));
		if (count > 5)
			bad.push_back(std::format("... {} of them", count));
	};
	some(sim.world.wrong.size(), [&](size_t i) { return sim.world.wrong[i]; });
	some(wrong.size(), [&](size_t i) { return wrong[i]; });
	some(again.size(), [&](size_t i) {
		return std::format("request {}: recomputed again at {:.3f} (attempt {}), the last fault at {:.3f}", again[i].request, again[i].t / 1e9,
				   again[i].attempt, again[i].fault / 1e9);
	});
	some(moved.size(), [&](size_t i) {
		const Move &m = moved[i];
		return std::format("at {:.3f} node {} left shard {} with request {}'s KV cache after step {}, the farthest left after step {}",
				   m.t / 1e9, m.node, m.from, m.request, m.cache, m.left);
	});
	// every request: its requester has all its tokens, the reference's; so has every node of those it has
	for (const auto &[k, ref] : sim.world.refs) {
		const Requester *q = sim.requester_of(k);
		if (!q || !q->on()) {
			bad.push_back(std::format("request {}: no requester started", k));
			continue;
		}
		if (!q->done())
			bad.push_back(std::format("request {}: no progress to its end: {} of {} tokens", k, q->tokens().out().size(), ref.n_gen));
		const std::vector<int32_t> &out = q->tokens().out();
		for (size_t i = 0; i < out.size(); i++)
			if (i >= ref.tokens.size() || out[i] != ref.tokens[i]) {
				bad.push_back(std::format("request {}: the requester's token {} is {}, the reference's {}", k, i, out[i],
							  i < ref.tokens.size() ? ref.tokens[i] : -1));
				break;
			}
		for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
			for (int l = 0; nd.machine.node && l < nd.machine.node->lanes(); l++)
				for (const auto &[step, token] : lane_of(*nd.machine.node, l, k) ? nd.machine.node->tokens(l) : std::map<int32_t, int32_t>{}) {
					const int32_t i = step - (ref.steps.M() - 1);
					if (i < 0 || i >= (int32_t)ref.tokens.size() || ref.tokens[(size_t)i] != token) {
						bad.push_back(std::format("request {}: node {}'s token of step {} is {}, the reference's {}", k, nd.machine.id, step,
									  token, i >= 0 && i < (int32_t)ref.tokens.size() ? ref.tokens[(size_t)i] : -1));
						break;
					}
				}
	}
	for (const std::string &d : sim.mem_over)
		bad.push_back(d);
	return bad;
}

// NothingLeft: every node that takes part keeps nothing of a request done: not its run, not its KV cache, not its
// checkpoints
std::vector<std::string> Oracle::let_go() const
{
	std::vector<std::string> bad;
	for (const auto &[k, ref] : sim.world.refs) {
		const Requester *q = sim.requester_of(k);
		if (!q || !q->done())
			continue;
		for (int n = 0; n < sim.world.layout.N; n++) {
			if (!sim.takes_part(n))
				continue;
			const SimulatedCluster::SimulatedNode &nd = sim.nodes[(size_t)n];
			for (int l = 0; l < nd.machine.node->lanes(); l++)
				if (lane_of(*nd.machine.node, l, k) && nd.machine.node->told(l).live())
					bad.push_back(std::format("node {} is not told request {} is done", n, k));
			for (const auto &[run, kv] : nd.compute.kv_caches)
				if (sim.world.request_no(kv.request) == k)
					bad.push_back(std::format("node {}'s compute side still holds request {}'s KV cache", n, k));
			for (const auto &[c, v] : nd.store.flash)
				if (sim.world.request_no(c.admission.request) == k) {
					bad.push_back(std::format("node {}'s storage still holds request {}'s checkpoint of shard {} after step {}", n, k,
								  c.shard, c.step));
					break;
				}
		}
	}
	if (bad.size() > 8) {
		const size_t more = bad.size() - 8;
		bad.resize(8);
		bad.push_back(std::format("... {} more", more));
	}
	return bad;
}

// where each request not done waits: what its requester has, its coordinators, each shard's farthest KV cache in the
// attempt of the nodes on it that run
std::vector<std::string> Oracle::waiting(size_t most) const
{
	std::vector<std::string> out;
	for (const auto &[k, ref] : sim.world.refs) {
		const Requester *q = sim.requester_of(k);
		if (!q || !q->on() || q->done())
			continue;
		std::string cs;
		Told told;
		int lane = -1;
		for (int c : sim.coordinators()) {
			cs += std::format(" {}", c);
			const Node &n = *sim.nodes[(size_t)c].machine.node;
			for (int l = 0; l < n.lanes(); l++)
				if (lane_of(n, l, k)) {
					lane = l;
					told.join(n.told(l));
				}
		}
		out.push_back(std::format("request {}: {} of {} tokens; coordinators{}; lane {}; attempt {} from {}, low watermark {}, completed {}", k,
					  q->tokens().out().size(), ref.n_gen, cs.empty() ? " none" : cs, lane, told.attempt.number, told.attempt.start,
					  told.watermark, told.completed));
		for (int s = 0; s < sim.world.layout.S && out.size() < most; s++) {
			std::string line;
			for (const SimulatedCluster::SimulatedNode &nd : sim.nodes) {
				if (!nd.machine.node || nd.machine.power != Power::up)
					continue;
				const Node &n = *nd.machine.node;
				if (n.self().role || n.self().shard != s)
					continue;
				const LaneRecord &r = lane >= 0 && lane_of(n, lane, k) ? n.record(lane) : at_start;
				line += std::format(" {}:{}{}{}", nd.machine.id, r.cache, r.attempt == told.attempt ? "" : "(other attempt)",
						    n.self().loaded ? "" : "(not loaded)");
			}
			out.push_back(std::format("  shard {}:{}", s, line.empty() ? " no node" : line));
		}
		// what the nodes furthest behind wait for, and the coordinators
		int32_t low = INT32_MAX;
		for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
			if (lane >= 0 && nd.machine.node && nd.machine.power == Power::up && lane_of(*nd.machine.node, lane, k) && !nd.machine.node->role())
				low = std::min(low, nd.machine.node->record(lane).cache);
		size_t shown = 0;
		for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
			if (nd.machine.node && nd.machine.power == Power::up &&
			    (nd.machine.node->role() || (lane >= 0 && lane_of(*nd.machine.node, lane, k) && nd.machine.node->record(lane).cache == low)) &&
			    shown++ < 24)
				out.push_back("  " + nd.machine.node->waits());
	}
	return out;
}

}	// namespace simulator
