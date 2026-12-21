// The oracle (oracle.h): as the run goes, each node that leaves its shard and each attempt begun; at its end, the checks,
// and where a run that did not finish waits.
#include "simulator/oracle/oracle.h"

#include <algorithm>
#include <format>

using namespace protocol;

namespace simulator {

// The last fault as coordinator c begins an attempt of the request: the run's; each node c takes as absent, from when
// it took it so (a timeout after it first asked it since it last heard it); with two coordinators, the later's taking
// over
uint64_t Oracle::fault_of(int c, uint32_t request) const
{
	uint64_t f = sim.last_fault;
	const Machine &m = sim.nodes[(size_t)c].machine;
	const Evidence &ev = m.node->evidence();
	const uint64_t now = m.clock();	// the node's clock, as its evidence is of
	for (const auto &[x, e] : ev.seen)
		if (sim.net.is_node(x) && ev.absent(x, now))
			f = std::max(f, m.world_time(e.asked + ev.timeout));
	if (const std::vector<int> cs = sim.coordinators_of(request); cs.size() > 1)
		for (int x : cs)
			if (auto it = role_since.find(x); it != role_since.end())
				f = std::max(f, it->second);
	return f;
}

void Oracle::after(int n, const Record &before, const Told &told_before)
{
	const Node &k = *sim.nodes[(size_t)n].machine.node;
	const Record &rec = k.record();
	const Told &t = k.told();
	const uint64_t now = sim.world.queue.now;
	if (rec.role && !before.role)
		role_since[n] = now;
	else if (!rec.role)
		role_since.erase(n);
	// an attempt begun: by a coordinator, the first to begin it
	if (rec.role && t.request != 0 && t.request == told_before.request && t.attempt.number > told_before.attempt.number) {
		uint32_t &b = begun[t.request];
		if (t.attempt.number > b) {
			b = t.attempt.number;
			const uint64_t fault = fault_of(n, t.request);
			auto &[since, attempts] = since_fault[t.request];
			if (fault > since) {
				since = fault;
				attempts.clear();
			}
			attempts.insert(b);
			if (attempts.size() > 1) {
				again.push_back(Again{ now, fault, t.request, b });
				sim.world.note("the recomputation is not the first since the last fault");
			}
		}
	}
	// a node left its shard holding a KV cache (a coordinator keeps the one it had, until it drops it): is what is left of
	// the shard behind it (Moves), every node believed on it up (one off or stopped for less than a timeout is believed)
	if (before.request == 0 || before.cache == NONE || before.request != t.request || rec.attempt != before.attempt ||
	    (rec.shard == before.shard && (!rec.role || rec.cache != NONE)))
		return;
	const int q = before.shard;
	int32_t left = NONE;
	for (const SimulatedCluster::SimulatedNode &nd : sim.nodes) {
		const int m = nd.machine.id;
		if (m == n || !nd.machine.node)
			continue;
		const Record &r = nd.machine.node->record();
		if (r.request != before.request || r.role || r.shard != q)
			continue;
		if (nd.machine.power != Power::up) {
			const uint64_t gone = nd.machine.power == Power::off ? sim.deaths_at[(size_t)m] : sim.stopped_at[(size_t)m];
			if (now - gone <= ms_ns(sim.world.set.failure_timeout_ms))
				return;
			continue;
		}
		if (r.attempt == before.attempt && r.cache != NONE)
			left = std::max(left, r.cache);
	}
	for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
		if (nd.machine.power == Power::up && nd.machine.incarnation > 0)
			for (const auto &[key, v] : nd.store.flash)
				if (std::get<0>(key) == before.request && std::get<1>(key) == q)
					left = std::max(left, std::get<2>(key));
	if (left < before.cache)
		moved.push_back(Move{ now, n, q, before.request, before.cache, left });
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
			if (nd.machine.node && nd.machine.node->told().request == k)
				for (const auto &[step, token] : nd.machine.node->tokens()) {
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

// NothingLeft: every node that takes part keeps nothing of a request done: not its coordinator's role, not its KV cache,
// not its checkpoints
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
			if (nd.machine.node->role() && nd.machine.node->told().request == k)
				bad.push_back(std::format("node {} still holds request {}'s coordinator role", n, k));
			if (nd.compute.kv_caches.count(k))
				bad.push_back(std::format("node {}'s compute side still holds request {}'s KV cache", n, k));
			for (const auto &[key, v] : nd.store.flash)
				if (std::get<0>(key) == k) {
					bad.push_back(std::format("node {}'s storage still holds request {}'s checkpoint of shard {} after step {}", n, k,
								  std::get<1>(key), std::get<2>(key)));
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
		for (int c : sim.coordinators_of(k)) {
			cs += std::format(" {}", c);
			told.join(sim.nodes[(size_t)c].machine.node->told());
		}
		out.push_back(std::format("request {}: {} of {} tokens; coordinators{}; attempt {} from {}, low watermark {}, completed {}", k,
					  q->tokens().out().size(), ref.n_gen, cs.empty() ? " none" : cs, told.attempt.number, told.attempt.start,
					  told.watermark, told.completed));
		for (int s = 0; s < sim.world.layout.S && out.size() < most; s++) {
			std::string line;
			for (const SimulatedCluster::SimulatedNode &nd : sim.nodes) {
				if (!nd.machine.node || nd.machine.power != Power::up)
					continue;
				const Record &r = nd.machine.node->record();
				if (r.request == k && !r.role && r.shard == s)
					line += std::format(" {}:{}{}{}", nd.machine.id, r.cache, r.attempt == told.attempt ? "" : "(other attempt)",
							    r.loaded ? "" : "(not loaded)");
			}
			out.push_back(std::format("  shard {}:{}", s, line.empty() ? " no node" : line));
		}
		// what the nodes furthest behind wait for, and the coordinators
		int32_t low = INT32_MAX;
		for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
			if (nd.machine.node && nd.machine.power == Power::up && nd.machine.node->record().request == k && !nd.machine.node->role())
				low = std::min(low, nd.machine.node->record().cache);
		size_t shown = 0;
		for (const SimulatedCluster::SimulatedNode &nd : sim.nodes)
			if (nd.machine.node && nd.machine.power == Power::up && nd.machine.node->record().request == k &&
			    (nd.machine.node->role() || nd.machine.node->record().cache == low) && shown++ < 24)
				out.push_back("  " + nd.machine.node->waits());
	}
	return out;
}

}	// namespace simulator
