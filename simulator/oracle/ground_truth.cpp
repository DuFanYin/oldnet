#include "simulator/oracle/ground_truth.h"

#include <algorithm>

using namespace protocol;

namespace simulator {

std::vector<int> GroundTruth::world() const
{
	// the endpoints no cut tells apart are alike: a side is looked at by one node of it that runs
	const std::vector<int> side = sim.net.sides();
	std::vector<std::vector<int>> of;	// by side: its nodes that run
	for (int x = 0; x < sim.env.layout.N; x++)
		if (sim.running(x)) {
			of.resize(std::max(of.size(), (size_t)side[(size_t)x] + 1));
			of[(size_t)side[(size_t)x]].push_back(x);
		}
	std::erase_if(of, [](const std::vector<int> &s) { return s.empty(); });
	std::vector<int> best;
	std::vector<char> seen(of.size());
	for (size_t s = 0; s < of.size(); s++) {
		if (seen[s])
			continue;
		std::vector<size_t> sides{ s };		// those a path leads to from it, one way at least, over others too
		seen[s] = true;
		for (size_t i = 0; i < sides.size(); i++)
			for (size_t t = 0; t < of.size(); t++)
				if (const int a = of[sides[i]].front(), b = of[t].front(); !seen[t] && (sim.net.reachable(a, b) || sim.net.reachable(b, a))) {
					seen[t] = true;
					sides.push_back(t);
				}
		const bool closed = std::all_of(sides.begin(), sides.end(), [&](size_t t) {
			return std::all_of(sides.begin(), sides.end(), [&](size_t u) { return sim.net.reachable(of[t].front(), of[u].front()); });
		});
		std::vector<int> nodes;
		for (size_t t : sides)
			nodes.insert(nodes.end(), of[t].begin(), of[t].end());
		if (closed && nodes.size() > best.size())
			best = std::move(nodes);
	}
	std::sort(best.begin(), best.end());
	return best;
}

bool GroundTruth::joined(int x, const std::vector<int> &nodes) const
{
	return sim.running(x) && std::all_of(nodes.begin(), nodes.end(), [&](int y) { return sim.net.reachable(x, y) && sim.net.reachable(y, x); });
}

int GroundTruth::serves(int x) const
{
	const Node &k = *sim.nodes[(size_t)x].machine.node;
	return k.role() ? -1 : k.shard();
}

int GroundTruth::on_shard(int x) const
{
	const SimulatedNode &nd = sim.nodes[(size_t)x];
	return sim.running(x) && nd.compute.ok && !nd.compute.loading && serves(x) == nd.compute.shard ? nd.compute.shard : -1;
}

int32_t GroundTruth::step(int x, uint32_t request) const
{
	if (on_shard(x) < 0)
		return NONE;
	for (const auto &[run, kv] : sim.nodes[(size_t)x].compute.kv_caches)
		if (kv.n_past > 0 && sim.env.request_no(kv.request) == request) {
			const RequestSteps &s = sim.env.refs.at(request).steps;
			if (kv.n_past > s.m)
				return s.M() - 1 + (kv.n_past - s.m);
			return (int32_t)(std::lower_bound(s.start.begin(), s.start.end(), kv.n_past) - s.start.begin()) - 1;
		}
	return EMPTY;
}

GroundTruth::Held GroundTruth::held(const std::vector<int> &nodes) const
{
	Admission latest;
	bool done = false;
	for (int x : nodes) {
		const Told &t = sim.nodes[(size_t)x].machine.node->told();
		if (t.admission.epoch == 0 || t.admission < latest)
			continue;
		done = t.done || (done && t.admission == latest);
		latest = t.admission;
	}
	return latest.epoch == 0 ? Held{} : Held{ sim.env.request_no(latest.request), done };
}

bool GroundTruth::known(uint32_t request, const std::vector<int> &nodes) const
{
	return std::any_of(nodes.begin(), nodes.end(), [&](int x) {
		const SimulatedNode &nd = sim.nodes[(size_t)x];
		const Node &k = *nd.machine.node;
		if (k.told().admission.epoch != 0 && sim.env.request_no(k.told().request()) == request && k.record().prompt)
			return true;
		return std::any_of(nd.store.logs.begin(), nd.store.logs.end(), [&](const auto &l) { return sim.env.request_no(l.first.request) == request; });
	});
}

int32_t GroundTruth::made(uint32_t request, const std::vector<int> &nodes, bool logs) const
{
	int32_t to = known(request, nodes) ? EMPTY : NONE;
	const Layout &layout = sim.env.layout;
	for (int x : nodes) {
		const SimulatedNode &nd = sim.nodes[(size_t)x];
		if (const int q = on_shard(x); q >= 0 && layout.last_stage(q))
			if (const int32_t i = step(x, request); i != EMPTY)	// (one with none says nothing of the request)
				to = std::max(to, i);
		const Node &k = *nd.machine.node;
			if (k.told(l).admission.epoch != 0 && sim.env.request_no(k.told(l).request()) == request && k.record(l).tokens > 0)
		if (k.told().admission.epoch != 0 && sim.env.request_no(k.told().request()) == request && k.record().tokens > last_of_prompt)
			to = std::max(to, k.record().tokens - 1);
		if (logs)
			for (const auto &[id, values] : nd.store.logs)
				if ((id.stage == layout.G - 1 || of_header(id)) && sim.env.request_no(id.request) == request)
					for (const auto &[n, bytes] : values)
						to = std::max(to, n.kind == Kind::request ? EMPTY : n.step);
	}
	return to;
}

}	// namespace simulator
