#include "simulator/oracle/ground_truth.h"

#include <algorithm>
#include <map>
#include <set>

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
	return sim.nodes[(size_t)x].machine.node->shard();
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

bool GroundTruth::ended(int x, uint32_t request) const
{
	const std::vector<RequestMark> marks = sim.nodes[(size_t)x].store.marks.last();
	return std::any_of(marks.begin(), marks.end(), [&](const RequestMark &m) {
		const RequestId r = sim.requester_of(request)->request_id;
		return m.request.requester == r.requester && m.request.number > r.number;
	});
}

bool GroundTruth::open(int x, uint32_t request) const
{
	const std::vector<RequestMark> marks = sim.nodes[(size_t)x].store.marks.last();
	return std::any_of(marks.begin(), marks.end(), [&](const RequestMark &m) { return m.request == sim.requester_of(request)->request_id; });
}

uint32_t GroundTruth::first(const std::vector<int> &nodes) const
{
	std::map<int32_t, RequestMark> all;	// by requester: what the storages say together
	for (int x : nodes)
		for (const RequestMark &m : sim.nodes[(size_t)x].store.marks.last()) {
			RequestMark &a = all.try_emplace(m.request.requester, m).first->second;
			if (m.request.number > a.request.number || (m.request == a.request && m.n_gen))
				a = m;
		}
	std::set<RequestId, ByNumber> queue;
	for (const auto &[q, m] : all)
		if (m.n_gen)
			queue.insert(m.request);
	for (const RequestId &r : queue) {
		const uint32_t k = sim.env.request_no(r);
		const bool whole = std::any_of(nodes.begin(), nodes.end(), [&](int x) {
			const auto &logs = sim.nodes[(size_t)x].store.logs;
			const auto h = logs.find(header_log(r));
			return h != logs.end() && (int)h->second.size() > sim.env.refs.at(k).n_gen;	// (the request itself, and each token)
		});
		if (!whole)
			return k;
	}
	return 0;
}

bool GroundTruth::known(uint32_t request, const std::vector<int> &nodes) const
{
	return std::any_of(nodes.begin(), nodes.end(), [&](int x) {
		const auto &logs = sim.nodes[(size_t)x].store.logs;
		return std::any_of(logs.begin(), logs.end(), [&](const auto &l) { return sim.env.request_no(l.first.request) == request; });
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
			if (k.told(l).admission.epoch != 0 && sim.env.request_no(k.told(l).request()) == request && k.record(l).tokens > 0)
		const auto of = [&](const auto &held) {
			for (const auto &[id, values] : held)
				if ((of_header(id) || (logs && id.stage == layout.G - 1)) && sim.env.request_no(id.request) == request)
					for (const auto &[n, bytes] : values)
						to = std::max(to, n.kind == Kind::request ? EMPTY : n.step);
		};
		of(nd.store.logs);
		of(nd.store.logs_unwritten);
	}
	return to;
}

}	// namespace simulator
