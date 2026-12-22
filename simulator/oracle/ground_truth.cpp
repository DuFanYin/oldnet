#include "simulator/oracle/ground_truth.h"

#include <algorithm>
#include <format>
#include <map>
#include <optional>

using namespace protocol;

namespace simulator {

int GroundTruth::on_shard(int x) const
{
	const SimulatedCluster::SimulatedNode &nd = sim.nodes[(size_t)x];
	const bool has = sim.running(x) && nd.compute.ok && !nd.compute.loading && !nd.machine.node->role();
	return has && nd.machine.node->self().shard == nd.compute.shard ? nd.compute.shard : -1;
}

GroundTruth::Where GroundTruth::where(uint32_t request) const
{
	Where w;
	for (int x = 0; x < sim.world.layout.N; x++) {
		if (!sim.running(x) || sim.net.cut_off(x))	// (one cut off from every other tells none: what it decides alone is
			continue;				// the request's once another hears it)
		const Node &k = *sim.nodes[(size_t)x].machine.node;
		for (int l = 0; l < k.lanes(); l++) {
			const Told &t = k.told(l);
			if (t.admission.epoch == 0 || sim.world.request_no(t.request()) != request || t.admission < w.admission)
				continue;
			if (t.admission > w.admission)
				w = Where{ l, t.admission, t.attempt, t.done };
			w.attempt = std::max(w.attempt, t.attempt);
			w.done = w.done || t.done;
		}
	}
	return w;
}

namespace {

// what the closure goes over: the nodes that run, who holds what as it goes, and the nodes on the shards, each at a step
struct Closure {
	const GroundTruth &truth;
	const GroundTruth::Where &w;
	const SimulatedCluster &sim;
	const World &world;
	const Layout &layout;
	const Reference &ref;
	const RequestId id;
	const int S, P, last_stage;
	const Requester *requester;
	std::vector<int> up;				// the nodes that run
	std::vector<std::vector<char>> near;		// by node, by endpoint: a question and its answer get between them
	std::vector<int> on;				// by node: its shard (-1: none)
	std::vector<int32_t> at;			// ... the step its KV cache is after (NONE: none)
	std::map<Name, std::vector<int>> held;		// by value: the nodes that hold it, as asked of them; and as made

	Closure(const GroundTruth &t, uint32_t request, const GroundTruth::Where &where)
		: truth(t), w(where), sim(t.sim), world(sim.world), layout(world.layout), ref(world.refs.at(request)), id(w.admission.request),
		  S(layout.S), P(layout.P), last_stage(layout.G - 1), requester(sim.requester_of(request))
	{
		const int N = layout.N, E = sim.net.endpoints();
		near.assign((size_t)N, std::vector<char>((size_t)E));
		on.assign((size_t)N, -1);
		at.assign((size_t)N, NONE);
		for (int x = 0; x < N; x++) {
			if (!sim.running(x))
				continue;
			up.push_back(x);
			on[(size_t)x] = truth.on_shard(x);
			for (int y = 0; y < E; y++)
				near[(size_t)x][(size_t)y] = x == y || sim.net.reach(x, y);
			if (on[(size_t)x] >= 0)
				at[(size_t)x] = step_of(x);
		}
	}

	// the step after which x's KV cache of the request is, in the attempt: its compute side's; with none, the empty one,
	// had for nothing, if the attempt starts there
	int32_t step_of(int x) const
	{
		const SimulatedCluster::SimulatedNode &nd = sim.nodes[(size_t)x];
		const Node &k = *nd.machine.node;
		if (k.told(w.lane).admission == w.admission && k.record(w.lane).attempt == w.attempt)
			if (auto kv = nd.compute.kv_caches.find(k.run_no(w.lane)); kv != nd.compute.kv_caches.end())
				for (int32_t i = ref.last(); i >= 0; i--)
					if (ref.steps.end(i) == kv->second.n_past)
						return i;
		return w.attempt.start == EMPTY ? EMPTY : NONE;
	}

	// a node more on each shard none is on, that reaches what the coordinator does: numbered after the endpoints
	void fill()
	{
		const std::vector<int> cs = sim.coordinators();
		if (cs.empty())
			return;
		const size_t c = (size_t)cs.front();
		for (int32_t q = 0; q < S; q++) {
			if (std::find(on.begin(), on.end(), q) != on.end())
				continue;
			const size_t x = near.front().size();
			while (near.size() < x) {	// (no node has the numbers between: the requesters)
				near.emplace_back(x);
				on.push_back(-1);
				at.push_back(NONE);
			}
			for (std::vector<char> &row : near)
				row.push_back(row[c]);
			near.push_back(near[c]);
			near.back().back() = true;
			on.push_back(q);
			at.push_back(w.attempt.start == EMPTY ? EMPTY : NONE);
			up.push_back((int)x);
		}
	}

	const std::vector<int> &holders(const Name &n)
	{
		auto [it, first] = held.try_emplace(n);
		if (first)
			for (int y : up) {
				if (y >= layout.N)	// one fill() put there
					continue;
				const Node &k = *sim.nodes[(size_t)y].machine.node;
				if (k.told(w.lane).admission == w.admission && k.has(w.lane, n))
					it->second.push_back(y);
			}
		return it->second;
	}
	void made(int x, const Name &n)
	{
		holders(n);
		std::vector<int> &h = held[n];
		if (std::find(h.begin(), h.end(), x) == h.end())
			h.push_back(x);
	}
	bool has(int x, const Name &n)
	{
		const std::vector<int> &h = holders(n);
		return std::any_of(h.begin(), h.end(), [&](int y) { return near[(size_t)x][(size_t)y]; });
	}
	bool asks_requester(int x) const { return requester && near[(size_t)x][(size_t)id.requester]; }
	bool token(int x, int32_t i)
	{
		return has(x, token_name(id, i)) ||
		       (asks_requester(x) && i - (ref.steps.M() - 1) < (int32_t)requester->tokens().out().size());
	}

	// a checkpoint of shard q after step c, in a storage x reaches (written or not)
	bool stored(int x, int32_t q, int32_t c) const
	{
		const CheckpointId k{ w.lane, w.admission, q, c };
		return std::any_of(up.begin(), up.end(), [&](int y) {
			if (y >= layout.N)
				return false;
			const FakeStorage &s = sim.nodes[(size_t)y].store;
			return near[(size_t)x][(size_t)y] && (s.flash.count(k) || s.unwritten.count(k));
		});
	}

	// what node x lacks of step i and cannot have, but the all-reduces' (its first; none: nothing)
	std::optional<Name> input_lacks(int x, int32_t i)
	{
		const int g = layout.stage(on[(size_t)x]);
		if (g > 0) {
			if (const Name h = handed_name(id, g - 1, i); !has(x, h))
				return h;
		} else if (i < ref.steps.M()) {
			if (!has(x, request_name(id)) && !asks_requester(x))
				return request_name(id);
		} else if (!token(x, i - 1))
			return token_name(id, i - 1);
		if (const Name r = rows_name(id, g, i); layout.reads_tables(g) && !layout.holds_tables(x, g) && !has(x, r) &&
						       std::none_of(up.begin(), up.end(), [&](int y) { return near[(size_t)x][(size_t)y] && layout.holds_tables(y, g); }))
			return r;
		return std::nullopt;
	}
	// a shard's part of an all-reduce of step i that no node x reaches holds, nor one of `with` makes with it (gs: the stage
	// the parts are of; none lacking, or the sum there: nothing)
	std::optional<Name> sum_lacks(int x, int gs, uint8_t j, int32_t i, const std::vector<int> &with)
	{
		if (has(x, sum_name(id, gs, j, i)))
			return std::nullopt;
		for (int k = 0; k < P; k++) {
			const int32_t q = gs * P + k;
			const bool makes = q == on[(size_t)x] ||
					   std::any_of(with.begin(), with.end(), [&](int y) { return on[(size_t)y] == q && near[(size_t)x][(size_t)y]; });
			if (!makes && !has(x, part_name(id, q, j, i)))
				return part_name(id, q, j, i);
		}
		return std::nullopt;
	}
	// ... of all of step i's: those of its stage, the handoff's before it, and where the head runs, the bests of the shards
	// it is the partner of, which any node on them makes of the head's input
	std::optional<Name> sums_lack(int x, int32_t i, const std::vector<int> &with)
	{
		const int g = layout.stage(on[(size_t)x]);
		if (world.hands_in(g))
			if (auto n = sum_lacks(x, g - 1, handoff_round, i, with))
				return n;
		for (int j = 0; j < world.own_allreduces(g); j++)
			if (auto n = sum_lacks(x, g, (uint8_t)j, i, with))
				return n;
		if (g != last_stage || !ref.steps.final(i) || S < 2)
			return std::nullopt;
		if (!has(x, sum_name(id, g, head_round, i)) && !has(x, part_name(id, on[(size_t)x], head_round, i)))
			for (int32_t q : layout.head_served(on[(size_t)x]))
				if (!has(x, part_name(id, q, head_round, i)) &&
				    std::none_of(up.begin(), up.end(), [&](int y) { return on[(size_t)y] == q && near[(size_t)x][(size_t)y]; }))
					return part_name(id, q, head_round, i);
		return sum_lacks(x, g, head_round, i, with);
	}

	// what a step of x gives
	// what a step of x gives: the sums it waited at and what the recipe says besides
	void gives(int x, int32_t i)
	{
		const int32_t q = on[(size_t)x];
		const int g = layout.stage(q);
		at[(size_t)x] = i;
		for (int j = 0; j < world.own_allreduces(g); j++)
			made(x, sum_name(id, g, (uint8_t)j, i));
		if (world.hands_in(g))
			made(x, sum_name(id, g - 1, handoff_round, i));
		if (world.hands_off(g))
			made(x, part_name(id, q, handoff_round, i));
		made(x, handed_name(id, g, i));
		if (g == last_stage && ref.steps.final(i))
			made(x, token_name(id, i));
			made(x, a.sum);
	}

	// KV caches taken: with none, the attempt's start; a checkpoint more than a step on, no farther than its shard is
	bool take()
	{
		std::vector<int32_t> best((size_t)S, NONE);
		for (int x : up)
			if (on[(size_t)x] >= 0)
				best[(size_t)on[(size_t)x]] = std::max(best[(size_t)on[(size_t)x]], at[(size_t)x]);
		bool changed = false;
		for (int x : up) {
			const int32_t q = on[(size_t)x];
			if (q < 0)
				continue;
			int32_t &a = at[(size_t)x];
			if (a == NONE && stored(x, q, w.attempt.start)) {
				a = w.attempt.start;
				changed = true;
			}
			for (int32_t c = best[(size_t)q]; a != NONE && c > a + 1; c--)
				if (stored(x, q, c)) {
					a = c;
					changed = true;
				}
		}
		return changed;
	}

	// the nodes of a stage that make step i, those that can together: each has its input, and of each all-reduce the sum
	// or each part, held or made by another of them
	std::vector<int> can(int g, int32_t i)
	{
		std::vector<int> out;
		for (int x : up)
			if (on[(size_t)x] >= 0 && layout.stage(on[(size_t)x]) == g && at[(size_t)x] == i - 1 && !input_lacks(x, i))
				out.push_back(x);
		for (bool less = true; less;) {
			const size_t n = out.size();
			const std::vector<int> with = out;
			std::erase_if(out, [&](int x) { return sums_lack(x, i, with).has_value(); });
			less = out.size() != n;
		}
		return out;
	}
};

}	// namespace

GroundTruth::Reach GroundTruth::reach(uint32_t request, const Where &w, bool filled) const
{
	Closure c(*this, request, w);
	if (filled)
		c.fill();
	const World &world = sim.world;
	const int S = c.S;
	Reach r;
	r.last = c.ref.last();
	auto by_shard = [&] {
		std::vector<int32_t> out((size_t)S, NONE);
		for (int x : c.up)
			if (c.on[(size_t)x] >= 0)
				out[(size_t)c.on[(size_t)x]] = std::max(out[(size_t)c.on[(size_t)x]], c.at[(size_t)x]);
		return out;
	};
	r.from = by_shard();
	for (int x : c.up)
		if (c.on[(size_t)x] >= 0)
			r.progress += c.at[(size_t)x];
	// past every step a value is held of, a step is made of what the step before gave: once two in a row are made by the same
	// nodes, all the rest are
	int32_t held_to = c.ref.steps.M() + (c.requester ? (int32_t)c.requester->tokens().out().size() : 0);
	for (int32_t a : c.at)
		held_to = std::max(held_to, a + 1);
	for (bool changed = true; changed;) {
		changed = c.take();
		int32_t first = r.last + 1;
		for (int x : c.up)
			if (c.on[(size_t)x] >= 0 && c.at[(size_t)x] != NONE)
				first = std::min(first, c.at[(size_t)x] + 1);
		std::vector<int> did, before;
		for (int32_t i = first; i <= r.last; i++) {
			before = std::move(did);
			did.clear();
			for (int g = 0; g < world.layout.G; g++)	// each stage takes what the one before gave of the step
				for (int x : c.can(g, i)) {
					if (r.next < 0) {
						r.next = x;
						r.next_step = i;
					}
					c.gives(x, i);
					did.push_back(x);
					changed = true;
				}
			if (i > held_to + 1 && !did.empty() && did == before) {
				for (int x : did)
					c.at[(size_t)x] = r.last;
				break;
			}
		}
	}
	r.to = by_shard();
	r.whole = true;
	for (int32_t q = c.last_stage * c.P; q < S; q++)
		r.whole = r.whole && r.to[(size_t)q] == r.last;
	if (r.whole)
		return r;
	// where it stops: of the shards the least far, the first; and what the farthest of its nodes lacks
	const int32_t q = (int32_t)(std::min_element(r.to.begin(), r.to.end()) - r.to.begin()), i = r.to[(size_t)q] + 1;
	if (r.to[(size_t)q] == NONE) {
		r.lacks = std::format("shard {}: no node on it{}", q, r.from[(size_t)q] == NONE && w.attempt.start != EMPTY ? " with the attempt's start" : "");
		return r;
	}
	for (int x : c.up)
		if (c.on[(size_t)x] == q && c.at[(size_t)x] == i - 1) {
			std::optional<Name> n = c.input_lacks(x, i);
			if (!n) {
				std::vector<int> with;
				for (int y : c.up)
					if (c.on[(size_t)y] >= 0 && world.layout.stage(c.on[(size_t)y]) == world.layout.stage(q) && c.at[(size_t)y] == i - 1)
						with.push_back(y);
				n = c.sums_lack(x, i, with);
			}
			r.lacks = std::format("shard {} at step {}: node {} cannot have {}", q, i, x, n ? n->str() : "what its stage's others lack");
			break;
		}
	return r;
}

// what is asked is asked again as it is lost, the longest wait 32 times ask_again_ms; a node gone is found a timeout and
// two poll periods on; what it takes is a KV cache at most, on a link up shared by a shard's nodes; then a step, on the
// slowest node of the slowest stage
uint64_t GroundTruth::going_by() const
{
	const World &w = sim.world;
	const Settings &s = w.set;
	const NetConfig &net = sim.net.cfg;
	const double trip = net.delay_ms + 2 * net.jitter_ms + s.ask_again_ms + 2 * s.tick_ms;
	double step = 0, slow = 1;
	for (int g = 0; g < w.layout.G; g++)
		step = std::max(step, w.host.model.ms_of(g) * 2 + (w.n_allreduces(g * w.layout.P, true) + 2) * trip);
	for (double x : w.slow)
		slow = std::max(slow, x);
	size_t kv = 0;
	int T = 1;
	for (const auto &[k, ref] : w.refs) {
		kv = std::max(kv, w.kv_cache_bytes(ref.steps.end(ref.last())));
		T = std::max(T, ref.steps.T(0));
	}
	const double shared = (w.layout.N + w.layout.S - 1) / w.layout.S;
	return ms_ns(s.failure_timeout_ms + 2 * s.poll_ms + 64 * s.ask_again_ms + (double)kv * 8 / (net.up_mbit * 1e3) * shared +
		     step * slow * s.requests_at_once + w.host.model.head_ms + T * 8.0 * (double)w.handed_bytes() / (net.up_mbit * 1e3) * shared);
}

// ... and the shard's weights pulled and loaded
uint64_t GroundTruth::repaired_by() const
{
	const World &w = sim.world;
	return going_by() + ms_ns(w.host.model.shard_mb * 8 / sim.net.cfg.up_mbit * 1e3 * 2 + w.host.model.load_ms);
}

}	// namespace simulator
