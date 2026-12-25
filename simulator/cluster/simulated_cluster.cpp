#include "simulator/cluster/simulated_cluster.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <tuple>
#include <utility>

#include "simulator/model/fake_model.h"
#include "simulator/model/reference.h"

using namespace protocol;

namespace simulator {

SimulatedCluster::SimulatedCluster(const Layout &l, const Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed_)
	: env(l, s, h, seed_), net(env.layout, n, env.queue, *this, seed_), rng_start(mix64(seed_, 0x7374617274ULL)),
	  rng_fault(mix64(seed_, 0x6661756c74ULL))
{
	const int N = env.layout.N;
	nodes.reserve((size_t)N);
	for (int i = 0; i < N; i++)
		nodes.emplace_back(env, net, i);
	deaths_at.assign((size_t)N, 0);
	shard_at_death.assign((size_t)N, -1);
	stopped_at.assign((size_t)N, 0);
	before.assign((size_t)N, NodeSays{});
	for (int i = 0; i < N; i++) {
		SimulatedNode &nd = nodes[(size_t)i];
		nd.machine.after_input = [this, &m = nd.machine] { after_event(m); };
	}
	for (int i = 0; i < N; i++)	// each node starts at a time of its own within 100 ms
		env.queue.at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	env.queue.at(200000000ULL, [this] { net.init_talk(); });
	env.queue.at(1000000000ULL, [this] { second(); });
	if (env.config.device.memory > 0)
		env.queue.at(100000000ULL, [this] { mem_tick(); });
}

// a process starts (SimulatedNode::start); its first tick at a time of its own
void SimulatedCluster::start_node(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	nd.start();
	before[(size_t)n] = NodeSays(*nd.machine.node);
	env.queue.push(env.queue.now + 1 + rng_start.next() % nd.machine.node->tick_ns(), EventKind::tick, n, nd.machine.life);
	net_changed(nd.machine.life > 1);
}

int SimulatedCluster::add_requester(std::vector<int32_t> prompt, int n_gen, double t_start_s, double gap_s)
{
	const int i = (int)requesters.size();
	const uint32_t request = (uint32_t)i + 1;
	env.refs[request] = reference(env.model, request, prompt, n_gen);
	requesters.emplace_back();
	net.add_requester();
	const int e = env.layout.N + i;
	SimulatedRequester &q = requesters.back();
	q.io = std::make_unique<RequesterIo>(*this, e);
	q.endpoint = e;
	q.t_start = s_ns(t_start_s);
	if (gap_s >= 0 && i > 0)
		q.gap = s_ns(gap_s);
	q.r = std::make_unique<Requester>(env.layout, env.model.shape, env.set, *q.io, e, 1, std::move(prompt), n_gen);
	if (!q.gap)
		env.queue.at(q.t_start, [this, i] { start_requester(i); });
	return i;
}

void SimulatedCluster::start_requester(int i)
{
	SimulatedRequester &q = requesters[(size_t)i];
	if (counterfactual || q.started)
		return;
	if (q.power == Power::off) {
		requester_ends(i);
		return;
	}
	q.started = true;
	log(std::format("simulation: requester {} starts request {}", env.layout.N + i, i + 1));
	q.r->start(env.queue.now);
	moments.asks();
	env.queue.push(env.queue.now, EventKind::requester_tick, i);
}

void SimulatedCluster::requester_ends(int i)
{
	if ((size_t)i + 1 >= requesters.size())
		return;
	const SimulatedRequester &next = requesters[(size_t)i + 1];
	if (!next.started && next.gap)
		env.queue.at(std::max(next.t_start, env.queue.now + *next.gap), [this, k = i + 1] { start_requester(k); });
}

void SimulatedCluster::dispatch(Event &e)
{
	switch (e.kind) {
	case EventKind::call:
		env.queue.take(e.slot)();
		break;
	case EventKind::device_call:
		nodes[(size_t)e.a].machine.on_call(e.b, e.slot);
		break;
	case EventKind::tick:
		nodes[(size_t)e.a].machine.on_tick(e.b);
		break;
	case EventKind::core_turn:
		nodes[(size_t)e.a].machine.on_core_turn(e.b);
		break;
	case EventKind::requester_tick: {
		SimulatedRequester &q = requesters[(size_t)e.a];
		if (q.power == Power::off)
			break;
		env.record.mix(0xc1 ^ (uint64_t)e.a);
		if (q.power == Power::up)
			q.r->tick(env.queue.now);
		if (q.r->done())
			requester_ends(e.a);
		env.queue.push(env.queue.now + q.r->tick_ns(), EventKind::requester_tick, e.a);
		break;
	}
	default:
		net.handle(e);
	}
}

void SimulatedCluster::run_until(uint64_t t, const std::function<bool()> &stop)
{
	Event e;
	for (;;) {
		if (!env.queue.next(t, e))
			break;
		dispatch(e);
		if (stop && stop())
			return;
	}
	env.queue.now = t;
}

const Requester *SimulatedCluster::requester_of(uint32_t request) const
{
	return request >= 1 && request <= requesters.size() ? requesters[request - 1].r.get() : nullptr;
}

Node::Counts SimulatedCluster::counts() const
{
	Node::Counts t;
	for (const SimulatedNode &nd : nodes) {
		t += nd.machine.past;
		if (nd.machine.node)
			t += nd.machine.node->counts();
	}
	return t;
}

std::vector<int> SimulatedCluster::coordinators() const
{
	std::vector<int> out;
	for (const SimulatedNode &nd : nodes)
		if (nd.machine.node && nd.machine.power != Power::off && nd.machine.node->role())
			out.push_back(nd.machine.id);
	return out;
}

void SimulatedCluster::learn(int node, int requester)
{
	if (!nodes[(size_t)node].machine.knows(requester))
		nodes[(size_t)node].machine.requesters_known.push_back(requester);
}

// the one way into a process: a requester's at once; a node's in its turn of the device's core; a stopped node's kernel
// holds it until the node runs again, unless that is frozen too
void SimulatedCluster::take(int to, int from, std::vector<char> &&d)
{
	delivered++;
	bytes += d.size();
	if (!net.is_node(to)) {
		env.record.mix((uint64_t)to << 32 ^ (uint64_t)(uint32_t)from << 8 ^ d.size());
		SimulatedRequester &q = requester(to);
		if (q.power == Power::stopped) {
			q.held.emplace_back(from, std::move(d));
			return;
		}
		Requester &r = *q.r;
		const size_t had = r.tokens().out().size();
		r.message(env.queue.now, from, std::move(d));
		moments.tokens(had, r.tokens().out().size(), (size_t)r.request().n_gen);
		return;
	}
	nodes[(size_t)to].take(from, std::move(d));
}

void SimulatedCluster::net_changed(bool heal)
{
	if (net.paths_changed(heal))
		fault_now();
}

void SimulatedCluster::mem_tick()
{
	env.queue.at(env.queue.now + 100000000ULL, [this] { mem_tick(); });
	bool off = false;
	for (int n = 0; n < env.layout.N; n++) {
		SimulatedNode &nd = nodes[(size_t)n];
		if (!alive(n))
			continue;
		int T = 1;
		for (const auto &[k, r] : nd.compute.steps)
			if (r.begun)
				T = std::max(T, r.job.T);
		double mb = env.config.model.mem_base + env.config.model.mem_tok_kb * T / 1024 + (double)nd.machine.node->held_bytes() / 1048576.0;
		for (const auto &[k, kv] : nd.compute.kv_caches)
			mb += env.config.model.graph_mb + env.config.model.kv_cache_kb * kv.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (env.config.device.memory > 0 && mb > (double)env.config.device.memory / 1048576.0) {
			mem_over.push_back(std::format("at {:.3f} node {}: out of memory ({:.1f} MiB, a step of {} tokens)", env.queue.now / 1e9, n, mb, T));
			log("simulation: " + mem_over.back());
			power_off(n);
			off = true;
		}
	}
	if (off)
		net_changed();
}

void SimulatedCluster::power_off(int n, bool back)
{
	if (!net.is_node(n)) {
		SimulatedRequester &q = requester(n);
		if (q.power == Power::off)
			return;
		q.power_off();
		fault_now();
		log(std::format("simulation: requester {} gone", n));
		if (q.started)
			requester_ends(n - env.layout.N);
		return;
	}
	SimulatedNode &nd = nodes[(size_t)n];
	if (back)	// (one off already too)
		nd.machine.back = true;
	if (nd.machine.power == Power::off)
		return;
	deaths_at[(size_t)n] = env.queue.now;
	shard_at_death[(size_t)n] = nd.machine.node ? nd.machine.node->shard() : -1;
	nd.power_off();
	fault_now();
	log(std::format("simulation: node {} off (was on shard {})", n, shard_at_death[(size_t)n]));
}

void SimulatedCluster::restart(int n, bool wiped)
{
	if (nodes[(size_t)n].machine.power != Power::off)
		return;
	nodes[(size_t)n].machine.back = false;
	fault_now();
	log(std::format("simulation: node {} restarts{}", n, wiped ? ", its storage wiped" : ""));
	start_node(n);
}

void SimulatedCluster::wipe(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	storages_wiped++;
	last_wipe = env.queue.now;
	nd.wipe();
}

std::set<int> SimulatedCluster::there() const
{
	std::set<int> out;
	for (int x = 0; x < env.layout.N; x++)
		if (takes_part(x))
			out.insert(x);
	return out;
}

int SimulatedCluster::unstored(const std::set<int> &nodes, const std::map<int, Held> &instead) const
{
	std::set<int> held;
	for (int x : nodes) {
		const auto i = instead.find(x);
		const std::set<int> &shards = i != instead.end() ? i->second.shards : this->nodes[(size_t)x].store.shards;
		held.insert(shards.begin(), shards.end());
	}
	return env.layout.S - (int)held.size();
}

bool SimulatedCluster::feasible(const std::set<int> &nodes, const std::map<int, Held> &instead) const
{
	const Layout &l = env.layout;
	auto tables = [&](int g) {
		return std::any_of(nodes.begin(), nodes.end(), [&](int x) {
			const auto i = instead.find(x);
			return (i != instead.end() ? i->second.tables : this->nodes[(size_t)x].store.tables).count(g) > 0;
		});
	};
	return (int)nodes.size() >= l.S + 1 && unstored(nodes, instead) == 0 && std::all_of(l.table_stages.begin(), l.table_stages.end(), tables);
}

bool SimulatedCluster::can_lose(const std::set<int> &xs, Loss loss) const
{
	std::set<int> there;
	for (int x = 0; x < env.layout.N; x++)
		if (comes_back(x) && !(loss == Loss::node && xs.count(x)))
			there.insert(x);
	if (loss == Loss::node)
		return feasible(there);
	std::map<int, Held> left;	// what their storages would hold: nothing; or what is written
	for (int x : xs)
		if (net.is_node(x)) {
			const FakeStorage &s = nodes[(size_t)x].store;
			Held &h = left[x];
			if (loss == Loss::storage)
				continue;
			h = Held{ s.shards, s.tables };
			for (int q : s.shards_unwritten)
				h.shards.erase(q);
			for (int g : s.tables_unwritten)
				h.tables.erase(g);
		}
	return feasible(there, left);
}

void SimulatedCluster::stop(int n, bool frozen)
{
	if (net.is_node(n)) {
		SimulatedNode &nd = nodes[(size_t)n];
		if (nd.machine.power != Power::up)
			return;
		nd.stop(frozen);
		stopped_at[(size_t)n] = env.queue.now;
	} else {
		SimulatedRequester &q = requester(n);
		if (q.power != Power::up)
			return;
		q.stop();
	}
	fault_now();
	log(std::format("simulation: {} {} stopped{}", net.is_node(n) ? "node" : "requester", n, frozen ? ", its kernel too" : ""));
	net_changed();
}

void SimulatedCluster::resume(int n)
{
	if (!net.is_node(n)) {
		SimulatedRequester &q = requester(n);
		if (q.power != Power::stopped)
			return;
		fault_now();
		log(std::format("simulation: requester {} runs again", n));
		q.resume(*this);	// (what came meanwhile taken again here: delivered and mixed once more)
		net_changed();
		return;
	}
	SimulatedNode &nd = nodes[(size_t)n];
	if (nd.machine.power != Power::stopped)
		return;
	fault_now();
	log("simulation: node " + std::to_string(n) + " runs again");
	nd.resume(*this);	// (what its kernel took taken again here: delivered once more)
	net_changed();
}

void SimulatedCluster::corrupt(int n)
{
	nodes[(size_t)n].compute.corrupt();
	log("simulation: node " + std::to_string(n) + "'s KV caches corrupted");
}

void SimulatedCluster::mute(int n)
{
	nodes[(size_t)n].compute.mute = true;
	log("simulation: node " + std::to_string(n) + "'s compute side gives no snapshot from now on");
}

int SimulatedCluster::add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway, bool for_good)
{
	const int id = net.add_cut(a, b, oneway, for_good);
	fault_now();
	net_changed();
	return id;
}

void SimulatedCluster::remove_cut(int id)
{
	net.remove_cut(id);
	fault_now();
	net_changed();
}

void SimulatedCluster::second()
{
	env.queue.at(env.queue.now + 1000000000ULL, [this] { second(); });
	if (watcher)
		watcher->second();
	if (env.counters) {
		WorkAt w;
		for (const SimulatedRequester &q : requesters)
			if (q.r)
				w.tokens += q.r->tokens().out().size();
		for (const SimulatedNode &nd : nodes)
			for (int k = 0; k < WorkMeter::inputs; k++) {
				w.by_input[k].instructions += nd.machine.meter.work[k].instructions;
				w.by_input[k].inputs += nd.machine.meter.work[k].inputs;
			}
		work_by_second.push_back(std::move(w));
	}
}

// after each input of node n's process: what it was before it told to the watcher, and to who sees the moments in it
void SimulatedCluster::after_event(Machine &m)
{
	if (!m.node)
		return;
	const size_t n = (size_t)m.id;
	if (watcher)
		watcher->after(m.id, before[n]);
	NodeSays now(*m.node);
	moments.node(m.id, before[n], now);
	before[n] = std::move(now);
}

}	// namespace simulator
