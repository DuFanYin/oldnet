#include "simulator/cluster/simulated_cluster.h"

#include <cstdio>
#include <format>
#include <tuple>
#include <utility>

#include "simulator/cluster/fake_model.h"
#include "simulator/cluster/reference.h"

using namespace protocol;

namespace simulator {

SimulatedCluster::SimulatedNode::SimulatedNode(SimulatedCluster &c, int i)
	: machine(c.world, i), store(c.world, machine), compute(c.world, machine, store)
{
}

SimulatedCluster::SimulatedCluster(const Layout &l, const Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed_)
	: world(l, s, h, seed_), net(world.layout, n, world.queue, *this, seed_), rng_start(mix64(seed_, 0x7374617274ULL)),
	  rng_fault(mix64(seed_, 0x6661756c74ULL))
{
	world.after_event = [this](Machine &m) { after_event(m); };
	const int N = world.layout.N;
	nodes.reserve((size_t)N);
	for (int i = 0; i < N; i++)
		nodes.emplace_back(*this, i);
	deaths_at.assign((size_t)N, 0);
	shard_at_death.assign((size_t)N, -1);
	stopped_at.assign((size_t)N, 0);
	before.assign((size_t)N, NodeSays{});
	for (int i = 0; i < N; i++) {
		SimulatedNode &nd = nodes[(size_t)i];
		nd.machine.io = std::make_unique<NodeIo>(*this, i);
		nd.store.shards = world.layout.stores[(size_t)i];
		nd.store.tables = world.layout.tables_held(i);
		nd.machine.take_message = [this, i](int from, std::vector<char> &&d) { takes_now(i, from, std::move(d)); };
	}
	for (int i = 0; i < N; i++)	// each node starts at a time of its own within 100 ms
		world.queue.at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	world.queue.at(200000000ULL, [this] { net.init_talk(); });
	world.queue.at(1000000000ULL, [this] { second(); });
	if (world.host.device.memory > 0)
		world.queue.at(100000000ULL, [this] { mem_tick(); });
}

// a process starts: its memory empty, its storage as it is; it loads its home shard
void SimulatedCluster::start_node(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	nd.machine.incarnation++;
	const uint64_t life = ++nd.machine.life;
	nd.machine.power = Power::up;
	// its device boots: its clock 1 to 5 s at its process's start, whatever it was before
	nd.machine.booted = world.queue.now;
	nd.machine.boot_clock = s_ns(1) + mix64(world.seed ^ 0x626f6f74, (uint64_t)n << 32 | nd.machine.incarnation) % s_ns(4);
	nd.compute.reset();
	nd.machine.on_resume.clear();
	nd.machine.held.clear();
	nd.machine.core_anew();
	nd.machine.requesters_known.clear();
	checkpoints_lost += nd.store.lose_unwritten();
	if (nd.machine.node)
		nd.machine.past += nd.machine.node->counts();
	nd.machine.node = std::make_unique<Node>(world.layout, world.shape, world.set, n, *nd.machine.io, nd.compute, nd.store);
	std::vector<StoredCheckpoint> checkpointed;
	for (const auto &[key, v] : nd.store.flash)
		checkpointed.push_back(StoredCheckpoint{ key, v.second });
	{
		Machine::InProtocol in(nd.machine, Machine::Input::call);
		// its life: the incarnation, and a draw of its own (of the seed: the same seed, the same run)
		const Life l{ nd.machine.incarnation, (uint32_t)mix64(world.seed ^ 0x64726177, (uint64_t)n << 32 | life) };
		nd.machine.node->start(nd.machine.clock(), l, nd.store.shards, nd.store.tables, checkpointed);
	}
	before[(size_t)n] = NodeSays(*nd.machine.node);
	world.queue.push(world.queue.now + 1 + rng_start.next() % nd.machine.node->tick_ns(), EventKind::tick, n, life);
	net_changed(life > 1);
}

int SimulatedCluster::add_requester(std::vector<int32_t> prompt, int n_gen, double t_start_s, double gap_s)
{
	const int i = (int)requesters.size();
	const uint32_t request = (uint32_t)i + 1;
	world.refs[request] = reference(world, request, prompt, n_gen);
	requesters.emplace_back();
	net.add_requester();
	const int e = world.layout.N + i;
	SimulatedRequester &q = requesters.back();
	q.io = std::make_unique<RequesterIo>(*this, e);
	q.t_start = s_ns(t_start_s);
	if (gap_s >= 0 && i > 0)
		q.gap = s_ns(gap_s);
	q.r = std::make_unique<Requester>(world.layout, world.shape, world.set, *q.io, e, 1, std::move(prompt), n_gen);
	if (!q.gap)
		world.queue.at(q.t_start, [this, i] { start_requester(i); });
	return i;
}

void SimulatedCluster::start_requester(int i)
{
	SimulatedRequester &q = requesters[(size_t)i];
	if (world.frozen || q.started)
		return;
	if (q.power == Power::off) {
		requester_ends(i);
		return;
	}
	q.started = true;
	log(std::format("simulation: requester {} starts request {}", world.layout.N + i, i + 1));
	q.r->start(world.queue.now);
	moments.asks();
	world.queue.push(world.queue.now, EventKind::requester_tick, i);
}

void SimulatedCluster::requester_ends(int i)
{
	if ((size_t)i + 1 >= requesters.size())
		return;
	const SimulatedRequester &next = requesters[(size_t)i + 1];
	if (!next.started && next.gap)
		world.queue.at(std::max(next.t_start, world.queue.now + *next.gap), [this, k = i + 1] { start_requester(k); });
}

void SimulatedCluster::dispatch(Event &e)
{
	switch (e.kind) {
	case EventKind::call:
		world.queue.take(e.slot)();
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
		world.mix(0xc1 ^ (uint64_t)e.a);
		if (q.power == Power::up)
			q.r->tick(world.queue.now);
		if (q.r->done())
			requester_ends(e.a);
		world.queue.push(world.queue.now + q.r->tick_ns(), EventKind::requester_tick, e.a);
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
		if (!world.queue.next(t, e))
			break;
		dispatch(e);
		if (stop && stop())
			return;
	}
	world.queue.now = t;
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
		world.mix((uint64_t)to << 32 ^ (uint64_t)(uint32_t)from << 8 ^ d.size());
		SimulatedRequester &q = requester(to);
		if (q.power == Power::stopped) {
			q.held.emplace_back(from, std::move(d));
			return;
		}
		Requester &r = *q.r;
		const size_t had = r.tokens().out().size();
		r.message(world.queue.now, from, std::move(d));
		moments.tokens(had, r.tokens().out().size(), (size_t)r.request().n_gen);
		return;
	}
	SimulatedNode &nd = nodes[(size_t)to];
	if (nd.machine.power == Power::stopped) {
		if (!nd.machine.frozen)
			nd.machine.held.emplace_back(from, std::move(d));
		return;
	}
	const Machine::Input kind = world.bulk(d) ? Machine::Input::bulk : Machine::Input::message;
	nd.machine.to_protocol(Machine::Pending{ kind, from, std::move(d), {} });
}

void SimulatedCluster::takes_now(int to, int from, std::vector<char> &&d)
{
	SimulatedNode &nd = nodes[(size_t)to];
	nd.machine.charge(world.host.device.core.in);
	const bool bulk = world.bulk(d);
	nd.machine.charge_work(bulk ? world.host.model.work.bulk_in : world.host.model.work.message);
	world.mix((uint64_t)to << 32 ^ (uint64_t)(uint32_t)from << 8 ^ d.size());
	Machine::InProtocol in(nd.machine, bulk ? Machine::Input::bulk : Machine::Input::message);
	nd.machine.node->input(nd.machine.clock(), Arrived{ from, std::move(d) });
}

void SimulatedCluster::net_changed(bool heal)
{
	if (net.paths_changed(heal))
		last_fault = world.queue.now;
}

// what a process sends goes to the network once its core has sent it
void SimulatedCluster::NodeIo::send(int to, std::vector<char> &&d)
{
	Machine &m = sim.nodes[(size_t)id].machine;
	Machine::Outside o(m);
	const uint64_t t = m.sends(sim.world.bulk(d));
	if (t <= sim.world.queue.now)
		sim.net.send(id, to, std::move(d));
	else
		m.later_for(t - sim.world.queue.now, [this, to, d = std::move(d)]() mutable { sim.net.send(id, to, std::move(d)); });
}

void SimulatedCluster::NodeIo::log(const std::string &line)
{
	Machine::Outside o(sim.nodes[(size_t)id].machine);
	sim.log(line);
}

void SimulatedCluster::mem_tick()
{
	world.queue.at(world.queue.now + 100000000ULL, [this] { mem_tick(); });
	bool off = false;
	for (int n = 0; n < world.layout.N; n++) {
		SimulatedNode &nd = nodes[(size_t)n];
		if (!alive(n))
			continue;
		int T = 1;
		for (const auto &[k, r] : nd.compute.steps)
			if (r.begun)
				T = std::max(T, r.job.T);
		double mb = world.host.model.mem_base + world.host.model.mem_tok_kb * T / 1024 + (double)nd.machine.node->held_bytes() / 1048576.0;
		for (const auto &[k, kv] : nd.compute.kv_caches)
			mb += world.host.model.graph_mb + world.host.model.kv_cache_kb * kv.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (world.host.device.memory > 0 && mb > (double)world.host.device.memory / 1048576.0) {
			mem_over.push_back(std::format("at {:.3f} node {}: out of memory ({:.1f} MiB, a step of {} tokens)", world.queue.now / 1e9, n, mb, T));
			log("simulation: " + mem_over.back());
			power_off(n);
			off = true;
		}
	}
	if (off)
		net_changed();
}

void SimulatedCluster::power_off(int n)
{
	if (!net.is_node(n)) {
		SimulatedRequester &q = requester(n);
		if (q.power == Power::off)
			return;
		q.power = Power::off;
		q.held.clear();
		last_fault = world.queue.now;
		log(std::format("simulation: requester {} gone", n));
		if (q.started)
			requester_ends(n - world.layout.N);
		return;
	}
	SimulatedNode &nd = nodes[(size_t)n];
	if (nd.machine.power == Power::off)
		return;
	nd.machine.power = Power::off;
	nd.machine.storage_lost();
	deaths_at[(size_t)n] = world.queue.now;
	shard_at_death[(size_t)n] = nd.machine.node ? nd.machine.node->shard() : -1;
	nd.machine.life++;
	nd.machine.held.clear();
	nd.machine.on_resume.clear();
	nd.machine.core_anew();
	nd.compute.reset();
	checkpoints_lost += nd.store.lose_unwritten();
	last_fault = world.queue.now;
	log(std::format("simulation: node {} off (was on shard {})", n, shard_at_death[(size_t)n]));
}

void SimulatedCluster::restart(int n, bool wiped)
{
	if (nodes[(size_t)n].machine.power != Power::off)
		return;
	nodes[(size_t)n].machine.back = false;
	last_fault = world.queue.now;
	log(std::format("simulation: node {} restarts{}", n, wiped ? ", its storage wiped" : ""));
	start_node(n);
}

void SimulatedCluster::wipe(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	storages_wiped++;
	last_wipe = world.queue.now;
	nd.machine.incarnation = 0;
	nd.store.flash.clear();
	nd.store.shards.clear();
	nd.store.tables.clear();
}

bool SimulatedCluster::can_lose(const std::set<int> &xs, Loss loss)
{
	std::set<int> there;
	for (int x = 0; x < world.layout.N; x++)
		if (comes_back(x) && !(loss == Loss::node && xs.count(x)))
			there.insert(x);
	if (loss == Loss::node)
		return feasible(there);
	std::vector<std::pair<int, std::pair<std::set<int>, std::set<int>>>> held;	// what the storages have now: put back
	for (int x : xs)
		if (net.is_node(x)) {
			FakeStorage &s = nodes[(size_t)x].store;
			held.push_back({ x, { s.shards, s.tables } });
			for (int q : loss == Loss::storage ? held.back().second.first : s.shards_unwritten)
				s.shards.erase(q);
			for (int g : loss == Loss::storage ? held.back().second.second : s.tables_unwritten)
				s.tables.erase(g);
		}
	const bool ok = feasible(there);
	for (auto &[x, had] : held)
		std::tie(nodes[(size_t)x].store.shards, nodes[(size_t)x].store.tables) = std::move(had);
	return ok;
}

void SimulatedCluster::stop(int n, bool frozen)
{
	Power &power = net.is_node(n) ? nodes[(size_t)n].machine.power : requester(n).power;
	if (power != Power::up)
		return;
	power = Power::stopped;
	if (net.is_node(n)) {
		nodes[(size_t)n].machine.frozen = frozen;
		stopped_at[(size_t)n] = world.queue.now;
	}
	last_fault = world.queue.now;
	log(std::format("simulation: {} {} stopped{}", net.is_node(n) ? "node" : "requester", n, frozen ? ", its kernel too" : ""));
	net_changed();
}

void SimulatedCluster::resume(int n)
{
	if (!net.is_node(n)) {
		SimulatedRequester &q = requester(n);
		if (q.power != Power::stopped)
			return;
		q.power = Power::up;
		last_fault = world.queue.now;
		log(std::format("simulation: requester {} runs again", n));
		for (auto &[from, d] : std::exchange(q.held, {}))
			take(n, from, std::move(d));
		net_changed();
		return;
	}
	SimulatedNode &nd = nodes[(size_t)n];
	if (nd.machine.power != Power::stopped)
		return;
	nd.machine.power = Power::up;
	last_fault = world.queue.now;
	log("simulation: node " + std::to_string(n) + " runs again");
	std::deque<std::pair<int, std::vector<char>>> h = std::move(nd.machine.held);
	nd.machine.held.clear();
	for (auto &[from, d] : h)
		take(n, from, std::move(d));
	std::vector<std::function<void()>> r = std::move(nd.machine.on_resume);
	nd.machine.on_resume.clear();
	for (auto &fn : r)
		fn();
	nd.machine.drain_core();
	net_changed();
}

int SimulatedCluster::add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway, bool for_good)
{
	const int id = net.add_cut(a, b, oneway, for_good);
	last_fault = world.queue.now;
	net_changed();
	return id;
}

void SimulatedCluster::remove_cut(int id)
{
	net.remove_cut(id);
	last_fault = world.queue.now;
	net_changed();
}

void SimulatedCluster::second()
{
	world.queue.at(world.queue.now + 1000000000ULL, [this] { second(); });
	if (watcher)
		watcher->second();
	if (world.counters) {
		WorkAt w;
		for (const SimulatedRequester &q : requesters)
			if (q.r)
				w.tokens += q.r->tokens().out().size();
		for (const SimulatedNode &nd : nodes)
			for (int k = 0; k < Machine::inputs; k++) {
				w.by_input[k].instructions += nd.machine.work[k].instructions;
				w.by_input[k].inputs += nd.machine.work[k].inputs;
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
	if (watcher) {
		Machine::Outside o(m);
		watcher->after(m.id, before[n]);
	}
	NodeSays now(*m.node);
	moments.node(m.id, before[n], now);
	before[n] = std::move(now);
}

}	// namespace simulator
