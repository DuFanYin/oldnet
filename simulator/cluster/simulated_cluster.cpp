#include "simulator/cluster/simulated_cluster.h"

#include <cstdio>
#include <format>
#include <print>
#include <utility>

#include "protocol/relay.h"
#include "simulator/cluster/fake_model.h"
#include "simulator/cluster/reference.h"

using namespace protocol;

namespace simulator {

SimulatedCluster::SimulatedNode::SimulatedNode(SimulatedCluster &c, int i)
	: Machine(c, i), store(c, *this), compute(c, *this, store, c.net, c, [&c](int n) -> const FakeCompute & { return c.nodes[n].compute; })
{
}

// everything set up in the same order whatever the run is for (the run, or a counterfactual of it)
SimulatedCluster::SimulatedCluster(const Layout &l, const Link &k, const Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed_)
	: World(l, k, s, h, seed_), net(layout, set, n, *this, *this, seed_), rng_start(mix64(seed_, 0x7374617274ULL)), rng_fault(mix64(seed_, 0x6661756c74ULL))
{
	nodes.reserve((size_t)layout.N);
	for (int i = 0; i < layout.N; i++)
		nodes.emplace_back(*this, i);
	deaths_at.assign((size_t)layout.N, 0);
	shard_at_death.assign((size_t)layout.N, -1);
	stopped_at.assign((size_t)layout.N, 0);
	for (int i = 0; i < layout.N; i++) {
		SimulatedNode &nd = nodes[(size_t)i];
		nd.io = std::make_unique<NodeIo>(*this, i);
		nd.coordinator_io = std::make_unique<CoordinatorIo>(*this, i);
		nd.store.shards = layout.stores[(size_t)i];
		nd.take_message = [this](int to, Msg &&m) { takes_now(to, std::move(m)); };
	}
	for (int i = 0; i < layout.N; i++)	// each node starts at a time of its own within 100 ms
		at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	at(200000000ULL, [this] { net.init_talk(); });
	at(1000000000ULL, [this] { net.sweep(); });
	at(1000000000ULL, [this] { second(); });
	if (host.device.memory > 0)
		at(100000000ULL, [this] { mem_tick(); });
}

// a process starts: its memory empty, its storage as it is, holding no coordinator; it loads its home shard
void SimulatedCluster::start_node(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	nd.incarnation++;
	const uint64_t life = ++nd.life;
	nd.power = Power::up;
	nd.compute.reset();
	nd.on_resume.clear();
	nd.held.clear();
	nd.core_anew();
	nd.requesters_known.clear();
	checkpoints_lost += nd.store.lose_unwritten();
	if (nd.protocol) {
		nd.moves += nd.protocol->counts().moves;
		nd.refused += nd.protocol->counts().refused;
	}
	coordinators_ended(n);
	nd.roles = std::make_unique<CoordinatorRoles>(layout, set, n, *nd.coordinator_io, [this, n](uint64_t t, uint32_t r) {
		nodes[(size_t)n].protocol->coordinator_ended(t, r);
	});
	nd.roles->simulation = &coordinator_simulation;
	nd.roles->ending = [this, n](const Coordinator &c) {
		Machine::Outside o(nodes[(size_t)n]);	// the simulation's: the oracle's verdicts
		recomputations_begun(n, c);
		recomputations_told.erase({ n, c.request_id });
		CoordinatorTally &t = ended_coordinators[c.request_id];
		t.coordinators++;
		for (const Coordinator::Counts::Recomputation &r : c.counts().recomputations)
			t.begun.insert(r.begins);
		t.assigns += c.counts().assigns;
		t.attempt = std::max(t.attempt, c.attempt());
	};
	nd.protocol = std::make_unique<Node>(layout, link, set, n, *nd.io, nd.compute, nd.store, *nd.roles);
	nd.invariants.restart();
	std::vector<StoredCheckpoint> checkpointed;
	for (const auto &[key, v] : nd.store.flash)
		checkpointed.push_back(StoredCheckpoint{ std::get<0>(key), std::get<1>(key), std::get<2>(key), v.second });
	nd.protocol->start(now, nd.incarnation, nd.store.shards, checkpointed);
	after_event(nd);
	push(now + 1 + rng_start.next() % nd.protocol->tick_ns(), EventKind::tick, n, life);
	net_changed(life > 1);
}

int SimulatedCluster::add_requester(uint32_t request_id, std::vector<int32_t> prompt, int n_gen, double t_start_s)
{
	const int i = (int)requesters.size();
	if (!refs.count(request_id))
		refs[request_id] = reference(*this, request_id, prompt, n_gen);
	requesters.emplace_back();
	net.add_requester();
	const int e = 2 * layout.N + i;
	SimulatedRequester &q = requesters.back();
	q.io = std::make_unique<RequesterIo>(*this, e);
	q.t_start = s_ns(t_start_s);
	q.r = std::make_unique<Requester>(layout, set, *q.io, e, request_id, std::move(prompt), n_gen);
	at(q.t_start, [this, i, e, request_id] {
		if (frozen)
			return;
		log("simulation: requester " + std::to_string(e) + " starts request " + std::to_string(request_id));
		requesters[(size_t)i].r->start(now);
		push(now, EventKind::requester_tick, i);
	});
	return i;
}

void SimulatedCluster::dispatch(Event &e)
{
	switch (e.kind) {
	case EventKind::call:
		EventQueue::take(e.slot)();
		break;
	case EventKind::device_call:
		nodes[(size_t)e.a].on_call(e.b, e.slot);
		break;
	case EventKind::tick:
		nodes[(size_t)e.a].on_tick(e.b);
		break;
	case EventKind::core_turn:
		nodes[(size_t)e.a].on_core_turn(e.b);
		break;
	case EventKind::wake:
		nodes[(size_t)e.a].on_wake(e.b);
		break;
	case EventKind::requester_tick: {
		Requester &r = *requesters[(size_t)e.a].r;
		mix(0xc1 ^ (uint64_t)e.a);
		r.tick(now);
		push(now + r.tick_ns(), EventKind::requester_tick, e.a);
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
		if (stop_before >= 0 && next_no(t) == stop_before) {	// a counterfactual, at the event it judges
			replayed = hash == expect_hash;
			freeze();
		}
		event_hash = hash;
		if (!next(t, e))
			break;
		dispatch(e);
		if (now >= stale_next) {
			look_at_directories();
			stale_next = now + 1000000000ULL;
		}
		if (stop && stop())
			return;
	}
	now = t;
}

std::vector<const Coordinator *> SimulatedCluster::coordinators_of(uint32_t request_id) const
{
	std::vector<const Coordinator *> out;
	for (const SimulatedNode &nd : nodes)
		if (nd.roles && nd.power != Power::off)
			if (auto it = nd.roles->coordinators().find(request_id); it != nd.roles->coordinators().end())
				out.push_back(it->second.get());
	return out;
}

std::vector<const Coordinator *> SimulatedCluster::all_coordinators() const
{
	std::vector<const Coordinator *> out;
	for (const SimulatedNode &nd : nodes)
		if (nd.roles && nd.power != Power::off)
			for (const auto &[r, c] : nd.roles->coordinators())
				out.push_back(c.get());
	return out;
}

SimulatedCluster::CoordinatorTally SimulatedCluster::coordinator_tally(uint32_t request_id) const
{
	auto it = ended_coordinators.find(request_id);
	CoordinatorTally t = it != ended_coordinators.end() ? it->second : CoordinatorTally{};
	for (const Coordinator *c : coordinators_of(request_id)) {
		t.coordinators++;
		for (const Coordinator::Counts::Recomputation &r : c->counts().recomputations)
			t.begun.insert(r.begins);
		t.assigns += c->counts().assigns;
		t.attempt = std::max(t.attempt, c->attempt());
	}
	return t;
}

const Requester *SimulatedCluster::requester_of(uint32_t request_id) const
{
	for (const SimulatedRequester &q : requesters)
		if (q.r && q.r->request_id == request_id)
			return q.r.get();
	return nullptr;
}

void SimulatedCluster::coordinators_ended(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	if (!nd.roles)
		return;
	for (const auto &[r, c] : nd.roles->coordinators())
		if (nd.roles->ending)
			nd.roles->ending(*c);
	nd.roles.reset();
}

void SimulatedCluster::look_at_directories()
{
	uint64_t entries = 0, stale = 0;
	for (int i = 0; i < layout.N; i++) {
		const Node *a = nodes[(size_t)i].protocol.get();
		if (!a || nodes[(size_t)i].power == Power::off)
			continue;
		for (int x = 0; x < layout.N; x++) {
			const Node *b = nodes[(size_t)x].protocol.get();
			if (x == i || !b || nodes[(size_t)x].power == Power::off)
				continue;
			entries++;
			stale += a->directory()[x].version < b->assignment().version();
		}
	}
	if (!entries)
		return;
	const double s = (double)stale / (double)entries;
	stale_sum += s;
	stale_most = std::max(stale_most, s);
	stale_looks++;
}

uint64_t SimulatedCluster::moves() const
{
	uint64_t m = 0;
	for (const SimulatedNode &nd : nodes)
		m += nd.moves + (nd.protocol ? nd.protocol->counts().moves : 0);
	return m;
}

uint64_t SimulatedCluster::refused() const
{
	uint64_t m = 0;
	for (const SimulatedNode &nd : nodes)
		m += nd.refused + (nd.protocol ? nd.protocol->counts().refused : 0);
	return m;
}

void SimulatedCluster::tally(const Msg &m)
{
	delivered++;
	by_kind[std::to_underlying(m.h.type)]++;
	bytes += m.data.size();
	if (m.h.type == MsgKind::record) {
		auto &r = records[why_of(m.h)];
		r.first++;
		r.second += sizeof(MsgHeader) + m.data.size();
	}
}

void SimulatedCluster::learn(int node, int requester)
{
	if (!nodes[(size_t)node].knows(requester))
		nodes[(size_t)node].requesters_known.push_back(requester);
}

// the one way into a process: a requester's at once; a node's, or a coordinator's its device holds, in its turn of the
// device's core; a stopped node's kernel holds it until the node runs again
void SimulatedCluster::take(int to, Msg &&m)
{
	if (layout.is_requester(to)) {
		tally(m);
		mix((uint64_t)to << 32 ^ (uint64_t)(uint32_t)m.h.src << 8 ^ std::to_underlying(m.h.type));
		requesters[(size_t)(to - 2 * layout.N)].r->message(now, std::move(m));
		return;
	}
	SimulatedNode &nd = nodes[(size_t)layout.device_of(to)];
	if (nd.power == Power::stopped) {
		nd.held.emplace_back(to, std::move(m));
		return;
	}
	nd.to_protocol(Machine::Pending{ Machine::Input::message, to, std::move(m), {} });
}

void SimulatedCluster::takes_now(int to, Msg &&m)
{
	const int from = m.h.src;
	SimulatedNode &nd = nodes[(size_t)layout.device_of(to)];
	nd.charge(host.device.core.in);
	nd.charge_work(host.model.work.message);
	if (m.h.type == MsgKind::relay && relay_header(m.h).carried.port) {	// the requester's address it passes on
		const int c = relayed_from(m);
		if (net.is_endpoint(c) && layout.is_requester(c))
			learn(nd.id, c);
	}
	tally(m);
	mix((uint64_t)to << 32 ^ (uint64_t)(uint32_t)from << 8 ^ std::to_underlying(m.h.type));
	Machine::InProtocol in(nd, Machine::Input::message, std::to_underlying(m.h.type));
	if (layout.is_coordinator(to)) {
		nd.roles->message(now, std::move(m));
		return;
	}
	if (watcher && (m.h.type == MsgKind::assign || m.h.type == MsgKind::relay)) {	// does it take a shard's farthest KV cache away
		const int was_on = nd.protocol->assignment().shard();
		int by = from;
		Msg inner;
		const Msg *assign = nullptr;
		if (m.h.type == MsgKind::assign)
			assign = &m;
		else if (relay_header(m.h).to == to && unpack_inner(m.data, inner) && inner.h.type == MsgKind::assign) {
			assign = &inner;
			by = inner.h.src;
		}
		{
			Machine::Outside o(nd);	// the oracle's
			watcher->assigning(to, assign);
		}
		nd.protocol->message(now, std::move(m));
		if (nd.protocol->assignment().shard() != was_on) {
			Machine::Outside o(nd);
			watcher->assigned(to, was_on, by);
		}
		return;
	}
	nd.protocol->message(now, std::move(m));
}

void SimulatedCluster::net_changed(bool heal)
{
	if (net.paths_changed(heal))
		last_fault = now;
}

// what a process sends goes to the network once its core has sent the first datagram of it
void SimulatedCluster::sent(int id, int from, int to, Msg &&m, bool reliable)
{
	const uint64_t t = nodes[(size_t)id].sends(1);
	if (t <= now)
		net.send(from, to, std::move(m), reliable);
	else
		nodes[(size_t)id].later_for(t - now, [this, from, to, reliable, m = std::move(m)]() mutable { net.send(from, to, std::move(m), reliable); });
}

void SimulatedCluster::NodeIo::send(int to, Msg &&m)
{
	Machine::Outside o(sim.nodes[(size_t)id]);
	sim.sent(id, id, to, std::move(m), true);
}

void SimulatedCluster::NodeIo::datagram(int to, Msg &&m)
{
	Machine::Outside o(sim.nodes[(size_t)id]);
	sim.sent(id, id, to, std::move(m), false);
}

void SimulatedCluster::CoordinatorIo::send(int to, Msg &&m)
{
	Machine::Outside o(sim.nodes[(size_t)id]);
	sim.sent(id, sim.layout.coordinator_of(id), to, std::move(m), true);
}

void SimulatedCluster::CoordinatorIo::datagram(int to, Msg &&m)
{
	Machine::Outside o(sim.nodes[(size_t)id]);
	sim.sent(id, sim.layout.coordinator_of(id), to, std::move(m), false);
}

void SimulatedCluster::NodeIo::datagrams_to(int to, std::vector<Msg> &&ms)
{
	Machine::Outside o(sim.nodes[(size_t)id]);
	const uint64_t t = sim.nodes[(size_t)id].sends(ms.size());
	if (t <= sim.now)
		sim.net.send_datagrams(id, to, std::move(ms));
	else
		sim.nodes[(size_t)id].later_for(t - sim.now, [this, to, ms = std::move(ms)]() mutable { sim.net.send_datagrams(id, to, std::move(ms)); });
}

void SimulatedCluster::mem_tick()
{
	at(now + 100000000ULL, [this] { mem_tick(); });
	bool off = false;
	for (int n = 0; n < layout.N; n++) {
		SimulatedNode &nd = nodes[(size_t)n];
		if (!alive(n))
			continue;
		int T = 1;
		for (const auto &[k, r] : nd.compute.steps)
			if (r.begun)
				T = std::max(T, r.job.T);
		double mb = host.model.mem_base + host.model.mem_tok_kb * T / 1024 + nd.protocol->counts().held_now / 1048576.0;
		for (const auto &[k, kv] : nd.compute.kv_caches)
			mb += host.model.graph_mb + host.model.kv_cache_kb * kv.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (host.device.memory > 0 && mb > host.device.memory / 1048576.0) {
			mem_over.push_back(std::format("at {:.3f} node {}: out of memory ({:.1f} MiB, {} requests, a step of {} tokens)", now / 1e9, n, mb,
						       nd.compute.kv_caches.size(), T));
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
	SimulatedNode &nd = nodes[(size_t)n];
	if (nd.power == Power::off)
		return;
	nd.power = Power::off;
	nd.storage.clear();
	deaths_at[(size_t)n] = now;
	if (trace_file)
		trace(n, "fault=Stop node=" + std::to_string(n));
	shard_at_death[(size_t)n] = nd.protocol ? nd.protocol->assignment().shard() : -1;
	nd.life++;
	coordinators_ended(n);
	nd.held.clear();
	nd.on_resume.clear();
	nd.core_anew();
	nd.compute.reset();
	checkpoints_lost += nd.store.lose_unwritten();
	net.process_ended(n);
	net.process_ended(layout.coordinator_of(n));
	last_fault = now;
	log("simulation: node " + std::to_string(n) + " off (was on shard " + std::to_string(shard_at_death[(size_t)n]) + ")");
}

void SimulatedCluster::restart(int n, bool wiped)
{
	if (nodes[(size_t)n].power != Power::off)
		return;
	last_fault = now;
	log("simulation: node " + std::to_string(n) + " restarts" + (wiped ? ", its storage wiped" : ""));
	if (trace_file)
		trace(n, "fault=Restart node=" + std::to_string(n) + " wiped=" + (wiped ? "1" : "0"));
	if (wiped) {
		storages_wiped++;
		nodes[(size_t)n].incarnation = 0;
		nodes[(size_t)n].store.flash.clear();
	}
	start_node(n);
}

void SimulatedCluster::stop(int n)
{
	if (nodes[(size_t)n].power != Power::up)
		return;
	nodes[(size_t)n].power = Power::stopped;
	stopped_at[(size_t)n] = now;
	last_fault = now;
	log("simulation: node " + std::to_string(n) + " stopped");
	net_changed();
}

void SimulatedCluster::resume(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	if (nd.power != Power::stopped)
		return;
	nd.power = Power::up;
	last_fault = now;
	log("simulation: node " + std::to_string(n) + " runs again");
	std::deque<std::pair<int, Msg>> h = std::move(nd.held);
	nd.held.clear();
	for (auto &[to, m] : h)
		take(to, std::move(m));
	std::vector<std::function<void()>> r = std::move(nd.on_resume);
	nd.on_resume.clear();
	for (auto &fn : r)
		fn();
	nd.drain_core();
	net_changed();
}

int SimulatedCluster::add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway)
{
	const int id = net.add_cut(a, b, oneway);
	last_fault = now;
	net_changed();
	return id;
}

void SimulatedCluster::remove_cut(int id)
{
	net.remove_cut(id);
	last_fault = now;
	net_changed();
}

void SimulatedCluster::second()
{
	at(now + 1000000000ULL, [this] { second(); });
	if (watcher)
		watcher->second();
}

void SimulatedCluster::freeze()
{
	frozen = true;
	coordinator_simulation.hold_done = true;
}

// after each input of node n's process: the recomputations its device's coordinators began (each told the watcher);
// its node's invariants, its coordinators', and its device holding the coordinators its node holds the role of
void SimulatedCluster::after_event(Machine &m)
{
	if (m.roles)
		for (const auto &[r, c] : m.roles->coordinators())
			recomputations_begun(m.id, *c);
	if (!checks || !m.protocol)
		return;
	SimulatedNode &nd = nodes[(size_t)m.id];
	std::vector<std::string> bad = nd.invariants.check(*m.protocol);
	if (m.roles)
		for (const auto &[r, c] : m.roles->coordinators())
			for (std::string &b : nd.coordinator_invariants[r].check(r, observe(*c)))
				bad.push_back("node " + std::to_string(m.id) + ": " + std::move(b));
	const std::set<uint32_t> &roles = m.protocol->assignment().coordinators();
	bool same = m.roles && m.roles->coordinators().size() == roles.size();
	if (same)
		for (const auto &[r, c] : m.roles->coordinators())
			same = same && roles.count(r) > 0;
	if (!same)
		bad.push_back(std::format("node {}: invariant: its device holds {} coordinators, not those of the {} requests its node holds the coordinator's role of",
					  m.id, m.roles ? m.roles->coordinators().size() : 0, roles.size()));
	for (std::string &b : bad) {
		n_broken++;
		if (broken.size() < 20)
			broken.push_back(std::format("{:.3f} ", now / 1e9) + b);
	}
}

void SimulatedCluster::recomputations_begun(int n, const Coordinator &c)
{
	size_t &told = recomputations_told[{ n, c.request_id }];
	const std::vector<Coordinator::Counts::Recomputation> &rs = c.counts().recomputations;
	for (; told < rs.size(); told++) {
		const int k = recomputations++;
		if (watcher)
			watcher->recomputing(c, rs[told], k);
	}
}

void SimulatedCluster::trace(int endpoint, const std::string &line)
{
	std::println(trace_file, "{:.6f} {} {}", now / 1e9, endpoint, line);
}

}	// namespace simulator
