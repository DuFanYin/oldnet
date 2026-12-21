#include "simulator/cluster/simulated_cluster.h"

#include "protocol/memory.h"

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
	: machine(c.world, i), store(c.world, machine), compute(c.world, machine, store)
{
}

// everything set up in the same order whatever the run is for (the run, or a counterfactual of it)
SimulatedCluster::SimulatedCluster(const Layout &l, const Link &k, const Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed_)
	: world(l, k, s, h, seed_), net(world.layout, world.set, n, world.queue, *this, seed_), rng_start(mix64(seed_, 0x7374617274ULL)), rng_fault(mix64(seed_, 0x6661756c74ULL))
{
	world.after_event = [this](Machine &m) { after_event(m); };
	nodes.reserve((size_t)world.layout.N);
	for (int i = 0; i < world.layout.N; i++)
		nodes.emplace_back(*this, i);
	deaths_at.assign((size_t)world.layout.N, 0);
	shard_at_death.assign((size_t)world.layout.N, -1);
	stopped_at.assign((size_t)world.layout.N, 0);
	for (int i = 0; i < world.layout.N; i++) {
		SimulatedNode &nd = nodes[(size_t)i];
		nd.machine.io = std::make_unique<NodeIo>(*this, i);
		nd.machine.coordinator_io = std::make_unique<CoordinatorIo>(*this, i);
		nd.store.shards = world.layout.stores[(size_t)i];
		nd.machine.take_message = [this](int to, Msg &&m) { takes_now(to, std::move(m)); };
	}
	for (int i = 0; i < world.layout.N; i++)	// each node starts at a time of its own within 100 ms
		world.queue.at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	world.queue.at(200000000ULL, [this] { net.init_talk(); });
	world.queue.at(1000000000ULL, [this] { second(); });
	if (world.host.device.memory > 0)
		world.queue.at(100000000ULL, [this] { mem_tick(); });
}

// a process starts: its memory empty, its storage as it is, holding no coordinator; it loads its home shard
void SimulatedCluster::start_node(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	nd.machine.incarnation++;
	const uint64_t life = ++nd.machine.life;
	nd.machine.power = Power::up;
	nd.compute.reset();
	nd.machine.on_resume.clear();
	nd.machine.held.clear();
	nd.machine.core_anew();
	nd.machine.requesters_known.clear();
	checkpoints_lost += nd.store.lose_unwritten();
	if (nd.machine.device) {
		nd.machine.moves += nd.machine.device->node.counts().moves;
		nd.machine.refused += nd.machine.device->node.counts().refused;
	}
	coordinators_ended(n);
	nd.machine.device = std::make_unique<protocol::Device>(world.layout, world.link, world.set, n, *nd.machine.io, *nd.machine.coordinator_io, nd.compute, nd.store);
	nd.machine.coordinators_counted = false;
	nd.machine.device->roles.simulation = &coordinator_simulation;
	nd.machine.device->roles.ending = [this, n](const Coordinator &c) {
		Machine::Outside o(nodes[(size_t)n].machine);	// the simulation's: the oracle's verdicts
		recomputations_begun(n, c);
		recomputations_told.erase({ n, c.request_id });
		CoordinatorTally &t = ended_coordinators[c.request_id];
		t.coordinators++;
		for (const Coordinator::Counts::Recomputation &r : c.counts().recomputations)
			t.begun.insert(r.begins);
		t.assigns += c.counts().assigns;
		t.attempt = std::max(t.attempt, c.attempt());
	};
	nd.invariants.restart();
	std::vector<StoredCheckpoint> checkpointed;
	for (const auto &[key, v] : nd.store.flash)
		checkpointed.push_back(StoredCheckpoint{ std::get<0>(key), std::get<1>(key), std::get<2>(key), v.second });
	nd.machine.device->node.start(world.queue.now, nd.machine.incarnation, nd.store.shards, checkpointed);
	after_event(nd.machine);
	world.queue.push(world.queue.now + 1 + rng_start.next() % nd.machine.device->node.tick_ns(), EventKind::tick, n, life);
	net_changed(life > 1);
}

int SimulatedCluster::add_requester(uint32_t request_id, std::vector<int32_t> prompt, int n_gen, double t_start_s)
{
	const int i = (int)requesters.size();
	if (!world.refs.count(request_id))
		world.refs[request_id] = reference(world, request_id, prompt, n_gen);
	requesters.emplace_back();
	net.add_requester();
	const int e = 2 * world.layout.N + i;
	SimulatedRequester &q = requesters.back();
	q.io = std::make_unique<RequesterIo>(*this, e);
	q.t_start = s_ns(t_start_s);
	q.up = std::make_unique<Uplink>(world.link);
	q.r = std::make_unique<Requester>(world.layout, world.set, *q.io, *q.up, e, request_id, std::move(prompt), n_gen);
	world.queue.at(q.t_start, [this, i, e, request_id] {
		if (world.frozen)
			return;
		log("simulation: requester " + std::to_string(e) + " starts request " + std::to_string(request_id));
		requesters[(size_t)i].r->start(world.queue.now);
		world.queue.push(world.queue.now, EventKind::requester_tick, i);
	});
	return i;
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
	case EventKind::wake:
		nodes[(size_t)e.a].machine.on_wake(e.b);
		break;
	case EventKind::requester_tick: {
		Requester &r = *requesters[(size_t)e.a].r;
		world.mix(0xc1 ^ (uint64_t)e.a);
		r.tick(world.queue.now);
		world.queue.push(world.queue.now + r.tick_ns(), EventKind::requester_tick, e.a);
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
		if (stop_before >= 0 && world.queue.next_no(t) == stop_before) {	// a counterfactual, at the event it judges
			replayed = world.hash == expect_hash;
			freeze();
		}
		event_hash = world.hash;
		if (!world.queue.next(t, e))
			break;
		dispatch(e);
		if (world.queue.now >= stale_next) {
			look_at_directories();
			stale_next = world.queue.now + 1000000000ULL;
		}
		if (stop && stop())
			return;
	}
	world.queue.now = t;
}

std::vector<const Coordinator *> SimulatedCluster::coordinators_of(uint32_t request_id) const
{
	std::vector<const Coordinator *> out;
	for (const SimulatedNode &nd : nodes)
		if (nd.machine.device && nd.machine.power != Power::off)
			if (auto it = nd.machine.device->roles.coordinators().find(request_id); it != nd.machine.device->roles.coordinators().end())
				out.push_back(it->second.get());
	return out;
}

std::vector<const Coordinator *> SimulatedCluster::all_coordinators() const
{
	std::vector<const Coordinator *> out;
	for (const SimulatedNode &nd : nodes)
		if (nd.machine.device && nd.machine.power != Power::off)
			for (const auto &[r, c] : nd.machine.device->roles.coordinators())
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

// its device's coordinators' work told once, as it stops (its device stays to be read until it starts again)
void SimulatedCluster::coordinators_ended(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	if (!nd.machine.device || nd.machine.coordinators_counted)
		return;
	nd.machine.coordinators_counted = true;
	for (const auto &[r, c] : nd.machine.device->roles.coordinators())
		if (nd.machine.device->roles.ending)
			nd.machine.device->roles.ending(*c);
}

void SimulatedCluster::look_at_directories()
{
	uint64_t entries = 0, stale = 0;
	for (int i = 0; i < world.layout.N; i++) {
		const Node *a = nodes[(size_t)i].machine.device ? &nodes[(size_t)i].machine.device->node : nullptr;
		if (!a || nodes[(size_t)i].machine.power == Power::off)
			continue;
		for (int x = 0; x < world.layout.N; x++) {
			const Node *b = nodes[(size_t)x].machine.device ? &nodes[(size_t)x].machine.device->node : nullptr;
			if (x == i || !b || nodes[(size_t)x].machine.power == Power::off)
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
		m += nd.machine.moves + (nd.machine.device ? nd.machine.device->node.counts().moves : 0);
	return m;
}

uint64_t SimulatedCluster::refused() const
{
	uint64_t m = 0;
	for (const SimulatedNode &nd : nodes)
		m += nd.machine.refused + (nd.machine.device ? nd.machine.device->node.counts().refused : 0);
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
	if (!nodes[(size_t)node].machine.knows(requester))
		nodes[(size_t)node].machine.requesters_known.push_back(requester);
}

// the one way into a process: a requester's at once; a node's, or a coordinator's its device holds, in its turn of the
// device's core; a stopped node's kernel holds it until the node runs again
void SimulatedCluster::take(int to, Msg &&m)
{
	if (world.layout.is_requester(to)) {
		tally(m);
		world.mix((uint64_t)to << 32 ^ (uint64_t)(uint32_t)m.h.src << 8 ^ std::to_underlying(m.h.type));
		requesters[(size_t)(to - 2 * world.layout.N)].r->message(world.queue.now, std::move(m));
		return;
	}
	SimulatedNode &nd = nodes[(size_t)world.layout.device_of(to)];
	if (nd.machine.power == Power::stopped) {
		nd.machine.held.emplace_back(to, std::move(m));
		return;
	}
	nd.machine.to_protocol(Machine::Pending{ Machine::Input::message, to, std::move(m), {} });
}

void SimulatedCluster::takes_now(int to, Msg &&m)
{
	const int from = m.h.src;
	SimulatedNode &nd = nodes[(size_t)world.layout.device_of(to)];
	nd.machine.charge(world.host.device.core.in);
	nd.machine.charge_work(world.host.model.work.message);
	if (m.h.type == MsgKind::relay && relay_header(m.h).carried.port) {	// the requester's address it passes on
		const int c = relayed_from(m);
		if (net.is_endpoint(c) && world.layout.is_requester(c))
			learn(nd.machine.id, c);
	}
	tally(m);
	world.mix((uint64_t)to << 32 ^ (uint64_t)(uint32_t)from << 8 ^ std::to_underlying(m.h.type));
	Machine::InProtocol in(nd.machine, Machine::Input::message, std::to_underlying(m.h.type));
	if (world.layout.is_coordinator(to)) {
		nd.machine.device->roles.message(world.queue.now, std::move(m));
		return;
	}
	if (watcher && (m.h.type == MsgKind::assign || m.h.type == MsgKind::relay)) {	// does it take a shard's farthest KV cache away
		const int was_on = nd.machine.device->node.assignment().shard();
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
			Machine::Outside o(nd.machine);	// the oracle's
			watcher->assigning(to, assign);
		}
		nd.machine.device->node.message(world.queue.now, std::move(m));
		if (nd.machine.device->node.assignment().shard() != was_on) {
			Machine::Outside o(nd.machine);
			watcher->assigned(to, was_on, by);
		}
		return;
	}
	nd.machine.device->node.message(world.queue.now, std::move(m));
}

void SimulatedCluster::net_changed(bool heal)
{
	if (net.paths_changed(heal))
		last_fault = world.queue.now;
}

// what a process sends goes to the network once its core has sent the first datagram of it
void SimulatedCluster::sent(int id, int from, int to, Msg &&m)
{
	const uint64_t t = nodes[(size_t)id].machine.sends(1);
	if (t <= world.queue.now)
		net.send(from, to, std::move(m));
	else
		nodes[(size_t)id].machine.later_for(t - world.queue.now, [this, from, to, m = std::move(m)]() mutable { net.send(from, to, std::move(m)); });
}

void SimulatedCluster::NodeIo::datagram(int to, Msg &&m)
{
	Machine::Outside o(sim.nodes[(size_t)id].machine);
	sim.sent(id, id, to, std::move(m));
}

void SimulatedCluster::CoordinatorIo::datagram(int to, Msg &&m)
{
	Machine::Outside o(sim.nodes[(size_t)id].machine);
	sim.sent(id, sim.world.layout.coordinator_of(id), to, std::move(m));
}

void SimulatedCluster::RequesterIo::wake_at(uint64_t t)
{
	sim.world.queue.at(std::max(t, sim.world.queue.now), [this] {
		if (Requester *r = sim.requesters[(size_t)(endpoint - 2 * sim.world.layout.N)].r.get())
			r->woken(sim.world.queue.now);
	});
}

void SimulatedCluster::NodeIo::datagrams_to(int to, std::vector<Msg> &&ms)
{
	Machine::Outside o(sim.nodes[(size_t)id].machine);
	const uint64_t t = sim.nodes[(size_t)id].machine.sends(ms.size());
	if (t <= sim.world.queue.now)
		sim.net.send_datagrams(id, to, std::move(ms));
	else
		sim.nodes[(size_t)id].machine.later_for(t - sim.world.queue.now, [this, to, ms = std::move(ms)]() mutable { sim.net.send_datagrams(id, to, std::move(ms)); });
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
		double mb = world.host.model.mem_base + world.host.model.mem_tok_kb * T / 1024 + nd.machine.device->node.counts().held_now / 1048576.0;
		for (const auto &[k, kv] : nd.compute.kv_caches)
			mb += world.host.model.graph_mb + world.host.model.kv_cache_kb * kv.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (world.host.device.memory > 0 && mb > world.host.device.memory / 1048576.0) {
			mem_over.push_back(std::format("at {:.3f} node {}: out of memory ({:.1f} MiB, {} requests, a step of {} tokens)", world.queue.now / 1e9, n, mb,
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
	if (nd.machine.power == Power::off)
		return;
	nd.machine.power = Power::off;
	nd.machine.storage.clear();
	deaths_at[(size_t)n] = world.queue.now;
	if (trace_file)
		trace(n, "fault=Stop node=" + std::to_string(n));
	shard_at_death[(size_t)n] = nd.machine.device ? nd.machine.device->node.assignment().shard() : -1;
	nd.machine.life++;
	coordinators_ended(n);
	nd.machine.held.clear();
	nd.machine.on_resume.clear();
	nd.machine.core_anew();
	nd.compute.reset();
	checkpoints_lost += nd.store.lose_unwritten();
	net.process_ended(n);
	net.process_ended(world.layout.coordinator_of(n));
	last_fault = world.queue.now;
	log("simulation: node " + std::to_string(n) + " off (was on shard " + std::to_string(shard_at_death[(size_t)n]) + ")");
}

void SimulatedCluster::restart(int n, bool wiped)
{
	if (nodes[(size_t)n].machine.power != Power::off)
		return;
	last_fault = world.queue.now;
	log("simulation: node " + std::to_string(n) + " restarts" + (wiped ? ", its storage wiped" : ""));
	if (trace_file)
		trace(n, "fault=Restart node=" + std::to_string(n) + " wiped=" + (wiped ? "1" : "0"));
	if (wiped) {
		storages_wiped++;
		nodes[(size_t)n].machine.incarnation = 0;
		nodes[(size_t)n].store.flash.clear();
	}
	start_node(n);
}

void SimulatedCluster::stop(int n)
{
	if (nodes[(size_t)n].machine.power != Power::up)
		return;
	nodes[(size_t)n].machine.power = Power::stopped;
	stopped_at[(size_t)n] = world.queue.now;
	last_fault = world.queue.now;
	log("simulation: node " + std::to_string(n) + " stopped");
	net_changed();
}

void SimulatedCluster::resume(int n)
{
	SimulatedNode &nd = nodes[(size_t)n];
	if (nd.machine.power != Power::stopped)
		return;
	nd.machine.power = Power::up;
	last_fault = world.queue.now;
	log("simulation: node " + std::to_string(n) + " runs again");
	std::deque<std::pair<int, Msg>> h = std::move(nd.machine.held);
	nd.machine.held.clear();
	for (auto &[to, m] : h)
		take(to, std::move(m));
	std::vector<std::function<void()>> r = std::move(nd.machine.on_resume);
	nd.machine.on_resume.clear();
	for (auto &fn : r)
		fn();
	nd.machine.drain_core();
	net_changed();
}

int SimulatedCluster::add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway)
{
	const int id = net.add_cut(a, b, oneway);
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
	if (checks)
		memory_held();
	if (world.counters) {
		WorkAt w;
		for (const SimulatedRequester &q : requesters)
			if (q.r)
				w.tokens += q.r->tokens().out().size();
		for (const SimulatedNode &nd : nodes) {
			for (int k = 0; k < 4; k++) {
				w.by_input[k].instructions += nd.machine.work[k].instructions;
				w.by_input[k].inputs += nd.machine.work[k].inputs;
			}
			for (const auto &[kind, m] : nd.machine.by_message) {
				w.by_message[kind].instructions += m.instructions;
				w.by_message[kind].inputs += m.inputs;
			}
		}
		work_by_second.push_back(std::move(w));
	}
	if (watcher)
		watcher->second();
}

// Every node's values, against what a node's budget counts of them (protocol/memory.h, the runtime's own sum): the stand-in
// model's bytes a token, its stage's all-reduces as one layer. Over it, the budget misses what the protocol holds: WRONG
void SimulatedCluster::memory_held()
{
	for (int n = 0; n < world.layout.N; n++) {
		const SimulatedNode &nd = nodes[(size_t)n];
		if (!nd.machine.incarnation || nd.machine.power == Power::off || !nd.machine.device)
			continue;
		const protocol::Node &node = nd.machine.device->node;
		const int q = node.assignment().shard();
		if (q < 0)
			continue;
		const int g = world.layout.stage(q);
		protocol::ValueBytes b;
		for (const protocol::AllreduceBytes &a : world.allreduce_bytes[(size_t)g]) {
			b.sums += a.added + (size_t)world.layout.P * a.own;
			b.partial_most = std::max<uint64_t>(b.partial_most, a.own + a.added);
		}
		b.hand = world.handed_bytes();
		b.handoff = std::max(world.handoff_bytes(g).added, g > 0 ? world.handoff_bytes(g - 1).added : 0);	// its own, or the stage before's
		const uint64_t most = protocol::request_values_most(world.layout, world.link, world.set, b).of_stage(1, false);
		for (const auto &[id, d] : node.requests()) {
			const uint64_t held = d.request.values().bytes();
			if (held <= most)
				continue;
			// by kind, stage or shard, all-reduce, slice: bytes, the first step, the last
			std::map<std::tuple<int, int, int, int>, std::tuple<uint64_t, int32_t, int32_t>> of;
			d.request.values().each([&](const protocol::ValueName &v, const protocol::Value &x) {
				auto [it, fresh] = of.try_emplace({ (int)v.kind, (int)v.at, (int)v.allreduce, (int)v.slice }, 0, v.step, v.step);
				auto &[bytes, first, last] = it->second;
				bytes += x.data ? x.data->size() : 0;
				first = std::min(first, v.step);
				last = std::max(last, v.step);
			});
			std::string kinds;
			for (const auto &[k, e] : of)
				kinds += std::format(" kind {} at {} all-reduce {} slice {}: {} bytes, steps {}-{};", std::get<0>(k), std::get<1>(k),
						     std::get<2>(k), std::get<3>(k), std::get<0>(e), std::get<1>(e), std::get<2>(e));
			world.log(std::format("node {}: WRONG: request {}'s values {} bytes, over the {} a node's budget counts (protocol/memory.h): done {}, "
					      "low watermark {};{}",
					      n, id, held, most, d.request.kv_cache().done(), d.request.heard.peers.low_watermark(), kinds));
		}
	}
}

void SimulatedCluster::freeze()
{
	world.frozen = true;
	coordinator_simulation.hold_done = true;
}

// after each input of node n's process: the recomputations its device's coordinators began (each told the watcher);
// its node's invariants, its coordinators', and its device holding the coordinators its node holds the role of
void SimulatedCluster::after_event(Machine &m)
{
	if (m.device)
		for (const auto &[r, c] : m.device->roles.coordinators())
			recomputations_begun(m.id, *c);
	if (!checks || !m.device)
		return;
	SimulatedNode &nd = nodes[(size_t)m.id];
	std::vector<std::string> bad = nd.invariants.check(m.device->node);
	if (m.device)
		for (const auto &[r, c] : m.device->roles.coordinators())
			for (std::string &b : nd.coordinator_invariants[r].check(r, observe(*c)))
				bad.push_back("node " + std::to_string(m.id) + ": " + std::move(b));
	const std::set<uint32_t> &roles = m.device->node.assignment().coordinators();
	bool same = m.device && m.device->roles.coordinators().size() == roles.size();
	if (same)
		for (const auto &[r, c] : m.device->roles.coordinators())
			same = same && roles.count(r) > 0;
	if (!same)
		bad.push_back(std::format("node {}: invariant: its device holds {} coordinators, not those of the {} requests its node holds the coordinator's role of",
					  m.id, m.device ? m.device->roles.coordinators().size() : 0, roles.size()));
	for (std::string &b : bad) {
		n_broken++;
		if (broken.size() < 20)
			broken.push_back(std::format("{:.3f} ", world.queue.now / 1e9) + b);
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
	std::println(trace_file, "{:.6f} {} {}", world.queue.now / 1e9, endpoint, line);
}

}	// namespace simulator
