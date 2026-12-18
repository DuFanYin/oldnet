#include "simulator/cluster/simulated_cluster.h"

#include <cstdio>
#include <format>
#include <print>
#include <utility>

using namespace protocol;

namespace simulator {

// Everything a run has is set up here, in the same order whatever the run is for (the run itself or
// a counterfactual of it): the same seed gives the same events.
SimulatedCluster::SimulatedCluster(const Layout &l, const Link &k, const Settings &s, const NetConfig &n, const SimulationConfig &h, uint64_t seed_)
	: SimulationEnvironment(l, k, s, h, seed_), net(layout, set, n, *this, *this, seed_), rng_start(mix64(seed_, 0x7374617274ULL)),
	  rng_fault(mix64(seed_, 0x6661756c74ULL))
{
	nodes.reserve(layout.N);
	for (int i = 0; i < layout.N; i++)
		nodes.emplace_back(*this, i);
	deaths_at.assign(layout.N, 0);
	shard_at_death.assign(layout.N, -1);
	stopped_at.assign(layout.N, 0);
	for (int i = 0; i < layout.N; i++) {
		nodes[i].io = std::make_unique<FakeNodeIo>(*this, i);
		nodes[i].coordinator_io = std::make_unique<FakeCoordinatorIo>(*this, i);
		nodes[i].store.shards = layout.stores[i];
	}
	for (int i = 0; i < layout.N; i++)		// each node starts at a time of its own within 100 ms
		at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	at(200000000ULL, [this] { net.init_talk(); });
	at(1000000000ULL, [this] { net.sweep(); });
	at(1000000000ULL, [this] { second(); });
	if (host.device.memory > 0)
		at(100000000ULL, [this] { mem_tick(); });
}

// a node's process starts: its memory empty, its storage as it is, its device holding no coordinator. It loads its home
// shard. The coordinators its device will hold are made with what the cluster's switches say (made), and their counts kept as
// each ends (ending)
void SimulatedCluster::start_node(int n)
{
	SimulatedNode &nd = nodes[n];
	nd.incarnation++;
	const uint64_t life = ++nd.life;
	nd.power = Power::up;
	nd.compute.reset();
	nd.on_resume.clear();
	nd.held.clear();
	nd.core_anew();
	nd.requesters_known.clear();
	checkpoints_lost += nd.store.lose_unwritten();	// a restart loses what its storage had not written
	if (nd.protocol) {
		nd.moves += nd.protocol->counts().moves;
		nd.refused += nd.protocol->counts().refused;
	}
	coordinators_ended(n);
	nd.roles = std::make_unique<CoordinatorRoles>(layout, set, n, *nd.coordinator_io, [this, n](uint64_t t, uint32_t r) {
		nodes[n].protocol->coordinator_ended(t, r);
	});
	nd.roles->simulation = &coordinator_simulation;
	nd.roles->ending = [this, n](const Coordinator &c) {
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
	for (const auto &[k, v] : nd.store.flash)
		checkpointed.push_back(StoredCheckpoint{ std::get<0>(k), std::get<1>(k), std::get<2>(k), v.second });
	nd.protocol->start(now, nd.incarnation, nd.store.shards, checkpointed);
	after_event(nd);
	// a tick in its turn of the core, which is charged the node's life since the last (two ticks at most: none while
	// it was stopped)
	struct Ticker {
		static void go(SimulatedCluster *sim, int i, uint64_t life)
		{
			SimulatedNode &nd = sim->nodes[i];
			if (nd.life != life || nd.power == Power::off)
				return;
			if (nd.power == Power::up)
				nd.to_protocol([sim, i] {
					SimulatedNode &d = sim->nodes[i];
					const uint64_t lived = std::min(sim->now - d.ticked, 2 * d.protocol->tick_ns());
					d.charge(sim->host.device.core.per_s * lived / 1000000000ULL);
					d.ticked = sim->now;
					sim->mix(0x7c ^ (uint64_t)i);
					d.protocol->tick(sim->now);
					d.roles->tick(sim->now);
				});
			sim->at(sim->now + nd.protocol->tick_ns(), [sim, i, life] { go(sim, i, life); });
		}
	};
	at(now + 1 + rng_start.next() % nd.protocol->tick_ns(), [this, n, life] { Ticker::go(this, n, life); });
	net_changed(life > 1);
}

int SimulatedCluster::add_requester(uint32_t request_id, std::vector<int32_t> prompt, int n_gen, double t_start_s)
{
	const int i = (int)requesters.size();
	if (!refs.count(request_id))
		refs[request_id] = reference(request_id, prompt, n_gen);
	requesters.emplace_back();
	net.add_requester();
	const int e = 2 * layout.N + i;
	requesters[i].io = std::make_unique<FakeRequesterIo>(*this, e);
	requesters[i].t_start = s_ns(t_start_s);
	requesters[i].r = std::make_unique<Requester>(layout, set, *requesters[i].io, e, request_id, std::move(prompt), n_gen);
	at(requesters[i].t_start, [this, i, e, request_id] {
		if (frozen)
			return;
		log("simulation: requester " + std::to_string(e) + " starts request " + std::to_string(request_id));
		requesters[i].r->start(now);
		struct Ticker {
			static void go(SimulatedCluster *sim, int i)
			{
				sim->mix(0xc1 ^ (uint64_t)i);
				sim->requesters[i].r->tick(sim->now);
				sim->at(sim->now + sim->requesters[i].r->tick_ns(), [sim, i] { go(sim, i); });
			}
		};
		Ticker::go(this, i);
	});
	return i;
}

std::vector<const Coordinator *> SimulatedCluster::coordinators_of(uint32_t request_id) const
{
	std::vector<const Coordinator *> out;
	for (const SimulatedNode &nd : nodes)
		if (nd.roles && nd.power != Power::off)
			for (const auto &[r, c] : nd.roles->coordinators())
				if (r == request_id)
					out.push_back(c.get());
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

// the coordinators a node's device held go with its process: their counts kept (ending)
void SimulatedCluster::coordinators_ended(int n)
{
	SimulatedNode &nd = nodes[n];
	if (!nd.roles)
		return;
	for (const auto &[r, c] : nd.roles->coordinators())
		if (nd.roles->ending)
			nd.roles->ending(*c);
	nd.roles.reset();
}

void SimulatedCluster::run_until(uint64_t t, const std::function<bool()> &stop)
{
	for (;;) {
		if (stop_before >= 0 && next(t) == stop_before) {	// a counterfactual, at the event its recomputation began in
			replayed = hash == expect_hash;
			freeze();
		}
		event_hash = hash;
		if (!step(t))
			break;
		if (now >= stale_next) {	// read only: the run is the same with or without it
			look_at_directories();
			stale_next = now + 1000000000ULL;
		}
		if (stop && stop())
			return;
	}
	now = t;
}

void SimulatedCluster::look_at_directories()
{
	uint64_t entries = 0, stale = 0;
	for (int i = 0; i < layout.N; i++) {
		const Node *a = nodes[i].protocol.get();
		if (!a || nodes[i].power == Power::off)
			continue;
		for (int x = 0; x < layout.N; x++) {
			const Node *b = nodes[x].protocol.get();
			if (x == i || !b || nodes[x].power == Power::off)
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

// A message the receiver's process takes in (the one way in, whatever held it): a requester's at once; a node's, or a
// coordinator's its device holds, through the device's core.
void SimulatedCluster::take(int to, Msg &&m)
{
	const int from = m.h.src;
	if (layout.is_requester(to)) {
		SimulatedRequester &q = requesters[to - 2 * layout.N];
		tally(m);
		mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ std::to_underlying(m.h.type));
		q.r->message(now, std::move(m));
		return;
	}
	SimulatedNode &nd = nodes[layout.device_of(to)];
	if (nd.power == Power::stopped) {	// its kernel takes it; the process reads it when it runs again
		nd.held.emplace_back(to, std::move(m));
		return;
	}
	if (nd.core_free()) {
		takes_now(to, std::move(m));
		after_event(nd);
		return;
	}
	nd.to_protocol([this, to, m = std::move(m)]() mutable { takes_now(to, std::move(m)); });
}

void SimulatedCluster::takes_now(int to, Msg &&m)
{
	const int from = m.h.src;
	SimulatedNode &nd = nodes[layout.device_of(to)];
	nd.charge(host.device.core.in);
	if (m.h.type == MsgKind::relay && relay_header(m.h).carried.port) {	// the address of the requester whose message it passes on (FakeNetwork::send)
		const int c = relayed_from(m);
		if (net.is_endpoint(c) && layout.is_requester(c))
			nd.requesters_known.insert(c);
	}
	tally(m);
	mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ std::to_underlying(m.h.type));
	if (layout.is_coordinator(to)) {
		nd.roles->message(now, std::move(m));
		return;
	}
	if (m.h.type == MsgKind::assign || m.h.type == MsgKind::relay) {	// watched: does it take a shard's farthest KV cache that can progress away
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
		if (watcher)
			watcher->assigning(to, assign);
		nd.protocol->message(now, std::move(m));
		if (watcher && nd.protocol->assignment().shard() != was_on)
			watcher->assigned(to, was_on, by);
		return;
	}
	nd.protocol->message(now, std::move(m));
}

// after any fault or heal: the network follows (FakeNetwork::paths_changed); two endpoints that could not talk and
// can again are a fault ended
void SimulatedCluster::net_changed(bool heal)
{
	if (net.paths_changed(heal))
		last_fault = now;
}

std::vector<int> SimulatedCluster::group(int n, int g) const
{
	std::vector<int> to;
	for (int x = 0; x < layout.N; x++) {
		const SimulatedNode &nd = nodes[x];
		if (x != n && alive(x) && nd.protocol->assignment().shard() >= 0 && layout.stage(nd.protocol->assignment().shard()) == g &&
		    layout.multicast_reaches(n, x))
			to.push_back(x);
	}
	return to;
}

// What the node sends goes to the network when its core has sent the first datagram of it (Machine::sends): later, as
// Machine::later_for has it (held while the node is stopped, as the runtime's endpoint holds what it releases later)
void SimulatedCluster::FakeNodeIo::send(int to, Msg &&m)
{
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.send(id, to, std::move(m), true);
	else
		sim.nodes[id].later_for(t - sim.now, [this, to, m = std::move(m)]() mutable { sim.net.send(id, to, std::move(m), true); });
}

void SimulatedCluster::FakeNodeIo::datagram(int to, Msg &&m)
{
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.send(id, to, std::move(m), false);
	else
		sim.nodes[id].later_for(t - sim.now, [this, to, m = std::move(m)]() mutable { sim.net.send(id, to, std::move(m), false); });
}

void SimulatedCluster::FakeCoordinatorIo::send(int to, Msg &&m)
{
	const int e = sim.layout.coordinator_of(id);
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.send(e, to, std::move(m), true);
	else
		sim.nodes[id].later_for(t - sim.now, [this, e, to, m = std::move(m)]() mutable { sim.net.send(e, to, std::move(m), true); });
}

void SimulatedCluster::FakeCoordinatorIo::datagram(int to, Msg &&m)
{
	const int e = sim.layout.coordinator_of(id);
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.send(e, to, std::move(m), false);
	else
		sim.nodes[id].later_for(t - sim.now, [this, e, to, m = std::move(m)]() mutable { sim.net.send(e, to, std::move(m), false); });
}

void SimulatedCluster::FakeNodeIo::datagrams_to(int to, std::vector<Msg> &&ms)
{
	const uint64_t t = sim.nodes[id].sends(ms.size());
	if (t <= sim.now)
		sim.net.send_datagrams(id, to, std::move(ms));
	else
		sim.nodes[id].later_for(t - sim.now, [this, to, ms = std::move(ms)]() mutable { sim.net.send_datagrams(id, to, std::move(ms)); });
}

// the switch copies it to the stage's group as that is when the datagram has left
void SimulatedCluster::FakeNodeIo::multicast(Msg &&m, int g)
{
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.multicast(id, sim.group(id, g), std::move(m));
	else
		sim.nodes[id].later_for(t - sim.now, [this, g, m = std::move(m)]() mutable { sim.net.multicast(id, sim.group(id, g), std::move(m)); });
}

void SimulatedCluster::FakeNodeIo::pieces_multicast(const PieceRun &r, int g)
{
	std::vector<Msg> ms = r.msgs();
	if (ms.empty() || sim.nodes[id].power != Power::up)
		return;
	const uint64_t t = sim.nodes[id].sends(ms.size());
	if (t <= sim.now)
		sim.net.multicasts(id, sim.group(id, g), std::move(ms));
	else
		sim.nodes[id].later_for(t - sim.now, [this, g, ms = std::move(ms)]() mutable { sim.net.multicasts(id, sim.group(id, g), std::move(ms)); });
}

// the node is woken when its protocol asks (its link up free, as it reckons, or a decision's time: Node::woken;
// while stopped, once it goes on), in its turn of the core
void SimulatedCluster::FakeNodeIo::wake_at(uint64_t t)
{
	sim.nodes[id].later_for(t > sim.now ? t - sim.now : 0, [this] {
		sim.nodes[id].to_protocol([this] { sim.nodes[id].protocol->woken(sim.now); });
	});
}

// Every 100 ms, each node's memory as SimulationConfig counts it; a node over its device's goes off
void SimulatedCluster::mem_tick()
{
	at(now + 100000000ULL, [this] { mem_tick(); });
	for (int n = 0; n < layout.N; n++) {
		SimulatedNode &nd = nodes[n];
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
			mem_over.push_back(std::format("at {:.3f} node {}: out of memory ({:.1f} MiB, {} requests, a step of {} tokens)",
				 now / 1e9, n, mb, nd.compute.kv_caches.size(), T));
			log("simulation: " + mem_over.back());
			power_off(n);
		}
	}
}

void SimulatedCluster::power_off(int n)
{
	SimulatedNode &nd = nodes[n];
	if (nd.power == Power::off)
		return;
	nd.power = Power::off;
	nd.storage.clear();	// what its storage was doing goes with it
	deaths_at[n] = now;
	if (trace_file)	// the model's Stop (spec/conformance/Trace.tla): a stop or a cut is judged, not a fault of its own
		trace(n, "fault=Stop node=" + std::to_string(n));
	shard_at_death[n] = nd.protocol ? nd.protocol->assignment().shard() : -1;
	nd.life++;
	coordinators_ended(n);
	nd.held.clear();
	nd.on_resume.clear();
	nd.core_anew();
	nd.compute.reset();
	checkpoints_lost += nd.store.lose_unwritten();	// what its storage had not written is lost
	net.process_ended(n);	// its connections go with it, and what they held, its coordinator endpoint's too
	net.process_ended(layout.coordinator_of(n));
	fault();
	log("simulation: node " + std::to_string(n) + " off (was on shard " + std::to_string(shard_at_death[n]) + ")");
	net_changed();
}

void SimulatedCluster::restart(int n, bool wiped)
{
	if (nodes[n].power != Power::off)
		return;
	fault();
	log("simulation: node " + std::to_string(n) + " restarts" + (wiped ? ", its storage wiped" : ""));
	if (trace_file)
		trace(n, "fault=Restart node=" + std::to_string(n) + " wiped=" + (wiped ? "1" : "0"));
	if (wiped) {	// what the protocol keeps there: its incarnation, its checkpoints (its shards are there again)
		storages_wiped++;
		nodes[n].incarnation = 0;
		nodes[n].store.flash.clear();
	}
	start_node(n);
}

void SimulatedCluster::stop(int n)
{
	if (nodes[n].power != Power::up)
		return;
	nodes[n].power = Power::stopped;
	stopped_at[n] = now;
	fault();
	log("simulation: node " + std::to_string(n) + " stopped");
	net_changed();
}

void SimulatedCluster::resume(int n)
{
	SimulatedNode &nd = nodes[n];
	if (nd.power != Power::stopped)
		return;
	nd.power = Power::up;
	fault();
	log("simulation: node " + std::to_string(n) + " runs again");
	std::deque<std::pair<int, Msg>> h = std::move(nd.held);
	nd.held.clear();
	for (auto &[to, m] : h)
		take(to, std::move(m));
	std::vector<std::function<void()>> r = std::move(nd.on_resume);
	nd.on_resume.clear();
	for (auto &fn : r)
		fn();
	nd.drain_core();	// what waited for its core when it stopped
	net_changed();
}

void SimulatedCluster::set_rack_down(int d, bool down)
{
	net.set_rack_down(d, down);
	fault();
	net_changed();
}

void SimulatedCluster::set_core(bool down)
{
	net.set_core(down);
	fault();
	net_changed();
}

int SimulatedCluster::add_cut(std::set<int> a, std::set<int> b, bool oneway)
{
	const int id = net.add_cut(std::move(a), std::move(b), oneway);
	fault();
	net_changed();
	return id;
}

void SimulatedCluster::remove_cut(int id)
{
	net.remove_cut(id);
	fault();
	net_changed();
}

// every second (the watcher looks at whether the run is frozen, or a counterfactual's, itself)
void SimulatedCluster::second()
{
	at(now + 1000000000ULL, [this] { second(); });
	if (watcher)
		watcher->second();
}

// from here the faults stay as they are, no shard load ends, and no coordinator says it has every token (--done-at-once):
// the oracle looks at the locations' KV caches
void SimulatedCluster::freeze()
{
	frozen = true;
	coordinator_simulation.hold_done = true;
}

// After each event of node n's process: the recomputations its device's coordinators began in it, each told the watcher;
// its node's invariants, and its device holding the coordinators its node holds the role of, no more and no fewer
void SimulatedCluster::after_event(Machine &m)
{
	if (m.roles)
		for (const auto &[r, c] : m.roles->coordinators())
			recomputations_begun(m.id, *c);
	if (!checks || !m.protocol)
		return;
	SimulatedNode &nd = nodes[m.id];
	std::vector<std::string> bad = nd.invariants.check(*m.protocol);
	const std::set<uint32_t> &roles = m.protocol->assignment().coordinators();
	bool same = m.roles && m.roles->coordinators().size() == roles.size();
	if (same)
		for (const auto &[r, c] : m.roles->coordinators())
			same = same && roles.count(r) > 0;
	if (!same)
		bad.push_back("node " + std::to_string(m.id) + ": invariant: its device holds " +
			      std::to_string(m.roles ? m.roles->coordinators().size() : 0) + " coordinators, not those of the " +
			      std::to_string(roles.size()) + " requests its node holds the coordinator's role of");
	for (std::string &b : bad) {
		n_broken++;
		if (broken.size() < 20) {
			broken.push_back(std::format("{:.3f} ", now / 1e9) + b);
		}
	}
}

// the recomputations coordinator c of node n's device began since it was last looked at (in this event: one that ends
// tells the rest of its own as it goes)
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
