#include "simulator/world.h"

#include <cstdio>

using namespace base;
using namespace protocol;

namespace simulator {

// Everything a run has is set up here, in the same order whatever the run is for (the run itself or
// a counterfactual of it): the same seed gives the same events.
World::World(const Layout &l, const Link &k, const Settings &s, const NetConfig &n, const WorldConfig &h, uint64_t seed_)
	: WorldEnvironment(l, k, s, h, seed_), net(lay, set, n, *this, *this, seed_), rng_start(mix64(seed_, 0x7374617274ULL)),
	  rng_fault(mix64(seed_, 0x6661756c74ULL)), nodes(lay.N, static_cast<WorldEnvironment &>(*this), net, static_cast<const EndpointProcesses &>(*this))
{
	deaths_at.assign(lay.N, 0);
	shard_at_death.assign(lay.N, -1);
	stopped_at.assign(lay.N, 0);
	for (int i = 0; i < lay.N; i++) {
		nodes[i].io = std::make_unique<FakeNodeIo>(*this, i);
		nodes[i].store.shards = lay.stores[i];
	}
	for (int i = 0; i < lay.N; i++)		// each node starts at a time of its own within 100 ms
		at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	at(200000000ULL, [this] { net.init_talk(); });
	at(1000000000ULL, [this] { net.sweep(); });
	at(1000000000ULL, [this] { second(); });
	if (host.mem_mb > 0)
		at(100000000ULL, [this] { mem_tick(); });
}

// a node's process starts: its memory empty, its storage as it is. It loads its home shard.
void World::start_node(int n)
{
	WorldNode &nd = nodes[n];
	nd.incarnation++;
	const uint64_t life = ++nd.life;
	nd.power = Power::up;
	nd.compute.reset();
	nd.on_resume.clear();
	nd.held.clear();
	nd.core_anew();
	nd.clients_known.clear();
	checkpoints_lost += nd.store.lose_unwritten();	// a restart loses what its storage had not written
	if (nd.protocol) {
		nd.moves += nd.protocol->counts().moves;
		nd.refused += nd.protocol->counts().refused;
	}
	nd.protocol = std::make_unique<Node>(lay, link, set, n, *nd.io);
	std::vector<StoredCheckpoint> checkpointed;
	for (const auto &[k, v] : nd.store.flash)
		checkpointed.push_back(StoredCheckpoint{ std::get<0>(k), std::get<1>(k), std::get<2>(k), v.second });
	nd.protocol->start(now, nd.incarnation, nd.store.shards, checkpointed);
	// a tick in its turn of the core, which is charged the node's life since the last (two ticks at most: none while
	// it was stopped)
	struct Ticker {
		static void go(World *sim, int i, uint64_t life)
		{
			WorldNode &nd = sim->nodes[i];
			if (nd.life != life || nd.power == Power::off)
				return;
			if (nd.power == Power::up)
				nd.to_protocol([sim, i] {
					WorldNode &d = sim->nodes[i];
					const uint64_t lived = std::min(sim->now - d.ticked, 2 * d.protocol->tick_ns());
					d.charge(sim->core_cost.per_s * lived / 1000000000ULL);
					d.ticked = sim->now;
					sim->mix(0x7c ^ (uint64_t)i);
					d.protocol->tick(sim->now);
				});
			sim->at(sim->now + nd.protocol->tick_ns(), [sim, i, life] { go(sim, i, life); });
		}
	};
	at(now + 1 + rng_start.next() % nd.protocol->tick_ns(), [this, n, life] { Ticker::go(this, n, life); });
	net_changed(life > 1);
}

int World::add_client(uint32_t req_id, std::vector<int32_t> prompt, int n_gen, double t_start_s, bool inherit)
{
	const int i = (int)clients.size();
	if (!refs.count(req_id))
		refs[req_id] = reference(req_id, prompt, n_gen);
	clients.emplace_back();
	net.add_client();
	clients[i].io = std::make_unique<FakeClientIo>(*this, lay.N + i);
	clients[i].t_start = s_ns(t_start_s);
	at(clients[i].t_start, [this, i, req_id, prompt = std::move(prompt), n_gen, inherit] {
		if (frozen)
			return;
		std::vector<int32_t> have;
		std::vector<uint64_t> when;
		if (inherit)		// a delegate takes over with the tokens the user has
			for (const WorldClient &o : clients)
				if (o.c && o.c->req_id == req_id && o.c->tokens().out().size() > have.size()) {
					have = o.c->tokens().out();
					when = o.c->tokens().came_at();
				}
		clients[i].c = std::make_unique<Client>(lay, set, *clients[i].io, lay.N + i, req_id, prompt, n_gen, have, when);
		log("simulation: client " + std::to_string(lay.N + i) + " starts request " + std::to_string(req_id) +
		    (inherit ? " (with " + std::to_string(have.size()) + " tokens)" : ""));
		Client::Simulation &d = clients[i].c->simulation;
		d.blind = host.blind;
		d.hold_done = hold_done;
		d.on_recompute = [this, i](const std::vector<int> &shards) { return recompute(i, shards); };
		clients[i].c->start(now);
		struct Ticker {
			static void go(World *sim, int i)
			{
				sim->mix(0xc1 ^ (uint64_t)i);
				sim->clients[i].c->simulation.no_recompute = sim->frozen || sim->never_recompute;
				sim->clients[i].c->simulation.hold_done = sim->hold_done;
				sim->clients[i].c->tick(sim->now);
				sim->at(sim->now + sim->clients[i].c->tick_ns(), [sim, i] { go(sim, i); });
			}
		};
		Ticker::go(this, i);
	});
	return i;
}

void World::run_until(uint64_t t, const std::function<bool()> &stop)
{
	while (step(t)) {
		if (now >= stale_next) {	// read only: the run is the same with or without it
			look_at_directories();
			stale_next = now + 1000000000ULL;
		}
		if (stop && stop())
			return;
	}
	now = t;
}

void World::look_at_directories()
{
	uint64_t entries = 0, stale = 0;
	for (int i = 0; i < lay.N; i++) {
		const Node *a = nodes[i].protocol.get();
		if (!a || nodes[i].power == Power::off)
			continue;
		for (int x = 0; x < lay.N; x++) {
			const Node *b = nodes[x].protocol.get();
			if (x == i || !b || nodes[x].power == Power::off)
				continue;
			entries++;
			stale += a->directory()[x].version < b->membership().version();
		}
	}
	if (!entries)
		return;
	const double s = (double)stale / (double)entries;
	stale_sum += s;
	stale_most = std::max(stale_most, s);
	stale_looks++;
}

uint64_t World::moves() const
{
	uint64_t m = 0;
	for (const WorldNode &nd : nodes)
		m += nd.moves + (nd.protocol ? nd.protocol->counts().moves : 0);
	return m;
}

uint64_t World::refused() const
{
	uint64_t m = 0;
	for (const WorldNode &nd : nodes)
		m += nd.refused + (nd.protocol ? nd.protocol->counts().refused : 0);
	return m;
}

void World::tally(const Msg &m)
{
	delivered++;
	by_kind[m.h.type]++;
	bytes += m.data.size();
	if (m.h.type == K_RECORD) {
		auto &r = records[m.h.flags & ~HEARD];
		r.first++;
		r.second += sizeof(MsgHeader) + m.data.size();
	}
}

// A message the receiver's process takes in (the one way in, whatever held it).
void World::take(int to, Msg &&m)
{
	const int from = m.h.src;
	if (!net.is_node(to)) {
		WorldClient &cl = clients[to - lay.N];
		tally(m);
		mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
		cl.c->message(now, std::move(m));
		return;
	}
	WorldNode &nd = nodes[to];
	if (nd.power == Power::stopped) {	// its kernel takes it; the process reads it when it runs again
		nd.held.push_back(std::move(m));
		return;
	}
	if (nd.core_free()) {
		takes_now(to, std::move(m));
		return;
	}
	nd.to_protocol([this, to, m = std::move(m)]() mutable { takes_now(to, std::move(m)); });
}

void World::takes_now(int to, Msg &&m)
{
	const int from = m.h.src;
	WorldNode &nd = nodes[to];
	nd.charge(core_cost.in);
	if (m.h.type == K_RELAY && m.h.aux) {	// the address of the client whose message it passes on (FakeNetwork::send)
		const int c = relayed_from(m);
		if (net.is_endpoint(c) && !net.is_node(c))
			nd.clients_known.insert(c);
	}
	tally(m);
	mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
	if (m.h.type == K_ASSIGN || m.h.type == K_RELAY) {	// watched: does it take a shard's farthest usable state away
		const int was_on = nd.protocol->membership().shard();
		int by = from;
		Msg inner;
		const Msg *assign = nullptr;
		if (m.h.type == K_ASSIGN)
			assign = &m;
		else if (m.h.pos == to && unpack_inner(m.data, inner) && inner.h.type == K_ASSIGN) {
			assign = &inner;
			by = inner.h.src;
		}
		if (watcher)
			watcher->assigning(to, assign);
		nd.protocol->message(now, std::move(m));
		if (watcher && nd.protocol->membership().shard() != was_on)
			watcher->assigned(to, was_on, by);
		return;
	}
	nd.protocol->message(now, std::move(m));
}

// after any fault or heal: the network follows (FakeNetwork::paths_changed); two endpoints that could not talk and
// can again are a fault ended
void World::net_changed(bool heal)
{
	if (net.paths_changed(heal))
		last_fault = now;
}

std::vector<int> World::group(int n, int g) const
{
	std::vector<int> to;
	for (int x = 0; x < lay.N; x++) {
		const WorldNode &nd = nodes[x];
		if (x != n && alive(x) && nd.protocol->membership().shard() >= 0 && lay.stage(nd.protocol->membership().shard()) == g &&
		    lay.multicast_reaches(n, x))
			to.push_back(x);
	}
	return to;
}

// What the node sends goes to the network when its core has sent the first datagram of it (Machine::sends): later, as
// Machine::later_for has it (held while the node is stopped, as the runtime's endpoint holds what it releases later)
void World::FakeNodeIo::send(int to, Msg &&m)
{
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.send(id, to, std::move(m), true);
	else
		sim.nodes[id].later_for(t - sim.now, [this, to, m = std::move(m)]() mutable { sim.net.send(id, to, std::move(m), true); });
}

void World::FakeNodeIo::datagram(int to, Msg &&m)
{
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.send(id, to, std::move(m), false);
	else
		sim.nodes[id].later_for(t - sim.now, [this, to, m = std::move(m)]() mutable { sim.net.send(id, to, std::move(m), false); });
}

void World::FakeNodeIo::datagrams_to(int to, std::vector<Msg> &&ms)
{
	const uint64_t t = sim.nodes[id].sends(ms.size());
	if (t <= sim.now)
		sim.net.send_datagrams(id, to, std::move(ms));
	else
		sim.nodes[id].later_for(t - sim.now, [this, to, ms = std::move(ms)]() mutable { sim.net.send_datagrams(id, to, std::move(ms)); });
}

// the switch copies it to the stage's group as that is when the datagram has left
void World::FakeNodeIo::multicast(Msg &&m, int g)
{
	const uint64_t t = sim.nodes[id].sends(1);
	if (t <= sim.now)
		sim.net.multicast(id, sim.group(id, g), std::move(m));
	else
		sim.nodes[id].later_for(t - sim.now, [this, g, m = std::move(m)]() mutable { sim.net.multicast(id, sim.group(id, g), std::move(m)); });
}

void World::FakeNodeIo::multicasts(std::vector<Msg> &&ms, int g)
{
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
void World::FakeNodeIo::wake_at(uint64_t t)
{
	sim.nodes[id].later_for(t > sim.now ? t - sim.now : 0, [this] {
		sim.nodes[id].to_protocol([this] { sim.nodes[id].protocol->woken(sim.now); });
	});
}

void World::FakeNodeIo::load(int shard, int from, uint32_t load_epoch)
{
	const WorldNode *src = from >= 0 ? &sim.nodes[from] : nullptr;
	sim.nodes[id].compute.load(shard, from, load_epoch, src, src ? &src->store : nullptr);
}

// Every 100 ms, each node's memory as WorldConfig counts it (mem_mb); a node over goes off
void World::mem_tick()
{
	at(now + 100000000ULL, [this] { mem_tick(); });
	for (int n = 0; n < lay.N; n++) {
		WorldNode &nd = nodes[n];
		if (!alive(n))
			continue;
		int T = 1;
		for (const auto &[k, r] : nd.compute.steps)
			if (r.begun)
				T = std::max(T, r.job.T);
		double mb = host.mem_base + host.mem_tok_kb * T / 1024 + nd.protocol->counts().held_now / 1048576.0;
		for (const auto &[k, st] : nd.compute.states)
			mb += host.graph_mb + host.state_kb * st.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (host.mem_mb > 0 && mb > host.mem_mb) {
			char buf[160];
			snprintf(buf, sizeof(buf), "at %.3f node %d: out of memory (%.1f MiB, %zu requests, a step of %d tokens)",
				 now / 1e9, n, mb, nd.compute.states.size(), T);
			mem_over.push_back(buf);
			log(std::string("simulation: ") + buf);
			power_off(n);
		}
	}
}

void World::power_off(int n)
{
	WorldNode &nd = nodes[n];
	if (nd.power == Power::off)
		return;
	nd.power = Power::off;
	deaths_at[n] = now;
	shard_at_death[n] = nd.protocol ? nd.protocol->membership().shard() : -1;
	nd.life++;
	nd.held.clear();
	nd.on_resume.clear();
	nd.core_anew();
	nd.compute.reset();
	checkpoints_lost += nd.store.lose_unwritten();	// what its storage had not written is lost
	net.gone(n);	// its connections go with it, and what they held
	fault();
	log("simulation: node " + std::to_string(n) + " off (was on shard " + std::to_string(shard_at_death[n]) + ")");
	net_changed();
}

void World::restart(int n, bool wiped)
{
	if (nodes[n].power != Power::off)
		return;
	fault();
	log("simulation: node " + std::to_string(n) + " restarts" + (wiped ? ", its storage wiped" : ""));
	if (wiped) {	// what the protocol keeps there: its incarnation, its checkpoints (its shards are there again)
		storages_wiped++;
		nodes[n].incarnation = 0;
		nodes[n].store.flash.clear();
	}
	start_node(n);
}

void World::stop(int n)
{
	if (nodes[n].power != Power::up)
		return;
	nodes[n].power = Power::stopped;
	stopped_at[n] = now;
	fault();
	log("simulation: node " + std::to_string(n) + " stopped");
	net_changed();
}

void World::resume(int n)
{
	WorldNode &nd = nodes[n];
	if (nd.power != Power::stopped)
		return;
	nd.power = Power::up;
	fault();
	log("simulation: node " + std::to_string(n) + " runs again");
	std::deque<Msg> h = std::move(nd.held);
	nd.held.clear();
	for (Msg &m : h)
		take(n, std::move(m));
	std::vector<std::function<void()>> r = std::move(nd.on_resume);
	nd.on_resume.clear();
	for (auto &fn : r)
		fn();
	nd.drain_core();	// what waited for its core when it stopped
	net_changed();
}

void World::set_domain_down(int d, bool down)
{
	net.set_domain_down(d, down);
	fault();
	net_changed();
}

void World::set_core(bool down)
{
	net.set_core(down);
	fault();
	net_changed();
}

int World::add_cut(std::set<int> a, std::set<int> b, bool oneway)
{
	const int id = net.add_cut(std::move(a), std::move(b), oneway);
	fault();
	net_changed();
	return id;
}

void World::remove_cut(int id)
{
	net.remove_cut(id);
	fault();
	net_changed();
}

// every second (the watcher looks at whether the run is frozen, or a counterfactual's, itself)
void World::second()
{
	at(now + 1000000000ULL, [this] { second(); });
	if (watcher)
		watcher->second();
}

bool World::recompute(int i, const std::vector<int> &shards)
{
	const int k = recompute_no++;
	if (k == stop_at) {	// the counterfactual: from here the faults stay as they are, nobody recomputes
		replayed = hash == expect_hash;
		freeze();
		return false;
	}
	if (stop_at < 0 && watcher)
		watcher->recomputing(i, shards, k);
	return true;
}

void World::freeze()
{
	frozen = true;
	// nor says it has every token (--done-at-once): the judge looks at the holders' states
	hold_done = true;
	for (WorldClient &cl : clients)
		if (cl.c) {
			cl.c->simulation.no_recompute = true;
			cl.c->simulation.hold_done = true;
		}
}

}	// namespace simulator
