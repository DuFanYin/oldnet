#include "simulator/simulation.h"

#include <cstdio>

// Everything a run has is set up here, in the same order whatever the run is for (the run itself or
// a counterfactual of it): the same seed gives the same events.
Simulation::Simulation(const Layout &l, const Link &k, const Settings &s, const NetConfig &n, const HostConfig &h, uint64_t seed_)
	: lay(l), link(k), set(s), host(h), seed(seed_), net(lay, set, n, *this, *this, seed_), rng_start(mix64(seed_, 0x7374617274ULL)), rng_fault(mix64(seed_, 0x6661756c74ULL))
{
	nodes.resize(lay.N);
	deaths_at.assign(lay.N, 0);
	shard_at_death.assign(lay.N, -1);
	stopped_at.assign(lay.N, 0);
	for (int i = 0; i < lay.N; i++) {
		nodes[i].io = std::make_unique<NodeIo>(*this, i);
		nodes[i].store.shards = lay.stores[i];
		rng_cb.emplace_back(mix64(seed_, 0x636200000000ULL + (uint64_t)i));
	}
	for (int i = 0; i < lay.N; i++)		// each node starts at a time of its own within 100 ms
		at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	at(200000000ULL, [this] { net.init_talk(); });
	at(1000000000ULL, [this] { net.sweep(); });
	at(1000000000ULL, [this] { judge_tick(); });
	if (host.mem_mb > 0)
		at(100000000ULL, [this] { mem_tick(); });
}

// a node's process starts: its memory empty, its storage as it is. It loads its home shard.
void Simulation::start_node(int n)
{
	Node &nd = nodes[n];
	nd.incarnation++;
	const uint64_t life = ++nd.life;
	nd.power = Power::up;
	nd.compute = FakeCompute{};
	nd.on_resume.clear();
	nd.held.clear();
	nd.clients_known.clear();
	checkpoints_lost += nd.store.lose_unwritten();	// a restart loses what its storage had not written
	if (nd.protocol) {
		nd.moves += nd.protocol->counts.moves;
		nd.refused += nd.protocol->counts.refused;
	}
	nd.protocol = std::make_unique<NodeProtocol>(lay, link, set, n, *nd.io);
	std::vector<CheckpointHeld> checkpointed;
	for (const auto &[k, v] : nd.store.flash)
		checkpointed.push_back(CheckpointHeld{ std::get<0>(k), std::get<1>(k), std::get<2>(k), v.second });
	nd.protocol->start(now, nd.incarnation, nd.store.shards, checkpointed);
	struct Ticker {
		static void go(Simulation *sim, int i, uint64_t life)
		{
			Node &nd = sim->nodes[i];
			if (nd.life != life || nd.power == Power::off)
				return;
			if (nd.power == Power::up) {
				sim->mix(0x7c ^ (uint64_t)i);
				nd.protocol->tick(sim->now);
			}
			sim->at(sim->now + nd.protocol->tick_ns(), [sim, i, life] { go(sim, i, life); });
		}
	};
	at(now + 1 + rng_start.next() % nd.protocol->tick_ns(), [this, n, life] { Ticker::go(this, n, life); });
	net_changed(life > 1);
}

int Simulation::add_client(uint32_t req_id, std::vector<int32_t> prompt, int n_gen, double t_start_s, bool inherit)
{
	const int i = (int)clients.size();
	if (!refs.count(req_id))
		refs[req_id] = reference(req_id, prompt, n_gen);
	clients.emplace_back();
	net.add_client();
	clients[i].io = std::make_unique<ClientIo>(*this, lay.N + i);
	clients[i].t_start = s_ns(t_start_s);
	at(clients[i].t_start, [this, i, req_id, prompt = std::move(prompt), n_gen, inherit] {
		if (frozen)
			return;
		std::vector<int32_t> have;
		std::vector<uint64_t> when;
		if (inherit)		// a delegate takes over with the tokens the user has
			for (const Client &o : clients)
				if (o.c && o.c->req_id == req_id && o.c->out.size() > have.size()) {
					have = o.c->out;
					when = o.c->tok_t;
				}
		clients[i].c = std::make_unique<ClientProtocol>(lay, set, *clients[i].io, lay.N + i, req_id, prompt, n_gen, have);
		log("simulation: client " + std::to_string(lay.N + i) + " starts request " + std::to_string(req_id) +
		    (inherit ? " (with " + std::to_string(have.size()) + " tokens)" : ""));
		ClientProtocol::Simulation &d = clients[i].c->simulation;
		d.blind = host.blind;
		d.hold_done = hold_done;
		d.on_recompute = [this, i](const std::vector<int> &shards) { return on_recompute(i, shards); };
		clients[i].c->start(now);
		if (inherit)
			clients[i].c->tok_t = when;	// when the user got them
		struct Ticker {
			static void go(Simulation *sim, int i)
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

void Simulation::run_until(uint64_t t, const std::function<bool()> &stop)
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

void Simulation::look_at_directories()
{
	uint64_t entries = 0, stale = 0;
	for (int i = 0; i < lay.N; i++) {
		const NodeProtocol *a = nodes[i].protocol.get();
		if (!a || nodes[i].power == Power::off)
			continue;
		for (int x = 0; x < lay.N; x++) {
			const NodeProtocol *b = nodes[x].protocol.get();
			if (x == i || !b || nodes[x].power == Power::off)
				continue;
			entries++;
			stale += a->directory[x].version < b->record_version;
		}
	}
	if (!entries)
		return;
	const double s = (double)stale / (double)entries;
	stale_sum += s;
	stale_most = std::max(stale_most, s);
	stale_looks++;
}

uint64_t Simulation::moves() const
{
	uint64_t m = 0;
	for (const Node &nd : nodes)
		m += nd.moves + (nd.protocol ? nd.protocol->counts.moves : 0);
	return m;
}

uint64_t Simulation::refused() const
{
	uint64_t m = 0;
	for (const Node &nd : nodes)
		m += nd.refused + (nd.protocol ? nd.protocol->counts.refused : 0);
	return m;
}

void Simulation::log(const std::string &line)
{
	mix(std::hash<std::string>{}(line));
	if (line.find("WRONG") != std::string::npos)
		wrong.push_back(line);
	static const char *kinds[] = { "is recomputed", "assigns node", "assigned to shard", "a dead end", "takes node",
				       "drops its state", "ready on shard", "could not load", "follows attempt" };
	for (const char *k : kinds)
		if (line.find(k) != std::string::npos)
			counts[k]++;
	if (verbose)
		printf("%10.3f %s\n", now / 1e9, line.c_str());
}

void Simulation::note(const std::string &line)
{
	if (verbose)
		printf("%10.3f simulation: %s\n", now / 1e9, line.c_str());
}

void Simulation::mix(uint64_t x)
{
	for (int i = 0; i < 8; i++) {
		hash ^= (x >> (8 * i)) & 0xff;
		hash *= 1099511628211ULL;
	}
}

void Simulation::tally(const Msg &m)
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
void Simulation::take(int to, Msg &&m)
{
	const int from = m.h.src;
	if (!net.is_node(to)) {
		Client &cl = clients[to - lay.N];
		tally(m);
		mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
		cl.c->message(now, std::move(m));
		return;
	}
	Node &nd = nodes[to];
	if (nd.power == Power::stopped) {	// its kernel takes it; the process reads it when it runs again
		nd.held.push_back(std::move(m));
		return;
	}
	if (m.h.type == K_RELAY && m.h.aux) {	// the address of the client whose message it passes on (FakeNet::send)
		const int c = relayed_from(m);
		if (net.is_endpoint(c) && !net.is_node(c))
			nd.clients_known.insert(c);
	}
	tally(m);
	mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
	if (m.h.type == K_ASSIGN || m.h.type == K_RELAY) {	// watched: does it take a shard's farthest usable state away
		std::vector<std::pair<uint32_t, int>> last_of;
		const int was_on = nd.protocol->shard;
		int by = from;
		if (m.h.type == K_ASSIGN)
			before_assign(to, m, last_of);
		else {
			Msg inner;
			if (m.h.pos == to && unpack_inner(m.data, inner) && inner.h.type == K_ASSIGN) {
				before_assign(to, inner, last_of);
				by = inner.h.src;
			}
		}
		nd.protocol->message(now, std::move(m));
		if (nd.protocol->shard != was_on)
			after_assign(to, was_on, by, last_of);
		return;
	}
	nd.protocol->message(now, std::move(m));
}

// after any fault or heal: the network follows (FakeNet::paths_changed); two endpoints that could not talk and
// can again are a fault ended
void Simulation::net_changed(bool heal)
{
	if (net.paths_changed(heal))
		last_fault = now;
}

std::vector<int> Simulation::group(int n) const
{
	const int g = lay.stage(nodes[n].protocol->shard);
	std::vector<int> to;
	for (int x = 0; x < lay.N; x++) {
		const Node &nd = nodes[x];
		if (x != n && alive(x) && nd.protocol->shard >= 0 && lay.stage(nd.protocol->shard) == g &&
		    lay.multicast_reaches(n, x))
			to.push_back(x);
	}
	return to;
}

void Simulation::NodeIo::multicast(Msg &&m)
{
	sim.net.multicast(id, sim.group(id), std::move(m));
}

void Simulation::NodeIo::multicasts(std::vector<Msg> &&ms)
{
	if (ms.empty() || sim.nodes[id].power != Power::up)
		return;
	sim.net.multicasts(id, sim.group(id), std::move(ms));
}

// the node is woken when its protocol asks (its link up free, as it reckons, or a decision's time: NodeProtocol::woken;
// while stopped, once it goes on)
void Simulation::NodeIo::wake_at(uint64_t t)
{
	sim.later_for(id, t > sim.now ? t - sim.now : 0, [this] { sim.nodes[id].protocol->woken(sim.now); });
}
