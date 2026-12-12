#include "simulator/world.h"

#include <cstdio>

// Everything a run has is set up here, in the same order whatever the run is for (the run itself or
// a counterfactual of it): the same seed gives the same events.
World::World(const Layout &l, const NetConfig &n, const FakeConfig &f, uint64_t seed_)
	: lay(l), net(n), fc(f), seed(seed_), rng_start(mix64(seed_, 0x7374617274ULL)), rng_fault(mix64(seed_, 0x6661756c74ULL))
{
	nodes.resize(lay.N);
	deaths_at.assign(lay.N, 0);
	shard_at_death.assign(lay.N, -1);
	stopped_at.assign(lay.N, 0);
	stored = lay.stores;
	flash.resize(lay.N);
	for (int i = 0; i < lay.N; i++) {
		nodes[i].io = std::make_unique<NodeIo>(*this, i);
		rng_cb.emplace_back(mix64(seed_, 0x636200000000ULL + (uint64_t)i));
	}
	for (int i = 0; i < lay.N; i++)		// each node starts at a time of its own within 100 ms
		at(rng_start.next() % 100000000ULL, [this, i] { start_node(i); });
	at(200000000ULL, [this] { init_talk(); });
	at(1000000000ULL, [this] { sweep(); });
	at(1000000000ULL, [this] { judge_tick(); });
	if (fc.mem_mb > 0)
		at(100000000ULL, [this] { mem_tick(); });
}

// a node's process starts: its memory empty, its storage as it is. It loads its home shard.
void World::start_node(int n)
{
	Node &nd = nodes[n];
	nd.incarnation++;
	const uint64_t life = ++nd.life;
	nd.power = Power::up;
	nd.fake = Fake{};
	nd.on_resume.clear();
	nd.held.clear();
	nd.clients_known.clear();
	checkpoints_lost += nd.lose_unwritten();	// a restart loses what its storage had not written
	if (nd.protocol) {
		nd.moves += nd.protocol->counts.moves;
		nd.refused += nd.protocol->counts.refused;
	}
	nd.protocol = std::make_unique<NodeProtocol>(lay, n, *nd.io);
	std::vector<CheckpointHeld> checkpointed;
	for (const auto &[k, v] : flash[n])
		checkpointed.push_back(CheckpointHeld{ std::get<0>(k), std::get<1>(k), std::get<2>(k), v.second });
	nd.protocol->start(now, nd.incarnation, stored[n], checkpointed);
	struct Ticker {
		static void go(World *w, int i, uint64_t life)
		{
			Node &nd = w->nodes[i];
			if (nd.life != life || nd.power == Power::off)
				return;
			if (nd.power == Power::up) {
				w->mix(0x7c ^ (uint64_t)i);
				nd.protocol->tick(w->now);
			}
			w->at(w->now + nd.protocol->tick_ns(), [w, i, life] { go(w, i, life); });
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
	clients[i].io = std::make_unique<ClientIo>(*this, lay.N + i);
	clients[i].t_start = (uint64_t)(t_start_s * 1e9);
	at(clients[i].t_start, [this, i, req_id, prompt = std::move(prompt), n_gen, inherit] {
		if (frozen)
			return;
		std::vector<int32_t> have;
		std::vector<uint64_t> when;
		if (inherit)		// a delegate takes over with the tokens the user has
			for (const Cl &o : clients)
				if (o.c && o.c->req_id == req_id && o.c->out.size() > have.size()) {
					have = o.c->out;
					when = o.c->tok_t;
				}
		clients[i].c = std::make_unique<ClientProtocol>(lay, *clients[i].io, lay.N + i, req_id, prompt, n_gen, have);
		log("simulation: client " + std::to_string(lay.N + i) + " starts request " + std::to_string(req_id) +
		    (inherit ? " (with " + std::to_string(have.size()) + " tokens)" : ""));
		ClientProtocol::Simulation &d = clients[i].c->simulation;
		d.blind = fc.blind;
		d.hold_done = hold_done;
		d.on_recompute = [this, i](const std::vector<int> &shards) { return on_recompute(i, shards); };
		clients[i].c->start(now);
		if (inherit)
			clients[i].c->tok_t = when;	// when the user got them
		struct Ticker {
			static void go(World *w, int i)
			{
				w->mix(0xc1 ^ (uint64_t)i);
				w->clients[i].c->simulation.no_recompute = w->frozen || w->never_recompute;
				w->clients[i].c->simulation.hold_done = w->hold_done;
				w->clients[i].c->tick(w->now);
				w->at(w->now + w->clients[i].c->tick_ns(), [w, i] { go(w, i); });
			}
		};
		Ticker::go(this, i);
	});
	return i;
}

void World::at(uint64_t t, std::function<void()> fn)
{
	queue.push(Event{ t, no++, std::move(fn) });
}

void World::run_until(uint64_t t, const std::function<bool()> &stop)
{
	while (!queue.empty() && queue.top().t <= t) {
		Event e = queue.top();
		queue.pop();
		now = e.t;
		e.fn();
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

uint64_t World::moves() const
{
	uint64_t m = 0;
	for (const Node &nd : nodes)
		m += nd.moves + (nd.protocol ? nd.protocol->counts.moves : 0);
	return m;
}

uint64_t World::refused() const
{
	uint64_t m = 0;
	for (const Node &nd : nodes)
		m += nd.refused + (nd.protocol ? nd.protocol->counts.refused : 0);
	return m;
}

void World::log(const std::string &line)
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

void World::note(const std::string &line)
{
	if (verbose)
		printf("%10.3f simulation: %s\n", now / 1e9, line.c_str());
}

void World::mix(uint64_t x)
{
	for (int i = 0; i < 8; i++) {
		hash ^= (x >> (8 * i)) & 0xff;
		hash *= 1099511628211ULL;
	}
}
