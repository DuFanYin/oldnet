#include "swarm/drill/world.h"

#include <cstdio>

uint64_t mix64(uint64_t a, uint64_t b)
{
	uint64_t z = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

World::World(const Layout &l, const NetConfig &n, const FakeConfig &f, uint64_t seed) : lay(l), net(n), fc(f), rng(seed)
{
	nodes.resize(lay.N);
	part.assign(lay.N + 1, 0);
	for (int i = 0; i < lay.N; i++) {
		nodes[i].io = std::make_unique<NodeIo>(*this, i);
		nodes[i].core = std::make_unique<Core>(lay, i, *nodes[i].io);
	}
	for (int i = 0; i < lay.N; i++) {
		// each node starts at a time of its own within a beat, and ticks from then on
		const uint64_t t0 = rng.next() % lay.beat_ns();
		at(t0, [this, i] { nodes[i].core->start(now); });
		const uint64_t step = nodes[i].core->tick_ns();
		struct Ticker {
			static void go(World *w, int i, uint64_t step)
			{
				Node &nd = w->nodes[i];
				if (nd.power == Power::off)
					return;
				if (nd.power == Power::up) {
					w->mix(0x7c ^ (uint64_t)i);
					nd.core->tick(w->now);
				}
				w->at(w->now + step, [w, i, step] { go(w, i, step); });
			}
		};
		at(t0 + 1, [this, i, step] { Ticker::go(this, i, step); });
	}
}

// the client starts 1 s after the nodes (all started by then), and ticks every 50 ms
void World::add_client(std::vector<std::vector<int32_t>> prompts, int n_gen, int conc, double stall_ms)
{
	client_io = std::make_unique<ClientIo>(*this);
	client = std::make_unique<ClientCore>(*client_io, lay.N, 0, std::move(prompts), n_gen, conc,
					      (uint64_t)(stall_ms * 1e6), "client", 7300, rng.next());
	at(1000000000ULL, [this] { client->start(now); });
	struct Ticker {
		static void go(World *w)
		{
			w->client->tick(w->now);
			if (!w->client->stopped)
				w->at(w->now + 50000000ULL, [w] { go(w); });
		}
	};
	at(1000000001ULL, [this] { Ticker::go(this); });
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
		if (stop && stop())
			return;
	}
	now = t;
}

bool World::reachable(int a, int b) const
{
	auto on = [&](int x) { return x >= lay.N || nodes[x].power != Power::off; };
	return on(a) && on(b) && path(a, b);
}

bool World::path(int a, int b) const
{
	auto cut = [&](int x) { return x < lay.N && nodes[x].cut; };
	if (cut(a) || cut(b))
		return false;
	const int la = leaf_of(a), lb = leaf_of(b);
	if (leaves_down.count(la) || leaves_down.count(lb))
		return false;
	if (la != lb && core_down)
		return false;
	return part[a] == part[b];
}

uint64_t World::latency(int a, int b, size_t bytes) const
{
	const int hops = leaf_of(a) == leaf_of(b) ? 2 : 4;
	const double per = net.delay_ms * 1e6 + (sizeof(MsgHeader) + bytes) * 8.0 / (net.rate_mbit * 1e6) * 1e9;
	return (uint64_t)(hops * per);
}

void World::send(int from, int to, Msg &&m, bool reliable)
{
	if (to < 0 || to > lay.N || to == from || (from < lay.N && nodes[from].power != Power::up))
		return;
	m.h.src = from;
	if (!reachable(from, to)) {
		if (reliable)
			pending[{ from, to }].push_back(std::move(m));
		else
			dropped++;
		return;
	}
	if (!reliable && net.loss > 0 && rng.uniform() < net.loss) {
		dropped++;
		return;
	}
	uint64_t t = now + latency(from, to, m.data.size());
	if (reliable) {
		uint64_t &last = last_at[{ from, to }];
		t = std::max(t, last);
		last = t;
	}
	at(t, [this, to, m = std::move(m), reliable]() mutable { deliver(to, std::move(m), reliable); });
}

void World::deliver(int to, Msg &&m, bool reliable)
{
	const int from = m.h.src;
	if (to == lay.N) {
		if (!reachable(from, to)) {
			if (reliable)
				pending[{ from, to }].push_front(std::move(m));
			return;
		}
		delivered++;
		mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
		client->message(now, std::move(m));
		return;
	}
	Node &nd = nodes[to];
	if (nd.power == Power::off || !reachable(from, to)) {
		if (reliable && nd.power != Power::off)
			pending[{ from, to }].push_front(std::move(m));	// cut on its way: sent again after a heal
		else
			dropped++;
		return;
	}
	if (nd.power == Power::stopped) {
		nd.held.push_back(std::move(m));
		return;
	}
	delivered++;
	mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
	nd.core->message(now, std::move(m));
}

void World::flush()
{
	for (auto it = pending.begin(); it != pending.end();) {
		const auto [a, b] = it->first;
		const bool off = (a < lay.N && nodes[a].power == Power::off) || (b < lay.N && nodes[b].power == Power::off);
		if (off) {
			dropped += it->second.size();
			it = pending.erase(it);
			continue;
		}
		if (!reachable(a, b)) {
			++it;
			continue;
		}
		std::deque<Msg> q = std::move(it->second);
		it = pending.erase(it);
		for (Msg &m : q) {	// as the sender sent them (the sender may be stopped: its kernel sends)
			uint64_t t = now + latency(a, b, m.data.size());
			uint64_t &last = last_at[{ a, b }];
			t = std::max(t, last);
			last = t;
			at(t, [this, b, m = std::move(m)]() mutable { deliver(b, std::move(m), true); });
		}
	}
}

void World::NodeIo::multicast(Msg &&m)
{
	// to whoever is in the group now: the nodes that are primaries of the group's seats in their views
	const int g = w.nodes[id].core->seat / w.lay.P;
	for (int n = 0; n < w.lay.N; n++) {
		const Core &c = *w.nodes[n].core;
		if (n != id && c.seat >= 0 && c.seat / w.lay.P == g && c.is_primary())
			w.send(id, n, Msg(m), false);
	}
}

bool World::NodeIo::to_client(const std::string &, int, Msg &&m)
{
	if (!w.client || !w.reachable(id, w.lay.N))
		return false;
	w.send(id, w.lay.N, std::move(m), true);
	return true;
}

void World::power_off(int n, bool rst)
{
	Node &nd = nodes[n];
	nd.power = Power::off;
	nd.held.clear();
	nd.on_resume.clear();
	nd.fake = Fake{};
	log("drill: node " + std::to_string(n) + " off" + (rst ? " (rst)" : " (blackhole)"));
	if (rst)	// every node that had a connection to it learns at once
		for (int i = 0; i < lay.N; i++)
			if (i != n && nodes[i].power == Power::up && path(i, n))
				at(now + latency(i, n, 0), [this, i, n] {
					if (nodes[i].power == Power::up)
						nodes[i].core->closed(now, n);
				});
	flush();
}

void World::stop(int n)
{
	if (nodes[n].power == Power::up)
		nodes[n].power = Power::stopped;
	log("drill: node " + std::to_string(n) + " stopped");
}

void World::resume(int n)
{
	Node &nd = nodes[n];
	if (nd.power != Power::stopped)
		return;
	nd.power = Power::up;
	log("drill: node " + std::to_string(n) + " runs again");
	std::deque<Msg> h = std::move(nd.held);
	for (Msg &m : h) {
		delivered++;
		nd.core->message(now, std::move(m));
	}
	std::vector<std::function<void()>> r = std::move(nd.on_resume);
	for (auto &fn : r)
		fn();
}

void World::set_cut(int n, bool c)
{
	nodes[n].cut = c;
	log("drill: node " + std::to_string(n) + (c ? " cut off" : " back"));
	flush();
}

void World::set_leaf(int l, bool down)
{
	if (down)
		leaves_down.insert(l);
	else
		leaves_down.erase(l);
	log("drill: access switch " + std::to_string(l) + (down ? " down" : " up"));
	flush();
}

void World::set_core(bool down)
{
	core_down = down;
	log(std::string("drill: core switch ") + (down ? "down" : "up"));
	flush();
}

void World::set_part(const std::vector<int> &sides)
{
	part.assign(lay.N + 1, 0);
	for (size_t i = 0; i < sides.size() && i < part.size(); i++)
		part[i] = sides[i];
	log(std::string("drill: ") + (sides.empty() ? "partition healed" : "partitioned"));
	flush();
}

void World::log(const std::string &line)
{
	mix(std::hash<std::string>{}(line));
	if (line.find("WRONG") != std::string::npos || line.find("BUG") != std::string::npos)
		wrong.push_back(line);
	static const char *kinds[] = { "takes over", "drops a copy", "claims:", "loaded:", "steps down", "lost",
				       "computed again", "no new steps", "nothing changed" };
	for (const char *k : kinds)
		if (line.find(k) != std::string::npos)
			counts[k]++;
	if (verbose)
		printf("%10.3f %s\n", now / 1e9, line.c_str());
}

void World::mix(uint64_t x)
{
	for (int i = 0; i < 8; i++) {
		hash ^= (x >> (8 * i)) & 0xff;
		hash *= 1099511628211ULL;
	}
}

std::vector<std::string> World::converged(bool redundancy) const
{
	std::vector<std::string> bad;
	// the nodes that count: on, running, and on the client's side (a node cut off cannot know)
	auto up = [&](int n) { return nodes[n].power == Power::up && path(n, lay.N); };
	int n_up = 0;
	for (int n = 0; n < lay.N; n++)
		n_up += up(n);
	const int want = std::min(lay.target, n_up / lay.S);	// the copies the nodes left allow
	for (int q = 0; q < lay.S; q++) {
		int p = -1;
		for (int n = 0; n < lay.N; n++) {
			const Core &c = *nodes[n].core;
			if (up(n) && c.seat == q && c.is_primary() && !c.view.seat[q].loading) {
				if (p >= 0)
					bad.push_back("seat " + std::to_string(q) + ": two primaries, " + std::to_string(p) + " and " +
						      std::to_string(n));
				p = n;
			}
		}
		if (p < 0) {
			bad.push_back("seat " + std::to_string(q) + ": no primary up");
			continue;
		}
		const Entry &e = nodes[p].core->view.seat[q];
		int alive = 0;
		for (int m : e.members)
			alive += up(m);
		if (alive < want && redundancy)
			bad.push_back("seat " + std::to_string(q) + ": " + std::to_string(alive) + " of " +
				      std::to_string(want) + " members up: " + nodes[p].core->view.describe(q));
		for (int m : e.members)
			if (m != p && up(m) && !(nodes[m].core->view.seat[q] == e))
				bad.push_back("seat " + std::to_string(q) + ": member " + std::to_string(m) + " has " +
					      nodes[m].core->view.describe(q) + ", the primary " + nodes[p].core->view.describe(q));
		std::vector<int> senders;	// the seats that send to q: its group, the seat before
		const int g0 = q - q % lay.P;
		for (int s = g0; s < g0 + lay.P; s++)
			if (s != q)
				senders.push_back(s);
		if (q - lay.P >= 0)
			senders.push_back(q - lay.P);
		for (int s : senders)
			for (int n = 0; n < lay.N; n++) {
				const Core &c = *nodes[n].core;
				if (up(n) && c.seat == s && c.is_primary() && c.view.seat[q].primary() != p)
					bad.push_back("seat " + std::to_string(q) + ": node " + std::to_string(n) + " (seat " +
						      std::to_string(s) + ") sends to " + std::to_string(c.view.seat[q].primary()) +
						      ", its primary is " + std::to_string(p));
			}
	}
	return bad;
}
