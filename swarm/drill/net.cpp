// The drill's network and faults (world.h): who can reach whom, a message's latency, reliable
// messages held while their pair cannot reach each other (and reset after the connection timeout),
// datagrams dropped, bulk copies sharing the links they cross; powering nodes off, stopping them,
// cutting them off, switches down, partitions.
#include "swarm/drill/world.h"

#include <algorithm>
#include <cstdio>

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
	if (sever[a] && sever[b] && sever[a] != sever[b])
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
			hold(from, to, std::move(m), false);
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
				hold(from, to, std::move(m), true);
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
			hold(from, to, std::move(m), true);	// cut on its way: sent again after a heal
		else
			dropped++;
		return;
	}
	if (nd.power == Power::stopped || !nd.begun) {
		nd.held.push_back(std::move(m));
		return;
	}
	delivered++;
	mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
	nd.core->message(now, std::move(m));
}

void World::hold(int from, int to, Msg &&m, bool front)
{
	std::deque<Msg> &q = pending[{ from, to }];
	if (q.empty())
		held_since[{ from, to }] = now;
	if (front)
		q.push_front(std::move(m));
	else
		q.push_back(std::move(m));
}

// a connection that could not deliver for tcp_timeout_s is reset: what it held is lost, both ends
// are told (Core::closed)
void World::sweep()
{
	const uint64_t lim = (uint64_t)(net.tcp_timeout_s * 1e9);
	for (auto it = pending.begin(); it != pending.end();) {
		const auto [a, b] = it->first;
		if (now - held_since[{ a, b }] < lim) {
			++it;
			continue;
		}
		dropped += it->second.size();
		held_since.erase({ a, b });
		it = pending.erase(it);
		for (auto [x, y] : { std::make_pair(a, b), std::make_pair(b, a) })
			if (x < lay.N && nodes[x].power == Power::up)
				nodes[x].core->closed(now, y);
	}
	at(now + 1000000000ULL, [this] { sweep(); });
}

void World::bulk(int from, int to, double bytes, std::function<void(bool)> done)
{
	reflow();
	transfers[transfer_no++] = Transfer{ from, to, bytes * 8, 0, 0, std::move(done) };
	reflow();
}

void World::reflow()
{
	const double dt = (now - flowed_at) / 1e9;
	flowed_at = now;
	const uint64_t lim = (uint64_t)(net.tcp_timeout_s * 1e9);
	std::vector<std::pair<std::function<void(bool)>, bool>> over;
	for (auto it = transfers.begin(); it != transfers.end();) {
		Transfer &t = it->second;
		t.bits -= t.rate * dt;
		const bool ok = reachable(t.from, t.to);
		if (ok)
			t.broken_since = 0;
		else if (!t.broken_since)
			t.broken_since = now;
		if (t.bits <= 1 || (!ok && now - t.broken_since >= lim)) {
			over.push_back({ std::move(t.done), ok });
			it = transfers.erase(it);
		} else
			++it;
	}
	// the links each copy crosses: the sender's up, the receiver's down, the switches' to the core
	auto links = [&](const Transfer &t) {
		std::vector<std::pair<int, double>> l = { { 4 * t.from, net.rate_mbit }, { 4 * t.to + 1, net.rate_mbit } };
		const int la = lay.leaf[t.from], lb = lay.leaf[t.to];
		if (la != lb) {
			l.push_back({ 4 * (lay.N + la) + 2, net.core_mbit });
			l.push_back({ 4 * (lay.N + lb) + 3, net.core_mbit });
		}
		return l;
	};
	std::map<int, int> on;
	for (auto &[k, t] : transfers)
		if (!t.broken_since)
			for (auto [id, cap] : links(t))
				on[id]++;
	uint64_t next = transfers.empty() ? 0 : now + 1000000000ULL;	// broken paths looked at every second
	for (auto &[k, t] : transfers) {
		t.rate = 0;
		if (t.broken_since)
			continue;
		double r = 1e300;
		for (auto [id, cap] : links(t))
			r = std::min(r, cap * 1e6 / on[id]);
		t.rate = r;
		next = std::min(next, now + (uint64_t)(t.bits / r * 1e9) + 1);
	}
	if (next) {
		const uint64_t g = ++flow_gen;
		at(next, [this, g] {
			if (g == flow_gen)
				reflow();
		});
	}
	for (auto &[fn, ok] : over)
		fn(ok);
}

void World::flush()
{
	for (auto it = pending.begin(); it != pending.end();) {
		const auto [a, b] = it->first;
		const bool off = (a < lay.N && nodes[a].power == Power::off) || (b < lay.N && nodes[b].power == Power::off);
		if (off) {
			dropped += it->second.size();
			held_since.erase(it->first);
			it = pending.erase(it);
			continue;
		}
		if (!reachable(a, b)) {
			++it;
			continue;
		}
		std::deque<Msg> q = std::move(it->second);
		held_since.erase(it->first);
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
	const int g = w.nodes[id].core->seat() / w.lay.P;
	for (int n = 0; n < w.lay.N; n++) {
		const Core &c = *w.nodes[n].core;
		if (n != id && c.is_primary() && c.seat() / w.lay.P == g)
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
	std::vector<bool> done(lay.S, false);	// the seats a node up still does
	for (int i = 0; i < lay.N; i++) {
		const Core &c = *nodes[i].core;
		if (nodes[i].power == Power::off)
			continue;
		if (c.seat() >= 0)
			done[c.seat()] = true;
		else if (c.m.role.kind == Role::loading && c.m.view.seat[c.m.role.q].primary() == i)
			done[c.m.role.q] = true;	// claimed it, reading its share
	}
	for (int q = 0; q < lay.S; q++)
		if (!done[q])
			emptied.insert(q);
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

void World::set_sever(const std::vector<int> &sets)
{
	sever.assign(lay.N + 1, 0);
	for (size_t i = 0; i < sets.size() && i < sever.size(); i++)
		sever[i] = sets[i];
	log(std::string("drill: ") + (sets.empty() ? "severing healed" : "two sets of nodes severed"));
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
