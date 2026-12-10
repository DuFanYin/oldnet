// The drill's network and faults (world.h): who can reach whom, a message's latency, reliable
// messages held while their pair cannot reach each other, datagrams dropped, bulk copies sharing the
// links they cross; nodes powered off and restarted, stopped, cut off, switches down, cuts.
#include "swarm/drill2/world.h"

#include <algorithm>
#include <cstdio>

bool World::reachable(int a, int b) const
{
	auto on = [&](int x) { return !is_node(x) || nodes[x].power != Power::off; };
	return on(a) && on(b) && path(a, b);
}

bool World::path(int a, int b) const
{
	auto cut = [&](int x) { return is_node(x) && nodes[x].cut; };
	if (cut(a) || cut(b))
		return false;
	const int la = leaf_of(a), lb = leaf_of(b);
	if (leaves_down.count(la) || leaves_down.count(lb))
		return false;
	if (la != lb && core_down)
		return false;
	for (const auto &[k, c] : cuts) {
		const bool aa = c.a.count(a), ab = c.a.count(b);
		if (c.oneway ? aa && c.b.count(b) : c.b.empty() ? aa != ab : ((aa && c.b.count(b)) || (ab && c.b.count(a))))
			return false;
	}
	return true;
}

uint64_t World::latency(int a, int b, size_t n) const
{
	const int hops = leaf_of(a) == leaf_of(b) ? 2 : 4;
	const double per = net.delay_ms * 1e6 + (sizeof(MsgHeader) + n) * 8.0 / (net.rate_mbit * 1e6) * 1e9;
	return (uint64_t)(hops * per);
}

uint64_t World::arrive(int a, int b, size_t n)
{
	if (!net.queue)
		return now + latency(a, b, n);
	const int hops = leaf_of(a) == leaf_of(b) ? 2 : 4;
	const double bits = (sizeof(MsgHeader) + n) * 8.0;
	const uint64_t ser = (uint64_t)(bits / (net.rate_mbit * 1e6) * 1e9), core = (uint64_t)(bits / (net.core_mbit * 1e6) * 1e9);
	const uint64_t delay = (uint64_t)(net.delay_ms * 1e6);
	uint64_t t = mc_out;
	if (!t) {
		uint64_t &up = up_free[a];
		t = std::max(now, up) + ser;	// out of the sender's link up
		up = t;
	}
	t += delay + (hops == 4 ? 2 * (core + delay) : 0);	// to the receiver's switch
	uint64_t &down = down_free[b];
	t = std::max(t, down) + ser;		// out of the receiver's link down
	down = t;
	return t + delay;
}

void World::send(int from, int to, Msg &&m, bool reliable)
{
	if (to < 0 || to >= lay.N + (int)clients.size() || to == from || (is_node(from) && nodes[from].power != Power::up))
		return;
	m.h.src = from;
	if (reliable ? !conn(from, to) : !reachable(from, to)) {	// a connection needs both ways (its acknowledgements)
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
	uint64_t t = arrive(from, to, m.data.size());
	if (net.jitter > 0)
		t += (uint64_t)(latency(from, to, m.data.size()) * net.jitter * rng.uniform());
	if (!reliable && net.dup > 0 && rng.uniform() < net.dup) {	// M47: delivered twice
		const uint64_t t2 = t + (uint64_t)(latency(from, to, m.data.size()) * rng.uniform());
		at(t2, [this, to, m2 = Msg(m)]() mutable { deliver(to, std::move(m2), false); });
	}
	if (!reliable && net.late > 0 && rng.uniform() < net.late)	// M47: long late
		t += (uint64_t)(net.late_s * 1e9 * rng.uniform());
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
	const bool off = is_node(to) && nodes[to].power == Power::off;
	if (off || (reliable ? !conn(from, to) : !reachable(from, to))) {
		if (reliable && !off)
			hold(from, to, std::move(m), true);	// cut on its way: sent again after a heal
		else
			dropped++;
		return;
	}
	if (!is_node(to)) {
		Cl &cl = clients[to - lay.N];
		if (!cl.c) {
			dropped++;
			return;
		}
		delivered++;
		by_kind[m.h.type]++;
		bytes += m.data.size();
		mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
		cl.c->message(now, std::move(m));
		return;
	}
	Node &nd = nodes[to];
	if (nd.power == Power::stopped || !nd.inc) {
		nd.held.push_back(std::move(m));
		return;
	}
	delivered++;
	by_kind[m.h.type]++;
	bytes += m.data.size();
	mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
	if (m.h.type == K_ASSIGN || m.h.type == K_RELAY) {	// watched: does it take a seat's farthest usable state away
		std::vector<std::pair<uint32_t, int>> last_of;
		const int was_on = nd.core->seat;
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
		nd.core->message(now, std::move(m));
		if (nd.core->seat != was_on)
			after_assign(to, was_on, by, last_of);
		return;
	}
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

// a connection that could not deliver for tcp_timeout_s is reset: what it held is lost
void World::sweep()
{
	const uint64_t lim = (uint64_t)(net.tcp_timeout_s * 1e9);
	for (auto it = pending.begin(); it != pending.end();) {
		if (now - held_since[it->first] < lim) {
			++it;
			continue;
		}
		dropped += it->second.size();
		held_since.erase(it->first);
		it = pending.erase(it);
	}
	at(now + 1000000000ULL, [this] { sweep(); });
}

void World::flush()
{
	for (auto it = pending.begin(); it != pending.end();) {
		const auto [a, b] = it->first;
		const bool off = (is_node(a) && nodes[a].power == Power::off) || (is_node(b) && nodes[b].power == Power::off);
		if (off) {
			dropped += it->second.size();
			held_since.erase(it->first);
			it = pending.erase(it);
			continue;
		}
		if (!conn(a, b)) {
			++it;
			continue;
		}
		std::deque<Msg> q = std::move(it->second);
		held_since.erase(it->first);
		it = pending.erase(it);
		for (Msg &m : q) {	// as the sender sent them (the sender may be stopped: its kernel sends)
			uint64_t t = arrive(a, b, m.data.size());
			uint64_t &last = last_at[{ a, b }];
			t = std::max(t, last);
			last = t;
			at(t, [this, b, m = std::move(m)]() mutable { deliver(b, std::move(m), true); });
		}
	}
}

void World::bulk(int from, int to, double n, std::function<void(bool)> done)
{
	reflow();
	transfers[transfer_no++] = Transfer{ from, to, n * 8, 0, 0, std::move(done) };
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
		const bool ok = conn(t.from, t.to);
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

// to the nodes that are on a seat of the sender's group now (they joined the group's address)
void World::NodeIo::multicast(Msg &&m)
{
	const int g = w.lay.group(w.nodes[id].core->seat);
	if (w.net.queue) {		// the switch copies it: it leaves the sender's link up once
		uint64_t &up = w.up_free[id];
		up = std::max(w.now, up) + (uint64_t)((sizeof(MsgHeader) + m.data.size()) * 8.0 / (w.net.rate_mbit * 1e6) * 1e9);
		w.mc_out = up;
	}
	for (int n = 0; n < w.lay.N; n++) {
		const Node &nd = w.nodes[n];
		if (n != id && nd.inc && nd.power != Power::off && nd.core->seat >= 0 && w.lay.group(nd.core->seat) == g)
			w.send(id, n, Msg(m), false);
	}
	w.mc_out = 0;
}

void World::power_off(int n)
{
	Node &nd = nodes[n];
	if (nd.power == Power::off)
		return;
	nd.power = Power::off;
	deaths_at[n] = now;
	nd.life++;
	nd.held.clear();
	nd.on_resume.clear();
	nd.fake = Fake{};
	fault();
	log("drill: node " + std::to_string(n) + " off (was on seat " + std::to_string(nd.core ? nd.core->seat : -1) + ")");
	flush();
}

void World::restart(int n)
{
	if (nodes[n].power != Power::off)
		return;
	healed();
	log("drill: node " + std::to_string(n) + " restarts");
	start_node(n);
}

void World::stop(int n)
{
	if (nodes[n].power != Power::up)
		return;
	nodes[n].power = Power::stopped;
	fault();
	log("drill: node " + std::to_string(n) + " stopped");
}

void World::resume(int n)
{
	Node &nd = nodes[n];
	if (nd.power != Power::stopped)
		return;
	nd.power = Power::up;
	healed();
	log("drill: node " + std::to_string(n) + " runs again");
	std::deque<Msg> h = std::move(nd.held);
	nd.held.clear();
	for (Msg &m : h) {
		delivered++;
		nd.core->message(now, std::move(m));
	}
	std::vector<std::function<void()>> r = std::move(nd.on_resume);
	nd.on_resume.clear();
	for (auto &fn : r)
		fn();
}

void World::set_cut(int n, bool c)
{
	nodes[n].cut = c;
	if (c)
		fault();
	else
		healed();
	log("drill: node " + std::to_string(n) + (c ? " cut off" : " back"));
	flush();
}

void World::set_leaf(int l, bool down)
{
	if (down)
		leaves_down.insert(l);
	else
		leaves_down.erase(l);
	if (down)
		fault();
	else
		healed();
	log("drill: access switch " + std::to_string(l) + (down ? " down" : " up"));
	flush();
}

void World::set_core(bool down)
{
	core_down = down;
	if (down)
		fault();
	else
		healed();
	log(std::string("drill: core switch ") + (down ? "down" : "up"));
	flush();
}

int World::add_cut(std::set<int> a, std::set<int> b, bool oneway)
{
	const int id = cut_no++;
	log("drill: cut " + std::to_string(id) + ": " + std::to_string(a.size()) + " endpoints " + (oneway ? "to " : "from ") +
	    (b.empty() ? "the rest" : std::to_string(b.size()) + " others") + (oneway ? ", one way" : ""));
	cuts[id] = Cut{ std::move(a), std::move(b), oneway && !b.empty() };
	fault();
	flush();
	return id;
}

void World::remove_cut(int id)
{
	cuts.erase(id);
	healed();
	log("drill: cut " + std::to_string(id) + " healed");
	flush();
}
