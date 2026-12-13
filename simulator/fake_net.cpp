// The simulation's network and faults (world.h): who can reach whom, a message's latency, connections
// as the runtime has them, their segments lost and resent, datagrams dropped, shard fetches sharing the
// links they cross; nodes powered off and restarted, stopped, cut off, switches down, cuts.
#include "simulator/world.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

Rng &World::net_rng(int endpoint)
{
	while ((int)rng_net.size() <= endpoint)
		rng_net.emplace_back(mix64(seed, 0x6e65740000ULL + rng_net.size()));
	return rng_net[endpoint];
}

Rng &World::tcp_rng(int endpoint)
{
	while ((int)rng_tcp.size() <= endpoint)
		rng_tcp.emplace_back(mix64(seed, 0x7463700000ULL + rng_tcp.size()));
	return rng_tcp[endpoint];
}

uint64_t tcp_late(const std::vector<int> &lost, uint64_t seg, uint64_t rtt, uint64_t rto)
{
	const size_t n = lost.size();
	if (!n)
		return 0;
	uint64_t end = (n - 1) * seg;	// when the last comes, none lost
	for (size_t s = 0; s < n; s++) {
		if (!lost[s])
			continue;
		size_t later = 0, j = s;	// the third later segment to come the first time
		while (later < 3 && ++j < n)
			later += !lost[j];
		int timeouts = 0;
		uint64_t t = later == 3 ? j * seg + rtt : s * seg + rto * (1ULL << timeouts++);
		for (int i = 1; i < lost[s]; i++)
			t += rto * (1ULL << timeouts++);
		end = std::max(end, t);
	}
	return end - (n - 1) * seg;
}

uint64_t World::tcp_repair(int a, int b, size_t n)
{
	if (net.loss <= 0)
		return 0;
	const size_t mss = net.mtu - 52;	// less the IP and TCP headers, with TCP's timestamps
	std::vector<int> lost((sizeof(MsgHeader) + n + mss - 1) / mss);
	Rng &r = tcp_rng(a);
	bool any = false;
	for (int &l : lost) {
		while (l < 10 && r.uniform() < net.loss)	// the 10th time it would have been reset
			l++;
		any |= l > 0;
	}
	if (!any)
		return 0;
	const uint64_t seg = (uint64_t)(net.mtu * 8.0 / (net.rate_mbit * 1e6) * 1e9);
	const uint64_t rtt = 2 * latency(a, b, 0);
	return tcp_late(lost, seg, rtt, std::max<uint64_t>(200000000ULL, 3 * rtt));
}

bool World::reachable(int a, int b) const
{
	return alive(a) && alive(b) && path(a, b);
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

// A node sends a datagram to a client only once it has the client's address (World::send): from what of the
// client's came to it, directly or passed on by a node that had it. The client asks every node every period,
// directly and, when it does not hear it, through nodes it hears: a node that has not had the address has it
// once one of these comes
bool World::datagram(int a, int b) const
{
	if (!reachable(a, b))
		return false;
	if (!is_node(a) || is_node(b) || nodes[a].clients_known.count(b) || reachable(b, a))
		return true;
	for (int c = 0; c < lay.N && relaying(); c++)
		if (c != a && running(c) && reachable(b, c) && reachable(c, b) && reachable(c, a))
			return true;
	return false;
}

// A sender asks through nodes it hears (Settings::relays of them, at random, anew each time: any may be)
bool World::via(int x, int c, int y) const
{
	return c != x && c != y && is_node(c) && running(c) && datagram(c, x) && datagram(x, c) && datagram(c, y);
}

// The relay feature as the network allows it, each way a datagram's: a question goes directly, or (relay)
// through a running node the asker hears; its answer goes the way the question came, or, to one that came
// directly, also through a running node the one answering hears (relay_heard). A question that comes and an
// answer that does not go back directly is a one-way fault's: only through others
bool World::reach(int a, int b) const
{
	if (a == b)
		return true;
	auto through = [&](int x, int y) {
		for (int c = 0; c < lay.N; c++)
			if (via(x, c, y))
				return true;
		return false;
	};
	if (datagram(a, b) && (datagram(b, a) || (relaying() && lay.set.relay_heard && through(b, a))))
		return true;
	for (int c = 0; c < lay.N && relaying(); c++)
		if (via(a, c, b) && datagram(b, c))
			return true;
	return false;
}

// World::reach for every two nodes (a node's datagrams to a node need no address): directly both ways; or
// through a node a hears and b hears both ways; or (relay_heard) a's question directly and the answer through
// a node b hears
std::vector<std::vector<uint64_t>> World::reach_sets() const
{
	const int N = lay.N, words = (N + 63) / 64;
	using Set = std::vector<uint64_t>;
	auto has = [](const Set &s, int i) { return (s[i / 64] >> (i % 64) & 1) != 0; };
	auto put = [](Set &s, int i) { s[i / 64] |= 1ULL << (i % 64); };
	std::vector<Set> to(N, Set(words, 0)), from(N, Set(words, 0)), both(N, Set(words, 0)), out(N, Set(words, 0));
	Set run(words, 0);
	for (int a = 0; a < N; a++) {
		if (running(a))
			put(run, a);
		for (int b = 0; b < N; b++)
			if (a != b && reachable(a, b)) {
				put(to[a], b);
				put(from[b], a);
			}
	}
	for (int a = 0; a < N; a++)
		for (int i = 0; i < words; i++)
			both[a][i] = to[a][i] & from[a][i];
	const bool heard = relaying() && lay.set.relay_heard;
	for (int a = 0; a < N; a++) {
		out[a] = both[a];
		put(out[a], a);
		for (int c = 0; c < N && relaying(); c++)
			if (has(both[a], c) && has(run, c))
				for (int i = 0; i < words; i++)
					out[a][i] |= both[c][i];
		for (int b = 0; b < N && heard; b++) {
			if (!has(to[a], b) || has(out[a], b))
				continue;
			for (int i = 0; i < words; i++)
				if (both[b][i] & run[i] & from[a][i]) {
					put(out[a], b);
					break;
				}
		}
	}
	return out;
}

uint64_t World::latency(int a, int b, size_t n) const
{
	const int hops = leaf_of(a) == leaf_of(b) ? 2 : 4;
	const double per = net.delay_ms * 1e6 + (sizeof(MsgHeader) + n) * 8.0 / (net.rate_mbit * 1e6) * 1e9;
	return (uint64_t)(hops * per);
}

// Links that queue (NetConfig::queue), a message whole (store-and-forward, as without them). The
// sender's link up serves its messages in the order they are sent, so it is taken when one is sent; a
// multicast leaves it once (mc_out). Then the link's delay to the access switch, and across the core
// its two links (at the core's rate, not queued). The receiver's link down is taken when the message
// gets to the receiver's switch (via_switch: an event at that time), so that it serves messages in the
// order they come there, as a switch serves a port. Taken when a message is sent, a small message behind a
// long queue on its sender's link up would hold the receiver's link, idle, for every message that came to
// the switch after it was sent and before it got there: 654 ms with 1024 nodes, behind 20 checkpoint
// copies, which made a stage's all-reduces late and rule L push.
uint64_t World::to_switch(int a, int b, size_t n, uint64_t t0)
{
	const int hops = leaf_of(a) == leaf_of(b) ? 2 : 4;
	const double bits = (sizeof(MsgHeader) + n) * 8.0;
	const uint64_t ser = (uint64_t)(bits / (net.rate_mbit * 1e6) * 1e9), core = (uint64_t)(bits / (net.core_mbit * 1e6) * 1e9);
	const uint64_t delay = (uint64_t)(net.delay_ms * 1e6);
	uint64_t t = mc_out;
	if (!t) {
		uint64_t &up = up_free[a];
		t = std::max(t0, up) + ser;	// out of the sender's link up
		up = t;
	}
	return t + delay + (hops == 4 ? 2 * (core + delay) : 0);	// to the receiver's switch
}

void World::via_switch(uint64_t t, std::function<void(uint64_t)> fn)
{
	at(t, [this, fn = std::move(fn)] { fn(now); });
}

uint64_t World::down(int b, size_t n, uint64_t t)
{
	const uint64_t ser = (uint64_t)((sizeof(MsgHeader) + n) * 8.0 / (net.rate_mbit * 1e6) * 1e9);
	uint64_t &busy = down_free[b];
	busy = std::max(t, busy) + ser;		// out of the receiver's link down
	return busy + (uint64_t)(net.delay_ms * 1e6);
}

// a connection's message at the receiver's switch: when it arrives, in order after the one before it
void World::reliable_at_switch(std::pair<int, int> k, uint64_t generation, uint64_t seq, uint64_t t)
{
	auto it = conns.find(k);
	if (it == conns.end() || it->second.generation != generation || it->second.st != ConnState::UP)
		return;		// sent again since (a heal, a connect), or lost (a reset)
	Conn &c = it->second;
	for (Conn::Out &o : c.q) {
		if (o.seq != seq)
			continue;
		if (o.t != Conn::ON_WAY)	// its path broke on the way: it waits for the heal
			return;
		o.t = std::max(down(k.second, o.m.data.size(), t) + o.repair, c.last) + o.jitter;
		c.last = o.t;
		if (&o == &c.q.front() && !c.pumping) {
			c.pumping = true;
			at(o.t, [this, k, generation] { pump(k, generation); });
		}
		return;
	}
}

// the checks of anything sent: false, it goes nowhere
bool World::may_send(int from, int to, const Msg &m)
{
	if (is_node(from) && nodes[from].power != Power::up)
		return false;
	if (m.h.src != from) {		// a runtime sends the header as it is: the receiver takes its word
		char buf[160];
		snprintf(buf, sizeof(buf), "%s %d: WRONG: a message of kind %d to endpoint %d says it is from %d",
			 is_node(from) ? "node" : "client", from, m.h.type, to, m.h.src);
		log(buf);
	}
	if (!is_endpoint(to)) {		// nothing sends to an endpoint that is not
		char buf[160];
		snprintf(buf, sizeof(buf), "%s %d: WRONG: a message of kind %d to endpoint %d, which there is not",
			 is_node(from) ? "node" : "client", from, m.h.type, to);
		log(buf);
		return false;
	}
	if (net.no_pulls && m.h.type == K_PULL && is_node(from) && is_node(to)) {	// a broken network
		dropped++;
		return false;
	}
	return true;
}

void World::send(int from, int to, Msg &&m, bool reliable)
{
	if (!may_send(from, to, m))
		return;
	// a message a node passes on from a client carries the client's address if the node knows it, as the
	// runtime's (relayed_from): only that it does, the simulation having no addresses
	if (m.h.type == K_RELAY) {
		const int c = relayed_from(m);
		m.h.aux = is_node(from) && !is_node(c) && nodes[from].clients_known.count(c) ? 1 : 0;
		m.h.aux2 = 0;
	}
	if (to == from) {		// handed back (the runtime posts it to its own loop)
		at(now, [this, to, m = std::move(m)]() mutable { hand(to, std::move(m)); });
		return;
	}
	// a node knows a client's address only from the client's datagrams and what other nodes pass on from it
	// (Node::clients_known): it cannot send one to a client it never had one from in its life, nor make a
	// connection to it
	const bool unknown = is_node(from) && !is_node(to) && !nodes[from].clients_known.count(to);
	if (unknown && !reliable) {
		to_unknown_client++;
		dropped++;
		return;
	}
	Rng &r = net_rng(from);
	if (!reliable) {
		std::vector<Msg> one;
		one.push_back(std::move(m));
		datagrams_go(from, to, std::move(one));
		return;
	}
	const auto k = std::make_pair(from, to);
	auto it = conns.find(k);
	const ConnSend what = it == conns.end() ? ConnSend::CONNECT : conn_send(it->second.st, it->second.since, now, net.connect_s);
	if (what == ConnSend::CONNECT && unknown) {
		to_unknown_client++;
		dropped++;
		return;
	}
	if (what == ConnSend::CONNECT) {	// a new connection
		Conn c;
		c.since = now;
		if (conns.count(k))
			c.generation = conns[k].generation + 1;
		conns[k] = std::move(c);
		Conn &cn = conns[k];
		cn.q.push_back({ std::move(m), 0 });
		cn.q.back().seq = ++cn.seq;
		connect(k);
		if (cn.st == ConnState::CONNECTING) {
			const uint64_t generation = cn.generation;
			at(now + (uint64_t)(net.connect_s * 1e9), [this, k, generation] {
				auto i = conns.find(k);
				if (i != conns.end() && i->second.generation == generation && i->second.st == ConnState::CONNECTING)
					connect(k);
			});
		}
		return;
	}
	Conn &c = it->second;
	switch (what) {
	case ConnSend::LOSE:
		dropped++;
		return;
	case ConnSend::QUEUE:
		c.q.push_back({ std::move(m), 0 });
		c.q.back().seq = ++c.seq;
		return;
	case ConnSend::CONNECT:		// made above
	case ConnSend::WRITE:
		break;
	}
	if (net.queue) {
		c.q.push_back({ std::move(m), 0 });
		Conn::Out &o = c.q.back();
		o.seq = ++c.seq;
		if (!c.broken && conn(from, to) && life_of(to) == c.peer) {
			o.t = Conn::ON_WAY;
			if (net.jitter > 0)
				o.jitter = (uint64_t)(latency(from, to, o.m.data.size()) * net.jitter * r.uniform());
			o.repair = tcp_repair(from, to, o.m.data.size());
			c.at_switch = std::max(to_switch(from, to, o.m.data.size(), now), c.at_switch);
			via_switch(c.at_switch, [this, k, g = c.generation, s = o.seq](uint64_t t) { reliable_at_switch(k, g, s, t); });
		}
		return;
	}
	uint64_t t = 0;
	if (!c.broken && conn(from, to) && life_of(to) == c.peer) {
		t = std::max(now + latency(from, to, m.data.size()) + tcp_repair(from, to, m.data.size()), c.last);
		if (net.jitter > 0)
			t += (uint64_t)(latency(from, to, m.data.size()) * net.jitter * r.uniform());
		c.last = t;
	}
	c.q.push_back({ std::move(m), t });
	c.q.back().seq = ++c.seq;
	if (t && !c.pumping) {
		c.pumping = true;
		const uint64_t generation = c.generation;
		at(c.q.front().t, [this, k, generation] { pump(k, generation); });
	}
}

void World::send_datagrams(int from, int to, std::vector<Msg> &&ms)
{
	if (ms.empty() || !may_send(from, to, ms[0]) || to == from || !is_node(to))
		return;
	for (size_t i = 0; i < ms.size();) {
		std::vector<Msg> b;
		size_t bytes = 0;
		while (i < ms.size() && (b.empty() || bytes + ms[i].data.size() <= BUNDLE)) {
			bytes += ms[i].data.size();
			b.push_back(std::move(ms[i++]));
		}
		datagrams_go(from, to, std::move(b));
	}
}

// datagrams that go together (one alone, or a bundle of pieces): each lost when one of its IP packets is (its UDP
// and our headers, in fragments of mtu - 20 bytes); the others through the network as one, handed in order, and
// not before the datagrams sent before them from the one endpoint to the other (path_last)
void World::datagrams_go(int from, int to, std::vector<Msg> &&ms)
{
	Rng &r = net_rng(from);
	std::vector<Msg> kept;
	size_t n = 0;
	for (Msg &m : ms) {
		const double k = std::ceil((8.0 + sizeof(MsgHeader) + m.data.size()) / (net.mtu - 20));
		const double p = k <= 1 ? net.loss : 1 - std::pow(1 - net.loss, k);
		if (!reachable(from, to) || (net.loss > 0 && r.uniform() < p)) {
			dropped++;
			continue;
		}
		n += (kept.empty() ? 0 : sizeof(MsgHeader)) + m.data.size();	// as one message of their bytes and headers
		kept.push_back(std::move(m));
	}
	if (kept.empty())
		return;
	// drawn now, in this order, whenever it gets to the receiver's switch
	const uint64_t lat = latency(from, to, n);
	const uint64_t jitter = net.jitter > 0 ? (uint64_t)(lat * net.jitter * r.uniform()) : 0;
	const bool twice = net.dup > 0 && r.uniform() < net.dup;	// delivered twice
	const uint64_t again = twice ? (uint64_t)(lat * r.uniform()) : 0;
	const uint64_t late = net.late > 0 && r.uniform() < net.late ? (uint64_t)(net.late_s * 1e9 * r.uniform()) : 0;	// long late
	auto go = [this, from, to, jitter, twice, again, late](uint64_t t, std::vector<Msg> &&ms) {	// t: when it arrives
		uint64_t &last = path_last[{ from, to }];
		t = last = std::max(t + jitter, last);	// not before what was sent before it on the path
		if (twice)
			at(t + again, [this, from, to, m2 = std::vector<Msg>(ms)]() mutable {
				for (Msg &m : m2)
					if (reachable(from, to))
						datagram_in(from, to, std::move(m));
					else
						dropped++;
			});
		at(t + late, [this, from, to, ms = std::move(ms)]() mutable {
			for (Msg &m : ms)
				if (reachable(from, to))	// a datagram on its way when the path broke is lost
					datagram_in(from, to, std::move(m));
				else
					dropped++;
		});
	};
	if (!net.queue) {
		go(now + lat, std::move(kept));
		return;
	}
	via_switch(to_switch(from, to, n, now), [this, to, n, go, ms = std::move(kept)](uint64_t t) mutable { go(down(to, n, t), std::move(ms)); });
}

// A connection being made: made if the two can reach each other and the receiver's process is there
// to take it (a node not started yet, or off, refuses or does not answer); given up after connect_s,
// what it was given lost.
void World::connect(std::pair<int, int> k)
{
	Conn &c = conns[k];
	const auto [from, to] = k;
	const bool there = is_node(to) ? nodes[to].incarnation > 0 : clients[to - lay.N].c != nullptr;
	if (conn(from, to) && there) {
		c.st = ConnState::UP;
		c.peer = life_of(to);
		c.broken = 0;
		retime(c, from, to, true);
		return;
	}
	if (now - c.since >= (uint64_t)(net.connect_s * 1e9)) {
		dropped += c.q.size();
		c.q.clear();
		c.st = ConnState::DEAD;
		c.since = now;
		c.generation++;
	}
}

// what the connection holds goes (again) from now: after a heal the sender's TCP sends it again; a
// new connection first takes a round trip
void World::retime(Conn &c, int from, int to, bool handshake)
{
	c.generation++;
	c.pumping = false;
	const uint64_t t0 = now + (handshake ? 2 * latency(from, to, 0) : 0);
	c.last = 0;
	if (net.queue) {	// each taken by the receiver's link down when it gets to the switch (the first then pumped)
		c.at_switch = 0;
		const auto k = std::make_pair(from, to);
		for (Conn::Out &o : c.q) {
			o.t = Conn::ON_WAY;
			o.jitter = 0;
			o.repair = tcp_repair(from, to, o.m.data.size());
			c.at_switch = std::max(to_switch(from, to, o.m.data.size(), t0), c.at_switch);
			via_switch(c.at_switch, [this, k, g = c.generation, s = o.seq](uint64_t t) { reliable_at_switch(k, g, s, t); });
		}
		return;
	}
	for (Conn::Out &o : c.q) {
		o.t = std::max(t0 + latency(from, to, o.m.data.size()) + tcp_repair(from, to, o.m.data.size()), c.last);
		c.last = o.t;
	}
	if (!c.q.empty()) {
		c.pumping = true;
		const uint64_t generation = c.generation;
		at(c.q.front().t, [this, k = std::make_pair(from, to), generation] { pump(k, generation); });
	}
}

void World::pump(std::pair<int, int> k, uint64_t generation)
{
	auto it = conns.find(k);
	if (it == conns.end() || it->second.generation != generation || it->second.st != ConnState::UP)
		return;
	Conn &c = it->second;
	c.pumping = false;
	const auto [from, to] = k;
	if (c.q.empty() || !c.q.front().t || c.q.front().t == Conn::ON_WAY)
		return;
	if (!conn(from, to) || life_of(to) != c.peer) {	// broken on its way: it waits for the heal
		for (Conn::Out &o : c.q)
			o.t = 0;
		if (!c.broken)
			c.broken = now;
		return;
	}
	Msg m = std::move(c.q.front().m);
	c.q.pop_front();
	if (!c.q.empty() && c.q.front().t && c.q.front().t != Conn::ON_WAY) {	// on its way: pumped when it gets to the switch
		c.pumping = true;
		at(std::max(now, c.q.front().t), [this, k, generation] { pump(k, generation); });
	}
	hand(to, std::move(m));
}

void World::reset(Conn &c)
{
	dropped += c.q.size();
	c.q.clear();
	c.st = ConnState::RESET;
	c.generation++;
	c.pumping = false;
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

// A datagram that came: a node takes the address of the client it is from (a stopped node's kernel takes it, and
// its process reads it before anything else when it runs again)
void World::datagram_in(int from, int to, Msg &&m)
{
	if (is_node(to) && !is_node(from))
		nodes[to].clients_known.insert(from);
	hand(to, std::move(m));
}

// A message the receiver's process takes in (the one way in, whatever held it).
void World::hand(int to, Msg &&m)
{
	if (on_hand) {		// --check-net
		on_hand(to, m);
		return;
	}
	const int from = m.h.src;
	if (!is_node(to)) {
		Cl &cl = clients[to - lay.N];
		if (!cl.c) {
			dropped++;
			return;
		}
		tally(m);
		mix(((uint64_t)to << 32) ^ ((uint64_t)(uint32_t)from << 8) ^ m.h.type);
		cl.c->message(now, std::move(m));
		return;
	}
	Node &nd = nodes[to];
	if (!nd.incarnation || nd.power == Power::off) {
		dropped++;
		return;
	}
	if (nd.power == Power::stopped) {	// its kernel takes it; the process reads it when it runs again
		nd.held.push_back(std::move(m));
		return;
	}
	if (m.h.type == K_RELAY && m.h.aux) {	// the address of the client whose message it passes on (World::send)
		const int c = relayed_from(m);
		if (is_endpoint(c) && !is_node(c))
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

uint64_t World::changed(int a, int b) const
{
	const size_t E = lay.N + clients.size();
	return talk_changed.size() == E * E ? talk_changed[a * E + b] : 0;
}

// who talks to whom once every node has started: from here a change is a fault or a heal
void World::init_talk()
{
	const size_t E = lay.N + clients.size();
	talk.assign(E * E, 0);
	talk_changed.assign(E * E, 0);
	for (size_t a = 0; a < E; a++)
		for (size_t b = 0; b < E; b++)
			talk[a * E + b] = a != b && running((int)a) && running((int)b) && conn((int)a, (int)b);
}

// After anything that changes who reaches whom: connections being made are made; broken ones wait
// (or are reset, their peer restarted); healed ones send again. And who talks to whom (talk): a heal is
// a moment two endpoints that could not talk can.
void World::net_changed(bool heal)
{
	for (auto &[k, c] : conns) {
		const auto [from, to] = k;
		if (c.st == ConnState::CONNECTING) {
			connect(k);
			continue;
		}
		if (c.st != ConnState::UP)
			continue;
		const bool ok = conn(from, to);
		if (ok && life_of(to) != c.peer)	// the new process answers with a reset
			reset(c);
		else if (!ok && !c.broken)
			c.broken = now;
		else if (ok && c.broken) {
			c.broken = 0;
			retime(c, from, to, false);
		}
	}
	if (!transfers.empty())	// the fetches follow the paths (shared anew, broken since now, or their source a new process)
		reflow();
	if (talk.empty())	// not yet: every node starting is no heal
		return;
	const size_t E = lay.N + clients.size();
	bool healed = false;
	for (size_t a = 0; a < E; a++)
		for (size_t b = a + 1; b < E; b++) {
			const char t = running((int)a) && running((int)b) && conn((int)a, (int)b);
			if (t != talk[a * E + b]) {
				talk[a * E + b] = talk[b * E + a] = t;
				talk_changed[a * E + b] = talk_changed[b * E + a] = now;
				healed = healed || t;
			}
		}
	if (healed && heal) {
		heals.push_back(now);
		last_fault = now;
	}
}

// a connection whose path stayed broken for the connection timeout is reset
void World::sweep()
{
	const uint64_t lim = (uint64_t)(net.tcp_timeout_s * 1e9);
	for (auto &[k, c] : conns)
		if (c.st == ConnState::UP && c.broken && now - c.broken >= lim)
			reset(c);
	at(now + 1000000000ULL, [this] { sweep(); });
}

void World::bulk(int from, int to, double n, std::function<void(bool)> done, std::function<bool()> wanted)
{
	reflow();
	transfers[transfer_no++] = Transfer{ from, to, n * 8, 0, 0, std::move(done), std::move(wanted) };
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
		if (t.wanted && !t.wanted()) {
			fetches_cut++;
			over.push_back({ std::move(t.done), false });
			it = transfers.erase(it);
		} else if (t.bits <= 1 || (!ok && now - t.broken_since >= lim)) {
			over.push_back({ std::move(t.done), ok });
			it = transfers.erase(it);
		} else
			++it;
	}
	// the links each fetch crosses: the sender's up, the receiver's down, the switches' to the core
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

// to the nodes that are on a shard of the sender's stage now (they joined the stage's multicast group) under
// the sender's access switch: the switches do not route multicast (docs/emulator.md)
void World::NodeIo::multicast(Msg &&m)
{
	const int g = w.lay.stage(w.nodes[id].protocol->shard);
	if (w.net.queue) {		// the switch copies it: it leaves the sender's link up once
		uint64_t &up = w.up_free[id];
		up = std::max(w.now, up) + (uint64_t)((sizeof(MsgHeader) + m.data.size()) * 8.0 / (w.net.rate_mbit * 1e6) * 1e9);
		w.mc_out = up;
	}
	for (int n = 0; n < w.lay.N; n++) {
		const Node &nd = w.nodes[n];
		if (n != id && w.alive(n) && nd.protocol->shard >= 0 && w.lay.stage(nd.protocol->shard) == g &&
		    w.leaf_of(n) == w.leaf_of(id))
			w.send(id, n, Msg(m), false);
	}
	w.mc_out = 0;
}

// a checkpoint's pieces wait for the node's link up to be free, as its protocol reckons: it is woken then (while
// stopped, once it goes on)
void World::NodeIo::wake_at(uint64_t t)
{
	w.later_for(id, t > w.now ? t - w.now : 0, [this] { w.nodes[id].protocol->link_free(w.now); });
}

// a value's pieces: in bundles (send_datagrams), each leaving the sender's link up once
void World::NodeIo::multicasts(std::vector<Msg> &&ms)
{
	const int g = w.lay.stage(w.nodes[id].protocol->shard);
	if (ms.empty() || w.nodes[id].power != Power::up)
		return;
	for (size_t i = 0; i < ms.size();) {
		std::vector<Msg> b;
		size_t bytes = 0;
		while (i < ms.size() && (b.empty() || bytes + ms[i].data.size() <= BUNDLE)) {
			bytes += ms[i].data.size();
			b.push_back(std::move(ms[i++]));
		}
		if (w.net.queue) {		// the switch copies it: it leaves the sender's link up once
			uint64_t &up = w.up_free[id];
			up = std::max(w.now, up) + (uint64_t)((b.size() * sizeof(MsgHeader) + bytes) * 8.0 / (w.net.rate_mbit * 1e6) * 1e9);
			w.mc_out = up;
		}
		for (int n = 0; n < w.lay.N; n++) {
			const Node &nd = w.nodes[n];
			if (n != id && w.alive(n) && nd.protocol->shard >= 0 && w.lay.stage(nd.protocol->shard) == g &&
			    w.leaf_of(n) == w.leaf_of(id))
				w.datagrams_go(id, n, std::vector<Msg>(b));
		}
		w.mc_out = 0;
	}
}

void World::power_off(int n)
{
	Node &nd = nodes[n];
	if (nd.power == Power::off)
		return;
	nd.power = Power::off;
	deaths_at[n] = now;
	shard_at_death[n] = nd.protocol ? nd.protocol->shard : -1;
	nd.life++;
	nd.held.clear();
	nd.on_resume.clear();
	nd.fake = Fake{};
	checkpoints_lost += nd.lose_unwritten();	// what its storage had not written is lost
	for (auto it = conns.begin(); it != conns.end();)	// its connections go with it, and what they held
		if (it->first.first == n) {
			dropped += it->second.q.size();
			it = conns.erase(it);
		} else
			++it;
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
		flash[n].clear();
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
	Node &nd = nodes[n];
	if (nd.power != Power::stopped)
		return;
	nd.power = Power::up;
	fault();
	log("simulation: node " + std::to_string(n) + " runs again");
	std::deque<Msg> h = std::move(nd.held);
	nd.held.clear();
	for (Msg &m : h)
		hand(n, std::move(m));
	std::vector<std::function<void()>> r = std::move(nd.on_resume);
	nd.on_resume.clear();
	for (auto &fn : r)
		fn();
	net_changed();
}

void World::set_cut(int n, bool c)
{
	nodes[n].cut = c;
	fault();
	log("simulation: node " + std::to_string(n) + (c ? " cut off" : " back"));
	net_changed();
}

void World::set_leaf(int l, bool down)
{
	if (down)
		leaves_down.insert(l);
	else
		leaves_down.erase(l);
	fault();
	log("simulation: access switch " + std::to_string(l) + (down ? " down" : " up"));
	net_changed();
}

void World::set_core(bool down)
{
	core_down = down;
	fault();
	log(std::string("simulation: core switch ") + (down ? "down" : "up"));
	net_changed();
}

int World::add_cut(std::set<int> a, std::set<int> b, bool oneway)
{
	const int id = cut_no++;
	Cut &c = cuts[id] = Cut{ std::move(a), std::move(b), oneway };
	c.oneway = c.oneway && !c.b.empty();	// of the cut as made (b moved into it: one way was never taken, 8f5f4b2)
	log("simulation: cut " + std::to_string(id) + ": " + std::to_string(c.a.size()) + " endpoints " + (c.oneway ? "to " : "from ") +
	    (c.b.empty() ? "the rest" : std::to_string(c.b.size()) + " others") + (c.oneway ? ", one way" : ""));
	fault();
	net_changed();
	return id;
}

void World::remove_cut(int id)
{
	cuts.erase(id);
	fault();
	log("simulation: cut " + std::to_string(id) + " healed");
	net_changed();
}
