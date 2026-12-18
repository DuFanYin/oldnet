// The simulation's fake network (fake_network.h): who can reach whom, a message's latency, connections as the runtime
// has them, their segments lost and resent, datagrams dropped, shard fetches sharing the links they cross; its
// faults: switches down, cuts.
#include "simulator/cluster/fake_network.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <utility>

#include "protocol/relay.h"
#include "simulator/cluster/fake_model.h"

using namespace protocol;

namespace simulator {

FakeNetwork::FakeNetwork(const Layout &l, const Settings &s, const NetConfig &c, Scheduler &sch, EndpointProcesses &h, uint64_t seed_)
	: cfg(c), layout(l), set(s), scheduler(sch), hosts(h), seed(seed_)
{
}

Rng &FakeNetwork::net_rng(int endpoint)
{
	while ((int)rng_net.size() <= endpoint)
		rng_net.emplace_back(mix64(seed, 0x6e65740000ULL + rng_net.size()));
	return rng_net[endpoint];
}

Rng &FakeNetwork::tcp_rng(int endpoint)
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

uint64_t FakeNetwork::tcp_repair(int a, int b, size_t n)
{
	if (cfg.loss <= 0)
		return 0;
	const size_t mss = cfg.mtu - 52;	// less the IP and TCP headers, with TCP's timestamps
	std::vector<int> lost((sizeof(MsgHeader) + n + mss - 1) / mss);
	Rng &r = tcp_rng(a);
	bool any = false;
	for (int &l : lost) {
		while (l < 10 && r.uniform() < cfg.loss)	// the 10th time it would have been reset
			l++;
		any |= l > 0;
	}
	if (!any)
		return 0;
	const uint64_t seg = (uint64_t)(cfg.mtu * 8.0 / (cfg.rate_mbit * 1e6) * 1e9);
	const uint64_t rtt = 2 * latency(a, b, 0);
	return tcp_late(lost, seg, rtt, std::max<uint64_t>(200000000ULL, 3 * rtt));
}

bool FakeNetwork::reachable(int a, int b) const
{
	return hosts.alive(a) && hosts.alive(b) && path(a, b);
}

bool FakeNetwork::cut_off(int e) const
{
	for (int x = 0; x < endpoints(); x++)
		if (device(x) != device(e) && (path(e, x) || path(x, e)))
			return false;
	return true;
}

bool FakeNetwork::path(int a, int b) const
{
	if (device(a) == device(b))	// a device's two endpoints: within the device
		return true;
	const int la = layout.rack_of(a), lb = layout.rack_of(b);
	if (racks_down.count(la) || racks_down.count(lb))
		return false;
	if (la != lb && core_down)
		return false;
	const int da = device(a), db = device(b);	// a cut is of devices: a node's number stands for its coordinator too
	for (const auto &[k, c] : cuts) {
		const bool aa = c.a.count(da), ab = c.a.count(db);
		if (c.oneway ? aa && c.b.count(db) : c.b.empty() ? aa != ab : ((aa && c.b.count(db)) || (ab && c.b.count(da))))
			return false;
	}
	return true;
}

// A node sends a datagram to a requester only once it has the requester's address (FakeNetwork::send): from what of
// the requester's came to it, directly or passed on by a node that had it; a coordinator's it has from the plan
bool FakeNetwork::datagram(int a, int b) const
{
	if (!reachable(a, b))
		return false;
	if (!is_node(a) || is_node(b) || hosts.knows(a, b) || reachable(b, a))
		return true;
	for (int c = 0; c < layout.N && relaying(); c++)
		if (c != a && hosts.running(c) && reachable(b, c) && reachable(c, b) && reachable(c, a))
			return true;
	return false;
}

// A sender asks through nodes it hears (Settings::relays of them, at random, anew each time: any may be)
bool FakeNetwork::via(int x, int c, int y) const
{
	return c != x && c != y && is_node(c) && hosts.running(c) && datagram(c, x) && datagram(x, c) && datagram(c, y);
}

// The relay feature as the network allows it, each way a datagram's: a question goes directly, or (relay)
// through a running node the asker hears; its answer goes the way the question came, or, to one that came
// directly, also through a running node the one answering hears (Contact::hears_back). A question that comes and an
// answer that does not go back directly is a one-way fault's: only through others
bool FakeNetwork::reach(int a, int b) const
{
	if (a == b)
		return true;
	auto through = [&](int x, int y) {
		for (int c = 0; c < layout.N; c++)
			if (via(x, c, y))
				return true;
		return false;
	};
	if (datagram(a, b) && (datagram(b, a) || (relaying() && through(b, a))))
		return true;
	for (int c = 0; c < layout.N && relaying(); c++)
		if (via(a, c, b) && datagram(b, c))
			return true;
	return false;
}

// FakeNetwork::reach for every two nodes (a node's datagrams to a node need no address): directly both ways; or
// through a node a hears and b hears both ways; or a's question directly and the answer through a node b hears
std::vector<std::vector<uint64_t>> FakeNetwork::reach_sets() const
{
	const int N = layout.N, words = (N + 63) / 64;
	using Set = std::vector<uint64_t>;
	auto has = [](const Set &s, int i) { return (s[i / 64] >> (i % 64) & 1) != 0; };
	auto put = [](Set &s, int i) { s[i / 64] |= 1ULL << (i % 64); };
	std::vector<Set> to(N, Set(words, 0)), from(N, Set(words, 0)), both(N, Set(words, 0)), out(N, Set(words, 0));
	Set run(words, 0);
	for (int a = 0; a < N; a++) {
		if (hosts.running(a))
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
	for (int a = 0; a < N; a++) {
		out[a] = both[a];
		put(out[a], a);
		for (int c = 0; c < N && relaying(); c++)
			if (has(both[a], c) && has(run, c))
				for (int i = 0; i < words; i++)
					out[a][i] |= both[c][i];
		for (int b = 0; b < N && relaying(); b++) {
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

uint64_t FakeNetwork::latency(int a, int b, size_t n) const
{
	const int hops = layout.rack_of(a) == layout.rack_of(b) ? 2 : 4;
	const double per = cfg.delay_ms * 1e6 + (sizeof(MsgHeader) + n) * 8.0 / (cfg.rate_mbit * 1e6) * 1e9;
	return (uint64_t)(hops * per);
}

// The links queue, a message whole (store-and-forward). The sender's link up serves its messages in the
// order they are sent, so it is taken when one is sent; a multicast leaves it once (mc_out). Then the
// link's delay to the access switch, and across the core its two links (at the core's rate, not queued). The receiver's link down is taken when the message
// gets to the receiver's switch (via_switch: an event at that time), so that it serves messages in the
// order they come there, as a switch serves a port. Taken when a message is sent, a small message behind a
// long queue on its sender's link up would hold the receiver's link, idle, for every message that came to
// the switch after it was sent and before it got there: 654 ms with 1024 nodes, behind 20 checkpoint
// copies, which made a stage's all-reduces late and nodes push to the late.
uint64_t FakeNetwork::to_switch(int a, int b, size_t n, uint64_t t0)
{
	const int hops = layout.rack_of(a) == layout.rack_of(b) ? 2 : 4;
	const double bits = (sizeof(MsgHeader) + n) * 8.0;
	const uint64_t ser = (uint64_t)(bits / (cfg.rate_mbit * 1e6) * 1e9), core = (uint64_t)(bits / (cfg.core_mbit * 1e6) * 1e9);
	const uint64_t delay = (uint64_t)(cfg.delay_ms * 1e6);
	uint64_t t = mc_out;
	if (!t) {
		uint64_t &up = up_free[device(a)];
		t = std::max(t0, up) + ser;	// out of the sender's link up
		up = t;
	}
	return t + delay + (hops == 4 ? 2 * (core + delay) : 0);	// to the receiver's switch
}

void FakeNetwork::via_switch(uint64_t t, std::function<void(uint64_t)> fn)
{
	scheduler.at(t, [this, fn = std::move(fn)] { fn(scheduler.now); });
}

uint64_t FakeNetwork::down(int b, size_t n, uint64_t t)
{
	const uint64_t ser = (uint64_t)((sizeof(MsgHeader) + n) * 8.0 / (cfg.rate_mbit * 1e6) * 1e9);
	uint64_t &busy = down_free[device(b)];
	busy = std::max(t, busy) + ser;		// out of the receiver's link down
	return busy + (uint64_t)(cfg.delay_ms * 1e6);
}

// a connection's message at the receiver's switch: when it arrives, in order after the one before it
void FakeNetwork::reliable_at_switch(std::pair<int, int> k, uint64_t generation, uint64_t seq, uint64_t t)
{
	auto it = conns.find(k);
	if (it == conns.end() || it->second.generation != generation || it->second.state != ConnState::up)
		return;		// sent again since (a heal, a connect), or lost (a reset)
	FakeConn &c = it->second;
	for (FakeConn::MsgInTransit &o : c.q) {
		if (o.seq != seq)
			continue;
		if (o.t != FakeConn::in_transit)	// its path broke on the way: it waits for the heal
			return;
		o.t = std::max(down(k.second, o.m.data.size(), t) + o.repair, c.last) + o.jitter;
		c.last = o.t;
		if (&o == &c.q.front() && !c.pumping) {
			c.pumping = true;
			scheduler.at(o.t, [this, k, generation] { pump(k, generation); });
		}
		return;
	}
}

// the checks of anything sent: false, it goes nowhere
bool FakeNetwork::may_send(int from, int to, const Msg &m)
{
	if (is_node(from) && !hosts.running(from))
		return false;
	if (m.h.src != from) {		// a runtime sends the header as it is: the receiver takes its word
		hosts.log(std::format("{} {}: WRONG: a message of kind {} to endpoint {} says it is from {}",
			 is_node(from) ? "node" : layout.is_coordinator(from) ? "coordinator" : "requester", from, std::to_underlying(m.h.type), to, m.h.src));
	}
	if (!is_endpoint(to)) {		// nothing sends to an endpoint that is not
		hosts.log(std::format("{} {}: WRONG: a message of kind {} to endpoint {}, which there is not",
			 is_node(from) ? "node" : layout.is_coordinator(from) ? "coordinator" : "requester", from, std::to_underlying(m.h.type), to));
		return false;
	}
	if (cfg.no_pulls && m.h.type == MsgKind::pull && is_node(from) && is_node(to)) {	// a broken network
		dropped++;
		return false;
	}
	return true;
}

void FakeNetwork::send(int from, int to, Msg &&m, bool reliable)
{
	if (!may_send(from, to, m))
		return;
	// a message a node passes on from another endpoint carries its address if the node knows it, as the runtime's
	// (relayed_from): only that it does, the simulation having no addresses
	if (m.h.type == MsgKind::relay) {
		const int c = relayed_from(m);
		RelayHeader r = relay_header(m.h);
		r.carried = NetworkAddress{ is_node(from) && !is_node(c) && hosts.knows(from, c) ? 1 : 0, 0 };
		encode(m.h, r);
	}
	if (to == from || device(to) == device(from)) {	// handed back (the runtime posts it to its own loop), or within
							// a device
		scheduler.at(scheduler.now, [this, to, m = std::move(m)]() mutable { hand(to, std::move(m)); });
		return;
	}
	// a node knows a requester's address only from the requester's datagrams and what other nodes pass on from it
	// (Machine::requesters_known): it cannot send one to a requester it never had one from in its life, nor make a
	// connection to it
	const bool unknown = is_node(from) && !is_node(to) && !hosts.knows(from, to);
	if (unknown && !reliable) {
		to_unknown++;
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
	const ConnSend what = it == conns.end() ? ConnSend::connect : conn_send(it->second.state, it->second.since, scheduler.now, cfg.connect_s);
	if (what == ConnSend::connect && unknown) {
		to_unknown++;
		dropped++;
		return;
	}
	if (what == ConnSend::connect) {	// a new connection
		FakeConn c;
		c.since = scheduler.now;
		if (conns.count(k))
			c.generation = conns[k].generation + 1;
		conns[k] = std::move(c);
		FakeConn &cn = conns[k];
		cn.q.push_back({ std::move(m), 0 });
		cn.q.back().seq = ++cn.seq;
		connect(k);
		if (cn.state == ConnState::connecting) {
			const uint64_t generation = cn.generation;
			scheduler.at(scheduler.now + s_ns(cfg.connect_s), [this, k, generation] {
				auto i = conns.find(k);
				if (i != conns.end() && i->second.generation == generation && i->second.state == ConnState::connecting)
					connect(k);
			});
		}
		return;
	}
	FakeConn &c = it->second;
	switch (what) {
	case ConnSend::lose:
		dropped++;
		return;
	case ConnSend::queue:
		c.q.push_back({ std::move(m), 0 });
		c.q.back().seq = ++c.seq;
		return;
	case ConnSend::connect:		// made above
	case ConnSend::write:
		break;
	}
	c.q.push_back({ std::move(m), 0 });
	FakeConn::MsgInTransit &o = c.q.back();
	o.seq = ++c.seq;
	if (!c.broken && conn(from, to) && hosts.life_of(to) == c.peer) {
		o.t = FakeConn::in_transit;
		if (cfg.jitter > 0)
			o.jitter = (uint64_t)(latency(from, to, o.m.data.size()) * cfg.jitter * r.uniform());
		o.repair = tcp_repair(from, to, o.m.data.size());
		c.at_switch = std::max(to_switch(from, to, o.m.data.size(), scheduler.now), c.at_switch);
		via_switch(c.at_switch, [this, k, g = c.generation, s = o.seq](uint64_t t) { reliable_at_switch(k, g, s, t); });
	}
}

// a value's pieces from ms[i] on, moved out, as many as go in a bundle (bundle_bytes bytes of data, one at least); i past
// them, bytes their data's
static std::vector<Msg> next_bundle(std::vector<Msg> &ms, size_t &i, size_t &bytes)
{
	std::vector<Msg> b;
	bytes = 0;
	while (i < ms.size() && (b.empty() || bytes + ms[i].data.size() <= FakeNetwork::bundle_bytes)) {
		bytes += ms[i].data.size();
		b.push_back(std::move(ms[i++]));
	}
	return b;
}

void FakeNetwork::send_datagrams(int from, int to, std::vector<Msg> &&ms)
{
	if (ms.empty() || !may_send(from, to, ms[0]) || to == from || !is_node(to))
		return;
	size_t bytes;
	for (size_t i = 0; i < ms.size();)
		datagrams_go(from, to, next_bundle(ms, i, bytes));
}

// datagrams that go together (one alone, or a bundle of pieces): each lost when one of its IP packets is (its UDP
// and our headers, in fragments of mtu - 20 bytes); the others through the network as one, handed in order, and
// not before the datagrams sent before them from the one endpoint to the other (path_last)
void FakeNetwork::datagrams_go(int from, int to, std::vector<Msg> &&ms)
{
	Rng &r = net_rng(from);
	std::vector<Msg> kept;
	size_t n = 0;
	for (Msg &m : ms) {
		const double k = std::ceil((8.0 + sizeof(MsgHeader) + m.data.size()) / (cfg.mtu - 20));
		const double p = k <= 1 ? cfg.loss : 1 - std::pow(1 - cfg.loss, k);
		if (!reachable(from, to) || (cfg.loss > 0 && r.uniform() < p)) {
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
	const uint64_t jitter = cfg.jitter > 0 ? (uint64_t)(lat * cfg.jitter * r.uniform()) : 0;
	const bool twice = cfg.dup > 0 && r.uniform() < cfg.dup;	// delivered twice
	const uint64_t again = twice ? (uint64_t)(lat * r.uniform()) : 0;
	const uint64_t late = cfg.late > 0 && r.uniform() < cfg.late ? (uint64_t)(cfg.late_s * 1e9 * r.uniform()) : 0;	// long late
	auto go = [this, from, to, jitter, twice, again, late](uint64_t t, std::vector<Msg> &&ms) {	// t: when it arrives
		uint64_t &last = path_last[{ from, to }];
		t = last = std::max(t + jitter, last);	// not before what was sent before it on the path
		if (twice)
			scheduler.at(t + again, [this, from, to, m2 = std::vector<Msg>(ms)]() mutable {
				for (Msg &m : m2)
					if (reachable(from, to))
						datagram_in(from, to, std::move(m));
					else
						dropped++;
			});
		scheduler.at(t + late, [this, from, to, ms = std::move(ms)]() mutable {
			for (Msg &m : ms)
				if (reachable(from, to))	// a datagram in flight when the path broke is lost
					datagram_in(from, to, std::move(m));
				else
					dropped++;
		});
	};
	via_switch(to_switch(from, to, n, scheduler.now), [this, to, n, go, ms = std::move(kept)](uint64_t t) mutable { go(down(to, n, t), std::move(ms)); });
}

// A connection being made: made if the two can reach each other and the receiver's process has started
// to take it (a node not started yet, or off, refuses or does not answer); given up after connect_s,
// what it was given lost.
void FakeNetwork::connect(std::pair<int, int> k)
{
	FakeConn &c = conns[k];
	const auto [from, to] = k;
	if (conn(from, to) && hosts.started(to)) {
		c.state = ConnState::up;
		c.peer = hosts.life_of(to);
		c.broken = 0;
		retime(c, from, to, true);
		return;
	}
	if (scheduler.now - c.since >= s_ns(cfg.connect_s)) {
		dropped += c.q.size();
		c.q.clear();
		c.state = ConnState::dead;
		c.since = scheduler.now;
		c.generation++;
	}
}

// what the connection holds goes (again) from now: after a heal the sender's TCP sends it again; a
// new connection first takes a round trip
void FakeNetwork::retime(FakeConn &c, int from, int to, bool handshake)
{
	c.generation++;
	c.pumping = false;
	const uint64_t t0 = scheduler.now + (handshake ? 2 * latency(from, to, 0) : 0);
	c.last = 0;
	c.at_switch = 0;	// each taken by the receiver's link down when it gets to the switch (the first then pumped)
	const auto k = std::make_pair(from, to);
	for (FakeConn::MsgInTransit &o : c.q) {
		o.t = FakeConn::in_transit;
		o.jitter = 0;
		o.repair = tcp_repair(from, to, o.m.data.size());
		c.at_switch = std::max(to_switch(from, to, o.m.data.size(), t0), c.at_switch);
		via_switch(c.at_switch, [this, k, g = c.generation, s = o.seq](uint64_t t) { reliable_at_switch(k, g, s, t); });
	}
}

void FakeNetwork::pump(std::pair<int, int> k, uint64_t generation)
{
	auto it = conns.find(k);
	if (it == conns.end() || it->second.generation != generation || it->second.state != ConnState::up)
		return;
	FakeConn &c = it->second;
	c.pumping = false;
	const auto [from, to] = k;
	if (c.q.empty() || !c.q.front().t || c.q.front().t == FakeConn::in_transit)
		return;
	if (!conn(from, to) || hosts.life_of(to) != c.peer) {	// broken in flight: it waits for the heal
		for (FakeConn::MsgInTransit &o : c.q)
			o.t = 0;
		if (!c.broken)
			c.broken = scheduler.now;
		return;
	}
	Msg m = std::move(c.q.front().m);
	c.q.pop_front();
	if (!c.q.empty() && c.q.front().t && c.q.front().t != FakeConn::in_transit) {	// in flight: pumped when it gets to the switch
		c.pumping = true;
		scheduler.at(std::max(scheduler.now, c.q.front().t), [this, k, generation] { pump(k, generation); });
	}
	hand(to, std::move(m));
}

void FakeNetwork::reset(FakeConn &c)
{
	dropped += c.q.size();
	c.q.clear();
	c.state = ConnState::reset;
	c.generation++;
	c.pumping = false;
}

// A datagram that came: a node takes the address of the requester it is from (a stopped node's kernel takes it, and
// its process reads it before anything else when it runs again)
void FakeNetwork::datagram_in(int from, int to, Msg &&m)
{
	if (is_node(to) && layout.is_requester(from))
		hosts.learn(to, from);
	hand(to, std::move(m));
}

// A message that came, to the receiver's process if there is one to take it (EndpointProcesses::take)
void FakeNetwork::hand(int to, Msg &&m)
{
	if (!hosts.alive(to) || !hosts.started(to)) {
		dropped++;
		return;
	}
	hosts.take(to, std::move(m));
}

uint64_t FakeNetwork::changed(int a, int b) const
{
	const size_t E = n_hosts();
	return reaches_changed.size() == E * E ? reaches_changed[host_index(a) * E + host_index(b)] : 0;
}

bool FakeNetwork::talks(int a, int b) const
{
	const size_t E = n_hosts();
	return reaches.size() == E * E && reaches[host_index(a) * E + host_index(b)];
}

// who talks to whom once every node has started: from here a change is a fault or a heal
void FakeNetwork::init_talk()
{
	const size_t E = n_hosts();
	reaches.assign(E * E, 0);
	reaches_changed.assign(E * E, 0);
	for (size_t a = 0; a < E; a++)
		for (size_t b = 0; b < E; b++) {
			const int x = host_endpoint((int)a), y = host_endpoint((int)b);
			reaches[a * E + b] = a != b && hosts.running(x) && hosts.running(y) && conn(x, y);
		}
}

// After anything that changes who reaches whom: connections being made are made; broken ones wait
// (or are reset, their peer restarted); healed ones send again. And who talks to whom (talk): a heal is
// a moment two endpoints that could not talk can.
bool FakeNetwork::paths_changed(bool heal)
{
	for (auto &[k, c] : conns) {
		const auto [from, to] = k;
		if (c.state == ConnState::connecting) {
			connect(k);
			continue;
		}
		if (c.state != ConnState::up)
			continue;
		const bool ok = conn(from, to);
		if (ok && hosts.life_of(to) != c.peer)	// the new process answers with a reset
			reset(c);
		else if (!ok && !c.broken)
			c.broken = scheduler.now;
		else if (ok && c.broken) {
			c.broken = 0;
			retime(c, from, to, false);
		}
	}
	if (!transfers.empty())	// the fetches follow the paths (shared anew, broken since now, or their source a new process)
		reflow();
	if (reaches.empty())	// not yet: every node starting is no heal
		return false;
	const size_t E = n_hosts();
	bool healed = false;
	for (size_t a = 0; a < E; a++)
		for (size_t b = a + 1; b < E; b++) {
			const int x = host_endpoint((int)a), y = host_endpoint((int)b);
			const char t = hosts.running(x) && hosts.running(y) && conn(x, y);
			if (t != reaches[a * E + b]) {
				reaches[a * E + b] = reaches[b * E + a] = t;
				reaches_changed[a * E + b] = reaches_changed[b * E + a] = scheduler.now;
				healed = healed || t;
			}
		}
	if (!healed || !heal)
		return false;
	heals.push_back(scheduler.now);
	return true;
}

// a connection whose path stayed broken for the connection timeout is reset
void FakeNetwork::sweep()
{
	const uint64_t lim = s_ns(cfg.tcp_timeout_s);
	for (auto &[k, c] : conns)
		if (c.state == ConnState::up && c.broken && scheduler.now - c.broken >= lim)
			reset(c);
	scheduler.at(scheduler.now + 1000000000ULL, [this] { sweep(); });
}

void FakeNetwork::bulk(int from, int to, double n, std::function<void(bool)> done, std::function<bool()> wanted)
{
	reflow();
	transfers[transfer_no++] = FakeShardFetch{ from, to, n * 8, 0, 0, std::move(done), std::move(wanted) };
	reflow();
}

void FakeNetwork::reflow()
{
	const double dt = (scheduler.now - flowed_at) / 1e9;
	flowed_at = scheduler.now;
	const uint64_t lim = s_ns(cfg.tcp_timeout_s);
	std::vector<std::pair<std::function<void(bool)>, bool>> over;
	for (auto it = transfers.begin(); it != transfers.end();) {
		FakeShardFetch &t = it->second;
		t.bits -= t.rate * dt;
		const bool ok = conn(t.from, t.to);
		if (ok)
			t.broken_since = 0;
		else if (!t.broken_since)
			t.broken_since = scheduler.now;
		if (t.wanted && !t.wanted()) {
			fetches_cut++;
			over.push_back({ std::move(t.done), false });
			it = transfers.erase(it);
		} else if (t.bits <= 1 || (!ok && scheduler.now - t.broken_since >= lim)) {
			over.push_back({ std::move(t.done), ok });
			it = transfers.erase(it);
		} else
			++it;
	}
	// the links each fetch crosses: the sender's up, the receiver's down, the switches' to the core
	auto links = [&](const FakeShardFetch &t) {
		std::vector<std::pair<int, double>> l = { { 4 * t.from, cfg.rate_mbit }, { 4 * t.to + 1, cfg.rate_mbit } };
		const int la = layout.rack_of(t.from), lb = layout.rack_of(t.to);
		if (la != lb) {
			l.push_back({ 4 * (layout.N + la) + 2, cfg.core_mbit });
			l.push_back({ 4 * (layout.N + lb) + 3, cfg.core_mbit });
		}
		return l;
	};
	std::map<int, int> on;
	for (auto &[k, t] : transfers)
		if (!t.broken_since)
			for (auto [id, cap] : links(t))
				on[id]++;
	uint64_t next = transfers.empty() ? 0 : scheduler.now + 1000000000ULL;	// broken paths looked at every second
	for (auto &[k, t] : transfers) {
		t.rate = 0;
		if (t.broken_since)
			continue;
		double r = 1e300;
		for (auto [id, cap] : links(t))
			r = std::min(r, cap * 1e6 / on[id]);
		t.rate = r;
		next = std::min(next, scheduler.now + (uint64_t)(t.bits / r * 1e9) + 1);
	}
	if (next) {
		const uint64_t g = ++flow_gen;
		scheduler.at(next, [this, g] {
			if (g == flow_gen)
				reflow();
		});
	}
	for (auto &[fn, ok] : over)
		fn(ok);
}

// a fetch may be wanted no more (the load it is for replaced): cut short now
void FakeNetwork::wanted_changed()
{
	for (const auto &[k, t] : transfers)
		if (t.wanted && !t.wanted()) {
			reflow();
			break;
		}
}

void FakeNetwork::multicast(int from, const std::vector<int> &group, Msg &&m)
{
	uint64_t &up = up_free[device(from)];	// the switch copies it: it leaves the sender's link up once
	up = std::max(scheduler.now, up) + (uint64_t)((sizeof(MsgHeader) + m.data.size()) * 8.0 / (cfg.rate_mbit * 1e6) * 1e9);
	mc_out = up;
	for (int n : group)
		send(from, n, Msg(m), false);
	mc_out = 0;
}

// a value's pieces: in bundles (next_bundle, as send_datagrams), each leaving the sender's link up once
void FakeNetwork::multicasts(int from, const std::vector<int> &group, std::vector<Msg> &&ms)
{
	for (size_t i = 0; i < ms.size();) {
		size_t bytes;
		const std::vector<Msg> b = next_bundle(ms, i, bytes);
		uint64_t &up = up_free[device(from)];	// the switch copies it: it leaves the sender's link up once
		up = std::max(scheduler.now, up) + (uint64_t)((b.size() * sizeof(MsgHeader) + bytes) * 8.0 / (cfg.rate_mbit * 1e6) * 1e9);
		mc_out = up;
		for (int n : group)
			datagrams_go(from, n, std::vector<Msg>(b));
		mc_out = 0;
	}
}

void FakeNetwork::process_ended(int n)
{
	for (auto it = conns.begin(); it != conns.end();)	// its connections go with it, and what they held
		if (it->first.first == n) {
			dropped += it->second.q.size();
			it = conns.erase(it);
		} else
			++it;
}

void FakeNetwork::set_rack_down(int d, bool down)
{
	if (down)
		racks_down.insert(d);
	else
		racks_down.erase(d);
	hosts.log("simulation: rack " + std::to_string(d) + "'s access switch " + (down ? "down" : "up"));
}

void FakeNetwork::set_core(bool down)
{
	core_down = down;
	hosts.log(std::string("simulation: core switch ") + (down ? "down" : "up"));
}

int FakeNetwork::add_cut(std::set<int> a, std::set<int> b, bool oneway)
{
	const int id = cut_no++;
	NetCut &c = cuts[id] = NetCut{ std::move(a), std::move(b), oneway };
	c.oneway = c.oneway && !c.b.empty();	// of the cut as made (b moved into it: one way was never taken, 8f5f4b2)
	hosts.log("simulation: cut " + std::to_string(id) + ": " + std::to_string(c.a.size()) + " endpoints " + (c.oneway ? "to " : "from ") +
		  (c.b.empty() ? "the rest" : std::to_string(c.b.size()) + " others") + (c.oneway ? ", one way" : ""));
	return id;
}

void FakeNetwork::remove_cut(int id)
{
	cuts.erase(id);
	hosts.log("simulation: cut " + std::to_string(id) + " healed");
}

}	// namespace simulator
