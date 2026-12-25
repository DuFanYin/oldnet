#include "simulator/cluster/network.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>

#include "device/network.h"

using namespace protocol;

namespace simulator {

Network::Network(const Layout &l, const NetConfig &c, EventQueue &e, EndpointProcesses &h, uint64_t seed_)
	: cfg(c), layout(l), events(e), hosts(h), seed(seed_)
{
	up_free.assign((size_t)layout.N, 0);
	down_free.assign((size_t)layout.N, 0);
}

void Network::add_requester()
{
	requesters++;
	up_free.push_back(0);
	down_free.push_back(0);
	for (auto &[k, c] : cuts) {	// a requester that came after a cut is on neither of its sides
		c.a.push_back(0);
		c.b.push_back(0);
	}
}

Rng &Network::stream(std::vector<Rng> &v, uint64_t salt, int e)
{
	while ((int)v.size() <= e)
		v.emplace_back(mix64(seed, salt + v.size()));
	return v[(size_t)e];
}

// Is a packet that leaves the link up at time `at` lost? With burst_ms, by the link's state then (Gilbert's model): the bad
// one loses every packet, the good one none; each lasts a time drawn (exponential), the bad burst_ms on average, the good as
// long as makes the bad `loss` of the time
bool Network::lost(int from, uint64_t at)
{
	if (cfg.loss <= 0)
		return false;
	Rng &r = stream(rng_loss, 0x6c6f730000ULL, from);
	if (cfg.burst_ms <= 0)
		return r.uniform() < cfg.loss;
	if (cfg.loss >= 1)
		return true;
	if ((int)link_state.size() <= from)
		link_state.resize((size_t)from + 1);
	LinkState &s = link_state[(size_t)from];
	auto lasts = [&] {
		const double ms = s.bad ? cfg.burst_ms : cfg.burst_ms * (1 - cfg.loss) / cfg.loss;
		return 1 + (uint64_t)(-std::log(1 - r.uniform()) * ms * 1e6);
	};
	if (s.until == 0) {	// as it is found
		s.bad = r.uniform() < cfg.loss;
		s.until = lasts();
	}
	while (s.until <= at) {
		s.bad = !s.bad;
		s.until += lasts();
	}
	return s.bad;
}

// ---- who reaches whom

bool Network::reachable(int a, int b) const
{
	return hosts.alive(a) && hosts.alive(b) && path(a, b);
}

bool Network::cut_off(int e, bool for_good) const
{
	for (int x = 0; x < endpoints(); x++)
		if (x != e && (path(e, x, for_good) || path(x, e, for_good)))
			return false;
	return true;
}

bool Network::path(int a, int b, bool for_good) const
{
	if (a == b)
		return true;
	for (const auto &[k, c] : cuts) {
		if (for_good && !c.for_good)
			continue;
		const bool aa = c.a[(size_t)a], ab = c.a[(size_t)b];
		if (c.rest ? aa != ab : c.oneway ? aa && c.b[(size_t)b] : (aa && c.b[(size_t)b]) || (ab && c.b[(size_t)a]))
			return false;
	}
	return true;
}

bool Network::datagram(int a, int b) const
{
	return reachable(a, b) && (!is_node(a) || is_node(b) || hosts.knows(a, b));
}

bool Network::reach(int a, int b) const
{
	return a == b || (datagram(a, b) && datagram(b, a));
}

uint64_t Network::wire(size_t n) const
{
	return (uint64_t)n + device::ip_udp_header_bytes;
}

uint64_t Network::latency(size_t n) const
{
	const double bits = (double)wire(n) * 8.0;
	return (uint64_t)(bits / (cfg.up_mbit * 1e6) * 1e9 + cfg.delay_ms * 1e6 + bits / (cfg.down_mbit * 1e6) * 1e9);
}

uint64_t Network::up_ns(size_t n) const
{
	return (uint64_t)((double)wire(n) * 8.0 / (cfg.up_mbit * 1e6) * 1e9);
}

uint64_t Network::down(int b, size_t n, uint64_t t)
{
	uint64_t &free = down_free[(size_t)b];
	free = std::max(t, free) + (uint64_t)((double)wire(n) * 8.0 / (cfg.down_mbit * 1e6) * 1e9);
	return free;
}

uint64_t Network::jitter(Rng &r) const
{
	return cfg.jitter_ms > 0 ? (uint64_t)(2 * cfg.jitter_ms * 1e6 * r.uniform()) : 0;
}

// ---- what is sent

// A datagram leaves the link up after the one before it (lost or not), is lost when one of its packets is, and crosses
// on its own; on a path none passes one sent before it (but those late or doubled on purpose)
void Network::send(int from, int to, std::vector<char> &&d)
{
	if (is_node(from) && !hosts.running(from))
		return;
	if (!is_endpoint(to) || to == from) {
		hosts.log(std::format("endpoint {}: WRONG: a datagram to endpoint {}, which there is not", from, to));
		return;
	}
	if (is_node(from) && !is_node(to) && !hosts.knows(from, to)) {
		to_unknown++;
		dropped++;
		return;
	}
	Rng &r = stream(rng_net, 0x6e65740000ULL, from);
	uint64_t &up = up_free[(size_t)from];
	up = std::max(up, events.now) + up_ns(d.size());
	if (up_busy.size() <= (size_t)from)
		up_busy.resize((size_t)from + 1);
	up_busy[(size_t)from] += up_ns(d.size());
	if (on_send)
		on_send(from, to, d);
	const size_t packets = (8 + d.size() + cfg.mtu - 21) / (size_t)(cfg.mtu - 20);
	const bool path_ok = reachable(from, to);
	bool gone = !path_ok;
	for (size_t i = 0; i < packets && path_ok; i++)
		gone = lost(from, up) || gone;
	if (gone) {
		dropped++;
		return;
	}
	uint64_t &last = path_last[(uint64_t)(uint32_t)from << 32 | (uint32_t)to];
	const uint64_t at_down = std::max(up + (uint64_t)(cfg.delay_ms * 1e6) + jitter(r), last);
	last = at_down;
	Flight f;
	f.from = from;
	f.to = to;
	if (cfg.dup > 0 && r.uniform() < cfg.dup)
		f.again = 1 + (uint64_t)(latency(d.size()) * r.uniform());
	if (cfg.late > 0 && r.uniform() < cfg.late)
		f.late = (uint64_t)(cfg.late_s * 1e9 * r.uniform());
	f.d = std::move(d);
	uint32_t id;
	if (free_flights.empty()) {
		id = (uint32_t)flights.size();
		flights.push_back(std::move(f));
	} else {
		id = free_flights.back();
		free_flights.pop_back();
		flights[id] = std::move(f);
	}
	events.push(at_down, EventKind::datagram_down, (int32_t)id);
}

void Network::flight_down(uint32_t id)
{
	Flight &f = flights[id];
	const uint64_t t = down(f.to, f.d.size(), events.now);
	if (f.again)
		events.at(t + f.again, [this, from = f.from, to = f.to, d = f.d]() mutable {
			if (reachable(from, to))
				datagram_in(from, to, std::move(d));
			else
				dropped++;
		});
	events.push(t + f.late, EventKind::datagram_in, (int32_t)id);
}

void Network::flight_in(uint32_t id)
{
	Flight f = std::move(flights[id]);
	flights[id] = Flight{};
	free_flights.push_back(id);
	if (reachable(f.from, f.to))	// a datagram in flight when the path broke is lost
		datagram_in(f.from, f.to, std::move(f.d));
	else
		dropped++;
}

void Network::datagram_in(int from, int to, std::vector<char> &&d)
{
	if (is_node(to) && !is_node(from))
		hosts.learn(to, from);
	if (!hosts.alive(to) || !hosts.started(to)) {
		dropped++;
		to_down++;
		return;
	}
	hosts.take(to, from, std::move(d));
}

void Network::handle(const Event &e)
{
	switch (e.kind) {
	case EventKind::datagram_down:
		flight_down((uint32_t)e.a);
		break;
	case EventKind::datagram_in:
		flight_in((uint32_t)e.a);
		break;
	default:
		break;
	}
}

// ---- faults

void Network::init_talk()
{
	const size_t E = (size_t)endpoints();
	talk.assign(E * E, 0);
	for (size_t a = 0; a < E; a++)
		for (size_t b = 0; b < E; b++)
			talk[a * E + b] = a != b && hosts.running((int)a) && hosts.running((int)b) && reach((int)a, (int)b);
}

bool Network::paths_changed(bool heal)
{
	if (talk.empty())
		return false;
	const size_t E = (size_t)endpoints();
	if (talk.size() != E * E) {	// a requester joined
		init_talk();
		return false;
	}
	bool healed = false;
	for (size_t a = 0; a < E; a++)
		for (size_t b = a + 1; b < E; b++) {
			const char t = hosts.running((int)a) && hosts.running((int)b) && reach((int)a, (int)b);
			if (t != talk[a * E + b]) {
				talk[a * E + b] = talk[b * E + a] = t;
				healed = healed || t;
			}
		}
	if (!healed || !heal)
		return false;
	heals.push_back(events.now);
	return true;
}

int Network::add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway, bool for_good)
{
	const int id = cut_no++;
	Cut c;
	c.a.assign((size_t)endpoints(), 0);
	c.b.assign((size_t)endpoints(), 0);
	for (int x : a)
		c.a[(size_t)x] = 1;
	for (int x : b)
		c.b[(size_t)x] = 1;
	c.rest = b.empty();
	c.oneway = oneway && !b.empty();
	c.for_good = for_good;
	cuts[id] = std::move(c);
	hosts.log("simulation: cut " + std::to_string(id) + ": " + std::to_string(a.size()) + " endpoints " + (oneway ? "to " : "from ") +
		  (b.empty() ? "the rest" : std::to_string(b.size()) + " others") + (oneway && !b.empty() ? ", one way" : ""));
	return id;
}

void Network::remove_cut(int id)
{
	cuts.erase(id);
	hosts.log("simulation: cut " + std::to_string(id) + " healed");
}

}	// namespace simulator
