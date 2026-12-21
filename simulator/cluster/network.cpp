#include "simulator/cluster/network.h"

#include <algorithm>
#include <format>
#include <utility>

#include "protocol/relay.h"
#include "simulator/cluster/fake_model.h"

using namespace protocol;

namespace simulator {

Network::Network(const Layout &l, const Settings &s, const NetConfig &c, EventQueue &e, EndpointProcesses &h, uint64_t seed_)
	: cfg(c), layout(l), set(s), events(e), hosts(h), seed(seed_)
{
	up_free.assign((size_t)layout.N, 0);
	down_free.assign((size_t)layout.N, 0);
}

void Network::add_requester()
{
	requesters++;
	up_free.push_back(0);
	down_free.push_back(0);
	version++;
}

Rng &Network::stream(std::vector<Rng> &v, uint64_t salt, int e)
{
	while ((int)v.size() <= e)
		v.emplace_back(mix64(seed, salt + v.size()));
	return v[(size_t)e];
}

// Gilbert's model: the bad state loses every packet, the good one none; left after a packet at 1 / burst, entered at
// loss / (1 - loss) of that
bool Network::lost(int from)
{
	if (cfg.loss <= 0)
		return false;
	Rng &r = stream(rng_loss, 0x6c6f730000ULL, from);
	if (cfg.burst <= 1)
		return r.uniform() < cfg.loss;
	if ((int)bad.size() <= from)
		bad.resize((size_t)from + 1, 0);
	const bool was = bad[(size_t)from] != 0;
	const double leave = 1 / cfg.burst, enter = std::min(1.0, cfg.loss / (1 - cfg.loss) * leave);
	bad[(size_t)from] = r.uniform() < (was ? 1 - leave : enter);
	return was;
}

// ---- who reaches whom

bool Network::reachable(int a, int b) const
{
	return hosts.alive(a) && hosts.alive(b) && path(a, b);
}

bool Network::cut_off(int e) const
{
	for (int x = 0; x < endpoints(); x++)
		if (host(x) != host(e) && (path(e, x) || path(x, e)))
			return false;
	return true;
}

bool Network::path(int a, int b) const
{
	const int ha = host(a), hb = host(b);
	if (ha == hb)
		return true;
	for (const auto &[k, c] : cuts) {
		const bool aa = c.a[(size_t)ha], ab = c.a[(size_t)hb];
		if (c.rest ? aa != ab : c.oneway ? aa && c.b[(size_t)hb] : (aa && c.b[(size_t)hb]) || (ab && c.b[(size_t)ha]))
			return false;
	}
	return true;
}

// a node sends a requester datagrams once it has its address: from the requester's own, or passed on by a node
bool Network::datagram(int a, int b) const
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

bool Network::via(int x, int c, int y) const
{
	return c != x && c != y && is_node(c) && hosts.running(c) && datagram(c, x) && datagram(x, c) && datagram(c, y);
}

// a question goes directly or through a running node the asker hears; its answer the way it came, or through a node
// the one answering hears
bool Network::reach(int a, int b) const
{
	if (a == b)
		return true;
	if (!layout.is_requester(a) && !layout.is_requester(b)) {	// a device's endpoints reach as it does
		const int da = layout.device_of(a), db = layout.device_of(b);
		if (da == db)
			return reachable(a, b);
		const std::vector<std::vector<uint64_t>> &r = reach_sets();
		return (r[(size_t)da][(size_t)db / 64] >> (db % 64) & 1) != 0;
	}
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

const std::vector<std::vector<uint64_t>> &Network::reach_sets() const
{
	if (reach_version == version)
		return reach_cache;
	const int N = layout.N, words = (N + 63) / 64;
	using Set = std::vector<uint64_t>;
	auto has = [](const Set &s, int i) { return (s[(size_t)i / 64] >> (i % 64) & 1) != 0; };
	auto put = [](Set &s, int i) { s[(size_t)i / 64] |= 1ULL << (i % 64); };
	std::vector<Set> to((size_t)N, Set((size_t)words, 0)), from((size_t)N, Set((size_t)words, 0)), both((size_t)N, Set((size_t)words, 0));
	std::vector<Set> &out = reach_cache;
	out.assign((size_t)N, Set((size_t)words, 0));
	Set run((size_t)words, 0);
	std::vector<char> alive((size_t)N);
	for (int a = 0; a < N; a++) {
		alive[(size_t)a] = hosts.alive(a);
		if (hosts.running(a))
			put(run, a);
	}
	for (int a = 0; a < N; a++)
		for (int b = 0; b < N && alive[(size_t)a]; b++)
			if (a != b && alive[(size_t)b] && path(a, b)) {
				put(to[(size_t)a], b);
				put(from[(size_t)b], a);
			}
	for (int a = 0; a < N; a++)
		for (int i = 0; i < words; i++)
			both[(size_t)a][(size_t)i] = to[(size_t)a][(size_t)i] & from[(size_t)a][(size_t)i];
	for (int a = 0; a < N; a++) {
		Set &o = out[(size_t)a];
		o = both[(size_t)a];
		put(o, a);
		for (int c = 0; c < N && relaying(); c++)
			if (has(both[(size_t)a], c) && has(run, c))
				for (int i = 0; i < words; i++)
					o[(size_t)i] |= both[(size_t)c][(size_t)i];
		for (int b = 0; b < N && relaying(); b++) {
			if (!has(to[(size_t)a], b) || has(o, b))
				continue;
			for (int i = 0; i < words; i++)
				if (both[(size_t)b][(size_t)i] & run[(size_t)i] & from[(size_t)a][(size_t)i]) {
					put(o, b);
					break;
				}
		}
	}
	reach_version = version;
	return reach_cache;
}

uint64_t Network::latency(int, int, size_t n) const
{
	const double bits = (double)cfg.wire_bytes(n) * 8.0;
	return (uint64_t)(bits / (cfg.up_mbit * 1e6) * 1e9 + cfg.delay_ms * 1e6 + bits / (cfg.down_mbit * 1e6) * 1e9);
}

uint64_t Network::up_ns(size_t n) const
{
	return (uint64_t)((double)cfg.wire_bytes(n) * 8.0 / (cfg.up_mbit * 1e6) * 1e9);
}

uint64_t Network::down(int b, size_t n, uint64_t t)
{
	uint64_t &free = down_free[(size_t)host(b)];
	free = std::max(t, free) + (uint64_t)((double)cfg.wire_bytes(n) * 8.0 / (cfg.down_mbit * 1e6) * 1e9);
	return free;
}

uint64_t Network::jitter(Rng &r) const
{
	return cfg.jitter_ms > 0 ? (uint64_t)(2 * cfg.jitter_ms * 1e6 * r.uniform()) : 0;
}

uint64_t Network::changed(int a, int b) const
{
	const size_t E = (size_t)hosts_n();
	return talk_changed.size() == E * E ? talk_changed[(size_t)host(a) * E + (size_t)host(b)] : 0;
}

bool Network::talks(int a, int b) const
{
	const size_t E = (size_t)hosts_n();
	return talk.size() == E * E && talk[(size_t)host(a) * E + (size_t)host(b)];
}

// ---- what is sent

bool Network::may_send(int from, int to, const Msg &m)
{
	if (is_node(from) && !hosts.running(from))
		return false;
	auto who = [&] { return is_node(from) ? "node" : layout.is_coordinator(from) ? "coordinator" : "requester"; };
	if (m.h.src != from)
		hosts.log(std::format("{} {}: WRONG: a message of kind {} to endpoint {} says it is from {}", who(), from, std::to_underlying(m.h.type), to, m.h.src));
	if (!is_endpoint(to)) {
		hosts.log(std::format("{} {}: WRONG: a message of kind {} to endpoint {}, which there is not", who(), from, std::to_underlying(m.h.type), to));
		return false;
	}
	if (cfg.no_pulls && m.h.type == MsgKind::pull && is_node(from) && is_node(to)) {
		dropped++;
		return false;
	}
	return true;
}

void Network::send(int from, int to, Msg &&m)
{
	if (!may_send(from, to, m))
		return;
	if (m.h.type == MsgKind::relay) {	// it carries its address if the node passing it on knows it
		const int c = relayed_from(m);
		RelayHeader r = relay_header(m.h);
		r.carried = NetworkAddress{ is_node(from) && !is_node(c) && hosts.knows(from, c) ? 1 : 0, 0 };
		encode(m.h, r);
	}
	if (to == from || host(to) == host(from)) {	// handed back, or within a device
		events.at(events.now, [this, to, m = std::move(m)]() mutable { hand(to, std::move(m)); });
		return;
	}
	if (is_node(from) && !is_node(to) && !hosts.knows(from, to)) {
		to_unknown++;
		dropped++;
		return;
	}
	std::vector<Msg> one;
	one.push_back(std::move(m));
	datagrams_go(from, to, std::move(one));
}

void Network::send_datagrams(int from, int to, std::vector<Msg> &&ms)
{
	if (ms.empty() || !may_send(from, to, ms[0]) || to == from || !is_node(to))
		return;
	datagrams_go(from, to, std::move(ms));
}

// Each datagram leaves the link up after the one before it (lost or not), is lost when one of its packets is, and
// crosses on its own; on a path none passes one sent before it (but those late or doubled on purpose)
void Network::datagrams_go(int from, int to, std::vector<Msg> &&ms)
{
	Rng &r = stream(rng_net, 0x6e65740000ULL, from);
	uint64_t &up = up_free[(size_t)host(from)];
	uint64_t &last = path_last[(uint64_t)(uint32_t)from << 32 | (uint32_t)to];
	Run run;
	run.from = from;
	run.to = to;
	for (Msg &m : ms) {
		up = std::max(up, events.now) + up_ns(m.data.size());
		const size_t packets = (8 + sizeof(MsgHeader) + m.data.size() + cfg.mtu - 21) / (size_t)(cfg.mtu - 20);
		const bool path_ok = reachable(from, to);
		bool gone = !path_ok;
		for (size_t i = 0; i < packets && path_ok; i++)	// each packet sent moves the loss on
			gone = lost(from) || gone;
		if (gone) {
			dropped++;
			continue;
		}
		Piece p;
		p.at_down = std::max(up + (uint64_t)(cfg.delay_ms * 1e6) + jitter(r), last);
		last = p.at_down;
		if (cfg.dup > 0 && r.uniform() < cfg.dup)
			p.again = 1 + (uint64_t)(latency(from, to, m.data.size()) * r.uniform());
		if (cfg.late > 0 && r.uniform() < cfg.late)
			p.late = (uint64_t)(cfg.late_s * 1e9 * r.uniform());
		p.m = std::move(m);
		run.pieces.push_back(std::move(p));
	}
	if (run.pieces.empty())
		return;
	uint32_t id;
	if (free_runs.empty()) {
		id = (uint32_t)runs.size();
		runs.push_back(std::move(run));
	} else {
		id = free_runs.back();
		free_runs.pop_back();
		runs[id] = std::move(run);
	}
	events.push(runs[id].pieces[0].at_down, EventKind::piece_down, (int32_t)id);
}

void Network::piece_down(uint32_t id)
{
	Run &r = runs[id];
	const size_t i = r.next++;
	Piece &p = r.pieces[i];
	const uint64_t t = down(r.to, p.m.data.size(), events.now);
	if (p.again)
		events.at(t + p.again, [this, from = r.from, to = r.to, m = p.m]() mutable {
			if (reachable(from, to))
				datagram_in(from, to, std::move(m));
			else
				dropped++;
		});
	r.pending++;
	events.push(t + p.late, EventKind::piece_in, (int32_t)id, 0, (uint32_t)i);
	if (r.next < r.pieces.size())
		events.push(r.pieces[r.next].at_down, EventKind::piece_down, (int32_t)id);
}

void Network::piece_in(uint32_t id, uint32_t i)
{
	Run &r = runs[id];
	const int from = r.from, to = r.to;
	Msg m = std::move(r.pieces[i].m);
	if (--r.pending == 0 && r.next == r.pieces.size()) {
		r = Run{};
		free_runs.push_back(id);
	}
	if (reachable(from, to))	// a datagram in flight when the path broke is lost
		datagram_in(from, to, std::move(m));
	else
		dropped++;
}

void Network::datagram_in(int from, int to, Msg &&m)
{
	if (is_node(to) && layout.is_requester(from))
		hosts.learn(to, from);
	hand(to, std::move(m));
}

void Network::hand(int to, Msg &&m)
{
	if (!hosts.alive(to) || !hosts.started(to)) {
		dropped++;
		to_down[std::to_underlying(m.h.type)]++;
		return;
	}
	hosts.take(to, std::move(m));
}

void Network::handle(const Event &e)
{
	switch (e.kind) {
	case EventKind::piece_down:
		piece_down((uint32_t)e.a);
		break;
	case EventKind::piece_in:
		piece_in((uint32_t)e.a, e.slot);
		break;
	default:
		break;
	}
}

// ---- faults

void Network::init_talk()
{
	const size_t E = (size_t)hosts_n();
	talk.assign(E * E, 0);
	talk_changed.assign(E * E, 0);
	for (size_t a = 0; a < E; a++)
		for (size_t b = 0; b < E; b++) {
			const int x = host_endpoint((int)a), y = host_endpoint((int)b);
			talk[a * E + b] = a != b && hosts.running(x) && hosts.running(y) && conn(x, y);
		}
}

bool Network::paths_changed(bool heal)
{
	version++;
	if (talk.empty())
		return false;
	const size_t E = (size_t)hosts_n();
	if (talk.size() != E * E) {	// a requester joined
		init_talk();
		return false;
	}
	bool healed = false;
	for (size_t a = 0; a < E; a++)
		for (size_t b = a + 1; b < E; b++) {
			const int x = host_endpoint((int)a), y = host_endpoint((int)b);
			const char t = hosts.running(x) && hosts.running(y) && conn(x, y);
			if (t != talk[a * E + b]) {
				talk[a * E + b] = talk[b * E + a] = t;
				talk_changed[a * E + b] = talk_changed[b * E + a] = events.now;
				healed = healed || t;
			}
		}
	if (!healed || !heal)
		return false;
	heals.push_back(events.now);
	return true;
}

void Network::process_ended(int)
{
	version++;
}

int Network::add_cut(const std::set<int> &a, const std::set<int> &b, bool oneway)
{
	const int id = cut_no++;
	Cut c;
	c.a.assign((size_t)hosts_n(), 0);
	c.b.assign((size_t)hosts_n(), 0);
	for (int x : a)
		c.a[(size_t)host(x)] = 1;
	for (int x : b)
		c.b[(size_t)host(x)] = 1;
	c.rest = b.empty();
	c.oneway = oneway && !b.empty();
	cuts[id] = std::move(c);
	version++;
	hosts.log("simulation: cut " + std::to_string(id) + ": " + std::to_string(a.size()) + " endpoints " + (oneway ? "to " : "from ") +
		  (b.empty() ? "the rest" : std::to_string(b.size()) + " others") + (oneway && !b.empty() ? ", one way" : ""));
	return id;
}

void Network::remove_cut(int id)
{
	cuts.erase(id);
	version++;
	hosts.log("simulation: cut " + std::to_string(id) + " healed");
}

}	// namespace simulator
