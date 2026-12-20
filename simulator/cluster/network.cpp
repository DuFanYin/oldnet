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
	conns.resize((size_t)endpoints());
}

void Network::add_requester()
{
	requesters++;
	up_free.push_back(0);
	down_free.push_back(0);
	conns.resize((size_t)endpoints());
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

uint64_t tcp_late(const std::vector<int> &lost, uint64_t seg, uint64_t rtt, uint64_t rto)
{
	const size_t n = lost.size();
	if (!n)
		return 0;
	uint64_t end = (n - 1) * seg;
	for (size_t s = 0; s < n; s++) {
		if (!lost[s])
			continue;
		size_t later = 0, j = s;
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

uint64_t Network::tcp_repair(int a, int b, size_t n)
{
	if (cfg.loss <= 0)
		return 0;
	const size_t mss = cfg.mtu - 52;
	std::vector<int> segs((sizeof(MsgHeader) + n + mss - 1) / mss);
	Rng &r = stream(rng_tcp, 0x7463700000ULL, a);
	bool any = false;
	for (int &l : segs) {
		if (lost(a)) {
			l = 1;
			while (l < 10 && r.uniform() < cfg.loss)	// the 10th time it would have been reset
				l++;
		}
		any |= l > 0;
	}
	if (!any)
		return 0;
	const uint64_t seg = (uint64_t)(cfg.mtu * 8.0 / (std::min(cfg.up_mbit, cfg.down_mbit) * 1e6) * 1e9);
	const uint64_t rtt = 2 * latency(a, b, 0);
	return tcp_late(segs, seg, rtt, std::max<uint64_t>(200000000ULL, 3 * rtt));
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
	const double bits = (sizeof(MsgHeader) + n) * 8.0;
	return (uint64_t)(bits / (cfg.up_mbit * 1e6) * 1e9 + cfg.delay_ms * 1e6 + bits / (cfg.down_mbit * 1e6) * 1e9);
}

uint64_t Network::up_ns(size_t n) const
{
	return (uint64_t)((sizeof(MsgHeader) + n) * 8.0 / (cfg.up_mbit * 1e6) * 1e9);
}

uint64_t Network::down(int b, size_t n, uint64_t t)
{
	uint64_t &free = down_free[(size_t)host(b)];
	free = std::max(t, free) + (uint64_t)((sizeof(MsgHeader) + n) * 8.0 / (cfg.down_mbit * 1e6) * 1e9);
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

Network::Conn *Network::conn_of(int from, int to)
{
	std::map<int, Conn> &m = conns[(size_t)from];
	auto it = m.find(to);
	return it == m.end() ? nullptr : &it->second;
}

void Network::send(int from, int to, Msg &&m, bool reliable)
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
	const bool unknown = is_node(from) && !is_node(to) && !hosts.knows(from, to);
	if (!reliable) {
		if (unknown) {
			to_unknown++;
			dropped++;
			return;
		}
		std::vector<Msg> one;
		one.push_back(std::move(m));
		datagrams_go(from, to, std::move(one));
		return;
	}
	Rng &r = stream(rng_net, 0x6e65740000ULL, from);
	Conn *c = conn_of(from, to);
	const ConnSend what = c ? conn_send(c->state, c->since, events.now, cfg.connect_s) : ConnSend::connect;
	if (what == ConnSend::connect && unknown) {
		to_unknown++;
		dropped++;
		return;
	}
	if (what == ConnSend::connect) {
		const uint64_t gen = c ? c->generation + 1 : 0;
		Conn &n = conns[(size_t)from][to] = Conn{};
		n.since = events.now;
		n.generation = gen;
		n.q.push_back({ std::move(m), 0, 0, ++n.seq });
		connect(from, to);
		if (n.state == ConnState::connecting)
			events.at(events.now + s_ns(cfg.connect_s), [this, from, to, gen] {
				Conn *k = conn_of(from, to);
				if (k && k->generation == gen && k->state == ConnState::connecting)
					connect(from, to);
			});
		return;
	}
	switch (what) {
	case ConnSend::lose:
		dropped++;
		return;
	case ConnSend::queue:
		c->q.push_back({ std::move(m), 0, 0, ++c->seq });
		return;
	default:
		break;
	}
	c->q.push_back({ std::move(m), 0, 0, ++c->seq });
	if (!c->broken && conn(from, to) && hosts.life_of(to) == c->peer)
		put_on_way(*c, from, to, c->q.back(), events.now, jitter(r));
}

// a connection's message out of the link up from t0 and across: at the receiver's link down not before the one before it
void Network::put_on_way(Conn &c, int from, int to, Conn::Sent &o, uint64_t t0, uint64_t j)
{
	o.t = Conn::in_transit;
	o.repair = tcp_repair(from, to, o.m.data.size());
	uint64_t &up = up_free[(size_t)host(from)];
	up = std::max(t0, up) + up_ns(o.m.data.size());
	c.at_down = std::max(up + (uint64_t)(cfg.delay_ms * 1e6) + j, c.at_down);
	events.push(c.at_down, EventKind::conn_down, from, c.generation << 32 | (o.seq & 0xffffffffULL), (uint32_t)to);
}

void Network::conn_down(int from, int to, uint64_t generation, uint64_t seq)
{
	Conn *c = conn_of(from, to);
	if (!c || (c->generation & 0xffffffffULL) != generation || c->state != ConnState::up)
		return;
	for (Conn::Sent &o : c->q) {
		if ((o.seq & 0xffffffffULL) != seq)
			continue;
		if (o.t != Conn::in_transit)	// its path broke on the way
			return;
		o.t = std::max(down(to, o.m.data.size(), events.now) + o.repair, c->last);
		c->last = o.t;
		if (&o == &c->q.front() && !c->pumping) {
			c->pumping = true;
			events.push(o.t, EventKind::conn_pump, from, c->generation, (uint32_t)to);
		}
		return;
	}
}

void Network::connect(int from, int to)
{
	Conn &c = *conn_of(from, to);
	if (conn(from, to) && hosts.started(to)) {
		c.state = ConnState::up;
		c.peer = hosts.life_of(to);
		c.broken = 0;
		retime(c, from, to, true);
		return;
	}
	if (events.now - c.since >= s_ns(cfg.connect_s)) {
		dropped += c.q.size();
		c.q.clear();
		c.state = ConnState::dead;
		c.since = events.now;
		c.generation++;
	}
}

// what it holds goes (again) from now: a new connection first takes a round trip
void Network::retime(Conn &c, int from, int to, bool handshake)
{
	c.generation++;
	c.pumping = false;
	c.last = 0;
	c.at_down = 0;
	const uint64_t t0 = events.now + (handshake ? 2 * latency(from, to, 0) : 0);
	for (Conn::Sent &o : c.q)
		put_on_way(c, from, to, o, t0, 0);
}

void Network::pump(int from, int to, uint64_t generation)
{
	Conn *cp = conn_of(from, to);
	if (!cp || cp->generation != generation || cp->state != ConnState::up)
		return;
	Conn &c = *cp;
	c.pumping = false;
	if (c.q.empty() || !c.q.front().t || c.q.front().t == Conn::in_transit)
		return;
	if (!conn(from, to) || hosts.life_of(to) != c.peer) {	// broken in flight: it waits for the heal
		for (Conn::Sent &o : c.q)
			o.t = 0;
		if (!c.broken)
			c.broken = events.now;
		return;
	}
	Msg m = std::move(c.q.front().m);
	c.q.pop_front();
	if (!c.q.empty() && c.q.front().t && c.q.front().t != Conn::in_transit) {
		c.pumping = true;
		events.push(std::max(events.now, c.q.front().t), EventKind::conn_pump, from, generation, (uint32_t)to);
	}
	hand(to, std::move(m));
}

void Network::reset(Conn &c)
{
	dropped += c.q.size();
	c.q.clear();
	c.state = ConnState::reset;
	c.generation++;
	c.pumping = false;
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
	case EventKind::conn_down:
		conn_down(e.a, (int)e.slot, e.b >> 32, e.b & 0xffffffffULL);
		break;
	case EventKind::conn_pump:
		pump(e.a, (int)e.slot, e.b);
		break;
	case EventKind::flows:
		if (e.b == flow_gen)
			reflow();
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
	for (int from = 0; from < endpoints(); from++)
		for (auto &[to, c] : conns[(size_t)from]) {
			if (c.state == ConnState::connecting) {
				connect(from, to);
				continue;
			}
			if (c.state != ConnState::up)
				continue;
			const bool ok = conn(from, to);
			if (ok && hosts.life_of(to) != c.peer)	// the new process answers with a reset
				reset(c);
			else if (!ok && !c.broken)
				c.broken = events.now;
			else if (ok && c.broken) {
				c.broken = 0;
				retime(c, from, to, false);
			}
		}
	if (!fetches.empty())
		reflow();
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

void Network::sweep()
{
	const uint64_t lim = s_ns(cfg.tcp_timeout_s);
	for (auto &m : conns)
		for (auto &[to, c] : m)
			if (c.state == ConnState::up && c.broken && events.now - c.broken >= lim)
				reset(c);
	events.at(events.now + 1000000000ULL, [this] { sweep(); });
}

void Network::process_ended(int n)
{
	version++;
	for (auto &[to, c] : conns[(size_t)n])
		dropped += c.q.size();
	conns[(size_t)n].clear();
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

// ---- shard fetches

void Network::bulk(int from, int to, double n, std::function<void(bool)> done, std::function<bool()> wanted)
{
	reflow();
	fetches[fetch_no++] = Fetch{ from, to, n * 8, 0, 0, std::move(done), std::move(wanted) };
	reflow();
}

void Network::reflow()
{
	const double dt = (events.now - flowed_at) / 1e9;
	flowed_at = events.now;
	const uint64_t lim = s_ns(cfg.tcp_timeout_s);
	std::vector<std::pair<std::function<void(bool)>, bool>> over;
	for (auto it = fetches.begin(); it != fetches.end();) {
		Fetch &f = it->second;
		f.bits -= f.rate * dt;
		const bool ok = conn(f.from, f.to);
		if (ok)
			f.broken_since = 0;
		else if (!f.broken_since)
			f.broken_since = events.now;
		if (f.wanted && !f.wanted()) {
			fetches_cut++;
			over.push_back({ std::move(f.done), false });
			it = fetches.erase(it);
		} else if (f.bits <= 1 || (!ok && events.now - f.broken_since >= lim)) {
			over.push_back({ std::move(f.done), ok });
			it = fetches.erase(it);
		} else
			++it;
	}
	// the links each crosses, shared equally: the sender's up, the receiver's down
	std::unordered_map<int, int> on;
	for (auto &[k, f] : fetches)
		if (!f.broken_since) {
			on[2 * host(f.from)]++;
			on[2 * host(f.to) + 1]++;
		}
	uint64_t next = fetches.empty() ? 0 : events.now + 1000000000ULL;	// broken paths looked at every second
	for (auto &[k, f] : fetches) {
		f.rate = 0;
		if (f.broken_since)
			continue;
		f.rate = std::min(cfg.up_mbit * 1e6 / on[2 * host(f.from)], cfg.down_mbit * 1e6 / on[2 * host(f.to) + 1]);
		next = std::min(next, events.now + (uint64_t)(f.bits / f.rate * 1e9) + 1);
	}
	if (next)
		events.push(next, EventKind::flows, 0, ++flow_gen);
	for (auto &[fn, ok] : over)
		fn(ok);
}

void Network::wanted_changed()
{
	for (const auto &[k, f] : fetches)
		if (f.wanted && !f.wanted()) {
			reflow();
			break;
		}
}

}	// namespace simulator
