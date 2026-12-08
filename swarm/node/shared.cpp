#include "swarm/node/shared.h"

#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>

#include "model/util.h"

// ---------------------------------------------------------------- inbox

void Inbox::push(Msg &&m, bool front)
{
	{
		std::lock_guard<std::mutex> g(mu);
		if (front)
			q.push_front(std::move(m));
		else
			q.push_back(std::move(m));
	}
	cv.notify_one();
}

bool Inbox::pop_for(uint64_t ns, Msg &m)
{
	std::unique_lock<std::mutex> g(mu);
	if (!cv.wait_for(g, std::chrono::nanoseconds(ns), [this] { return !q.empty(); }))
		return false;
	m = std::move(q.front());
	q.pop_front();
	return true;
}

// ---------------------------------------------------------------- peers

void Peers::init(int self_, std::vector<Addr> addrs_, uint64_t backoff_, double pad_, Trace *trace_)
{
	self = self_;
	addrs = std::move(addrs_);
	backoff = backoff_;
	pad = pad_;
	trace = trace_;
}

bool Peers::send(int to, Msg &&msg, uint32_t inc)
{
	std::lock_guard<std::mutex> g(mu);
	if (dead.count(to))
		return false;
	auto it = out.find(to);
	if (it != out.end()) {
		if (!it->second->dead) {
			it->second->send(std::move(msg));
			return true;
		}
		if (now_ns() - it->second->dead_at < backoff)
			return false;
		it->second->stop();	// its thread is done connecting (it failed): no wait
		out.erase(it);
	}
	auto s = std::make_unique<Sender>();
	s->pad = pad;
	Msg hello = make_msg(MSG_HELLO, 0, ROLE_UPSTREAM, self, 0);
	hello.h.src = self;
	hello.h.inc = inc;
	s->send(std::move(hello));
	s->send(std::move(msg));
	s->start_to(addrs[to].first, addrs[to].second, 2000, trace);
	out[to] = std::move(s);
	return true;
}

void Peers::gone(int n)
{
	std::lock_guard<std::mutex> g(mu);
	dead.insert(n);
}

void Peers::back(int n)
{
	std::lock_guard<std::mutex> g(mu);
	dead.erase(n);
	auto o = out.find(n);
	if (o != out.end()) {		// a connection of the old incarnation's time: a new one
		o->second->stop();
		out.erase(o);
	}
}

void Peers::bye()
{
	std::lock_guard<std::mutex> g(mu);
	for (auto &[to, s] : out) {	// done: not gone
		Msg b = make_msg(MSG_BYE, 0, 0, self, 0);
		b.h.src = self;
		s->send(std::move(b));
		s->stop();
	}
}

// ---------------------------------------------------------------- heartbeats

void Beats::open(const std::string &ip, int port)
{
	rx = udp_bind(ip, port);
	tx = udp_socket();
}

void Beats::start(int self, uint64_t beat, int k, std::function<void()> each)
{
	start_ns = now_ns();
	running = true;
	th = std::thread([this, self, beat, k, each] {
		prctl(PR_SET_TIMERSLACK, 1UL);
		uint64_t n = 0;
		while (running) {
			std::vector<std::pair<int, Addr>> dst;
			Msg b = make_msg(MSG_BEAT, 0, 0, self, 0);
			b.h.src = self;
			{
				std::lock_guard<std::mutex> g(mu);
				dst = to;
				b.h.from = seat;
				b.h.gen = gen;
				b.h.inc = (uint16_t)inc;
			}
			for (const auto &[node, addr] : dst)
				udp_send(tx, addr.first, addr.second, b);
			if (++n % k == 0)
				each();
			sleep_ns(beat);
		}
	});
}

void Beats::stop()
{
	running = false;
	if (th.joinable())
		th.join();
}

void Beats::close()
{
	for (int *fd : { &rx, &tx })
		if (*fd >= 0) {
			::close(*fd);
			*fd = -1;
		}
}

void Beats::aim(std::vector<std::pair<int, Addr>> to_, int seat_, uint32_t gen_, uint32_t inc_)
{
	std::lock_guard<std::mutex> g(mu);
	to = std::move(to_);
	seat = seat_;
	gen = gen_;
	inc = inc_;
}

void Beats::heard(int n, int seat_, uint32_t gen_)
{
	std::lock_guard<std::mutex> g(mu);
	last_at[n] = now_ns();
	if (seat_ >= 0) {
		uint32_t &hg = seen_gen[seat_];
		hg = std::max(hg, gen_);
	}
}

void Beats::touch(int n)
{
	std::lock_guard<std::mutex> g(mu);
	last_at[n] = now_ns();
}

bool Beats::last(int n, uint64_t &at) const
{
	std::lock_guard<std::mutex> g(mu);
	auto it = last_at.find(n);
	if (it == last_at.end())
		return false;
	at = it->second;
	return true;
}

std::map<int, uint32_t> Beats::gens() const
{
	std::lock_guard<std::mutex> g(mu);
	return seen_gen;
}

void Beats::datagram(const Addr &a, const Msg &m)
{
	udp_send(tx, a.first, a.second, m);
}

// ---------------------------------------------------------------- the client

void ClientLink::connect(const std::string &ip_, int port_, int self, uint64_t backoff, Trace *trace)
{
	std::lock_guard<std::mutex> g(mu);
	if (s && !s->dead && ip == ip_ && port == port_)
		return;
	if (s) {
		if (s->dead && now_ns() - s->dead_at < backoff)
			return;		// failed lately: tried again later
		s->stop();
		s.reset();
	}
	s = std::make_unique<Sender>();
	Msg hello = make_msg(MSG_HELLO, 0, ROLE_OWNER, self, 0);
	hello.h.src = self;
	s->send(std::move(hello));
	s->start_to(ip_, port_, 2000, trace);
	ip = ip_;
	port = port_;
}

bool ClientLink::push(Msg &&m)
{
	std::lock_guard<std::mutex> g(mu);
	if (!s || s->dead)
		return false;
	s->send(std::move(m));
	return true;
}

void ClientLink::stop()
{
	std::lock_guard<std::mutex> g(mu);
	if (s) {
		s->stop();
		s.reset();
	}
}

// ---------------------------------------------------------------- partial sums sent

void PartLog::add(Msg &&pm, size_t keep)
{
	std::lock_guard<std::mutex> g(mu);
	q.push_back(std::move(pm));
	while (q.size() > keep)
		q.pop_front();
}

bool PartLog::find(uint32_t seq, int32_t pos, int32_t sync, uint32_t round, Msg &out)
{
	std::lock_guard<std::mutex> g(mu);
	auto it = std::find_if(q.begin(), q.end(), [&](const Msg &pm) {
		int32_t s;
		memcpy(&s, pm.data.data() + sizeof(int32_t), sizeof(s));
		return pm.h.seq == seq && pm.h.pos == pos && s == sync && pm.h.round == round;
	});
	if (it == q.end())
		return false;
	out = *it;
	return true;
}

void PartLog::clear()
{
	std::lock_guard<std::mutex> g(mu);
	q.clear();
}
