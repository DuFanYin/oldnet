#include "swarm/runtime/endpoint.h"

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <cstdio>
#include <thread>

#include "model/util.h"

Endpoint::Endpoint(const Plan &p, int id_, const std::string &ip_, int port_, Loop &l, std::function<void(Msg &&)> d)
	: plan(p), id(id_), ip(ip_), port(port_), loop(l), deliver(std::move(d))
{
	if (plan.log_t0)
		t0 = plan.log_t0;
}

void Endpoint::start()
{
	if (pipe2(wake, O_CLOEXEC | O_NONBLOCK) != 0)
		die("pipe");
	const int lfd = listen_on(ip, port);
	udp = udp_bind(ip, port);
	if (plan.multicast_port > 0)
		multicast_setup(udp, ip, plan.multicast_ttl, plan.multicast_loop);
	std::thread([this, lfd] { accept_loop(lfd); }).detach();
	std::thread([this] { udp_loop(); }).detach();
}

void Endpoint::log(const std::string &line)
{
	std::lock_guard<std::mutex> g(log_mu);
	fprintf(stderr, "%10.3f %s\n", (now_ns() - t0) / 1e9, line.c_str());
	fflush(stderr);
}

std::string Endpoint::counts_line() const
{
	uint64_t lost = counts.lost;
	for (const auto &[k, sd] : out)
		lost += sd ? sd->dropped() : 0;
	char b[300];
	snprintf(b, sizeof(b), "messages in: %llu tcp, %llu udp, %llu multicast, %llu bytes; out: %llu tcp, %llu udp, %llu multicast, "
		 "%llu bytes; dropped going out %llu", (unsigned long long)counts.in_tcp, (unsigned long long)counts.in_udp,
		 (unsigned long long)counts.in_mc, (unsigned long long)counts.in_bytes, (unsigned long long)counts.out_tcp,
		 (unsigned long long)counts.out_udp, (unsigned long long)counts.out_mc, (unsigned long long)counts.out_bytes,
		 (unsigned long long)lost);
	return b;
}

bool Endpoint::where(int to, std::string &ip_, int &port_)
{
	if (to >= 0 && to < (int)plan.addr.size()) {
		ip_ = plan.addr[to].first;
		port_ = plan.addr[to].second;
		return true;
	}
	std::lock_guard<std::mutex> g(mu);
	auto it = learned.find(to);
	if (it == learned.end())
		return false;
	ip_ = it->second.first;
	port_ = it->second.second;
	return true;
}

// a message that came: to the loop's thread
void Endpoint::in(Msg &&m)
{
	auto p = std::make_shared<Msg>(std::move(m));
	loop.post([this, p] { deliver(std::move(*p)); });
}

void Endpoint::send(int to, Msg &&m)
{
	if (to == id) {
		in(std::move(m));
		return;
	}
	std::unique_ptr<Sender> &s = out[to];
	if (s && s->dead()) {
		if (now_ns() - s->dead_at() < 1000000000ULL) {
			counts.lost++;	// a connection failed less than a second ago: dropped
			return;
		}
		counts.lost += s->dropped();
		s.reset();
	}
	if (!s) {
		std::string a;
		int pt;
		if (!where(to, a, pt)) {
			counts.lost++;
			return;
		}
		s = std::make_unique<Sender>();
		s->start_to(a, pt, 1000);
	}
	counts.out_tcp++;
	counts.out_bytes += sizeof(MsgHeader) + m.data.size();
	s->send(std::move(m));
}

void Endpoint::datagram(int to, Msg &&m)
{
	if (sizeof(MsgHeader) + m.data.size() > MAX_DATAGRAM) {
		send(to, std::move(m));
		return;
	}
	if (to == id) {
		in(std::move(m));
		return;
	}
	std::string a;
	int pt;
	if (where(to, a, pt)) {
		counts.out_udp++;
		counts.out_bytes += sizeof(MsgHeader) + m.data.size();
		udp_send(udp, a, pt, m);
	} else
		counts.lost++;
}

void Endpoint::multicast(Msg &&m)
{
	int g;
	{
		std::lock_guard<std::mutex> l(mu);
		g = group;
	}
	if (g < 0 || sizeof(MsgHeader) + m.data.size() > MAX_DATAGRAM) {	// not on a group yet; too large
		counts.lost++;
		return;
	}
	counts.out_mc++;
	counts.out_bytes += sizeof(MsgHeader) + m.data.size();
	udp_send(udp, multicast_group(g), plan.multicast_port, m);
}

void Endpoint::join_group(int g)
{
	if (plan.multicast_port <= 0)
		return;
	std::lock_guard<std::mutex> l(mu);
	if (g == group)
		return;
	if (mc_rx >= 0)
		close(mc_rx);
	mc_rx = g >= 0 ? multicast_rx(multicast_group(g), plan.multicast_port, ip) : -1;
	group = g;
	const char c = 1;
	(void)!write(wake[1], &c, 1);	// the receiving thread polls the new socket
}

void Endpoint::accept_loop(int lfd)
{
	for (;;) {
		const int fd = accept_one(lfd);
		if (fd >= 0)
			std::thread([this, fd] { read_loop(fd); }).detach();
		else
			usleep(10000);
	}
}

void Endpoint::read_loop(int fd)
{
	Msg m;
	while (read_msg(fd, m)) {
		counts.in_tcp++;
		counts.in_bytes += sizeof(MsgHeader) + m.data.size();
		in(std::move(m));
	}
	close(fd);
}

void Endpoint::udp_loop()
{
	for (;;) {
		int mc;
		{
			std::lock_guard<std::mutex> l(mu);
			mc = mc_rx;
		}
		pollfd pf[3] = { { udp, POLLIN, 0 }, { wake[0], POLLIN, 0 }, { mc, POLLIN, 0 } };
		if (poll(pf, mc >= 0 ? 3 : 2, 1000) <= 0)
			continue;
		if (pf[1].revents) {
			char buf[64];
			while (read(wake[0], buf, sizeof(buf)) > 0) {
			}
		}
		Msg m;
		std::string a;
		int pt;
		if (pf[0].revents)
			while (udp_recv(udp, m, a, pt)) {
				if (m.h.src >= (int)plan.addr.size()) {	// a client: where it is (a node passes its messages on as its own)
					std::lock_guard<std::mutex> l(mu);
					learned[m.h.src] = { a, pt };
				}
				counts.in_udp++;
				counts.in_bytes += sizeof(MsgHeader) + m.data.size();
				in(std::move(m));
			}
		if (mc >= 0 && pf[2].revents) {
			std::lock_guard<std::mutex> l(mu);	// not closed meanwhile (join_group)
			if (mc == mc_rx)
				while (udp_recv(mc, m, a, pt))
					if (m.h.src != id) {	// not its own, looped back
						counts.in_mc++;
						counts.in_bytes += sizeof(MsgHeader) + m.data.size();
						in(std::move(m));
					}
		}
	}
}
