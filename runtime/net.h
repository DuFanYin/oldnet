// Sockets: UDP datagrams (endpoint.h). What their buffers ask is the planning's (planning/sockets.h).
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "device/clock.h"
#include "device/network.h"
#include "device/spec.h"
#include "planning/sockets.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace runtime {

constexpr size_t max_datagram = protocol::max_datagram_bytes;  // a datagram's bytes at most: the protocol's
// Whether the host gives a UDP socket the buffers of b (in, out): the kernel caps a
// size at net.core.rmem_max (wmem_max) unless the process may force it (CAP_NET_ADMIN). "" if the host gives each,
// else why not: the host does not meet the device's spec.
std::string udp_bufs_short(const planning::UdpBuffers &b);

// UDP: a socket bound to ip:port, its buffers b's in and out; ip:port as a socket address, once (false: not an
// IPv4 address); one datagram to an address, lost if it cannot go now: `bytes` bytes at data. udp_send: 0, or why the
// kernel did not take it (errno: EAGAIN or ENOBUFS, no room in the socket's send buffer or the device's queue)
int udp_bind(const std::string &ip, int port, const planning::UdpBuffers &b);
void stamp_arrivals(int fd);  // the kernel stamps each datagram as it reaches the UDP socket fd (UdpIn::at)
bool udp_addr(const std::string &ip, int port, sockaddr_in &a);
int udp_send(int fd, const sockaddr_in &to, const char *data, size_t bytes);

// Datagrams received one a call (recvmsg), each into a buffer kept (max_datagram + 1 bytes). recv: whether one came
// (1), none was there (0) or there was an error (-1); bytes: its bytes, with the address it came from, true, or false
// if it is longer than a datagram of the protocol (dropped). at: when it reached its socket, on device::device_ns()'s
// clock, if the socket has the kernel stamp what comes (stamp_arrivals); else 0.
class UdpIn {
public:
	UdpIn()
		: buf(new char[max_datagram + 1])
	{
	}
	int recv(int fd);
	bool bytes(std::vector<char> &out, sockaddr_in &from) const;
	uint64_t at = 0;

private:
	std::unique_ptr<char[]> buf;
	size_t got = 0;
	sockaddr_in from_{};
};

}  // namespace runtime
