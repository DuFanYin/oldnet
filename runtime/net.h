// Sockets: UDP datagrams (endpoint.h).
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <memory>
#include <string>

#include "device/clock.h"
#include "device/spec.h"
#include "protocol/wire.h"

namespace runtime {

constexpr size_t max_datagram = 65000;		// header and data of one datagram, at most
// A UDP socket's buffers, in datagrams: the kernel charges a socket datagram_charge for each datagram of up to about
// 1.7 KB (a piece of a value) and takes the size it is asked for doubled; a datagram that does not fit is lost.
constexpr int64_t datagram_charge = 2304;
struct UdpBuffers {
	int64_t in = 0, out = 0;	// bytes as the kernel counts them (twice what it is asked)
	device::SocketLimits max;				// the device's: no buffer is asked, or forced, beyond them
};
// the buffers that hold that many datagrams at once each way, under the device's limits
inline UdpBuffers udp_buffers(int64_t in_datagrams, int64_t out_datagrams, const device::SocketLimits &max)
{
	return UdpBuffers{ in_datagrams * datagram_charge, out_datagrams * datagram_charge, max };
}
// What a socket's buffer, `what`, asks of the device's limit on it: asked bytes (half what the kernel counts) against
// limit, its net.core.<name> (0: not said). "" if it fits, else why not.
std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name);
// Whether the host gives a UDP socket the buffers of b (in, out): the kernel caps a
// size at net.core.rmem_max (wmem_max) unless the process may force it (CAP_NET_ADMIN). "" if the host gives each,
// else why not: the host does not meet the device's spec.
std::string udp_bufs_short(const UdpBuffers &b);

// UDP: a socket bound to ip:port, its buffers b's in and out; ip:port as a socket address, once (false: not an
// IPv4 address); one datagram to an address, lost if it cannot go now: of header h and `bytes` bytes at data, read
// in place (a value's piece from the value's bytes). udp_send: 0, or why the kernel did not take it
// (errno: EAGAIN or ENOBUFS, no room in the socket's send buffer or the device's queue)
int udp_bind(const std::string &ip, int port, const UdpBuffers &b);
void stamp_arrivals(int fd);	// the kernel stamps each datagram as it reaches the UDP socket fd (UdpIn::at)
bool udp_addr(const std::string &ip, int port, sockaddr_in &a);
int udp_send(int fd, const sockaddr_in &to, const protocol::MsgHeader &h, const char *data, size_t bytes);

// Datagrams received one a call (recvmsg), each into a buffer kept (max_datagram + 1 bytes). recv: whether one came
// (1), none was there (0) or there was an error (-1); msg: it as a message, with the address it came from, true, or
// false if it is not a message of this version (dropped). at: when it reached its socket, on device::device_ns()'s
// clock, if the socket has the kernel stamp what comes (stamp_arrivals); else 0.
class UdpIn {
public:
	UdpIn() : buf(new char[max_datagram + 1]) {}
	int recv(int fd);
	bool msg(protocol::Msg &m, sockaddr_in &from) const;
	uint64_t at = 0;

private:
	std::unique_ptr<char[]> buf;
	size_t got = 0;
	sockaddr_in from_{};
};

// an IPv4 address as the 32 bits of its in_addr, as a message carries one (protocol/relay.h, relayed_from), and
// back; 0 for a text that is not one
uint32_t ipv4_bits(const std::string &ip);
std::string ipv4_text(uint32_t bits);

}	// namespace runtime
