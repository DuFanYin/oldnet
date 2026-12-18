// Sockets: TCP (the protocol's connections, endpoint.h, and the shard fetches, fetch.h), UDP datagrams, to one
// address or to a multicast group.
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "device/clock.h"
#include "device/spec.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/settings.h"
#include "protocol/wire.h"

namespace runtime {

constexpr size_t max_datagram = 65000;		// header and data of one datagram, at most
constexpr int tcp_timeout_ms = (int)(protocol::tcp_user_timeout_s * 1000);	// a connection whose data is not acknowledged
								// this long is closed (TCP_USER_TIMEOUT)
// A TCP socket's buffers, each way: the kernel doubles them and charges them to the process's memory
// (runtime/node/budget.h counts them).
constexpr int tcp_buf = 32 << 10;
// A UDP socket's buffers, in datagrams: the kernel charges a socket datagram_charge for each datagram of up to about
// 1.7 KB (a piece of a value) and takes the size it is asked for doubled. The buffers hold what a step of a prompt's
// chunk takes or sends at once (udp_bufs) and small_datagrams more; a datagram that does not fit is lost.
constexpr int64_t datagram_charge = 2304, small_datagrams = 128;
struct UdpBuffers {
	int64_t in = 0, out = 0, multicast = 0;	// bytes as the kernel counts them (twice what it is asked)
	device::SocketLimits max;				// the device's: no buffer is asked, or forced, beyond them
};
// in: a chunk's input from the stage before, and on a partner of the head its stages' shards' best; out: what the
// stage hands on and a partial sum; multicast (more than one shard): the other shards' partial sums of one all-reduce,
// and the head's. sum_token, hand_token, head_token: the largest partial sum a token, what a stage hands on a token,
// the head's input (ModelCosts: partial_most_token, hand_token, embd_token); 0: not known (a coordinator)
UdpBuffers udp_bufs(const protocol::Layout &layout, const protocol::Link &link, const protocol::Settings &set, uint64_t sum_token, uint64_t hand_token,
		 uint64_t head_token);
// What a socket's buffer, `what`, asks of the device's limit on it: asked bytes (half what the kernel counts) against
// limit, its net.core.<name> (0: not said). "" if it fits, else why not.
std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name);
// Whether the host gives a UDP socket the buffers of b (in, out; multicast another socket's in): the kernel caps a
// size at net.core.rmem_max (wmem_max) unless the process may force it (CAP_NET_ADMIN). "" if the host gives each,
// else why not: the host does not meet the device's spec.
std::string udp_bufs_short(const UdpBuffers &b);

int listen_on(const std::string &ip, int port);	// non-blocking
// blocking; retries every connect_retry_s until the peer listens; -1 after timeout_ms, or once give_up() (if
// given: asked at least every 200 ms) says so
int connect_to(const std::string &ip, int port, int timeout_ms, const std::function<bool()> &give_up = {});
void tune(int fd);		// a TCP socket's options: no Nagle, tcp_buf, tcp_timeout_ms, keepalives

// A blocking socket's n bytes sent, or received waiting no longer than ms for each recv() (give_up() asked every
// give_up_ms meanwhile): false on an error, the end, a wait too long or give_up()
constexpr int give_up_ms = 200;
bool send_all(int fd, const void *p, size_t n);
bool recv_all(int fd, void *p, size_t n, int ms, const std::function<bool()> &give_up = [] { return false; });
// a TCP socket connected to ip:port, tuned and blocking, once: -1 when it is refused, or not made within ms, or
// give_up() says so (asked every give_up_ms)
int connect_once(const std::string &ip, int port, int ms, const std::function<bool()> &give_up);

// a non-blocking TCP socket connecting to ip:port, tuned: -1 if it could not even begin (a bad address, no
// sockets left), else the socket, with err 0 (connected), EINPROGRESS (being made: writable once it is over,
// connect_error() then says how) or why it failed
int connect_begin(const std::string &ip, int port, int &err);
int connect_error(int fd);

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

// multicast on the interface with address if_ip: a socket receiving what is sent to group:port
// (bound to the group, joined), with buffers of b's multicast; sending to a group from a socket (udp_send), with
// the interface, the TTL and whether it is looped back to this host's own sockets
int multicast_rx(const std::string &group, int port, const std::string &if_ip, const UdpBuffers &b);
void multicast_setup(int fd, const std::string &if_ip, int ttl, bool loop);

}	// namespace runtime
