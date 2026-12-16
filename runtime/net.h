// Sockets: TCP (the protocol's connections, endpoint.h, and the shard fetches, fetch.h), UDP datagrams, to one
// address or to a multicast group.
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "base/clock.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/settings.h"
#include "protocol/wire.h"

namespace runtime {

inline uint64_t now_ns() { return base::mono_ns(); }	// CLOCK_MONOTONIC, ns: the runtime's name for base/'s clock

constexpr size_t MAX_DATAGRAM = 65000;		// header and data of one datagram, at most
constexpr int TCP_TIMEOUT_MS = (int)(protocol::TCP_TIMEOUT_S * 1000);	// a connection whose data is not acknowledged
								// this long is closed (TCP_USER_TIMEOUT)
// A TCP socket's buffers, each way: the kernel doubles them, and charges what they hold to the process's memory
// (runtime/node/budget.h counts them). A connection carries messages one way (one a peer each way), so it holds at most
// twice this. Doubled, it is more than a link's bandwidth-delay product (100 Mbit x 2 ms is 25 KB); what does not fit
// waits in the endpoint's queue, which is counted once (endpoint.h, OUT_BUDGET), not in both.
constexpr int TCP_BUF = 32 << 10;
// A UDP socket's buffers, in datagrams: a value larger than a datagram goes in pieces of datagram_max bytes, each
// a datagram (protocol/pieces.h). The kernel charges a socket each datagram's sk_buff and its data as kmalloc
// gives them, DATAGRAM_CHARGE for one of up to about 1.7 KB (a piece, its 64-byte header and 1200 bytes, 1264:
// measured on loopback, 1.8 times its bytes), and takes the size it is asked for doubled. The buffers hold what a
// step of a prompt's chunk takes or sends at once (udp_bufs) and SMALL_DATAGRAMS more (polls, records,
// questions, answers); a datagram that does not fit is lost there, and its piece pulled as any lost.
constexpr int64_t DATAGRAM_CHARGE = 2304, SMALL_DATAGRAMS = 128;
// The device's limits on what one socket may ask for its buffers, receiving and sending: its OS image's
// net.core.rmem_max and wmem_max (the plan's socket_max line, from src/emulator/devices.py). A fact of the device, as
// its memory is: the budget's buffers must fit them, or the plan is refused (runtime/node/budget.h). 0: not said.
struct SocketLimits {
	int64_t rmem = 0, wmem = 0;
	bool said() const { return rmem > 0 || wmem > 0; }
};
struct UdpBuffers {
	int64_t in = 0, out = 0, multicast = 0;	// bytes as the kernel counts them (twice what it is asked)
	SocketLimits max;				// the device's: no buffer is asked, or forced, beyond them
};
// in: a chunk's input from the stage before, and on a partner of the head (protocol/layout.h, head_from) its
// stages' shards' best of their rows, a datagram each; out: what the stage hands on, to each node of this rank in
// the next stage, and a partial sum; multicast (more than one shard): the other P - 1 shards' partial sums of one
// all-reduce, and the head's (protocol/msg.h, HEAD_ALLREDUCE): on the last stage the other P - 1 partners' (each
// its rows' best and its stages' shards', 8 bytes each), on another stage the head's input from its partner.
// sum_token, hand_token, head_token: the largest partial sum a
// token, what a stage hands on a token, the head's input (model/cost/budget.h, ModelCosts: partial_most_token,
// hand_token, embd_token); 0: the values' sizes not known (a client: what it takes is datagrams alone)
UdpBuffers udp_bufs(const protocol::Layout &lay, const protocol::Link &link, const protocol::Settings &set, uint64_t sum_token, uint64_t hand_token,
		 uint64_t head_token);
// What a socket's buffer, `what`, asks of the device's limit on it: asked bytes (half what the kernel counts) against
// limit, its net.core.<name> (0: not said). "" if it fits, else why not. A node's budget checks every buffer its
// sockets take (runtime/node/budget.h, bufs_over); a UDP socket's is checked again as it is made (udp_bufs_short,
// udp_bind).
std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name);
// Whether the host gives a UDP socket the buffers of b (in, out; multicast another socket's in): the kernel caps a
// size at the host's net.core.rmem_max (wmem_max) unless the process may force it (CAP_NET_ADMIN: root in the
// container). A node forces a buffer only to what its budget gives it, which the plan has checked against the
// device's limits (runtime/node/budget.h, bufs_over): never beyond the device's limit, whatever the host would
// allow. "" if the host gives each, else why not: the host does not meet the device's spec, and the node does not
// start (runtime/node/node.cpp); udp_bind and multicast_rx end the process too.
std::string udp_bufs_short(const UdpBuffers &b);

int listen_on(const std::string &ip, int port);	// non-blocking
int accept_one(int lfd);				// blocking; -1 if none could be taken
// blocking; retries every CONNECT_RETRY_S until the peer listens; -1 after timeout_ms, or once give_up() (if
// given: asked at least every 200 ms) says so
int connect_to(const std::string &ip, int port, int timeout_ms, const std::function<bool()> &give_up = {});
void tune(int fd);		// a TCP socket's options: no Nagle, TCP_BUF, TCP_TIMEOUT_MS, keepalives

// A blocking socket's n bytes sent, or received waiting no longer than ms for each recv() (give_up() asked every
// GIVE_UP_MS meanwhile): false on an error, the end, a wait too long or give_up()
constexpr int GIVE_UP_MS = 200;
bool send_all(int fd, const void *p, size_t n);
bool recv_all(int fd, void *p, size_t n, int ms, const std::function<bool()> &give_up = [] { return false; });
// a TCP socket connected to ip:port, tuned and blocking, once: -1 when it is refused, or not made within ms, or
// give_up() says so (asked every GIVE_UP_MS)
int connect_once(const std::string &ip, int port, int ms, const std::function<bool()> &give_up);

// a non-blocking TCP socket connecting to ip:port, tuned: -1 if it could not even begin (a bad address, no
// sockets left), else the socket, with err 0 (connected), EINPROGRESS (being made: writable once it is over,
// connect_error() then says how) or why it failed
int connect_begin(const std::string &ip, int port, int &err);
int connect_error(int fd);

// UDP: a socket bound to ip:port, its buffers b's in and out; ip:port as a socket address, once (false: not an
// IPv4 address); one datagram to an address, lost if it cannot go now: of header h and `bytes` bytes at data, read
// in place (a value's piece from the value's bytes), or a message's. udp_send: 0, or why the kernel did not take it
// (errno: EAGAIN or ENOBUFS, no room in the socket's send buffer or the device's queue)
int udp_bind(const std::string &ip, int port, const UdpBuffers &b);
void stamp_arrivals(int fd);	// the kernel stamps each datagram as it reaches the UDP socket fd (UdpIn::at)
bool udp_addr(const std::string &ip, int port, sockaddr_in &a);
int udp_send(int fd, const sockaddr_in &to, const protocol::MsgHeader &h, const char *data, size_t bytes);
inline int udp_send(int fd, const sockaddr_in &to, const protocol::Msg &m)
{
	return udp_send(fd, to, m.h, m.data.data(), m.data.size());
}

// Datagrams received one a call (recvmsg), each into a buffer kept (MAX_DATAGRAM + 1 bytes, touched only as far as
// the datagrams go: one larger than MAX_DATAGRAM is not a message). recv: whether one came (1), none was there (0) or
// there was an error (-1); msg: it as a message, with the address it came from (kept as it is: no text), true, or
// false if it is not a message of this version (dropped). m's data keeps its buffer from one datagram to the next:
// a datagram costs no allocation unless it is larger. (In batches, recvmmsg and sendmmsg, the kernel's time a
// datagram was the same: item 122.) at: when it reached its socket, on now_ns()'s clock, if the socket has the kernel
// stamp what comes (stamp_arrivals: its stamp is the real-time clock's, taken back to the monotonic one); else 0.
class UdpIn {
public:
	UdpIn() : buf(new char[MAX_DATAGRAM + 1]) {}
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
