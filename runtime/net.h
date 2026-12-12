// Sockets: TCP (the protocol's connections, endpoint.h, and the shard fetches, fetch.h), UDP datagrams, to one
// address or to a multicast group.
#pragma once
#include <cstdint>
#include <string>

#include "base/clock.h"
#include "protocol/wire.h"

inline uint64_t now_ns() { return mono_ns(); }	// CLOCK_MONOTONIC, ns: the runtime's name for base/'s clock

constexpr size_t MAX_DATAGRAM = 65000;		// header and data of one datagram, at most
constexpr int TCP_TIMEOUT_MS = (int)(TCP_TIMEOUT_S * 1000);	// a connection whose data is not acknowledged
								// this long is closed (TCP_USER_TIMEOUT)
constexpr int TCP_BUF = 1 << 20;		// a TCP socket's buffers, each way (the kernel doubles them, and
						// charges what they hold to the process's memory: R1)

int listen_on(const std::string &ip, int port);	// non-blocking
int accept_one(int lfd);				// blocking; -1 if none could be taken
int connect_to(const std::string &ip, int port, int timeout_ms);	// blocking; retries every
									// CONNECT_RETRY_S until the peer listens; -1 after timeout_ms
void tune(int fd);		// a TCP socket's options: no Nagle, TCP_BUF, TCP_TIMEOUT_MS, keepalives

// a non-blocking TCP socket connecting to ip:port, tuned: -1 if it could not even begin (a bad address, no
// sockets left), else the socket, with err 0 (connected), EINPROGRESS (being made: writable once it is over,
// connect_error() then says how) or why it failed
int connect_begin(const std::string &ip, int port, int &err);
int connect_error(int fd);

// UDP: a socket bound to ip:port; one datagram (header and data) to ip:port, lost if it cannot go
// now; one received, with the address it came from: 1, 0 if none is there, -1 if what came is not a message of
// this version (dropped)
int udp_bind(const std::string &ip, int port);
void udp_send(int fd, const std::string &ip, int port, const Msg &m);
int udp_recv(int fd, Msg &m, std::string &ip, int &port);

// an IPv4 address as the 32 bits of its in_addr, as a message carries one (protocol/relay.h, relayed_from), and
// back; 0 for a text that is not one
uint32_t ipv4_bits(const std::string &ip);
std::string ipv4_text(uint32_t bits);

// multicast on the interface with address if_ip: a socket receiving what is sent to group:port
// (bound to the group, joined); sending to a group from a socket (udp_send), with the interface, the
// TTL and whether it is looped back to this host's own sockets
int multicast_rx(const std::string &group, int port, const std::string &if_ip);
void multicast_setup(int fd, const std::string &if_ip, int ttl, bool loop);
