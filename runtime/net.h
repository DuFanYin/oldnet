// Moving messages (wire.h) between processes: TCP connections, each written by a sender thread of
// its own, so that no other thread ever waits on a connect or a slow write; UDP datagrams, to one
// address or to a multicast group.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "protocol/wire.h"

uint64_t now_ns();		// CLOCK_MONOTONIC, ns

constexpr size_t MAX_DATAGRAM = 65000;		// header and data of one datagram, at most
constexpr int TCP_TIMEOUT_MS = 20000;		// a connection whose data is not acknowledged this long
						// is closed (TCP_USER_TIMEOUT; the simulation's tcp_timeout_s)

int listen_on(const std::string &ip, int port);
int accept_one(int lfd);				// -1 if none could be taken
int connect_to(const std::string &ip, int port, int timeout_ms);	// retries until the peer listens; -1
								// after timeout_ms
bool read_msg(int fd, Msg &m);				// false at the end of the stream, on an error, or on
							// something that is not a message of this version

// UDP: a socket bound to ip:port; one datagram (header and data) to ip:port, lost if it cannot go
// now; one received, with the address it came from
int udp_bind(const std::string &ip, int port);
void udp_send(int fd, const std::string &ip, int port, const Msg &m);
bool udp_recv(int fd, Msg &m, std::string &ip, int &port);

// multicast on the interface with address if_ip: a socket receiving what is sent to group:port
// (bound to the group, joined); sending to a group from a socket (udp_send), with the interface, the
// TTL and whether it is looped back to this host's own sockets
int multicast_rx(const std::string &group, int port, const std::string &if_ip);
void multicast_setup(int fd, const std::string &if_ip, int ttl, bool loop);

// A connection to one peer, made and written by a thread of its own. A message is dropped when the
// connection could not be made or broke (the peer gone, or TCP_TIMEOUT_MS without an
// acknowledgement), and when more than `cap` bytes wait to be written: whoever needs it asks again.
// The thread may outlive its Sender (it may be blocked in a write): what it uses is shared.
struct Sender {
	explicit Sender(size_t cap = 64u << 20);
	~Sender();
	void start_to(const std::string &ip, int port, int timeout_ms);
	void send(Msg &&m);		// queue it; the thread writes it whole
	bool dead() const { return s->dead; }	// never connected, or a write failed: the rest is dropped
	uint64_t dead_at() const { return s->dead_at; }
	uint64_t dropped() const { return s->dropped; }

private:
	struct Shared {
		std::mutex mu;
		std::condition_variable cv;
		std::deque<Msg> q;
		size_t bytes = 0, cap = 0;
		bool stopping = false;
		std::atomic<bool> dead{ false };
		std::atomic<uint64_t> dead_at{ 0 }, dropped{ 0 };
	};
	std::shared_ptr<Shared> s;
};
