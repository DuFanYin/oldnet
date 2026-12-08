// Moving messages (wire.h) between nodes: TCP connections, each written by a sender thread of its
// own, so that a node's compute never waits on a slow write and nodes in a ring cannot block each
// other by all writing at once; UDP datagrams (heartbeats, multicast partial sums); probes.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "swarm/net/trace.h"
#include "swarm/net/wire.h"

uint64_t now_ns();		// CLOCK_MONOTONIC, ns: the clock of every node of the host (and of trace.h)

int listen_on(const std::string &ip, int port);
int accept_one(int lfd);
int connect_to(const std::string &ip, int port, int timeout_ms, bool must = true);	// retries until the peer
											// listens; -1 after timeout_ms unless must
bool read_msg(int fd, Msg &m);						// false on a clean end of stream

// UDP multicast on the interface with address if_ip: a socket that receives what is sent to
// group:port (joined, bound to the group), and one that sends to it (connected; not looped back)
constexpr size_t MAX_DATAGRAM = 65000;		// header and data of one multicast message, at most
int multicast_rx(const std::string &group, int port, const std::string &if_ip, bool join = true);
void multicast_join(int fd, const std::string &group, const std::string &if_ip);	// a socket made with join false
void multicast_leave(int fd, const std::string &group, const std::string &if_ip);
int multicast_tx(const std::string &group, int port, const std::string &if_ip);
bool read_datagram(int fd, Msg &m);		// one whole message; false if it is not one

// UDP: a socket bound to ip:port (heartbeats come to a node's own address and port), one to send
// from, and a message (header and data, one datagram) to ip:port; a datagram lost is lost
int udp_bind(const std::string &ip, int port);
int udp_socket();
void udp_send(int fd, const std::string &ip, int port, const Msg &m);

// Probe nodes at once (addrs: ip, port): connect, send hello, wait for one message back, all within
// timeout_ms; the answers by index (a header with type 0: no answer). need > 0: done as soon as
// that many answers have flags 1 (a vote's majority: the others are not waited for)
std::vector<Msg> probe_many(const std::vector<std::pair<std::string, int>> &addrs, const Msg &hello, int timeout_ms,
			    int need = 0);

// ---------------------------------------------------------------- sender

struct Sender {
	int fd = -1;
	std::atomic<bool> dead{ false };	// a write failed (the peer is gone), or it never connected:
						// the rest is dropped
	std::atomic<uint64_t> dead_at{ 0 };	// when
	Trace *trace = nullptr;
	double pad = 0;		// emulating a slower CPU: wait this many times the CPU the last write took
				// before each write (the design notes)
	bool lossy = false;	// a datagram socket: a write that fails drops the message (counted), as the
				// network may (multicast partial results, asked for again over TCP), not the node.
				// A stream whose write fails is dead (its peer is gone)
	uint64_t dropped = 0;

	void start(int fd, Trace *trace);
	// as start, the connection to ip:port made by the sender thread itself (within timeout_ms):
	// the caller never waits for a connect; messages queued meanwhile go once it is made
	void start_to(const std::string &ip, int port, int timeout_ms, Trace *trace);
	void send(Msg &&m);		// queue it; the thread writes it whole
	void stop();			// write what is queued, then end the thread and close
	~Sender() { stop(); }

private:
	std::mutex mu;
	std::condition_variable cv;
	std::deque<Msg> q;
	bool stopping = false;
	std::thread th;
	std::string ip;		// start_to's peer
	int port = 0, timeout_ms = 0;
	uint64_t last_cost = 0;	// CPU ns of the last write
	void loop();
};
