// A process's network (the protocol's Net): the node or client `id` of a plan, listening for TCP and UDP on its
// port. All of it on the loop's thread (loop.h): what reads and writes its sockets are coroutines.
//
// - send: reliable and in order per peer while the connection holds: one outgoing TCP connection a peer, which
//   goes as the simulation's (World::Conn; the times and conn_send in protocol/wire.h): made on the first message
//   to the peer (a refusal tried again every CONNECT_RETRY_S, given up after CONNECT_S: what it was given is
//   lost); written as fast as the socket takes it; reset when a write fails or the peer closes it (its process
//   gone): what it held is lost, and the next message to the peer too; then for CONNECT_S every message to the
//   peer is lost, and the one after makes a new connection. Whoever needs a message asks again (R3, R4).
// - What waits to be written, to all peers together, is at most OUT_BUDGET bytes, beyond one message a peer:
//   a message that does not fit is lost (R1).
// - What comes in is handled as it is read, a message at a time: there is no queue between the sockets and
//   the protocol, so a process that falls behind reads less and TCP holds its senders back (R1). A
//   connection's reader takes at most READ_BUDGET bytes a pass of the loop, then gives the others their turn.
// - datagram: UDP from this process's own port; one too large for a datagram goes by TCP.
// - multicast: to the stage this node is on (join_group), looped back to the host's other processes when the
//   plan says so; the copy of its own that comes back is dropped. One too large for a datagram is lost (the
//   protocol sends a value larger than a datagram in pieces of one: protocol/pieces.h).
// - A client (id >= N) is not in the plan: its address is learnt from its datagrams, and from a message a node
//   passes on from it (K_RELAY), which carries where that node learnt the client is (carry, learn; relay.h,
//   relayed_from). So a node the client cannot reach can still send it what it pushes.
// - log: the process's log (log.h), from any thread.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <string>

#include "protocol/io.h"
#include "runtime/loop.h"
#include "runtime/plan.h"

struct Endpoint : Net {
	static constexpr size_t OUT_BUDGET = 16u << 20;
	static constexpr size_t READ_BUDGET = 256u << 10;
	static constexpr int DATAGRAM_BUDGET = 256;	// datagrams a socket gives a pass, at most

	Endpoint(const Plan &p, int id, const std::string &ip, int port, Loop &loop, std::function<void(Msg &&)> deliver);
	~Endpoint() override;
	void start();			// listening, reading
	void join_group(int g);		// the stage whose multicast this node takes part in (-1: none)

	void send(int to, Msg &&m) override;
	void datagram(int to, Msg &&m) override;
	void multicast(Msg &&m) override;
	void log(const std::string &line) override;

	// messages by way: TCP, datagrams, multicast; in, out, and lost going out; bytes in and out (header and
	// data: what a multicast sends once)
	struct Counts {
		uint64_t in_tcp = 0, in_udp = 0, in_mc = 0, out_tcp = 0, out_udp = 0, out_mc = 0, lost = 0, in_bytes = 0,
			 out_bytes = 0;
	} counts;
	std::string counts_line() const;
	size_t connections_out() const;		// up or being made
	size_t connections_in() const { return readers; }
	size_t queued_bytes() const { return queued; }

private:
	struct Peer {
		ConnState st = ConnState::IDLE;
		uint64_t since = 0;	// DEAD: since when
		std::deque<Msg> q;	// to be written, in order, the first maybe in part
		size_t off = 0;		// bytes of the first written
		Event more;		// a message queued
	};

	const Plan &plan;
	const int id;
	const std::string ip;
	const int port;
	Loop &loop;
	std::function<void(Msg &&)> deliver;
	int lfd = -1, udp = -1, mc_rx = -1, stage = -1;
	uint32_t mc_gen = 0;			// the multicast socket's: its reader ends when it changes
	std::map<int, Peer> peers;		// by peer
	size_t queued = 0;			// bytes in the peers' queues
	size_t readers = 0;
	uint64_t full_logged = 0;
	std::map<int, std::pair<std::string, int>> learned;	// clients' addresses, by id (learn)
	Tasks tasks;				// last: its coroutines are destroyed before what they use

	bool where(int to, std::string &ip_, int &port_) const;
	void carry(Msg &m) const;
	void learn(const Msg &m, const std::string *from_ip, int from_port);
	void self(Msg &&m);
	void enqueue(Peer &p, Msg &&m);
	void lose(Peer &p);
	bool write_some(Peer &p, int fd);
	Task sender(int to, std::string ip_, int port_);
	Task acceptor();
	Task reader(int fd);
	Task datagrams(int fd, bool mc, uint32_t gen);
};
