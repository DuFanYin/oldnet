// A process's network (the protocol's NodeNetwork): the endpoint `id` of a plan (a node, the client endpoint of a node's
// device, or a requester: layout/layout.h), listening for TCP and UDP on its port. All of it on the loop's thread
// (loop.h): what reads and writes its sockets are coroutines. A node's process has two, its node's and its device's
// client endpoint's (sibling): one core, one link up.
//
// - send: reliable and in order per peer while the connection holds: one outgoing TCP connection a peer, which
//   goes as the simulation's (FakeNetwork::FakeConn; the times and conn_send in protocol/wire.h): made on the first message
//   to the peer (a refusal tried again every CONNECT_RETRY_S, given up after CONNECT_S: what it was given is
//   lost); written as fast as the socket takes it; reset when a write fails or the peer closes it (its process
//   gone): what it held is lost, and the next message to the peer too; then for CONNECT_S every message to the
//   peer is lost, and the one after makes a new connection. Whoever needs a message asks again (Keep, Pull).
// - What waits to be written, to all peers together, is at most OUT_BUDGET bytes, beyond one message of at most
//   OUT_SMALL bytes a peer with nothing waiting (a question or an answer still goes when values fill it), and
//   any one message when nothing waits: a message that does not fit is lost.
// - A node has at most CONN_MAX connections each way. One more to make ends the one out that has been idle longest
//   (nothing waiting: nothing is lost; the next message to its peer makes a new one), or the message is lost
//   if every one is busy (lost_at_cap). One more that comes in waits in the listening socket's backlog (TCP holds its sender
//   back) while the one in that has been idle longest between messages is asked to end (ASK_END, written on
//   it the other way): its peer writes whole the message it has begun, ends the connection, and sends what it
//   has left on a new one. Nothing is lost, and the peer takes it as a sign of nothing: a connection its peer
//   ends without asking is what says the peer's process is gone (RESET, then messages lost for CONNECT_S, as
//   in the simulation's FakeNetwork::FakeConn). One asked that is not ended within CONNECT_S (its peer stopped) is ended.
// - What comes in is handled as it is read, a message at a time: there is no queue between the sockets and
//   the protocol, so a process that falls behind reads less and TCP holds its senders back. A connection's reader takes
//   at most READ_BUDGET bytes a pass of the loop, then gives the others their turn.
//   The messages being read hold at most IN_BUDGET bytes, or any one when no other is: a reader whose next
//   message does not fit waits, and TCP holds its sender back.
// What all of it holds at most is layout/node_budget.h's network_bound.
// - datagram: UDP from this process's own port; one too large for a datagram goes by TCP.
// - multicast: to a stage's group (that of the stage this node is on, which it takes part in: join_group; the last
//   stage's, the head's partial sums; another stage's, the head's input), looped back to the host's other
//   processes when the plan says so; the copy of its own that comes back is dropped. One too large for a datagram is lost (the
//   protocol sends a value larger than a datagram in pieces of one: protocol/pieces.h). What comes to the UDP socket
//   and to the multicast's is handed as one queue, in the order it came (the kernel's stamps): a node's datagrams
//   to another keep the order they were sent in, as the protocol takes them (datagrams).
// - The nodes' and their client endpoints' addresses are the plan's (plan_address). A requester (2N on) is not in the
//   plan: its address is learnt from its datagrams, and from a message a node passes on from it (K_RELAY), which
//   carries where that node learnt the requester is (carry, learn; relay.h, relayed_from). So a node the requester
//   cannot reach can still answer it.
// - What goes to the device's other endpoint (sibling) is handed over in the process, as what goes to itself: the
//   device's two endpoints are one process, as the simulation hands it back (simulator/world/fake_network.h).
// - A node's core (core, node_core.h; a requester has none; a node's two endpoints share it): a message is read only once the core is free (the next
//   stays in its socket, or a message read whole from a connection waits), and charged from when it came (a datagram:
//   the kernel's stamp, stamp_arrivals) or from when the core was free, if later; a datagram sent is charged and
//   leaves once the core has sent it (out: RELEASE_EARLY early at most; what goes later is copied and held in order;
//   one that leaves after that is late), a message over a connection is charged as it is queued.
// - Its link up, where the network gives it no rate of its own (the plan's pace_link: a run on one host with no
//   emulated links, the loopback): what it sends goes on the link one message after another at the link's rate
//   (link_mbit), from when it is ready (the core has sent it, or now), as the device's port and the simulation's link
//   (FakeNetwork::up_free) take it, and is given the kernel as it goes on (to_link; the device's two endpoints share the
//   link: link_free): a datagram held as one the core has
//   not sent yet is, a message over a connection queued at once and written then. The datagrams waiting for the link or
//   on it have the room of the UDP socket's send buffer, as the device's kernel counts it (net.h, DATAGRAM_CHARGE
//   each); one more is lost there, as the kernel would lose it. Where the network gives the link its rate (the
//   emulator's tc netem), the kernel does both, and a datagram it does not take is counted so too (lost_at_buffer).
//   Its link down is not paced here: the protocol reckons its link up (protocol/link.h, Uplink), and measures the
//   trips to its link down (Downlink), so nothing it reckons is belied by a link down faster than the device's.
// - log: the process's log (log.h), from any thread.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "protocol/io.h"
#include "runtime/loop.h"
#include "runtime/node_core.h"
#include "runtime/run_plan.h"

namespace runtime {

struct Endpoint : protocol::NodeNetwork {
	static constexpr size_t OUT_BUDGET = 4u << 20, OUT_SMALL = 16u << 10;
	static constexpr size_t IN_BUDGET = 2u << 20;
	static constexpr size_t READ_BUDGET = 256u << 10;
	static constexpr size_t STAGE = 16u << 10;	// a reader's buffer: small messages, many a read
	static constexpr int DATAGRAM_BUDGET = 256;	// datagrams the UDP sockets give a pass, at most
	static constexpr unsigned char ASK_END = 0xe5;	// on a connection in, to its peer: end it (CONN_MAX)
	// A node's connections each way, at most, whatever the network's size. TCP carries a message too large for a
	// datagram that does not go in pieces, what goes to a client whole, and what a node passes on across a one-way
	// fault and the answers through it (relay.cpp); between nodes values, checkpoints and states go in pieces, as
	// datagrams. A run of 512 nodes (store 5) held at most 12 connections out and 5 in. A client's are not capped.
	static constexpr size_t CONN_MAX = 32;
	// a datagram whose core's work ends within this goes at once; one that ends later is held until this before
	// then (a timer a datagram would cost the loop more than the core's time it is early by)
	static constexpr uint64_t RELEASE_EARLY = 500000;

	Endpoint(const RunPlan &p, int id, const std::string &ip, int port, Loop &loop, std::function<void(protocol::Msg &&)> deliver);
	~Endpoint() override;
	NodeCore *core = nullptr;	// a node's device's, set before start (none: nothing charged, nothing waits)
	// the UDP sockets' buffers (net.h): a node's are its budget's (layout/node_budget.h), set before start; until then
	// those of datagrams alone (a requester's, a client endpoint's)
	UdpBuffers bufs;
	// its device's other endpoint, set before start (a node's and its client endpoint's, each the other's)
	Endpoint *sibling = nullptr;
	// pacing the link up (pace_link): when all sent so far will have left it; the device's endpoints share it (set
	// before start)
	std::shared_ptr<uint64_t> link_free = std::make_shared<uint64_t>(0);
	void start();			// listening, reading
	void join_group(int g);		// the stage whose multicast this node takes part in (-1: none)

	void send(int to, protocol::Msg &&m) override;
	void datagram(int to, protocol::Msg &&m) override;
	void multicast(protocol::Msg &&m, int g) override;
	// a value's datagrams (PieceRun): as datagram and multicast send them, read in place
	void pieces_to(int to, const protocol::PieceRun &r) override;
	void pieces_multicast(const protocol::PieceRun &r, int g) override;
	void wake_at(uint64_t t) override;	// on_wake, at t (a node: Node::woken)
	void log(const std::string &line) override;
	std::function<void()> on_wake;

	// messages by way: TCP, datagrams, multicast; in, out, and lost going out (of them, at CONN_MAX with every
	// connection busy; datagrams with no room in the send buffer); bytes in and out (header and
	// data: what a multicast sends once); pacing the link up (pace_link), the messages that waited for it, and the
	// longest wait, ns. Each named once, in ENDPOINT_COUNTS; each() gives every one with its name
#define ENDPOINT_COUNTS(X) \
	X(in_tcp) X(in_udp) X(in_mc) X(in_bytes) X(out_tcp) X(out_udp) X(out_mc) X(out_bytes) X(lost) X(lost_at_cap) \
	X(lost_at_buffer) X(link_held) X(link_wait_most_ns)
	struct EndpointCounts {
#define X(n) uint64_t n = 0;
		ENDPOINT_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n);
			ENDPOINT_COUNTS(X)
#undef X
		}
	} counts;
	std::string counts_line() const;	// its counts line (log.h): the counts, the connections now
	size_t connections_out() const;		// up or being made
	size_t connections_in() const { return reading.size(); }	// those asked to end too
	size_t queued_bytes() const { return queued; }
	size_t held_out_bytes() const { return held_bytes; }	// datagrams held to go later (out)

private:
	struct Conn {
		protocol::ConnState st = protocol::ConnState::IDLE;
		uint64_t since = 0;	// DEAD: since when
		std::deque<protocol::Msg> q;	// to be written, in order, the first maybe in part
		std::deque<uint64_t> go;	// pacing the link up: when each of q goes on it, written from then (0: at once)
		size_t off = 0;		// bytes of the first written
		LoopEvent more;		// a message queued, or end (idle)
		uint64_t used = 0;	// when a message was last queued
		bool end = false;	// UP and idle: to end, to make room for another (CONN_MAX)
	};
	struct ConnReader {
		uint64_t last = 0;	// when its last message was read whole (or it began)
		bool mid = false;	// a message read in part
		bool waiting = false;	// for IN_BUDGET's room
		bool asked = false;	// asked to end, to make room for another (CONN_MAX)
		uint64_t end_by = 0;	// then: ended by this time if its peer has not ended it
		LoopEvent room;
	};

	const RunPlan &plan;
	const int id;
	const std::string ip;
	const int port;
	Loop &loop;
	std::function<void(protocol::Msg &&)> deliver;
	int lfd = -1, udp = -1, mc_rx = -1, stage = -1;
	uint32_t mc_gen = 0;			// the multicast socket's: what its reader holds of it is lost when it changes
	LoopEvent group_joined;			// the datagrams' reader told of another multicast socket (join_group)
	std::map<int, Conn> conns;		// by peer
	size_t queued = 0;			// bytes in the peers' queues
	std::map<int, ConnReader> reading;		// the connections in, by socket
	size_t in_held = 0;			// bytes of the messages being read
	size_t asked_in = 0;			// readers asked to end, not gone yet
	LoopEvent slot;				// a reader gone: room for one more (the acceptor)
	uint64_t full_logged = 0;
	std::map<int, std::pair<std::string, int>> learned;	// requesters' addresses, by id (learn)
	// the nodes' and their client endpoints' UDP addresses (the plan's), by id, and the stages' multicast groups
	// (multicast_port), by stage: resolved once (sin_family 0: not an address)
	std::vector<sockaddr_in> plan_at, group_at;
	// pacing the link up (pace_link): when each datagram in the send buffer (waiting for the link or on it) leaves it,
	// in order
	std::deque<uint64_t> in_buffer;
	// datagrams not to go yet (out), in order: until the core has sent them and, pacing the link, until they go on it;
	// when, where to, the header and the data
	struct HeldOut {
		uint64_t at;
		sockaddr_in to;
		std::vector<char> bytes;
	};
	std::deque<HeldOut> held_out;
	size_t held_bytes = 0;
	bool release_set = false;		// release() is to run
	LoopTasks tasks;				// last: its coroutines are destroyed before what they use

	bool where(int to, std::string &ip_, int &port_) const;
	bool where(int to, sockaddr_in &a) const;	// for a datagram
	void carry(protocol::Msg &m) const;
	void learn(const protocol::Msg &m, const sockaddr_in *from);
	void self(protocol::Msg &&m);
	// to itself or its device's other endpoint: handed over in the process (self)
	bool local(int to) const { return to == id || (sibling && to == sibling->id); }
	void to_local(int to, protocol::Msg &&m);
	bool core_free() const { return !core || core->free(); }
	void hand(protocol::Msg &&m, uint64_t at);	// to the protocol (deliver), the core charged its in from at (0: now)
	// the one way a datagram leaves (datagram, multicast, the pieces'): the core charged its out, sent now or held
	void out(const sockaddr_in &to, const protocol::MsgHeader &h, const char *data, size_t bytes);
	void release();				// the held datagrams due, sent
	// when what is sent now, a datagram or a message over a connection of `bytes` bytes of data, is given the kernel:
	// once the core has sent it (its out charged), and, pacing the link, once the link up has taken all sent before it.
	// 0: a datagram with no room in the send buffer then, lost there
	uint64_t to_link(size_t bytes, bool datagram);
	void unsent(int err);			// a datagram the kernel did not take (udp_send's err, 0: it did): lost
	void enqueue(Conn &p, protocol::Msg &&m);
	void lose(Conn &p);
	bool write_some(Conn &p, int fd, bool begun_only = false);
	bool capped() const { return plan.lay.is_node(id); }	// CONN_MAX holds: a node, not a client endpoint or a requester
	bool make_room(int to);
	bool ask_end();
	void in_room();
	LoopTask sender(int to, std::string ip_, int port_);
	LoopTask acceptor();
	LoopTask reader(int fd);
	LoopTask datagrams();
};

}	// namespace runtime
