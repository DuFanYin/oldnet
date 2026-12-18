// A process's network (the protocol's NodeNetwork): endpoint `id` of a plan (protocol/layout.h), listening for TCP and
// UDP on its port, all on the loop's thread (loop.h); an endpoint of a device (device.h), whose core and link up it shares.
// - send: one TCP connection a peer, in order while it holds; a message is lost when the connection resets or cannot be
//   made within connect_timeout_s, or when it fits neither out_budget nor conn_max. What comes in is handled as it is read.
// - datagram, multicast: UDP, handed on in the order they came; one too large for a datagram goes by TCP (multicast: lost).
// - The device's core charges each message read and sent; with pace_link, what it sends is paced at link_mbit.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "protocol/io.h"
#include "runtime/device.h"
#include "runtime/loop.h"
#include "runtime/run_plan.h"

namespace runtime {

struct Endpoint : protocol::NodeNetwork {
private:
	std::unique_ptr<HostDevice> own_device;	// a device of its own (the constructor without one)

public:
	static constexpr size_t out_budget = 4u << 20, out_small = 16u << 10;
	static constexpr size_t in_budget = 2u << 20;
	static constexpr size_t read_budget = 256u << 10;
	static constexpr size_t staging_bytes = 16u << 10;	// a reader's buffer: small messages, many a read
	static constexpr int datagram_budget = 256;	// datagrams the UDP sockets give a pass, at most
	static constexpr unsigned char ask_end_byte = 0xe5;	// on a connection in, to its peer: end it (conn_max)
	// A node's connections each way, at most, whatever the network's size (a coordinator's are not capped)
	static constexpr size_t conn_max = 32;
	// a datagram whose core's work ends within this goes at once; one that ends later is held until this before
	// then (a timer a datagram would cost the loop more than the core's time it is early by)
	static constexpr uint64_t release_early = 500000;

	// an endpoint of device; or of a device of its own that charges nothing (a requester's)
	Endpoint(const RunPlan &p, int id, const std::string &ip, int port, Loop &loop, HostDevice &device,
		 std::function<void(protocol::Msg &&)> deliver);
	Endpoint(const RunPlan &p, int id, const std::string &ip, int port, Loop &loop, std::function<void(protocol::Msg &&)> deliver);
	~Endpoint() override;
	HostDevice &device;
	// the UDP sockets' buffers (net.h): a node's are its budget's (runtime/node/budget.h), set before start; until then
	// those of datagrams alone (a requester's, a coordinator endpoint's)
	UdpBuffers bufs;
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

	// messages by way: TCP, datagrams, multicast; in, out, and lost going out (of them, at conn_max with every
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
	size_t held_out_bytes() const { return held_bytes; }	// datagrams held to go later (out)

private:
	struct Conn {
		protocol::ConnState state = protocol::ConnState::idle;
		uint64_t since = 0;	// DEAD: since when
		std::deque<protocol::Msg> q;	// to be written, in order, the first maybe in part
		std::deque<uint64_t> go;	// pacing the link up: when each of q goes on it, written from then (0: at once)
		size_t off = 0;		// bytes of the first written
		LoopEvent more;		// a message queued, or end (idle)
		uint64_t used = 0;	// when a message was last queued
		bool end = false;	// UP and idle: to end, to make room for another (conn_max)
	};
	struct ConnReader {
		uint64_t last = 0;	// when its last message was read whole (or it began)
		bool mid = false;	// a message read in part
		bool waiting = false;	// for in_budget's room
		bool asked = false;	// asked to end, to make room for another (conn_max)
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
	// the nodes' and their coordinator endpoints' UDP addresses (the plan's), by id, and the stages' multicast groups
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
	void resolve();				// plan_at, group_at
	Endpoint *on_device(int to) const;	// endpoint `to` if it is on its device (itself too): handed over in the process (self)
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
	bool capped() const { return plan.layout.is_node(id); }	// conn_max holds: a node, not a coordinator endpoint or a requester
	bool make_room(int to);
	bool ask_end();
	void in_room();
	LoopTask sender(int to, std::string ip_, int port_);
	LoopTask acceptor();
	LoopTask reader(int fd);
	LoopTask datagrams();
};

}	// namespace runtime
