// A process's network (the protocol core's Net): the node or client `id` of a plan, listening for TCP
// and UDP on its port. What comes in goes to the loop, whole messages only.
//
// - send: reliable and in order per peer while the connection holds: one outgoing TCP connection a
//   peer, written by a thread of its own (net.h, Sender). A connection that could not be made or
//   broke drops what it had; the next is made on the next send a second later at the earliest
//   (meanwhile messages to that peer are dropped). Whoever needs a message asks again (R3, R4).
// - datagram: UDP from this process's own port; one too large for a datagram goes by TCP.
// - multicast: to the group this node is on (join_group), looped back to the host's other processes
//   when the plan says so; the copy of its own that comes back is dropped.
// - A client (id >= N) is not in the plan: its address is learned from its datagrams.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "swarm/core/core.h"
#include "swarm/runtime/loop.h"
#include "swarm/runtime/plan.h"

struct Endpoint : Net {
	Endpoint(const Plan &p, int id, const std::string &ip, int port, Loop &loop, std::function<void(Msg &&)> deliver);
	void start();			// listening; the receiving threads
	void join_group(int g);		// the group whose multicast this node takes part in (-1: none)

	void send(int to, Msg &&m) override;
	void datagram(int to, Msg &&m) override;
	void multicast(Msg &&m) override;
	void log(const std::string &line) override;

	uint64_t t0 = now_ns();		// the log's times are since then (or the plan's log_t0)
	// messages by way: TCP, datagrams, multicast; in, out, and dropped going out; bytes in and out
	// (header and data: what a multicast sends once)
	struct Counts {
		std::atomic<uint64_t> in_tcp{ 0 }, in_udp{ 0 }, in_mc{ 0 }, out_tcp{ 0 }, out_udp{ 0 }, out_mc{ 0 },
			lost{ 0 }, in_bytes{ 0 }, out_bytes{ 0 };
	} counts;
	std::string counts_line() const;

private:
	const Plan &plan;
	const int id;
	const std::string ip;
	const int port;
	Loop &loop;
	std::function<void(Msg &&)> deliver;
	int udp = -1, wake[2] = { -1, -1 };
	std::map<int, std::unique_ptr<Sender>> out;	// by peer (the loop's thread only)
	std::mutex mu;					// what the receiving threads share with the loop's
	std::map<int, std::pair<std::string, int>> learned;	// clients' addresses, by id
	int mc_rx = -1, group = -1;
	std::mutex log_mu;

	bool where(int to, std::string &ip_, int &port_);
	void in(Msg &&m);
	void accept_loop(int lfd);
	void read_loop(int fd);
	void udp_loop();
};
