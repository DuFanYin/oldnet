// A device's network (docs/system.md): the protocol's NodeNetwork for each endpoint the process hosts (a node's process:
// its node and its coordinator endpoint; a requester's: itself), each a UDP socket at its own address, all on the loop's
// thread (loop.h). What comes is handed on in the order it came, in the device's turns of its core, charged from when it
// came; what the protocol's link up lets go (protocol/link.h) goes as the device's core has sent it. A message to the
// other endpoint of the device is handed over in the process, in the loop's next pass, in its turn of the core.
#pragma once
#include <netinet/in.h>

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
#include "runtime/net.h"
#include "runtime/run_plan.h"

namespace runtime {

class Endpoint {
public:
	// the datagrams a socket gives a pass, at most: a choice, so that a busy socket keeps neither the loop's timers nor
	// the device's other socket waiting
	static constexpr int datagram_budget = 256;
	// a datagram whose core's work ends within this goes at once; one that ends later is held until this before then:
	// a choice, a timer for each datagram would cost the loop more than the core's time it is early by
	static constexpr uint64_t release_early = 500000;

	struct At {	// an endpoint it hosts: its id (protocol/layout.h) and address
		int id;
		std::string ip;
		int port;
	};
	// the endpoints `at` of a plan's run, on device dev, their sockets bound with buffers bufs (UdpBuffers: the device's
	// limits checked)
	Endpoint(const RunPlan &p, std::vector<At> at, Loop &loop, HostDevice &dev, const UdpBuffers &bufs);
	~Endpoint();
	Endpoint(const Endpoint &) = delete;
	Endpoint &operator=(const Endpoint &) = delete;

	protocol::NodeNetwork &way_out(int id);	// endpoint id's (one it hosts)
	// Reading begins: what comes to endpoint e is deliver(e, the message) in the device's turn of its core; wake() at
	// the times the protocol asks (NodeNetwork::wake_at), in the device's turn too
	void start(std::function<void(int, protocol::Msg &&)> deliver, std::function<void()> wake);

	// each endpoint's datagrams in and out, lost going out (of them, for want of room in the send buffer), bytes in and
	// out (header and data). Each named once, in ENDPOINT_COUNTS; each() gives every one with its name
#define ENDPOINT_COUNTS(X) X(in_udp) X(in_bytes) X(out_udp) X(out_bytes) X(lost) X(lost_at_buffer)
	struct Counts {
#define X(n) uint64_t n = 0;
		ENDPOINT_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n);
			ENDPOINT_COUNTS(X)
#undef X
		}
	};
	const Counts &counts(int id) const;
	std::string counts_line(int id) const;	// its counts line (log.h)
	size_t held_out_bytes() const;		// datagrams held to go later (out)

private:
	struct Port;
	Port &port(int id) const;
	Port *on_device(int to) const;		// the port of endpoint `to` if the device hosts it
	bool where(int to, sockaddr_in &a) const;
	void carry(protocol::Msg &m) const;
	void learn(const protocol::Msg &m, const sockaddr_in *from);
	LoopTask datagrams(Port &p);
	void hand(Port &p, protocol::Msg &&m, uint64_t at);
	void out(Port &p, const sockaddr_in &to, const protocol::MsgHeader &h, const char *data, size_t bytes);
	void release(Port &p);
	void unsent(Port &p, int err);

	const RunPlan &plan;
	Loop &loop;
	HostDevice &device;
	std::vector<std::unique_ptr<Port>> ports;
	std::function<void(int, protocol::Msg &&)> deliver;
	std::function<void()> wake;
	std::map<int, std::pair<std::string, int>> learned;	// requesters' addresses, by id (learn)
	// the nodes' and their coordinator endpoints' UDP addresses (the plan's), by id: resolved once (sin_family 0: not an
	// address)
	std::vector<sockaddr_in> plan_at;
	LoopTasks tasks;				// last: its coroutines are destroyed before what they use
};

}	// namespace runtime
