// A device's network (docs/system.md): the protocol's NodeNetwork for the one endpoint the process hosts (a node's
// process: its node; a requester's: itself), a UDP socket at its own address, on the loop's thread (loop.h). What comes is
// handed on in the order it came, in the device's turns of its core, charged from when it came, with the endpoint it
// came from: a node's by its address, the plan's; a requester's by the datagram's sender, whose address is learnt from
// it (a node sends a requester nothing before it heard from it). What the protocol sends goes as the device's core has
// sent it.
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "protocol/io/network.h"
#include "runtime/device.h"
#include "runtime/loop.h"
#include "runtime/net.h"
#include "runtime/run_plan.h"

namespace runtime {

class Endpoint {
public:
	// the datagrams the socket gives a pass, at most: a choice, so that a busy socket keeps neither the loop's timers nor
	// the device's other work waiting
	static constexpr int datagram_budget = 256;
	// a datagram whose core's work ends within this goes at once; one that ends later is held until this before then:
	// a choice, a timer for each datagram would cost the loop more than the core's time it is early by
	static constexpr uint64_t release_early = 500000;

	struct At {	// the endpoint it hosts: its id (protocol/base/layout.h) and address
		int id;
		std::string ip;
		int port;
	};
	// the endpoint `at` of a plan's run, on device dev, its socket bound with buffers bufs (planning::UdpBuffers: the device's
	// limits checked)
	Endpoint(const RunPlan &p, At at, Loop &loop, HostDevice &dev, const planning::UdpBuffers &bufs);
	~Endpoint();
	Endpoint(const Endpoint &) = delete;
	Endpoint &operator=(const Endpoint &) = delete;

	protocol::NodeNetwork &way_out();
	// Reading begins: what comes is deliver(the endpoint it came from, its bytes) in the device's turn of its core
	void start(std::function<void(int, std::vector<char> &&)> deliver);

	// datagrams in and out, lost going out (of them, for want of room in the send buffer), their bytes in and out; and
	// datagrams that came from no endpoint it knows. Each named once, in ENDPOINT_COUNTS; each() gives every one with its name
#define ENDPOINT_COUNTS(X) X(in_udp) X(in_bytes) X(out_udp) X(out_bytes) X(lost) X(lost_at_buffer) X(in_unknown)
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
	const Counts &counts() const;
	std::string counts_line() const;	// its counts line (log.h)
	size_t held_out_bytes() const;		// datagrams held to go later (out)

private:
	struct Port;
	bool where(int to, sockaddr_in &a) const;
	int sender(const std::vector<char> &d, const sockaddr_in &a);
	LoopTask datagrams();
	void out(const sockaddr_in &to, std::vector<char> &&d);
	void release();
	void unsent(int err);

	const RunPlan &plan;
	const uint32_t group;	// the group's identity (protocol/transport/datagram.h)
	Loop &loop;
	HostDevice &device;
	std::unique_ptr<Port> port;
	std::function<void(int, std::vector<char> &&)> deliver;
	std::vector<sockaddr_in> plan_at;		// the nodes' UDP addresses (the plan's), by id: resolved once (sin_family 0: not an address)
	std::map<uint64_t, int> at_of;			// ... and the endpoint at each address: the nodes', and the requesters' learnt
	std::map<int, sockaddr_in> learned;		// the requesters' addresses, by id (sender)
	LoopTasks tasks;				// last: its coroutines are destroyed before what they use
};

}	// namespace runtime
