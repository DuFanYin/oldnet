// The network of the one endpoint that the process hosts (a node, or a requester): a UDP socket at its own address, on
// the loop's thread. It is the protocol's NodeNetwork, and it hands on what comes, in the order it came.
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "protocol/io/network.h"
#include "runtime/event_gate.h"
#include "runtime/loop.h"
#include "runtime/net.h"
#include "runtime/run_plan.h"

namespace runtime {

class Endpoint final : public protocol::NodeNetwork {
public:
	// the datagrams the socket gives a pass, at most: a choice, so that a busy socket keeps neither the loop's
	// timers nor the process's other events waiting
	static constexpr int datagram_budget = 256;

	struct At {  // the endpoint it hosts: its id (protocol/base/layout.h) and address
		int id;
		std::string ip;
		int port;
	};
	// the endpoint `at` of a plan's run, its socket bound with buffers bufs (planning::UdpBuffers: the device's
	// limits checked). What comes goes through the gate.
	Endpoint(const RunPlan &p, At at, Loop &loop, EventGate &gate, const planning::UdpBuffers &bufs);
	~Endpoint() override;
	Endpoint(const Endpoint &) = delete;
	Endpoint &operator=(const Endpoint &) = delete;

	// Lost, and counted so: a datagram to itself, one larger than the protocol's, one to a requester it has not
	// heard from (it knows no address of it), and one that the kernel does not take now.
	void send(int to, std::vector<char> &&bytes) override;
	// Reading begins. Each datagram is an event at the gate: deliver(the endpoint it came from, its bytes). A node
	// is known by its address, the plan's. A requester is the datagram's sender, and its address is learnt from
	// each of its datagrams (a node sends a requester nothing before it heard from it).
	void start(std::function<void(int, std::vector<char> &&)> deliver);

	// datagrams in and out, lost going out (of them, for want of room in the send buffer), their bytes in and out;
	// and datagrams that came from no endpoint it knows. Each named once, in ENDPOINT_COUNTS; each() gives every
	// one with its name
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
	const Counts &counts() const { return counts_; }
	std::string counts_line() const;  // its counts line (common/line.h)

private:
	bool where(int to, sockaddr_in &a) const;
	int sender(const std::vector<char> &bytes, const sockaddr_in &a);
	LoopTask datagrams();

	const RunPlan &plan;
	const int id;
	const uint32_t group;  // the group's identity (protocol/transport/datagram.h)
	Loop &loop;
	EventGate &gate;
	int fd = -1;
	Counts counts_;
	std::function<void(int, std::vector<char> &&)> deliver;
	std::vector<sockaddr_in>
		plan_at;  // the nodes' UDP addresses (the plan's), by id: resolved once (sin_family 0: not an address)
	std::map<uint64_t, int> node_at;  // ... and the node at each
	std::map<int, sockaddr_in>
		learned;  // the requesters' addresses, by id: where each was last heard from (sender)
	LoopTasks tasks;  // last: its coroutines are destroyed before what they use
};

}  // namespace runtime
