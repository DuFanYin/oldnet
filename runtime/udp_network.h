// The network of the one endpoint that the process hosts, a node or a requester: a UDP socket at its own address, on
// the loop's thread. It is the protocol's NodeNetwork, and it hands on what comes, in the order it came.
#pragma once
#include <netinet/in.h>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/io/network.h"
#include "runtime/input_gate.h"
#include "runtime/loop.h"
#include "runtime/run_plan.h"
#include "runtime/udp_socket.h"

namespace runtime {

class UdpNetwork final : public protocol::NodeNetwork {
public:
	// The most datagrams read in one pass of the loop. A choice: a busy socket then keeps neither the loop's calls
	// nor the process's other events waiting.
	static constexpr int max_reads_per_pass = 256;

	// Endpoint `id` of the plan's run, at its own address. What comes goes through the gate.
	UdpNetwork(const RunPlan &plan, int id, const EndpointAddress &own_address, Loop &loop, InputGate &gate,
		const planning::UdpBuffers &buffers);
	~UdpNetwork() override;
	UdpNetwork(const UdpNetwork &) = delete;
	UdpNetwork &operator=(const UdpNetwork &) = delete;

	// Lost, and counted so: a datagram to itself, one longer than the protocol's, one to a requester that it has
	// not heard from, whose address it does not know, and one that the kernel does not take now.
	void send(int to, std::vector<char> &&bytes) override;

	// Reading begins. Each datagram is an input at the gate: deliver(the endpoint it came from, its bytes). A node
	// is known by its address, which the plan says. A requester is whoever the datagram says sent it. Its address
	// is learnt from each of its datagrams, so a node sends a requester nothing before it has heard from it.
	void start(std::function<void(int, std::vector<char> &&)> deliver);

	// Datagrams in and out, with their bytes. lost: those that did not go out. lost_at_buffer: those of them that
	// found no room to go. in_unknown: those that came from no endpoint it knows. Each is named once, here, and
	// each() gives every one with its name.
#define UDP_NETWORK_COUNTS(X) X(in_udp) X(in_bytes) X(out_udp) X(out_bytes) X(lost) X(lost_at_buffer) X(in_unknown)
	struct Counts {
#define X(n) uint64_t n = 0;
		UDP_NETWORK_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n);
			UDP_NETWORK_COUNTS(X)
#undef X
		}
	};
	const Counts &counts() const { return counts_; }
	std::string counts_line() const;  // its counts line (common/line.h)

private:
	std::optional<sockaddr_in> find_address(int endpoint) const;
	std::optional<int> identify_sender(const ReceivedDatagram &datagram);
	void read_datagrams();
	void receive(ReceivedDatagram &&datagram);

	const protocol::Layout &layout_;
	const int id_;
	const uint32_t group_id_;
	Loop &loop_;
	InputGate &gate_;
	int socket_ = -1;
	Counts counts_;
	std::function<void(int, std::vector<char> &&)> deliver_;
	// By node, from the plan. Nothing: what the plan says is no IPv4 address.
	std::vector<std::optional<sockaddr_in>> node_addresses_;
	std::map<uint64_t, int> node_by_address_;
	std::map<int, sockaddr_in> requester_addresses_;  // where each requester was last heard from
};

}  // namespace runtime
