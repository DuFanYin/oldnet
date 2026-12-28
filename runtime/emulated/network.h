// A node's network as its small device sends on it: each datagram leaves once the device's core has sent it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#include "protocol/io/network.h"
#include "runtime/emulated/core.h"
#include "runtime/loop.h"

namespace runtime {

class EmulatedNetwork final : public protocol::NodeNetwork {
public:
	// A datagram goes on at once if the core has sent it within this from now. One of later waits until this
	// before then. A choice: a timer for each datagram would cost the loop more than the core's time it is early
	// by.
	static constexpr uint64_t release_early = 500000;

	// network: where the datagrams go on to
	EmulatedNetwork(protocol::NodeNetwork &network, EmulatedCore &core, Loop &loop)
		: network_(network),
		  core_(core),
		  loop_(loop)
	{
	}
	// Charges the core for the datagram, whether the network can send it or not. The datagrams leave in the order
	// they were sent.
	void send(int to, std::vector<char> &&bytes) override;
	size_t waiting_bytes() const { return waiting_bytes_; }

private:
	struct WaitingDatagram {
		uint64_t sent_at;  // by the core
		int to;
		std::vector<char> bytes;
	};
	void go_on(WaitingDatagram &&datagram, uint64_t now);
	void release_later();

	protocol::NodeNetwork &network_;
	EmulatedCore &core_;
	Loop &loop_;
	std::deque<WaitingDatagram> waiting_;  // if any are, a call to release them is set
	size_t waiting_bytes_ = 0;
};

}  // namespace runtime
