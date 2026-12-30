// What the protocol asks of the network, and a datagram's arrival. The simulator has a fake network, the runtime a real
// one.
#pragma once
#include <vector>

#include "common/time.h"
#include "protocol/base/names.h"

namespace protocol {

// Sends UDP datagrams: each may be lost, duplicated or late. `to` is a node or a requester (Layout::is_requester).
struct NodeNetwork {
	virtual ~NodeNetwork() = default;
	virtual void send(int32_t to, std::vector<char> &&bytes) = 0;
};

// A datagram arrived: one of a node's inputs. sender: the endpoint that the network received it from, whatever the
// bytes name. waited: from when it reached the device until this input, what came before it being taken first.
struct DatagramInput {
	int32_t sender = no_node;
	std::vector<char> bytes;
	Duration waited = {};
};

}  // namespace protocol
