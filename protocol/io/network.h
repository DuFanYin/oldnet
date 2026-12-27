// What the protocol asks of the network, and a datagram's arrival as a node's input. The simulator gives every node a
// made-up network, the runtime a real one.
#pragma once
#include <string>
#include <vector>

namespace protocol {

// Datagrams (UDP): each may be lost, duplicated or late. The endpoints are the nodes (0 .. N - 1) and the requesters
// (Layout::is_requester).
struct NodeNetwork {
	virtual ~NodeNetwork() = default;
	virtual void send(int to, std::vector<char> &&bytes) = 0;
	virtual void log(const std::string &line) = 0;
};

// A datagram arrived: one of a node's inputs.
struct Arrived {
	int from = -1;
	std::vector<char> bytes;
};

}	// namespace protocol
