// What the protocol asks of the network, and what comes of it into a node. The simulation (simulator/) gives every node a
// made-up one, the runtime (runtime/) a real one.
#pragma once
#include <string>
#include <vector>

namespace protocol {

// What the protocol asks of the network: datagrams (UDP), each its bytes; they may be lost, doubled, late. The endpoints
// are the nodes (0 .. N - 1) and the requesters (Layout::is_requester).
struct NodeNetwork {
	virtual ~NodeNetwork() = default;
	virtual void send(int to, std::vector<char> &&bytes) = 0;
	virtual void log(const std::string &line) = 0;
};

// a datagram came: one of a node's inputs (Node::input)
struct Arrived {
	int from = -1;
	std::vector<char> bytes;	// a datagram's
};

}	// namespace protocol
