// The network's facts: the smallest datagram that every path carries, a node's link, the delay between two nodes, the
// datagrams lost, and what a node's core spends on a datagram.
#pragma once

#include "device/core.h"

namespace device {

// The smallest MTU that every path carries is IPv6's. The IP and UDP headers are IPv6's too, which are the larger: so
// what a node reckons is never faster than its link.
constexpr int min_mtu = 1280, ip_udp_header_bytes = 40 + 8;

// The network is the same for every node. A run's plan says it. The simulated network and the emulator take it as it
// is.
struct NetworkSpec {
	double up_mbit = 20, down_mbit = 100;  // Mbit/s, the link's way up (what it sends) and down
	double delay_ms = 20;                  // from one node to any other, one way
	double jitter_ms = 2;  // a datagram takes this much longer on average: from 0 to twice it, at random
	double loss = 0.001;   // of the datagrams, lost at random
	CoreCosts core;        // what the core spends taking in a datagram and sending one (0: not charged)
	// a datagram's way at its longest: the delay and the jitter's span
	double one_way_delay_ms() const { return delay_ms + 2 * jitter_ms; }
};

}  // namespace device
