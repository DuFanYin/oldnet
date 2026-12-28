// The network's facts: the smallest datagram that every path carries, a node's link, the delay between two nodes, and
// the datagrams lost.
#pragma once

#include "device/core.h"

namespace device {

// IPv6's smallest MTU, which every path carries, and the IPv6 and UDP headers, larger than IPv4's: so a node never
// takes its link for faster than it is.
constexpr int min_mtu = 1280, ip_udp_header_bytes = 40 + 8;

// The network, the same for every node.
struct NetworkSpec {
	double up_mbit = 20, down_mbit = 100;  // Mbit/s, the link's way up (what it sends) and down
	double delay_ms = 20;                  // from one node to any other, one way
	double jitter_ms = 2;                  // a datagram takes from 0 to twice this longer, at random
	double loss = 0.001;                   // the share of the datagrams lost, at random
	CoreCosts core;  // what the core spends taking in a datagram and sending one (0: not charged)
	// Of the datagram that takes the longest.
	double one_way_delay_ms() const { return delay_ms + 2 * jitter_ms; }
};

}  // namespace device
