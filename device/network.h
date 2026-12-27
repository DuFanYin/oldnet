// What the network costs a node: its link's rates each way, the delay from one node to any other, the datagrams a value
// goes in, and what its core spends on each datagram; and, of these, how long an all-reduce of a stage takes its
// busiest node. One rule for the protocol, which sends an all-reduce in slices where they end it sooner, and for the
// model, which splits a weight only where the read it saves takes longer than the all-reduces it adds
// (model/costs/splits.h).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "device/core.h"

namespace device {

// The datagrams' sizes are the facts of the packets: the least MTU every path carries (IPv6's), less the IP and UDP
// headers (IPv6's, the larger: what a node reckons is never faster than its link). A value goes in pieces of
// piece_bytes, one a datagram: what the least MTU leaves beside the headers and the protocol's own, with room for what
// it tells (protocol/transport/datagram.h)
constexpr int min_mtu = 1280, ip_udp_header_bytes = 40 + 8;
constexpr size_t piece_bytes = 896;

// The network's facts, every node's alike: the run's plan says them (the device's link), the simulation's network and
// the emulator take them as they are
struct NetworkSpec {
	double up_mbit = 20, down_mbit = 100;  // Mbit/s, the link's way up (what it sends) and down
	double delay_ms = 20;                  // from one node to any other, one way
	double jitter_ms = 2;  // a datagram takes this much longer on average: from 0 to twice it, at random
	double loss = 0.001;   // of the datagrams, lost at random
	CoreCosts core;        // what the core spends taking in a datagram and sending one (0: not charged)
	// a datagram's way at its longest: the delay and the jitter's span
	double one_way_delay_ms() const { return delay_ms + 2 * jitter_ms; }
};

// A value of `bytes` bytes: its pieces (one at least), and their bytes on a link, each a datagram of the least MTU at
// most
inline size_t pieces_of(size_t bytes) { return bytes <= piece_bytes ? 1 : (bytes + piece_bytes - 1) / piece_bytes; }
inline double wire_bytes(size_t bytes)
{
	return (double)bytes + (double)pieces_of(bytes) * (double)(min_mtu - piece_bytes);
}

// The largest of P slices of `bytes` bytes that are added, whole 4-byte words each (protocol/base/reduce.h,
// slice_range)
inline size_t largest_slice(size_t bytes, int P)
{
	const size_t words = bytes / 4;
	return 4 * ((words + (size_t)P - 1) / (size_t)P);
}

// What an all-reduce of a stage of P ranks puts on a node, whole or in slices, from its first partial sum sent to its
// sum had: its link's bytes each way; the datagrams its core takes in and sends; its rounds (whole one, in slices two:
// the slices' sums after the slices). The partial sums are of `bytes` bytes, the first `own` of each its node's own
// (taken as they are), the rest added. Whole, a node sends its partial sum to the node of each other rank and takes in
// theirs; in slices (of what is added), a slice of its partial sum to each of them and its slice of the sum, its own
// bytes before it, and takes in theirs. The handoff (handoff: the next stage adds a stage's partial sums) sends each
// partial sum, or each of its slices, to each of the next stage's P nodes; in slices, the node of the next stage that
// adds a slice then sends its sum to the other P - 1: the two rounds one after the other, on two nodes' links, counted
// as one way through.
struct AllreduceLoad {
	double up = 0, down = 0;  // bytes
	double in = 0, out = 0;   // datagrams
	int rounds = 1;
};

inline AllreduceLoad allreduce_load(int P, size_t bytes, bool slices, size_t own = 0, bool handoff = false)
{
	AllreduceLoad l;
	const int to = handoff ? P : P - 1;  // the nodes a partial sum (or its slices) goes to, and comes from
	if (!slices) {
		l.up = l.down = to * wire_bytes(bytes);
		l.out = l.in = to * (double)pieces_of(bytes);
		return l;
	}
	const size_t a = largest_slice(bytes - own, P);
	l.rounds = 2;
	l.up = l.down = to * wire_bytes(a) + (P - 1) * wire_bytes(own + a);
	l.out = l.in = to * (double)pieces_of(a) + (P - 1) * (double)pieces_of(own + a);
	return l;
}

// The time an all-reduce takes: its link's busier way (each at its own rate) or its core (what it takes in and sends,
// at what each datagram costs it), whichever is the longer, as the core takes each datagram in as it comes; and a trip
// (the delay) a round
inline double allreduce_ms(
	const NetworkSpec &net, int P, size_t bytes, bool slices, size_t own = 0, bool handoff = false)
{
	const AllreduceLoad l = allreduce_load(P, bytes, slices, own, handoff);
	const double link_ms = std::max(l.up / net.up_mbit, l.down / net.down_mbit) * 8 / 1e3;
	const double core_ms = (l.in * (double)net.core.message_in() + l.out * (double)net.core.out) / 1e6;
	return std::max(link_ms, core_ms) + l.rounds * net.delay_ms;
}

// An all-reduce goes in slices where what they save the link up, at up_mbit, takes longer than a trip at its longest
// (trip_ms), which the slices' round adds. Only what is added word by word is sliced, at least a word a slice; never
// with P < 2. The protocol reckons with its own rate and trip (protocol/base/settings.h, one_way_delay_ms), the model
// with the network's (NetworkSpec::trip_ms): the same where the settings are the network's
// (protocol::set_times_from_network).
inline bool allreduce_in_slices(
	double up_mbit, double trip_ms, int P, size_t bytes, size_t own = 0, bool handoff = false)
{
	if (P < 2 || own > bytes || (bytes - own) % 4 || (bytes - own) / 4 < (size_t)P)
		return false;
	const double saved =
		allreduce_load(P, bytes, false, own, handoff).up - allreduce_load(P, bytes, true, own, handoff).up;
	return saved * 8 / (up_mbit * 1e3) > trip_ms;
}

// ... the time it takes as it goes, whole or in slices
inline double allreduce_ms_as_sent(const NetworkSpec &net, int P, size_t bytes, size_t own = 0, bool handoff = false)
{
	return allreduce_ms(
		net, P, bytes, allreduce_in_slices(net.up_mbit, net.trip_ms(), P, bytes, own, handoff), own, handoff);
}

}  // namespace device
