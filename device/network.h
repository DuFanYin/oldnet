// What the network costs a node: its link's rates each way, the delay from one node to any other, the datagrams values
// go in, and what its core spends on each datagram; and, of these, how long an all-reduce of a stage takes its busiest
// node (docs/protocol.md, "Slices"). One rule for the protocol, which sends an all-reduce in slices where they end it
// sooner, and for the model, which splits a weight only where the read it saves takes longer than the all-reduces it
// adds (model/costs/splits.h).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "device/core.h"

namespace device {

// The network's facts, every node's alike: the protocol's link is these (protocol/link.h), the simulation's network
// and the emulator's take them as they are. The datagrams' sizes are the facts of the packets: the least MTU every
// path carries (IPv6's), less the IP and UDP headers and the protocol's message header (protocol/wire.h checks it)
constexpr int min_mtu = 1280, ip_udp_header_bytes = 40 + 8;
// a value's parity piece's bytes beyond a piece: the last piece's size (protocol/pieces.h, parity_bytes)
constexpr int parity_tail_bytes = 2;
struct NetworkSpec {
	double up_mbit = 20, down_mbit = 100;	// Mbit/s, the link's way up (what it sends) and down
	double delay_ms = 20;			// from one node to any other, one way
	double jitter_ms = 2;			// a message takes this much longer on average: from 0 to twice it, at random
	double loss = 0.001;			// of the datagrams, lost at random
	int header_bytes = 64;			// each datagram's header besides its bytes: the protocol's message header
	// a message's data at most (a value of more goes in pieces of this many): with its header it fits one datagram of
	// the smallest MTU, and so does a relay of it, the message's header in the relay's data
	int datagram_max = min_mtu - ip_udp_header_bytes - 2 * header_bytes;
	int piece_bytes = 0;			// a value's pieces' bytes; 0: piece_max's
	CoreCosts core;				// what the core spends taking in a datagram and sending one (0: not charged)

	// a datagram of `bytes` bytes of data on a link: those, its message header, and the IP and UDP headers (IPv6's, the
	// larger: what a node reckons is never faster than its link)
	// a value's pieces' bytes, and the most it goes whole with: as many as a message holds beside what its parity adds
	// (the parity of a value in pieces is a message of its own)
	int piece_max() const { return piece_bytes > 0 ? piece_bytes : datagram_max - parity_tail_bytes; }
	uint64_t wire_bytes(uint64_t bytes) const { return bytes + (uint64_t)header_bytes + ip_udp_header_bytes; }
};

// How the values go: a value of one datagram this many times (no parity), a value in pieces with its parity or not;
// an all-reduce in slices where they save more than slices_save_ms (allreduce_in_slices), or never
struct Delivery {
	int copies = 2;
	bool parity = true;
	bool slices = true;
	double slices_save_ms = 0;
};

// The datagrams of a value of `bytes` bytes, in pieces of `max`: one at least
inline size_t datagrams_of(size_t bytes, size_t max)
{
	return bytes <= max ? 1 : (bytes + max - 1) / max;
}

// The largest of P slices of `bytes` bytes that are added, whole 4-byte words each (protocol/reduce.h, slice_of)
inline size_t largest_slice(size_t bytes, int P)
{
	const size_t words = bytes / 4;
	return 4 * ((words + (size_t)P - 1) / (size_t)P);
}

// What an all-reduce of a stage of P ranks puts on its busiest node, whole or in slices: its link's bytes each way, each
// datagram with its header; the datagrams its core takes in and sends; its rounds (whole one, in slices two: the
// slices' sums after the slices). The partial sums are of `bytes` bytes, the first `own` of each its node's own (taken
// as they are), the rest added. Whole, a node sends its partial sum to its group's node of each other rank and takes
// in theirs; in slices (of what is added), a slice of its partial sum to each of them and its slice of the sum, its own
// bytes before it, and takes in theirs. A value of one datagram goes copies times, a value in pieces with its parity.
// The handoff (handoff: the next stage adds a stage's partial sums) sends each partial sum, or each of its slices, to
// the next stage's group of P, which takes them in from P nodes and puts the slices' sums together among itself: the
// sending and the adding are on two nodes, and each way's load is the busier one's; the core's is the adding node's,
// which takes in and sends the more.
struct AllreduceLoad {
	double up = 0, down = 0;	// bytes
	double in = 0, out = 0;		// datagrams
	int rounds = 1;
};

inline AllreduceLoad allreduce_load(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, bool slices, size_t own = 0,
				    bool handoff = false)
{
	const size_t dmax = (size_t)net.piece_max();
	const double header = (double)net.wire_bytes(0);	// a datagram's bytes besides its data
	auto datagrams = [&](size_t b) {	// to a node, of a value of b bytes
		const size_t n = datagrams_of(b, dmax);
		return n == 1 ? (double)std::max(1, d.copies) : (double)n + (d.parity ? 1 : 0);
	};
	auto sent = [&](size_t b) {		// ... their bytes
		const size_t n = datagrams_of(b, dmax);
		const double once = (double)b + (double)n * header;
		return n == 1 ? std::max(1, d.copies) * once : once + (d.parity ? (double)(dmax + 2) + header : 0);
	};
	AllreduceLoad l;
	const int to = handoff ? P : P - 1;	// the nodes a partial sum (or its slices) goes to, and comes from
	if (!slices) {
		l.up = l.down = to * sent(bytes);
		l.out = l.in = to * datagrams(bytes);
		return l;
	}
	const size_t a = largest_slice(bytes - own, P);
	l.rounds = 2;
	if (handoff) {
		l.up = std::max(to * sent(a), (P - 1) * sent(own + a));
		l.down = to * sent(a) + (P - 1) * sent(own + a);
		l.in = to * datagrams(a) + (P - 1) * datagrams(own + a);
		l.out = (P - 1) * datagrams(own + a);
		return l;
	}
	l.up = l.down = (P - 1) * (sent(a) + sent(own + a));
	l.out = l.in = (P - 1) * (datagrams(a) + datagrams(own + a));
	return l;
}

// The time an all-reduce takes its busiest node: its link's busier way (each at its own rate) or its core (what it takes
// in and sends, at what each datagram costs it), whichever is the longer, as the core takes each datagram in as it
// comes; and a trip a round
inline double allreduce_ms(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, bool slices, size_t own = 0,
			   bool handoff = false)
{
	const AllreduceLoad l = allreduce_load(net, d, P, bytes, slices, own, handoff);
	const double link_ms = std::max(l.up / net.up_mbit, l.down / net.down_mbit) * 8 / 1e3;
	const double core_ms = (l.in * (double)net.core.message_in() + l.out * (double)net.core.out) / 1e6;
	return std::max(link_ms, core_ms) + l.rounds * net.delay_ms;
}

// An all-reduce goes in slices where they end it sooner on its busiest node than the partial sums whole by more than
// d.slices_save_ms: the slices' sums go out a trip after the slices, once added, and a slice is a datagram its core
// takes in and sends however small. Only what is added word by word is sliced, at least a word a slice; never with
// P < 2, nor with d.slices off.
inline bool allreduce_in_slices(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, size_t own = 0, bool handoff = false)
{
	if (!d.slices || P < 2 || own > bytes || (bytes - own) % 4 || (bytes - own) / 4 < (size_t)P)
		return false;
	return allreduce_ms(net, d, P, bytes, false, own, handoff) - allreduce_ms(net, d, P, bytes, true, own, handoff) > d.slices_save_ms;
}

// ... the time it takes as it goes, whole or in slices
inline double allreduce_ms_as_sent(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, size_t own = 0, bool handoff = false)
{
	return allreduce_ms(net, d, P, bytes, allreduce_in_slices(net, d, P, bytes, own, handoff), own, handoff);
}

}	// namespace device
