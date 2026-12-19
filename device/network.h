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

struct NetworkSpec {
	double up_mbit = 20, down_mbit = 100;	// Mbit/s, the link's way up (what it sends) and down
	double delay_ms = 20;			// from one node to any other, one way
	int datagram_max = 1200;		// a value's bytes in one datagram; a larger one goes in pieces of this many
	int header_bytes = 0;			// each datagram's header besides its bytes
	CoreCosts core;				// what the core spends taking in a datagram and sending one (0: not charged)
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
struct AllreduceLoad {
	double up = 0, down = 0;	// bytes
	double in = 0, out = 0;		// datagrams
	int rounds = 1;
};

inline AllreduceLoad allreduce_load(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, bool slices, size_t own = 0)
{
	const size_t dmax = (size_t)net.datagram_max;
	const double header = net.header_bytes;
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
	if (!slices) {
		l.up = l.down = (P - 1) * sent(bytes);
		l.out = l.in = (P - 1) * datagrams(bytes);
		return l;
	}
	const size_t a = largest_slice(bytes - own, P);
	l.up = l.down = (P - 1) * (sent(a) + sent(own + a));
	l.out = l.in = (P - 1) * (datagrams(a) + datagrams(own + a));
	l.rounds = 2;
	return l;
}

// The time an all-reduce takes its busiest node: its link's busier way (each at its own rate) or its core (what it takes
// in and sends, at what each datagram costs it), whichever is the longer, as the core takes each datagram in as it
// comes; and a trip a round
inline double allreduce_ms(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, bool slices, size_t own = 0)
{
	const AllreduceLoad l = allreduce_load(net, d, P, bytes, slices, own);
	const double link_ms = std::max(l.up / net.up_mbit, l.down / net.down_mbit) * 8 / 1e3;
	const double core_ms = (l.in * (double)net.core.in + l.out * (double)net.core.out) / 1e6;
	return std::max(link_ms, core_ms) + l.rounds * net.delay_ms;
}

// An all-reduce goes in slices where they end it sooner on its busiest node than the partial sums whole by more than
// d.slices_save_ms: the slices' sums go out a trip after the slices, once added, and a slice is a datagram its core
// takes in and sends however small. Only what is added word by word is sliced, at least a word a slice; never with
// P < 2, nor with d.slices off.
inline bool allreduce_in_slices(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, size_t own = 0)
{
	if (!d.slices || P < 2 || own > bytes || (bytes - own) % 4 || (bytes - own) / 4 < (size_t)P)
		return false;
	return allreduce_ms(net, d, P, bytes, false, own) - allreduce_ms(net, d, P, bytes, true, own) > d.slices_save_ms;
}

// ... the time it takes as it goes, whole or in slices
inline double allreduce_ms_as_sent(const NetworkSpec &net, const Delivery &d, int P, size_t bytes, size_t own = 0)
{
	return allreduce_ms(net, d, P, bytes, allreduce_in_slices(net, d, P, bytes, own), own);
}

}	// namespace device
