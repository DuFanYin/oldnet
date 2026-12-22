// The protocol's settings (Settings): the times and sizes every node of a run goes by, each set by its name (the plan
// file's "set" lines, simulate's --set). They are the outside's: a node is given them in four parts (the group's terms,
// a request's, the switches, the timetable) and no part of the protocol has them whole.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "device/network.h"

namespace protocol {

// a time of the settings (milliseconds, seconds) on the protocol's clock (nanoseconds)
inline uint64_t ms_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_ns(double s) { return (uint64_t)(s * 1e9); }

struct Settings {
	double tick_ms = 25;		// the protocol is ticked at least this often
	double poll_ms = 1000;		// a node asks a node of its shard, and the node before it in the order, once this long
	double failure_timeout_ms = 4000;	// asked and not heard of this long: absent. The one time that judges a fault
	double ask_again_ms = 50;	// a value still missing is asked of another node after this long (derive_times)
	double up_mbit = 20;		// the node's link up, Mbit/s: what it gives leaves no faster (derive_times: the network's)
	int retention_steps = 16;	// K: a value of step i is kept while i > the low watermark - K
	int steps_in_flight = 16;	// a node computes step i only while i <= the low watermark + this
	int chunk_len = 8;		// tokens in a chunk of a prompt
	int n_ctx = 2048;		// positions a node's KV cache holds: a longer request is not taken
	int checkpoint_every = 16;	// checkpoints at the prompt's last step and every this many steps after (0: none)
	int attempts_most = -1;		// a request is computed again this many times at most (below 0: as often as it takes)
	int catch_up = 1;		// a node the low watermark left behind takes its shard's KV cache farther on (0: it waits for the next attempt)
	int asks_kept = 1;		// an ask for a value is kept by the node that is to make it, and answered once it has it (0: every ask is of a node that may hold it now)
	int allreduce_slices = 1;	// an all-reduce goes in slices where they end it sooner on a link up (0: every one whole)
	double loss = 0.001;		// of the datagrams on a link, lost: what a node reckons with (how many pieces a parity is of: Timing::run)
	int parity = 1;			// the pieces given are followed by their parity, a run at a time (of one piece: the piece again): a piece lost is made of the others, not asked for again (0: none)
	int checkpoint_copies = 1;	// a shard's checkpoints are kept off it too, in the storages that hold its weights (0: by its own nodes only)
	int order_asked = 4;		// a node takes the coordinator's role over once it heard this many before it in the order
	int requests_at_once = 1;	// the lanes: how many requests the nodes compute at once, each with memory of its own
	int requesters_heard = 16;	// a node keeps what this many requesters said at most: one more is heard again later
	int range_kb = 1024;		// a shard's weights go in ranges of this many KiB
	int verify = 0;			// a node makes all it keeps from one settling to the next anew each time, and stops the process if what it kept is other: for the checks, at the cost of the work kept things save (0: it does not)
};

// The settings that follow from the network's facts: a value asked of a node has come by twice the delay and the
// jitter's span, and a margin of a tick; the link up's rate. (Not the loss: a run's network may lose none, a
// simulation's does unless told to; what a node reckons with is the link's profile's)
void derive_times(Settings &set, const device::NetworkSpec &net);

// a datagram's way at its longest, as a node reckons it: what ask_again_ms leaves beside a tick, each way (the network's
// trip, device::NetworkSpec::trip_ms, where derive_times set it)
inline double trip_ms(const Settings &s) { return (s.ask_again_ms - s.tick_ms) / 2; }

// a setting by its name in Settings; false: no such setting, or a value that is not one (a number for a number, whole for
// a count)
bool set_setting(Settings &s, const std::string &name, const std::string &value);

// ---- the four parts a node is given

// A request's terms: how what a node says of the request is read (what it still holds, what it will make), so that
// every node goes by the same for one request. A lane's: the group's, copied as a request is admitted into the lane,
// and read of the lane alone
struct RequestTerms {
	int retention_steps = 16;	// K: a value of step i is kept while i > the low watermark - K
	int steps_in_flight = 16;	// J: a node computes step i only while i <= the low watermark + J
	int checkpoint_every = 16;	// E: checkpoints at the prompt's last step and every E steps after (0: none)
};

// The condition of a link: a datagram's way over it at its longest, the rate up, and how many of the datagrams are
// lost. The link's profile's, the same to every peer, until a node measures the link to each
struct Link {
	uint64_t trip_ns = ms_ns(24);
	double up_mbit = 20;
	double loss = 0.001;
};

// the pieces a parity is of at most: what a datagram's one byte says, beside "no piece" and "a piece" (Piece::parity)
constexpr uint32_t parity_most = 254;

// The group's terms: what the nodes deployed together must all agree on, beside the layout (Layout). Two nodes that
// differ in one of them wait for each other for ever, or take different bytes by one name
struct Terms {
	int lanes = 1;			// how many requests the nodes compute at once
	int n_ctx = 2048;		// positions a node's KV cache holds: a longer request is not taken
	uint64_t range_bytes = 1024 * 1024;	// a shard's weights go in ranges of this many bytes
	int order_asked = 4;		// a node takes the coordinator's role over once it heard this many before it in the order
	int requesters_heard = 16;	// a node keeps what this many requesters said at most
	int attempts_most = -1;		// a request is computed again this many times at most (below 0: as often as it takes)
	Link link;			// the link's profile: what all go by where all must judge alike (whether an all-reduce
					// goes in slices), whatever each measures of its own
	RequestTerms request;		// ... of every request, for now
};

// The switches: one an optimization, each off leaves a request as right and only slower
struct Switches {
	bool catch_up = true, asks_kept = true, allreduce_slices = true, parity = true, asked_once = true, last_window_once = true,
	     checkpoint_copies = true;
};

// The timetable: every "how long" and "how fast" of the protocol, and nothing of its state. The group's numbers are
// agreed between nodes (how long an ask is kept against how often it is said again); those by the peer are of the
// condition of the link to it, which only say what comes first and how fast: taken wrong, they cost time and bytes
struct Timing {
	// ---- the group's (ns)
	uint64_t tick = ms_ns(25);	// the protocol is ticked at least this often
	uint64_t poll = ms_ns(1000);	// a node asks a node of its shard, and the node before it in the order, once this long
	uint64_t timeout = ms_ns(4000);	// asked and not heard of this long: absent. The one time that judges a fault; and how
					// long what is kept for another is kept
	// ---- the device's
	uint64_t late = ms_ns(1);	// a call the node asks for at a time (Node::link_free_at) comes this long after it at most
	// ---- by the peer
	// an answer has come by then: there and back, and a tick's margin. A value still missing is asked for again
	uint64_t ask_again(const Link &l) const { return 2 * l.trip_ns + tick; }
	// a few times that with no answer: no value is asked of it meanwhile
	uint64_t quiet_after(const Link &l) const { return 4 * ask_again(l); }
	// a piece that left less than this before it is asked again crossed the ask on its way
	uint64_t crossing(const Link &l) const { return 2 * l.trip_ns; }
	// of a larger value, this many bytes are asked of one holder at a time: what the link up sends in two round trips, in
	// whole 64 KiB, so that a window asked again once half of it came keeps the link busy
	uint32_t window(const Link &l) const
	{
		const double kb = 2 * l.up_mbit * 1e3 / 8 * 2 * ((double)l.trip_ns / 1e6) / 1e3;
		return (uint32_t)std::max(64, 64 * (int)std::ceil(kb / 64)) * 1024;
	}
	// a datagram of this many bytes takes the link up this long
	uint64_t on_link(const Link &l, size_t bytes) const { return (uint64_t)((double)(bytes + device::ip_udp_header_bytes) * 8e3 / l.up_mbit); }
	// A parity for every so many pieces given at most (Uplink): where one more piece's time on the link is what the
	// repairs it saves take. A run of g pieces and its parity loses two, of which one is then asked for again, about
	// (g p)^2 / 2 of the times (p: Link::loss); a repair takes an ask's time and the way there and back. A piece's share
	// of that, g p^2 / 2 repairs, against its share of the parity, a piece's time over g: the g where they are equal
	uint32_t run(const Link &l) const
	{
		if (l.loss <= 0)
			return parity_most;
		const double piece = (double)on_link(l, (size_t)(device::min_mtu - device::ip_udp_header_bytes)), repair = (double)(ask_again(l) + 2 * l.trip_ns);
		return (uint32_t)std::clamp(std::sqrt(2 * piece / (l.loss * l.loss * repair)), 1.0, (double)parity_most);
	}
};

Terms terms_of(const Settings &s);
Switches switches_of(const Settings &s);
Timing timing_of(const Settings &s);

}	// namespace protocol
