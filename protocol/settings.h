// The protocol's settings (Settings): the times and sizes every node of a run goes by, each set by its name (the plan
// file's "set" lines, simulate's --set).
#pragma once
#include <cstdint>
#include <string>

#include "device/network.h"

namespace protocol {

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
	int order_asked = 4;		// a node takes the coordinator's role over once it heard this many before it in the order
	int requests_at_once = 1;	// the lanes: how many requests the nodes compute at once, each with memory of its own
	int requesters_heard = 16;	// a node keeps what this many requesters said at most: one more is heard again later
	int window_kb = 64;		// of a value larger than this, a node asks this much of one holder at a time (derive_times)
	int range_kb = 1024;		// a shard's weights go in ranges of this many KiB
};

// The settings that follow from the network's facts: a value asked of a node has come by twice the delay and the
// jitter's span, and a margin of a tick; the link up's rate; the window, what the link up sends in two round trips
void derive_times(Settings &set, const device::NetworkSpec &net);

// a datagram's way at its longest, as a node reckons it: what ask_again_ms leaves beside a tick, each way (the network's
// trip, device::NetworkSpec::trip_ms, where derive_times set it)
inline double trip_ms(const Settings &s) { return (s.ask_again_ms - s.tick_ms) / 2; }

// a time of the settings (milliseconds, seconds) on the protocol's clock (nanoseconds)
inline uint64_t ms_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_ns(double s) { return (uint64_t)(s * 1e9); }

// a setting by its name in Settings; false: no such setting, or a value that is not one (a number for a number, whole for
// a count)
bool set_setting(Settings &s, const std::string &name, const std::string &value);

}	// namespace protocol
