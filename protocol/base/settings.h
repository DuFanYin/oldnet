// The protocol's settings (Settings): the times and sizes every node of a run goes by, each set by its name (the plan
// file's "set" lines, simulate's --set). They are the outside's: a node is given them in four parts (the group's terms,
// a request's, the switches, the timetable) and no part of the protocol has them whole.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/base/names.h"

namespace protocol {

// a time of the settings (milliseconds, seconds) on the protocol's clock (nanoseconds)
inline uint64_t ms_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_ns(double s) { return (uint64_t)(s * 1e9); }

// The numbers a person chose, each here alone: what Settings, a request's terms and the timetable start from. A number
// is chosen within the range its conditions leave it (planning/numbers.h reckons the range in any conditions, what
// follows of the number chosen, and whether it is within), for the study's layouts: 20 stages of 16 shards, 321 to 1601
// nodes, five shards stored; a trip of 24 ms, 20 Mbit/s up, a datagram in a thousand lost; a shard loaded in 5.3 s.
// A group in other conditions sets its own (its plan's set lines).
namespace chosen {
// The failure timeout. From the least in which the coordinator's device carries a round of every node taking every
// ask (0.6 s at 321 nodes, 4.5 s at 1601), to 5.3 s, what a node's replacement takes. 4 s: with it a cut of 2 s and a
// pause of 3.95 s take no node as absent. A layout whose least is above it goes by that least where it sets none
// (planning::failure_timeout_ms): the least is a premise of the rules, the most only a cost
inline constexpr double failure_timeout_ms = 4000;
// The poll period. From 73 ms, what an answer takes, to a quarter of the timeout, with which an ask kept is said again
// three times before it goes. The most: the least work, and the three times are the margin against loss
inline constexpr double poll_ms = 1000;
// The meeting period. The most: with which the oldest word of a node that is there is within the timeout by a half again
// (it comes to all in a few times the logarithm of their number of meetings); the least: a hundredth of the link up and
// of the core. A meeting's two columns are of a byte a node each
inline constexpr double meet_ms = 250;
// The checkpoint interval. A checkpoint adds 0.39 s to a request at a short context and 1.4 s at 1024 positions
// (measured; by the two, 2.4 s at the longest), of a token's 7 s; a recomputation computes half an interval again on
// average, 0.57 s a step (measured). From 2, with which one is completed before
// the next, to 43, whose steps take as long again as the rest of the pause. 16: of the worlds from no fault at all
// to a recomputation every 20 tokens, at any context, none has an interval that costs 0.15 s a token (2%) less; 32
// costs 0.32 s more than the best with a recomputation every 20 tokens, 8 costs 0.29 s more with none
inline constexpr int checkpoint_every = 16;
}	// namespace chosen

struct Settings {
	double tick_ms = 25;		// the protocol is ticked at least this often
	double poll_ms = chosen::poll_ms;	// a node asks a node of its shard and the nodes before it in the order once this long
	double meet_ms = chosen::meet_ms;	// ... and meets the next of all the others in its turn once this long
	double failure_timeout_ms = chosen::failure_timeout_ms;	// asked and not heard of this long: absent. The one time that judges a fault
	double ask_again_ms = 50;	// a value still missing is asked of another node after this long (derive_times)
	double up_mbit = 20;		// the node's link up, Mbit/s: what it gives leaves no faster (derive_times: the network's)
	double down_mbit = 100;		// ... and down: what it takes of several nodes at once comes no faster (derive_times)
	int chunk_len = 8;		// tokens in a chunk of a prompt
	int n_ctx = 2048;		// positions a node's KV cache holds: a longer request is not taken
	int checkpoint_every = chosen::checkpoint_every;	// checkpoints at the prompt's last step and every this many steps after (0: none)
	int attempts_most = -1;		// a request is computed again this many times at most (below 0: as often as it takes)
	int asks_kept = 1;		// an ask for a value is kept by the node that is to make it, and answered once it has it (0: every ask is of a node that may hold it now)
	int allreduce_slices = 1;	// an all-reduce goes in slices where they end it sooner on a link up (0: every one whole)
	double loss = 0.001;		// of the datagrams on a link, lost: what a node reckons with (how many pieces a parity is of: Timing::run)
	int parity = 1;			// the pieces given are followed by their parity, a run at a time (of one piece: the piece again): a piece lost is made of the others, not asked for again (0: none)
	int asked_once = 1;		// an ask that waits at the node that is to make the value is said until that node says it keeps it: then once a poll period, and each ask_again once the value is late (0: each ask_again)
	int last_window_once = 1;	// a value's last window is asked for once: not again when half of it came, as a window with more to come past it is (0: every window)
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

// A request's terms: what is the same of one request on every node (where its checkpoints are). A lane's: the group's,
// copied as a request is admitted into the lane, and read of the lane alone
struct RequestTerms {
	int checkpoint_every = chosen::checkpoint_every;	// E: checkpoints at the prompt's last step and every E steps after (0: none)
};

// The condition of a link: a datagram's way over it at its longest, the rates up and down, and how many of the
// datagrams are lost. The link's profile's, the same to every peer, until a node measures the link to each
struct Link {
	uint64_t trip_ns = ms_ns(24);
	double up_mbit = 20;
	double loss = 0.001;
	double down_mbit = 100;
	// how many nodes' links up one link down takes at once: what is in a storage of several nodes (a shard's weights,
	// in ranges) is taken of so many of them at a time, and comes as fast as the link down lets it. Two at least:
	// of one node too, a range is on its way while the one before is written
	int givers_at_once() const { return std::max(2, (int)(down_mbit / up_mbit)); }
};

// the pieces a parity is of at most: what a datagram's one byte says, beside "no piece" and "a piece" (Piece::parity)
constexpr uint32_t parity_most = 254;

// An all-reduce's partial sums, bytes a token: a node's own first (its share of a value put together), then what is
// added word by word (Node::partial_out)
struct AllreduceBytes {
	size_t own = 0, added = 0;
	bool operator==(const AllreduceBytes &) const = default;
};

// The model's shape on the layout, by stage: what of the model says which values there are and how many bytes each is.
// The model's, the same on every node and for the whole run, known before any shard loads: whoever makes a node gives
// it the shape, and two nodes that differ in it are of two groups (one would ask for a value the other never makes)
struct ModelShape {
	struct Stage {
		// the all-reduces a step of the stage waits at besides the handoff's and the head's, by number: their partial
		// sums' bytes a token
		std::vector<AllreduceBytes> allreduces;
		AllreduceBytes handoff;		// ... of its handoff (handoff_round), which the next stage adds (none: it hands off none)
		uint64_t handed_bytes = 0;	// what it hands on whole, a token: to the next stage; the last, the head's input
		// how many tokens before a step's its rows of the tables the stage reads are of (the PLE table's n-grams'; 0:
		// none): the node that reads the rows works out which tokens they are of
		int rows_history = 0;
		// the bytes of the weights of a shard of the stage as a storage holds them: what a node pulls of the nodes
		// that hold it, in ranges (W(q, r)), when its own storage does not
		uint64_t shard_bytes = 0;
		// ... and of the tables the stage reads (0: it reads none): pulled alike, in ranges (T(g, r)), by a node whose
		// storage is to hold them and does not
		uint64_t tables_bytes = 0;
		bool operator==(const Stage &) const = default;
	};
	ModelShape() = default;		// of no stage: a model nobody runs
	explicit ModelShape(int G) : stages((size_t)G) {}	// of G stages, each with no all-reduce and no weights yet
	std::vector<Stage> stages;
	bool operator==(const ModelShape &) const = default;
};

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
	// The two optimizations whose judgment is every node's alike: whether an all-reduce goes in slices where they end it
	// sooner (what a value is named and who makes it); whether a shard's checkpoints are kept off it too (the coordinator
	// completes one by the copies, the nodes that keep them go by the same). Off, a request is as right and only slower
	bool allreduce_slices = true, checkpoint_copies = true;
	ModelShape model;		// the model's shape on the layout, a stage of the layout each
	// the ranges so many bytes go in; those of the weights of a shard of stage g, and of the tables stage g reads
	int32_t ranges_of(uint64_t bytes) const { return (int32_t)((bytes + range_bytes - 1) / range_bytes); }
	int32_t ranges(int g) const { return ranges_of(model.stages[(size_t)g].shard_bytes); }
	int32_t table_ranges(int g) const { return ranges_of(model.stages[(size_t)g].tables_bytes); }
};

// The switches: one an optimization, a node's own (another's may be otherwise), each off leaves a request as right and
// only slower
struct Switches {
	bool asks_kept = true, parity = true, asked_once = true, last_window_once = true;
};

// The timetable: every "how long" and "how fast" of the protocol, and nothing of its state. The group's numbers are
// agreed between nodes (how long an ask is kept against how often it is said again); those by the peer are of the
// condition of the link to it, which only say what comes first and how fast: taken wrong, they cost time and bytes
struct Timing {
	// ---- the group's (ns)
	uint64_t tick = ms_ns(25);	// the protocol is ticked at least this often
	uint64_t poll = ms_ns(chosen::poll_ms);	// a node asks a node of its shard and the nodes before it in the order once this long
	uint64_t timeout = ms_ns(chosen::failure_timeout_ms);	// asked and not heard of this long: absent. The one time that judges a fault; and how
					// long what is made for another is kept
	uint64_t meet = ms_ns(chosen::meet_ms);	// a node meets the next of all the others in its turn once this long
	// An ask kept by the node that is to make what is asked (Giving::kept) is kept this long after it was last
	// said: three of the periods at which its asker says it again, which is the group's poll period on either side. So
	// the two ends go by one number, and two sayings lost in a row leave the ask where it is, whatever the timeout
	uint64_t asks_kept_for() const { return 3 * poll; }
	// ---- the device's
	uint64_t late = ms_ns(1);	// a call the node asks for at a time (Node::link_free_at) comes this long after it at most
	// ---- of the layout and the model on it
	// what the values of a step take of a link up, on the busiest stage (step_up_most): what no step waits for (a lower
	// Class) may wait for its turn on the link that long, behind them
	uint64_t step_up = 0;
	// ---- by the peer
	// an answer has come by then: there and back, and a tick's margin. A value still missing is asked for again, whatever
	// it is wanted for: it is asked again for a piece that was lost
	uint64_t ask_again(const Link &l) const { return 2 * l.trip_ns + tick; }
	// a few times that with no answer: no value is asked of it meanwhile
	uint64_t quiet_after(const Link &l) const { return 4 * ask_again(l); }
	// What was read of the storage for another is held this long after the last piece of it left (Reads): that one lost,
	// its asker says so an answer's time after the last that came, and is heard a trip later
	uint64_t read_kept(const Link &l) const { return 2 * ask_again(l); }
	// By then a node's link up has sent a datagram of this class, if any waits: a step's pieces are handed to it a tick
	// ahead, and a datagram takes its time; what no step waits for leaves behind a step's values. A node asked says how
	// much waits before the value (Answer), and is gone by as long as that goes down: two of its words are compared only
	// if they are so far apart (Fetch::answered)
	uint64_t sends_one(const Link &l, Class c) const
	{
		return tick + on_link(l, (size_t)(device::min_mtu - device::ip_udp_header_bytes)) + (c == Class::step ? 0 : step_up);
	}
	// An ask of what a node holds is said each ask_again: one not said for a few of those is no more, its asker asks
	// another or has the value
	uint64_t said_still(const Link &l) const { return 4 * ask_again(l); }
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

Terms terms_of(const Settings &s, const ModelShape &model);
Switches switches_of(const Settings &s);
Timing timing_of(const Settings &s);
// ... on a layout of P shards a stage, with the model's shape on it (t.model), the settings' chunk in a step
Timing timing_of(const Settings &s, int P, const Terms &t);
// What a step of so many tokens puts on the link up of a node of stage g, in bytes: its all-reduces, its handoff's among
// them, each whole or in slices as it goes (Graph::in_slices); and what it hands on, to one node of the next stage, or of
// the last stage, the last token's, to one of each other
double step_up_bytes(int P, const Terms &t, int g, int tokens);
// ... the most of a stage
double step_up_most(int P, const Terms &t, int tokens);

}	// namespace protocol
