// The protocol's settings: the times and sizes every node of a run goes by, each settable by name (a plan file's "set"
// lines, simulate's --set). They come from outside: a node is given them as Terms, Switches and Timing, and no part of
// the protocol holds Settings whole.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/base/names.h"

namespace protocol {

// Settings are in milliseconds or seconds; the protocol's clock is in nanoseconds.
inline uint64_t ms_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_ns(double s) { return (uint64_t)(s * 1e9); }

// Hand-picked defaults, each defined here and nowhere else. Each lies within the range its constraints leave
// (planning/numbers.h computes the range under any conditions, and what follows from the number chosen) for the study's
// layouts: 20 stages of 16 shards, 320 to 1600 nodes, eight shards stored per node; a 24 ms trip, 20 Mbit/s up, one
// datagram in a thousand lost; a shard loaded in 5.3 s. A group under other conditions sets its own (its plan's set
// lines).
namespace chosen {
// The failure timeout. Lower bound: one and a half times the age the news of a live node can reach, or the longest a
// node may hear nothing before it judges again (3.2 s at 320 nodes, 3.7 s at 1600). Upper bound: 5.3 s, the time a
// node's replacement takes. At 4 s a node cut off or stopped for 2.1 s (1.6 s at 1600 nodes) is declared gone by no
// one. The lower bound is a premise of the rules, the upper only a cost: a layout whose lower bound is above 4 s goes
// by that bound unless it sets a value (planning::failure_timeout_ms).
inline constexpr double failure_timeout_ms = 4000;
// The poll period. Range: from 73 ms, the time an answer takes, to a quarter of the timeout, so that a kept ask is
// repeated three times before it expires. Chosen at the top: the least work, and the three repeats are the margin
// against loss.
inline constexpr double poll_ms = 1000;
// The meeting period. Upper bound: the oldest news of a live node must stay within two thirds of the timeout (news
// reaches every node within a few times log N meetings). Lower bound: meetings may take a hundredth of the uplink and
// of a core; a meeting's two columns cost one byte per node each.
inline constexpr double meet_ms = 250;
// How many nodes must tell a requester that they wrote its request, or that it ended, before the requester counts that
// as done (capped at the number of shards: a group able to compute has that many nodes). It covers the few seconds
// until every node has heard: with seven tenths of the nodes destroyed in that time, all of these are among them once
// in a hundred thousand. Upper bound: as many as a requester can talk to within a round trip or two.
inline constexpr int nodes_said = 33;
}	// namespace chosen

struct Settings {
	double tick_ms = 25;		// the protocol is ticked at least this often
	// poll period: a node asks one node of its own shard, and the nodes before it in the order, once per period
	double poll_ms = chosen::poll_ms;
	// meeting period: a node meets the next of all the other nodes, in rotation, once per period
	double meet_ms = chosen::meet_ms;
	// a node asked and not heard of for this long is absent: the only failure detector
	double failure_timeout_ms = chosen::failure_timeout_ms;
	// retry: a value still missing after this long is asked from another node (derive_times)
	double ask_again_ms = 50;
	double jitter_ms = 4;		// jitter span: the most one datagram's delay exceeds another's (derive_times)
	double up_mbit = 20;		// uplink rate, Mbit/s: what a node sends leaves no faster (derive_times)
	// downlink rate, Mbit/s: what it receives from several nodes at once arrives no faster (derive_times)
	double down_mbit = 100;
	int chunk_len = 8;		// tokens per prompt chunk
	int n_ctx = 2048;		// positions a node's KV cache holds: a longer request is not taken
	// 1: an ask is kept by the node that will make the value and answered once it has it. It is said again only
	// until that node says it keeps it, then once a poll period, and every ask_again once the value is late; and
	// while it waits there the value is looked for by name at other nodes. 0: every ask goes to a node that may hold
	// the value now, each ask_again
	int asks_kept = 1;
	// 1: an all-reduce is exchanged in slices where that ends it sooner on the uplinks; 0: always whole. Only with
	// asks kept: a slice is asked of the node that makes it before it is made (terms_of)
	int allreduce_slices = 1;
	// fraction of datagrams lost on a link, as nodes plan for it (it sizes the parity runs: Timing::run)
	double loss = 0.001;
	// 1: the pieces sent are followed by a parity per run, so a lost piece is rebuilt from the others instead of
	// asked again (a one-piece run: the piece twice); 0: no parity
	int parity = 1;
	int requesters_heard = 16;	// requesters whose word a node keeps, at most; one more is heard again later
	// requester: its request is the nodes' to keep once this many say they wrote it
	int nodes_said = chosen::nodes_said;
	// weights and tables are exchanged in ranges of this many KiB: one storage read per ask
	int range_kb = 512;
	// 1: every cached result is recomputed at each settle and the process aborts on a difference: for tests, at the
	// cost of what caching saves; 0: off
	int verify = 0;
};

// Sets what follows from the network: ask_again (a round trip at the longest delay, plus a tick), the jitter span and
// the link rates. Not the loss: a run's network may lose nothing while its nodes still plan for the profile's loss.
void derive_times(Settings &set, const device::NetworkSpec &net);

// The longest one-way delay nodes assume, ms: derive_times inverted.
inline double trip_ms(const Settings &s) { return (s.ask_again_ms - s.tick_ms) / 2; }

// Sets a setting by its field name. False: no such setting, or the value is not a number (not a whole number, for an
// integer setting).
bool set_setting(Settings &s, const std::string &name, const std::string &value);

// ---- the three parts a node is given

// A link's condition: the longest one-way delay, the rates up and down, the fraction of datagrams lost, and the jitter
// span (of two datagrams sent in order, the second may arrive up to this long before the first).
//
// A node reads a link in one of three ways, each from a place of its own: the group's, which all nodes decide alike by
// (Terms::link); its own (Env::own); that of the node it speaks with (Evidence::link). All three are the profile's until
// nodes measure their links.
struct Link {
	uint64_t trip_ns = ms_ns(24);
	double up_mbit = 20;
	double loss = 0.001;
	double down_mbit = 100;
	uint64_t jitter_ns = ms_ns(4);
	// How many uplinks like the giver's this downlink absorbs: what several storages hold (a shard's weights, in
	// ranges) is fetched from this many nodes at a time and arrives as fast as the downlink allows. At least two:
	// even from a single node, one range is in flight while the one before is written.
	int givers_at_once(const Link &giver) const { return std::max(2, (int)(down_mbit / giver.up_mbit)); }
	int givers_at_once() const { return givers_at_once(*this); }	// ... of givers whose links are as this one
};

// Upper bound on the pieces one parity covers: the count travels in one byte (Piece::parity, where 0 is a data piece).
constexpr uint32_t parity_most = 254;

// The size of an all-reduce's partial sums, in bytes per token: the shard's own bytes (kept as they are), then the
// bytes summed word by word.
struct AllreduceBytes {
	size_t own = 0, added = 0;
	bool operator==(const AllreduceBytes &) const = default;
};

// The model's shape on the layout, by stage: which values exist and how many bytes each has. Fixed for the run, the
// same on every node and known before any shard is loaded; whoever constructs a node supplies it. Two nodes that differ
// in it are two groups: one would ask for a value the other never makes.
struct ModelShape {
	struct Stage {
		// partial-sum sizes of the all-reduces within a step, by number; the handoff's and the head's are not
		// among them
		std::vector<AllreduceBytes> allreduces;
		AllreduceBytes handoff;		// the handoff's (handoff_round), summed by the next stage (zero: none)
		// stage output, bytes per token: the next stage's input; the last stage's is the head's input
		uint64_t handed_bytes = 0;
		// how many tokens before the step's own its table rows depend on (the PLE table's n-grams; 0: none);
		// the node that reads the rows works out which tokens they are
		int rows_history = 0;
		// size of one shard's weights in a storage; fetched in ranges, W(q, r)
		uint64_t shard_bytes = 0;
		// size of the tables the stage reads (0: none); fetched in ranges, T(g, r)
		uint64_t tables_bytes = 0;
		bool operator==(const Stage &) const = default;
	};
	ModelShape() = default;
	explicit ModelShape(int G) : stages((size_t)G) {}
	std::vector<Stage> stages;
	bool operator==(const ModelShape &) const = default;
};

// The group's terms: what all nodes deployed together must agree on, besides the Layout. Two nodes that differ in one
// wait for each other forever, or hold different bytes under one name.
struct Terms {
	int n_ctx = 2048;		// positions a node's KV cache holds: a longer request is not taken
	uint64_t range_bytes = 512 * 1024;	// weights and tables are exchanged in ranges of this many bytes
	int requesters_heard = 16;	// a node keeps what this many requesters said at most
	// the profile's link: used where all nodes must decide alike (whether an all-reduce is sliced, how long after an
	// ask it is said again), whatever each measures
	Link link;
	// The one optimization every node must decide alike, because it changes which values exist and who makes them:
	// an all-reduce is sliced where that ends it sooner. Off: the same results, slower. Set only where asks are
	// kept as well (terms_of): so whether they are is the group's too, wherever slices are set.
	bool allreduce_slices = true;
	ModelShape model;		// one entry per stage of the layout
	// Number of ranges: of `bytes` bytes; of a stage-g shard's weights; of the tables stage g reads.
	int32_t ranges_of(uint64_t bytes) const { return (int32_t)((bytes + range_bytes - 1) / range_bytes); }
	int32_t ranges(int g) const { return ranges_of(model.stages[(size_t)g].shard_bytes); }
	int32_t table_ranges(int g) const { return ranges_of(model.stages[(size_t)g].tables_bytes); }
};

// Optimization switches, a node's own. Any of them off leaves every result the same, only slower. (Another node's
// parity may differ. Its asks kept may not where the settings ask for slices: Terms::allreduce_slices goes by both.)
struct Switches {
	bool asks_kept = true, parity = true;
};

// Every duration and rate of the protocol, and none of its state. The group's values must agree between nodes (how long
// an ask is kept against how often it is repeated). The per-link ones follow the condition of the link to a peer and
// only decide what goes first and how fast: a wrong one costs time and bytes, never a result.
struct Timing {
	// ---- the group's (ns)
	uint64_t tick = ms_ns(25);	// the protocol is ticked at least this often
	uint64_t poll = ms_ns(chosen::poll_ms);	// poll period (Settings::poll_ms)
	// failure timeout (Settings::failure_timeout_ms); also how long a value made for another node is kept
	uint64_t timeout = ms_ns(chosen::failure_timeout_ms);
	uint64_t meet = ms_ns(chosen::meet_ms);	// meeting period (Settings::meet_ms)
	// A kept ask expires this long after it was last repeated: three poll periods, where its asker repeats it once
	// per poll period. Both ends derive it from the same number, so two repeats lost in a row leave the ask in
	// place, whatever the timeout.
	uint64_t asks_kept_for() const { return 3 * poll; }
	// ---- the device's
	uint64_t late = ms_ns(1);	// a wakeup the node asks for at a given time comes at most this long after it
	// ---- of the layout and the model on it
	// How long one step's values occupy an uplink at the busiest stage (step_up_most): a lower Class may wait this
	// long behind them for its turn.
	uint64_t step_up = 0;
	// ---- per link (l: the link to the peer)
	// By then an answer has arrived: a round trip and a tick's margin. A value still missing is then asked for
	// again, whatever its class: this retry is what recovers a lost piece.
	uint64_t ask_again(const Link &l) const { return 2 * l.trip_ns + tick; }
	// A peer that has not answered for this long is quiet: no value is asked from it meanwhile.
	uint64_t quiet_after(const Link &l) const { return 4 * ask_again(l); }
	// What was read from storage for another node is kept this long after its last piece was sent: if that piece is
	// lost, the asker says so within an ask_again of it (it asks every ask_again while it lacks the value), and is
	// heard a trip later.
	uint64_t read_kept(const Link &l) const { return 2 * ask_again(l); }
	// By then an uplink has sent one queued datagram of class c: step pieces are handed to the link a tick ahead
	// and a datagram takes its time on it; lower classes also wait behind a step's values. A node asked reports how
	// much is queued ahead of the value (Answer::ahead), and its asker stays with it while that shrinks: two
	// reports are compared only if they are at least this far apart.
	uint64_t sends_one(const Link &l, Class c) const
	{
		return tick + on_link(l, (size_t)(device::min_mtu - device::ip_udp_header_bytes)) + (c == Class::step ? 0 : step_up);
	}
	// An ask for a value its holder has is repeated every ask_again: one not repeated for this long is over (its
	// asker has the value, or asks another node).
	uint64_t said_still(const Link &l) const { return 4 * ask_again(l); }
	// What a node was asked for last is void this long after that ask left: nothing more of it comes. The ask takes
	// a trip; the node hands its link nothing more of it said_still after it heard it (Uplink::drain); the last piece
	// takes a trip; and each end hands its link a datagram up to two late wakeups ahead, the ask and the piece alike:
	// four of them, taken twice over for margin.
	uint64_t slot_void(const Link &l) const { return said_still(l) + 2 * l.trip_ns + 8 * late; }
	// A piece sent less than this before an ask for it arrives crossed that ask in flight: it is not lost.
	uint64_t crossing(const Link &l) const { return 2 * l.trip_ns; }
	// The bytes of a larger value asked from one holder at a time: what the uplink sends in two round trips,
	// rounded up to whole 64 KiB. A window is asked again once half of it has arrived, which keeps the link busy.
	uint32_t window(const Link &l) const
	{
		const double kb = 2 * l.up_mbit * 1e3 / 8 * 2 * ((double)l.trip_ns / 1e6) / 1e3;
		return (uint32_t)std::max(64, 64 * (int)std::ceil(kb / 64)) * 1024;
	}
	// How long a datagram with `bytes` bytes of payload occupies the uplink, ns.
	uint64_t on_link(const Link &l, size_t bytes) const { return (uint64_t)((double)(bytes + device::ip_udp_header_bytes) * 8e3 / l.up_mbit); }
	// The most pieces one parity covers (a run): the g where one more piece's time on the link equals the retries
	// the parity saves. A run of g pieces and its parity loses two, so that one must be asked again, about (g p)^2
	// / 2 of the time (p: Link::loss); a retry costs ask_again plus a round trip. Per piece that is g p^2 / 2
	// retries saved, against 1 / g of a piece's time on the link for the parity.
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
// With step_up, for a layout of P shards per stage and steps of the settings' chunk_len tokens.
Timing timing_of(const Settings &s, int P, const Terms &t);
// The bytes one step of `tokens` tokens puts on the uplink of a node at stage g: its all-reduces, the handoff among
// them, each whole or in slices as it would be exchanged; and its stage output, to one node of the next stage, or, at
// the last stage, the last token's to one node of each other stage.
double step_up_bytes(int P, const Terms &t, int g, int tokens);
// The maximum over the stages.
double step_up_most(int P, const Terms &t, int tokens);

}	// namespace protocol
