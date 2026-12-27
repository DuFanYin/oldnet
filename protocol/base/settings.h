// The protocol's settings: the times and sizes that every node of a run goes by. Each can be set by name, in a plan
// file's "set" lines or with simulate's --set. The protocol keeps them in three parts, GroupConfig,
// OptimizationSwitches and Timing, and never holds Settings whole.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/base/names.h"

namespace protocol {

// Settings are in milliseconds or seconds; the protocol's clock is in nanoseconds.
inline uint64_t ms_to_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_to_ns(double s) { return (uint64_t)(s * 1e9); }

// ---- the settings, as a run is given them

// Four defaults are chosen by hand within a range: refresh_interval_ms, gossip_interval_ms, failure_timeout_ms and
// required_writers. They fit 320 to 1600 nodes, a 24 ms one-way delay, 20 Mbit/s uplinks and one datagram in a thousand
// lost. A group under other conditions sets its own; planning/numbers.h computes the ranges.
struct Settings {
	double tick_ms = 25;  // a node is called at least this often
	// How often a kept ask is repeated, and how often a requester repeats itself to a node. At least the time an
	// answer takes. At most what lets a node notice that it was cut off (after this plus
	// Timing::unresponsive_after) before live nodes seem failed to it.
	double refresh_interval_ms = 1000;
	// How often a node gossips, with each other node in turn. Not so often that gossip takes more than a hundredth
	// of the uplink or of a core. Often enough that news, which spreads in a few times log N intervals, stays
	// younger than two thirds of the failure timeout.
	double gossip_interval_ms = 250;
	// A node not heard of for this long counts as failed; nothing else detects failures. At least one and a half
	// times the age that news of a live node can reach. The rules depend on this, so a layout where it exceeds the
	// default goes by it, unless a value is set (planning::failure_timeout_ms). At most the time it takes to
	// replace a node: more only costs time.
	double failure_timeout_ms = 4000;
	// The retry interval, the jitter and the link rates follow from the network (set_from_network). A value still
	// missing after the retry interval is asked for again.
	double retry_interval_ms = 50;
	double jitter_ms = 4;    // the most by which one datagram's delay exceeds another's
	double up_mbit = 20;     // uplink rate, Mbit/s
	double down_mbit = 100;  // downlink rate, Mbit/s
	int chunk_len = 8;       // tokens per prompt chunk
	int n_ctx = 2048;        // positions in a node's KV cache; a longer request is refused
	// 1: the node that will make a value keeps the ask and answers once it has the value. The asker repeats a kept
	// ask once per refresh interval, or per retry interval once the value is late, and looks for the value
	// elsewhere meanwhile. 0: every ask goes to a node that may hold the value now, once per retry interval.
	int kept_asks = 1;
	// 1: an all-reduce is exchanged in slices where that ends it sooner. 0: always whole. It needs kept_asks,
	// because a slice is asked for before it is made (make_group_config).
	int allreduce_slices = 1;
	// The fraction of datagrams lost that nodes plan for. It sets how many pieces one parity covers
	// (Timing::max_parity_group).
	double loss = 0.001;
	// 1: a parity follows each group of pieces, so that one lost piece is rebuilt instead of asked for again. A
	// group of one piece is sent twice. 0: no parity.
	int parity = 1;
	int max_requesters = 16;  // how many requesters' reports a node keeps at most
	// How many nodes must say they wrote a request before it is accepted, and that it ended before it is over;
	// capped at the number of shards. It covers the seconds until every node has heard: if seven tenths of all
	// nodes fail in that time, all 33 are among them once in a hundred thousand. At most as many as a requester can
	// talk to within a round trip or two.
	int required_writers = 33;
	// weights and tables are fetched in ranges of this many KiB, one storage read each
	int range_kb = 512;
	// 1: every cached result is recomputed each time the node reconciles, and the process aborts on a difference.
	// For tests: it costs what caching saves. 0: off.
	int verify = 0;
};

// Sets a setting by its field name. False: there is no such setting, or the value is not a number (for an integer
// setting, not a whole number).
bool set_setting(Settings &settings, const std::string &name, const std::string &value);

// Sets the retry interval, the jitter and the link rates from the network. The retry interval is a round trip at the
// longest delay plus a tick. The loss is not set: a run's network may lose nothing while its nodes still plan for
// losses.
void set_from_network(Settings &settings, const device::NetworkSpec &network);

// The longest one-way delay that nodes assume, ms. The inverse of set_from_network.
inline double one_way_delay_ms(const Settings &settings) { return (settings.retry_interval_ms - settings.tick_ms) / 2; }

// ---- the three parts the protocol keeps: GroupConfig, OptimizationSwitches, Timing

// A link's condition. A node reads it from one of three places: GroupConfig::link where all nodes must decide alike,
// Env::own_link for its own link, PeerRecords::link_to for a peer's. All three are the configured profile until nodes
// measure their links.
struct Link {
	uint64_t one_way_delay_ns = ms_to_ns(24);  // the longest, jitter included
	double up_mbit = 20;
	double loss = 0.001;  // fraction of datagrams lost
	double down_mbit = 100;
	uint64_t jitter_ns = ms_to_ns(4);  // a datagram may arrive up to this long before one sent earlier

	// How many providers' uplinks this downlink takes in. A value that several storages hold is fetched from this
	// many nodes at once. At least two: even with a single node, one range is then in flight while the one before
	// is written.
	int max_providers(const Link &provider_link) const
	{
		return std::max(2, (int)(down_mbit / provider_link.up_mbit));
	}
	int max_providers() const { return max_providers(*this); }  // for providers with links like this one
};

// The size of a partial sum, in bytes per token: first the shard's own bytes, which are not summed, then the added
// bytes, which are (protocol/base/reduce.h).
struct AllreduceBytes {
	size_t own = 0, added = 0;
	bool operator==(const AllreduceBytes &) const = default;
};

// The model on this layout, stage by stage: which values exist and how many bytes each has. It is fixed for the run and
// known before any shard is loaded. All nodes must have the same: otherwise one would ask for a value that the other
// never makes.
struct ModelShape {
	struct StageShape {
		// the all-reduces within a step, by number; without the handoff and the head
		std::vector<AllreduceBytes> allreduces;
		AllreduceBytes handoff;  // zero: the stage has none
		// stage output, bytes per token (the last stage's is the head's input)
		uint64_t output_bytes_per_token = 0;
		// How many tokens before the step's own its table rows depend on, for the n-grams of the PLE table (0:
		// none).
		int row_history_tokens = 0;
		// size of one shard's weights
		uint64_t weights_bytes = 0;
		// size of the tables the stage reads (0: none)
		uint64_t tables_bytes = 0;
		bool operator==(const StageShape &) const = default;
	};
	std::vector<StageShape> stages;

	ModelShape() = default;
	explicit ModelShape(int G)
		: stages((size_t)G)
	{
	}
	bool operator==(const ModelShape &) const = default;
};

// What all nodes of a group must agree on, besides the layout. Two nodes that differ in any of it wait for each other
// forever, or hold different bytes under one name.
struct GroupConfig {
	int n_ctx = 2048;                   // positions in a node's KV cache; a longer request is refused
	uint64_t range_bytes = 512 * 1024;  // weights and tables are fetched in ranges of this size
	int max_requesters = 16;            // how many requesters' reports a node keeps at most
	// for what all nodes must decide alike, whatever each measures: whether an all-reduce is sliced, when an ask is
	// repeated
	Link link;
	// An all-reduce is sliced where that ends it sooner. This is the one optimization that all nodes must agree on,
	// because it changes which values exist and who makes them. It is set only together with kept asks
	// (make_group_config).
	bool allreduce_slices = true;
	ModelShape model;  // one entry per stage of the layout

	int32_t count_ranges(uint64_t bytes) const { return (int32_t)((bytes + range_bytes - 1) / range_bytes); }
};

// The optimizations a node switches on for itself. Switching one off changes no result, only the time. One restriction:
// where GroupConfig::allreduce_slices is set, every node must keep asks.
struct OptimizationSwitches {
	bool kept_asks = true, parity = true;
};

// Upper bound on the pieces one parity covers. The count travels in one byte (Piece::parity_count), where 0 means a
// data piece.
constexpr uint32_t max_parity_count = 254;

// Every duration of the protocol; it holds no state. The group's values must be the same on all nodes: one end drops a
// kept ask after a time, the other must repeat it within that time. What depends on a link only decides order and
// speed: a wrong value costs time and bytes, never a result.
struct Timing {
	// the group's, ns
	uint64_t tick_interval = ms_to_ns(Settings{}.tick_ms);                 // a node is called at least this often
	uint64_t refresh_interval = ms_to_ns(Settings{}.refresh_interval_ms);  // how often a kept ask is repeated
	// a node not heard of for this long counts as failed; a value made for another node is kept for as long
	uint64_t failure_timeout = ms_to_ns(Settings{}.failure_timeout_ms);
	uint64_t gossip_interval = ms_to_ns(Settings{}.gossip_interval_ms);  // how often a node gossips
	// the device's, ns: a node is woken at most this long after the time it asked for
	uint64_t max_wakeup_delay = ms_to_ns(1);
	// of the layout and the model, ns: how long the values of one step occupy an uplink at the busiest stage
	// (max_step_uplink_bytes); a lower Priority may wait this long behind them
	uint64_t step_uplink_time = 0;

	// ---- how long an ask lasts, and when it is repeated
	// A kept ask expires this long after it was last repeated. Its asker repeats it every refresh interval, so two
	// repeats lost in a row do not drop it.
	uint64_t kept_ask_expires_after() const { return 3 * refresh_interval; }
	// How long after an ask a value still missing is asked for again: a round trip and one tick. This is what
	// recovers a lost piece. (Here and below, `link` is the link to the peer.)
	uint64_t retry_interval(const Link &link) const { return 2 * link.one_way_delay_ns + tick_interval; }
	// A peer that has not answered for this long is unresponsive: no value is asked of it until it answers.
	uint64_t unresponsive_after(const Link &link) const { return 4 * retry_interval(link); }
	// An ask for a value that the provider has is over when it was not repeated for this long. The asker repeats it
	// every retry interval while it lacks the value, so by then it has the value or asks another node.
	uint64_t ask_expires_after(const Link &link) const { return 4 * retry_interval(link); }
	// How long after the last ask to a node its slot becomes free (ProviderSlots): the node sends nothing more for
	// that ask. The ask takes one delay, the provider sends for up to ask_expires_after from then, the last piece
	// takes one delay. Ask and piece may each be handed to a link two late wakeups early; these four are doubled
	// for margin.
	uint64_t provider_slot_expires_after(const Link &link) const
	{
		return ask_expires_after(link) + 2 * link.one_way_delay_ns + 8 * max_wakeup_delay;
	}
	// A value read from storage for another node is kept this long after its last piece was sent. If that piece is
	// lost, the asker repeats its ask within one retry interval, and the ask arrives one delay later.
	uint64_t peer_read_retention(const Link &link) const { return 2 * retry_interval(link); }

	// ---- what a link takes, and how much is asked of it at once
	// How long a datagram with `bytes` bytes of payload occupies the uplink, ns.
	uint64_t transmit_time(const Link &link, size_t bytes) const
	{
		return (uint64_t)((double)(bytes + device::ip_udp_header_bytes) * 8e3 / link.up_mbit);
	}
	// Two answers of a provider are compared only if they are at least this far apart. By then its uplink has sent
	// a queued datagram of the priority, so Answer::bytes_ahead has shrunk if the provider is sending. Step pieces
	// are handed over a tick ahead; lower priorities also wait behind a step's values.
	uint64_t min_answer_comparison_gap(const Link &link, Priority priority) const;
	// A piece sent less than this before an ask for it arrives may still be in flight: it does not count as lost.
	uint64_t in_flight_time(const Link &link) const { return 2 * link.one_way_delay_ns; }
	// How many bytes of a large value are asked of one holder at a time: what the uplink sends in two round trips,
	// rounded up to 64 KiB. The next window is asked for when half of this one has arrived, which keeps the link
	// busy.
	uint32_t window_bytes(const Link &link) const;
	// The most pieces one parity covers: g = sqrt(2 t / (p^2 R)), where t is a piece's time on the link, p the loss
	// and R the time a retry takes. At this g the parities cost as much time as the retries that remain, those of
	// groups that lose two pieces.
	uint32_t max_parity_group(const Link &link) const;
};

GroupConfig make_group_config(const Settings &settings, const ModelShape &model);
OptimizationSwitches make_switches(const Settings &settings);
Timing make_timing(const Settings &settings);
// Also sets step_uplink_time, for P shards per stage and steps of the settings' chunk_len tokens.
Timing make_timing(const Settings &settings, int P, const GroupConfig &group_config);

// ---- what a step puts on an uplink

// Whether an all-reduce among P shards ends sooner in slices than whole, on uplinks of this rate. whole: the bytes of a
// partial sum; own: those of them that are not summed; handoff: the next stage sums it.
bool is_slicing_sooner(const Link &link, int P, size_t whole, size_t own, bool handoff);
// How many bytes a step of `tokens` tokens puts on the uplink of a node at this stage: its all-reduces with the
// handoff, as they would be exchanged, and its stage output to one node of the next stage. The last stage sends only
// the last token's output, to one node of every other stage, as the head's input.
double step_uplink_bytes(int P, const GroupConfig &group_config, int stage, int tokens);
// The maximum over the stages.
double max_step_uplink_bytes(int P, const GroupConfig &group_config, int tokens);

}  // namespace protocol
