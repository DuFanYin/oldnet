// The protocol's settings: the times and sizes that every node of a run goes by. Each can be set by its name
// (set_setting). The protocol keeps them in three parts, GroupConfig, Optimizations and Timing, and never holds
// Settings whole.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/numbers.h"
#include "device/network.h"
#include "protocol/base/allreduce_load.h"
#include "protocol/base/names.h"

namespace protocol {

// ---- the settings, as a run is given them

// refresh_interval_ms, gossip_interval_ms, failure_timeout_ms and required_writers are chosen by hand. Of the four only
// the refresh interval and the failure timeout have a range that is reckoned from a run's conditions
// (planning/numbers.h); the gossip interval and required_writers stand on the reasons that are written at them.
struct Settings {
	double tick_ms = 25;  // a node is called at least this often
	// How often a kept ask is repeated, and how often a requester repeats itself to a node. At least as long as an
	// answer takes. At most so long that a node which hears no one stops judging the others before live nodes seem
	// failed to it.
	double refresh_interval_ms = 1000;
	// How often a node gossips, with each other node in turn. The longer it is, the older the news of a live node
	// gets, and the longer the failure timeout must be.
	double gossip_interval_ms = 250;
	// A node not heard of for this long counts as failed. It must be longer than the news of a live node can be
	// old, or live nodes count as failed. So a layout that needs more than the default gets more, unless a value is
	// set (planning::run_settings).
	double failure_timeout_ms = 4000;
	// The one-way delay, the jitter and the link rates follow from the network (set_from_network).
	double one_way_delay_ms = 24;  // the longest that nodes assume, jitter included
	double max_jitter_ms = 4;      // the most by which one datagram's delay exceeds another's
	double up_mbit = 20;           // uplink rate, Mbit/s
	double down_mbit = 100;        // downlink rate, Mbit/s
	int chunk_len = 8;             // tokens per prompt chunk
	int n_ctx = 2048;              // positions in a node's KV cache; a longer request is refused
	// 1: the node that will produce a value keeps the ask and sends the value once it has it. 0: every ask goes to
	// a node that may hold the value already, and is repeated every retry interval.
	int kept_asks = 1;
	// 1: an all-reduce is exchanged in slices where that ends it sooner (is_slicing_sooner). 0: always whole. It
	// needs kept_asks, because a slice is asked for before it is produced.
	int allreduce_slices = 1;
	// The fraction of datagrams lost that nodes plan for. It sets how many pieces one parity covers
	// (Timing::max_parity_group).
	double loss = 0.001;
	// 1: a parity follows each group of pieces, so that one lost piece is rebuilt instead of asked for again. 0: no
	// parity.
	int parity = 1;
	int max_requesters = 16;  // how many requesters' reports a node keeps at most
	// How many nodes must say they wrote a request before it is accepted, and that it ended before it is over; a
	// layout with fewer shards requires one for each shard. So many that a mass failure before every node has heard
	// of the request hardly ever takes all of them.
	int required_writers = 33;
	// weights and tables are fetched in ranges of this many KiB, one storage read each
	int range_kb = 512;
	// The threads that every node computes with. A run's plan gives the number; it is no setting by name. A value's
	// bits follow from it too: the model adds the parts of an attention in an order that its threads set.
	int compute_threads = 1;
	// 1: cached results are checked against their rules, and the process aborts on a difference (Verifier). For
	// tests: it costs what caching saves. 0: off.
	int verify = 0;
	// A node on a shard saves its KV cache as a snapshot after every so many steps (0: never): whoever comes on the
	// shard goes on from the latest. The default is near the interval with which a request ends soonest, over the
	// rates at which nodes leave that formulas/churn.py reckons it for.
	int snapshot_every = 128;
};

// Sets a setting by its field name. False, and nothing is set: there is no such setting, or the value is not a number
// (for an integer setting, not a whole number that an int holds).
bool set_setting(Settings &settings, const std::string &name, const std::string &value);

// Sets the one-way delay, the jitter and the link rates from the network. The retry interval is no setting: it follows
// from the delay and the tick (Timing::retry_interval). The loss is not set: a run's network may lose nothing while its
// nodes still plan for losses.
void set_from_network(Settings &settings, const device::NetworkSpec &network);

// ---- the three parts the protocol keeps: GroupConfig, Optimizations, Timing

// A link's condition. A node reads it from one of two places: GroupConfig::link where all nodes must decide alike,
// which is also what it takes for a peer's link, and Env::own_link for its own. Both hold the configured profile.
struct Link {
	Duration one_way_delay = Duration::from_ms(24);  // the longest, jitter included
	double up_mbit = 20;
	double loss = 0.001;  // fraction of datagrams lost
	double down_mbit = 100;
	Duration max_jitter = Duration::from_ns(
		common::ms_to_ns(4));  // a datagram may arrive up to this long before one sent earlier

	double one_way_delay_ms() const { return common::ns_to_ms(one_way_delay.ns()); }

	// How many providers' uplinks this downlink takes in. A value that several storages hold is fetched from this
	// many nodes at once. At least two, also where the downlink takes in fewer: chosen by hand, no rule gives it.
	int max_providers(const Link &provider_link) const
	{
		return std::max(2, static_cast<int>(down_mbit / provider_link.up_mbit));
	}
	int max_providers() const { return max_providers(*this); }  // for providers with links like this one
};

// The size of a partial sum, in bytes per token: first the shard's own bytes, which are not summed, then the added
// bytes, which are (protocol/base/reduce.h).
struct AllreduceBytes {
	size_t own = 0, added = 0;
	// Of a value of this many tokens, given the bytes per token.
	AllreduceBytes of_tokens(int tokens) const
	{
		return { .own = own * static_cast<size_t>(tokens), .added = added * static_cast<size_t>(tokens) };
	}
	bool operator==(const AllreduceBytes &) const = default;
};

// The model on this layout, stage by stage: which values a step has and how many bytes each takes. All nodes must have
// the same: otherwise one would ask for a value that the other never produces.
struct ModelShape {
	struct StageShape {
		// the all-reduces within a step, by number; without the handoff and the head
		IndexedVector<AllreduceBytes> allreduces;
		AllreduceBytes handoff;  // of the handoff that ends the stage's steps (Graph::has_handoff)
		// stage output, bytes per token (the last stage's is the head's input)
		uint64_t output_bytes_per_token = 0;
		// How many tokens before the step's own its table rows depend on, for the n-grams of the PLE table (0:
		// none).
		int row_history_tokens = 0;
		// size of one shard's weights
		uint64_t weights_bytes = 0;
		// size of the tables the stage reads (0: none)
		uint64_t tables_bytes = 0;
		// a snapshot of one shard's KV cache: with no position filled, and more for each position
		uint64_t snapshot_bytes = 0, snapshot_position_bytes = 0;
		uint64_t snapshot_bytes_at(int positions) const
		{
			return snapshot_bytes + static_cast<uint64_t>(positions) * snapshot_position_bytes;
		}
		bool operator==(const StageShape &) const = default;
	};
	IndexedVector<StageShape> stages;  // by stage

	ModelShape() = default;
	explicit ModelShape(int G)
		: stages(G)
	{
	}
	bool operator==(const ModelShape &) const = default;
};

// What all nodes of a group must agree on, besides the layout and the group's times. Two nodes that differ in it may
// wait for each other forever, or hold different bytes under one name. So a field added here belongs in make_group_id,
// which keeps such nodes apart. Only the link's loss is not in it: it sizes the parities and nothing else.
struct GroupConfig {
	int n_ctx = 2048;                   // positions in a node's KV cache; a longer request is refused
	uint64_t range_bytes = 512 * 1024;  // weights and tables are fetched in ranges of this size
	int max_requesters = 16;            // how many requesters' reports a node keeps at most
	// for what all nodes must decide alike: whether an all-reduce is sliced, when an ask is repeated
	Link link;
	// The one optimization that all nodes must agree on, because it changes which values exist and who produces
	// them. It is set only together with kept asks (make_group_config).
	bool allreduce_slices = true;
	// The threads a node computes with: with another number, a value of the same name has other bytes.
	int compute_threads = 1;
	ModelShape model;  // one entry per stage of the layout
	// A snapshot is taken after each step whose number, counted from 1, is a multiple of this (0: none). It changes
	// which values exist.
	int snapshot_every = 0;

	uint64_t range_offset(int32_t range) const { return static_cast<uint64_t>(range) * range_bytes; }
	int32_t count_ranges(uint64_t bytes) const
	{
		return common::narrow<int32_t>((bytes + range_bytes - 1) / range_bytes);
	}
	bool is_snapshot_step(int32_t step) const { return snapshot_every > 0 && (step + 1) % snapshot_every == 0; }
	// The last step at or before `step` that a snapshot is taken after (no_step: none).
	int32_t last_snapshot_step(int32_t step) const
	{
		const bool has_one = snapshot_every > 0 && step + 1 >= snapshot_every;
		return has_one ? (step + 1) / snapshot_every * snapshot_every - 1 : no_step;
	}
};

// The optimizations a node switches on for itself. They change no result, only the time. Where
// GroupConfig::allreduce_slices is set, every node must keep asks.
struct Optimizations {
	bool kept_asks = true, parity = true;
};

// The most pieces one parity covers. The count travels in one byte (Piece::parity_count), where 0 means a data piece,
// so the format takes 255 at most.
constexpr uint32_t max_parity_count = 254;

// Every duration of the protocol; it holds no state. The group's times must be the same on all nodes: one end drops a
// kept ask after a time, the other must repeat it within that time. What depends on a link only decides order and
// speed: a wrong value costs time and bytes, never a result.
struct Timing {
	// ns, as the settings of the same names
	Duration tick_interval = Duration::from_ms(Settings{}.tick_ms);
	Duration refresh_interval = Duration::from_ms(Settings{}.refresh_interval_ms);
	// also how long a value produced for another node is kept
	Duration failure_timeout = Duration::from_ms(Settings{}.failure_timeout_ms);
	Duration gossip_interval = Duration::from_ms(Settings{}.gossip_interval_ms);
	// ns: a node is woken at most this long after the time it asked for
	Duration max_wakeup_delay = Duration::from_ms(1);

	// ---- how long an ask lasts, and when it is repeated
	// A kept ask expires this long after it was last repeated. Its asker repeats it every refresh interval, so one
	// lost repeat does not drop it.
	Duration kept_ask_expires_after() const { return 3 * refresh_interval; }
	// How long after an ask a value still missing is asked for again: a round trip and one tick. (Here and below,
	// `link` is the link to the peer.)
	Duration retry_interval(const Link &link) const { return 2 * link.one_way_delay + tick_interval; }
	// After so many retry intervals without a word either end gives an ask up: the ask and three repeats of it were
	// lost or left unanswered. Chosen by hand. Losses alone do that with the loss rate to the fourth power; more
	// intervals make a peer that is gone cost longer.
	static constexpr uint64_t retry_intervals_before_given_up = 4;
	// A peer that leaves an ask unanswered for this long is unresponsive: until it answers, a value is asked of it
	// only when an ask to it is due (PeerRecords::is_ask_due).
	Duration unresponsive_after(const Link &link) const
	{
		return retry_intervals_before_given_up * retry_interval(link);
	}
	// An ask for a value that the provider has is over when it was not repeated for this long. The asker repeats it
	// every retry interval while it lacks the value, so by then it has the value or asks another node.
	Duration ask_expires_after(const Link &link) const
	{
		return retry_intervals_before_given_up * retry_interval(link);
	}
	// How long after the last ask to a node its slot becomes free (ProviderSlots): by then every piece that the
	// node sends for that ask has arrived. The ask and the last piece take one delay each, and the provider sends
	// for up to ask_expires_after. The rest is for late wakeups on both ends, doubled for margin.
	Duration provider_slot_expires_after(const Link &link) const
	{
		return ask_expires_after(link) + 2 * link.one_way_delay + 8 * max_wakeup_delay;
	}
	// A value read from storage for another node is kept this long after its last piece was sent. If that piece is
	// lost, the ask for it comes within one retry interval and a delay.
	Duration peer_read_retention(const Link &link) const { return 2 * retry_interval(link); }

	// ---- what a link takes, and how much is asked of it at once
	// How long a datagram with `bytes` bytes of payload occupies the uplink.
	Duration transmit_time(const Link &link, size_t bytes) const
	{
		return Duration::from_ns(static_cast<uint64_t>(
			static_cast<double>(bytes + device::ip_udp_header_bytes) * 8e3 / link.up_mbit));
	}
	// Two answers of a provider are compared only if they are at least this far apart. By then the uplink of a
	// provider that is sending has sent a queued datagram of the priority, so Answer::bytes_ahead has shrunk. A
	// priority below Priority::step may wait behind a step's values for step_uplink_time
	// (protocol::step_uplink_time).
	Duration min_answer_comparison_gap(const Link &link, Priority priority, Duration step_uplink_time) const;
	// How much earlier an ask may say that its asker has read (protocol::read_through) than it has: the stamp that
	// it echoes was given before that datagram left the link, which may have come late by a jitter, and the time
	// since is told in whole ms.
	Duration max_read_through_error(const Link &link) const;
	// A piece that left this long ago has come, or is lost.
	Duration in_flight_time(const Link &link) const { return 2 * link.one_way_delay; }
	// How many bytes of a large value are asked of one holder at a time: what the uplink sends in two round trips,
	// rounded up to 64 KiB. The next window is asked for when half of this one has arrived.
	uint32_t window_bytes(const Link &link) const;
	// How many asks for stored values to keep at each priority. Those of all together are as many as the pieces the
	// uplink sends in one retry interval: so they keep the uplink busy, even at one piece each, until an ask that
	// is not kept is repeated. Half of them are for background: a node that fills its log asks for the sums of many
	// steps at once, and one turned away goes to another node, which reads the same values once more.
	ByPriority<size_t> max_kept_asks(const Link &link) const
	{
		const double pieces = link.up_mbit * 1e6 / 8 * common::ns_to_s(retry_interval(link).ns()) / piece_bytes;
		const auto share = [&](double part) { return static_cast<size_t>(std::ceil(pieces * part)); };
		return { { share(1.0 / 6), share(1.0 / 6), share(1.0 / 2), share(1.0 / 6) } };
	}
	// The most pieces one parity covers: sqrt(2 t / (p^2 R)), where t is a piece's time on the link, p the loss and
	// R the time a retry takes. With so many the parities cost as much time as the retries they leave, those of
	// groups that lose two pieces.
	uint32_t max_parity_group(const Link &link) const;
};

GroupConfig make_group_config(const Settings &settings, const ModelShape &model);
Optimizations make_optimizations(const Settings &settings);
Timing make_timing(const Settings &settings);
// ms: Timing::retry_interval with these settings, over the link they give every node
double retry_interval_ms(const Settings &settings);
// How many ticks go by until an ask that was not answered is repeated: it is at the first tick that finds the retry
// interval over.
double ticks_until_asked_again(const Settings &settings);
// How long what a node gives of one step at Priority::step occupies its uplink at the busiest stage
// (max_step_uplink_bytes), for P shards per stage and steps of the settings' chunk_len tokens.
Duration step_uplink_time(const Settings &settings, int P, const GroupConfig &group_config);

// ---- what a step puts on an uplink

// Of one all-reduce in a step of `tokens` tokens, whole or in slices as it would be exchanged.
AllreduceLoad step_allreduce_load(
	int P, const GroupConfig &group_config, const AllreduceBytes &per_token, int tokens, SummedBy summed_by);
// How many bytes a step of `tokens` tokens puts on the uplink of a node at this stage: its all-reduces with the
// handoff, as they would be exchanged, and its stage output to one node of the next stage. The last stage sends only
// the last token's output, to one node of every other stage, as the head's input. The head's all-reduce and the token
// are not counted.
double step_uplink_bytes(int P, const GroupConfig &group_config, int32_t stage, int tokens);
// The maximum over the stages.
double max_step_uplink_bytes(int P, const GroupConfig &group_config, int tokens);
// The bytes of the longest value of a step of `tokens` tokens: a stage output, with its tokens, or a whole partial sum.
uint64_t max_step_value_bytes(const ModelShape &model, int tokens);

}  // namespace protocol
