// Checks the numbers that a person chooses (protocol/base/settings.h: the failure timeout, the refresh interval)
// against the conditions the group runs in: the layout, the link, the device, the model's times. It gives the range
// that the conditions leave each number, what follows from the numbers chosen, and whether each is within its range. It
// chooses nothing.
//
// A number out of its range does one of two things. It breaks a premise of the protocol even with no fault (a timeout
// so short that a live node is taken as failed; a refresh interval shorter than an answer takes), and a group must not
// run so. Or it only costs time (a timeout longer than a replacement takes).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/base/allreduce_load.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace planning {

// What the ranges follow from (made by planning::conditions, planning/step_time.h). Times are in seconds.
struct Conditions {
	// ---- the layout
	int N = 0, G = 0, P = 0;  // nodes, stages, shards a stage
	// As many nodes as a shard has when they are spread evenly, rounded up.
	int nodes_per_shard() const { return (N + G * P - 1) / (G * P); }
	// ---- the link and the device
	double one_way_delay_s = 0.024;  // the longest a datagram takes one way
	double tick_s = 0.025;           // the protocol is called at least this often
	// An answer has come by then: a round trip and a tick (protocol::Timing::retry_interval).
	double retry_interval_s() const { return 2 * one_way_delay_s + tick_s; }
	double up_mbit = 20;
	double loss = 0.001;  // fraction of datagrams lost
	// ---- the model on the layout
	double load_s = 0;  // a shard's weights read from storage
	double pull_s = 0;  // ... pulled first, by a node whose storage has none (weights_pull_s)
	// ... at the longest: with each scan of the node that provides them as late as a node may be called
	double longest_pull_s = 0;
	// One step of one token on the slowest stage: its compute and its waits. The stages work as a pipeline, which
	// goes no faster than this.
	double step_s = 0;
	// ... of a prompt's chunk (Settings::chunk_len tokens), taken to compute no longer than its tokens one by one.
	double chunk_step_s = 0;
	// ---- the snapshots of KV caches (all 0: the group takes none)
	int copied_shards = 0;     // whose snapshots a node pulls: those it stores but the one it is on
	double snapshot_s = 0;     // a largest snapshot sent, by an uplink that is never idle (pull_s)
	double partial_sum_s = 0;  // ... and with it, for each step, a shard's partial sum of the handoff
	int copied_stages = 0;     // whose logs it keeps up to their snapshots: at the most, but the one it is on
	double kept_log_s = 0;     // ... and of such a log, for each step, what it takes (kept_log_bytes)
	double step_uplink_s = 0;  // what a token's own step takes of an uplink, at the busiest stage
};

// The numbers chosen (from protocol::Settings).
struct Chosen {
	double timeout_s = 0, refresh_interval_s = 0, gossip_interval_s = 0;
	int snapshot_every = 0;  // steps (0: no snapshots)
};
Chosen chosen_in(const protocol::Settings &settings);

struct Bounds {
	double min = 0, max = 0;
};

struct Numbers {
	// ---- what the conditions settle
	double retry_interval_s = 0;  // an answer has come by then (a round trip and a tick)
	uint32_t parity_group = 0;    // the most pieces one parity covers
	double parity_from = 0;       // a group of fewer pieces than this saves less than its parity costs
	// ---- the range of each number chosen, given the conditions and the other numbers chosen
	// min: the age of the oldest news of a live node (gossip_spread_s) and a margin. The margin is the time a node
	// may hear nothing before it stops judging the others (Liveness::isolated_after): after hearing nothing for
	// less than that, all its news is older by that much. It is at least half that age, chosen by hand:
	// gossip_spread_s is an estimate for many nodes and no bound. max: what replacing a node takes, but no less
	// than the shortest timeout that can be set (min in whole ms).
	Bounds timeout_s;
	// min: what an answer takes. max: the longest interval for which the chosen timeout is still at least
	// timeout_s.min.
	Bounds refresh_interval_s;
	// The fewest steps between snapshots in which a node's uplink, beside the steps, sends what the others pull of
	// it, as much as it pulls itself. Infinite: the steps and what is logged alone fill the uplink. 0: no
	// snapshots.
	double least_snapshot_every = 0;
	// ---- what follows from the numbers chosen
	double gossip_spread_s = 0;  // the age of the oldest news that any node has of a live one
	double outage_s = 0;         // a node cut off or stopped for less than this is taken as failed by none
	double last_news_age_s = 0;  // the age of the last news of a node when it fails, on average
	double find_s = 0;           // from the loss of a shard's last node until another moves there, on average
	// The shortest pause after a shard is lost, from the fault to the next token, if the replacement's storage
	// holds the shard. The replay of the request's earlier steps comes on top.
	double min_pause_s = 0;
	double pull_s = 0;  // what the pause is longer by if the replacement must pull the shard first
	// ---- the verdict: each number out of its range, by its setting's name, and what is wrong. broken_premises: it
	// breaks a premise of the protocol. costs: it only costs time.
	struct Out {
		std::string setting, why;
	};
	std::vector<Out> broken_premises, costs;
	void print(FILE *file, const Chosen &chosen) const;
	// The same for a program: "name value name value ..". F, A and T are the failure timeout, what an answer takes,
	// and the refresh interval.
	std::string figures(const Chosen &chosen) const;
};

Numbers numbers(const Conditions &conditions, const Chosen &chosen);

// Seconds until gossip has brought what one of the nodes says to all of them. It is also the age of the oldest news
// that any node has of a live one. In a round, a gossip interval and one way, each node gossips what it knows with
// one other. So three times as many know it after each round, and the last few of N nodes take about ln ln N rounds
// more (Karp et al., Randomized rumor spreading, 2000; measured to hold here with 321 to 1601 nodes).
double gossip_spread_s(int node_count, double gossip_interval_s, double one_way_delay_s);

// A whole piece in its datagram, headers included.
inline constexpr double piece_datagram_bytes =
	protocol::piece_bytes + protocol::piece_header_bytes + device::ip_udp_header_bytes;

// Seconds that `bytes` bytes take on an uplink that is never idle: a piece a datagram.
inline double pull_s(double bytes, double up_mbit)
{
	return bytes / protocol::piece_bytes * piece_datagram_bytes * 8.0 / (up_mbit * 1e6);
}

// Seconds to pull `bytes` bytes of weights from the only node left that stores them, in ranges of range_bytes, over the
// conditions' link. A range follows the one before no sooner than the uplink carries it, than the storage reads it
// (range_read_s), and than the node lets go of one of the few that it holds at a time
// (ReadsForPeers::values_per_priority, range_held_s). scan_late_s: how much later than its tick each scan of that node
// comes. Late scans let go of a range after as many scans as scans on time, or fewer: so with the latest a node may be
// called (Timing::max_wakeup_delay) these seconds are the longest, and with 0 they are what is expected.
double weights_pull_s(
	double bytes, double range_bytes, double range_read_s, const Conditions &conditions, double scan_late_s);

// Of the asks: those that bring no answer, because the ask is lost or its answer.
inline double unanswered_share(double lost_share) { return 1 - (1 - lost_share) * (1 - lost_share); }

// How many times the missing pieces of a value are asked for again until the last has come, on average. `losses`: how
// many of its pieces are lost when it is first sent, on average, each by itself. A piece asked for again is missing
// once more unanswered_share(lost_share) of the time, so it takes a geometric count of rounds. This is the mean of
// the largest count among a Poisson number of pieces: the sum, over k, of the chance that one is missing after k
// rounds.
double rounds_asked_again(double losses, double lost_share);

// The settings that a run goes by under its conditions: the given ones, but a failure timeout that no one set by hand
// is made as long as the conditions need, in whole ms.
protocol::Settings run_settings(protocol::Settings given, bool is_timeout_set, const Conditions &conditions);

}  // namespace planning
