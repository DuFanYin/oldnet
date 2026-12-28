// What sets the pace of a recovery, from the run's facts (rates_of, simulator/run/build.h): how fast bytes move, and
// how long each thing takes when nothing else uses the links, the storages and the devices. RecoveryPace compares each
// part of a recovery with these.
#pragma once
#include <cstddef>
#include <set>
#include <vector>

namespace simulator {

struct RecoveryRates {
	// How long a step takes.
	struct Step {
		struct Stage {
			std::vector<double> compute_s;  // to compute it, by kind of device (device::Devices::kinds)
			double wait_for_others_s = 0;   // its waits for other nodes
			double log_s = 0;               // to write its log, on the slowest storage
			double uplink_s = 0;            // for an uplink to send each value of a node once
		};
		std::vector<Stage> stages;
		std::vector<double> head_s;  // to compute the head's rows, by kind of device
		double ask_s = 0;            // the ask that the head's step waits for

		// By stage, the kind of device that sets its pace, given the kinds of the nodes on each shard. A shard
		// is as fast as its fastest node, and a stage waits for its slowest shard. A shard with no node is left
		// out. A stage with no node at all counts as the nominal device.
		std::vector<int> pacing_device_kinds(const std::vector<std::set<int>> &kinds) const;

		// device_kind_by_stage: what pacing_device_kinds returned. all_stages_s: a step through every stage and
		// the head, which the slowest of these kinds sets the pace of. catch_up_s: the step on one stage, or
		// the write of its log if that is longer. slowest_stage: the stage where catch_up_s is longest.
		double all_stages_s(const std::vector<int> &device_kind_by_stage) const;
		double catch_up_s(size_t stage, const std::vector<int> &device_kind_by_stage) const;
		size_t slowest_stage(const std::vector<int> &device_kind_by_stage) const;

		double max_log_s() const;  // the largest of any stage
		double max_uplink_s() const;
	};
	struct Storage {
		double bytes_per_second = 0;  // reading or writing (0: no limit)
		double load_s = 0;            // to read a shard (0: no time)
	};

	double timeout_s = 0;
	double spread_s = 0;        // until one node's news has reached all
	double first_answer_s = 0;  // from an ask to the first piece of what it asks for

	// Bytes as they are sent: with the headers of each piece, and with lost pieces sent again.
	double shard_bytes = 0;    // a shard's weights
	double range_bytes = 0;    // one range of them
	double table_bytes = 0;    // one stage's tables
	double range_retry_s = 0;  // at the end of a range: asking again until its last piece has come

	double uplink_bytes_per_second = 0;
	double downlink_bytes_per_second = 0;
	int max_providers = 2;  // how many nodes a downlink takes from at once (Link::max_providers)
	std::vector<Storage> storage_by_device_kind;  // by kind of device (device::Devices::kinds)
	// The longest piece of a read or write on the slowest storage (0: no time). A log's write waits for one under
	// way.
	double max_piece_s = 0;

	int stage_count = 1;
	Step token_step;  // a step of one token
	Step chunk_step;  // a step of a prompt chunk
	// With kept asks off (Settings::kept_asks), a stage output is asked of one candidate after another: the nodes
	// of its stage and of the next one. A value that only one of them has comes half a round of asking late. (The
	// last stage's output and the tokens have slightly fewer or more candidates, which is left out.)
	double lone_value_delay_s = 0;
};

}  // namespace simulator
