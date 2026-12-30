// What sets the pace of a recovery, from the run's facts (rates_of, simulator/run/build.h): how fast bytes move, and
// how long each thing takes when nothing else uses the links, the storages and the devices.
#pragma once
#include <cstddef>
#include <set>

#include "common/indexed_vector.h"

namespace simulator {

struct RecoveryRates {
	struct Step {
		struct Stage {
			common::IndexedVector<double> compute_s;  // by kind of device (device::Devices::kinds)
			double wait_for_others_s = 0;
			double log_s = 0;     // to write its log, on the slowest storage
			double uplink_s = 0;  // for an uplink to send each value of a node once
		};
		common::IndexedVector<Stage> stages;
		common::IndexedVector<double> head_s;  // to compute the head's rows, by kind of device
		double ask_s = 0;                      // the ask that the head's step waits for

		// By stage, the kind of device that sets its pace, given the kinds of the nodes on each shard. A shard
		// is as fast as its fastest node, and a stage waits for its slowest shard. A shard with no node does
		// not count. A stage with no node at all has the nominal device.
		common::IndexedVector<int> pacing_device_kinds(const common::IndexedVector<std::set<int>> &kinds) const;

		// device_kind_by_stage: what pacing_device_kinds returned. all_stages_s: a step through every stage and
		// the head. catch_up_s: the step on one stage, or the write of its log if that is longer.
		// slowest_stage: where catch_up_s is longest.
		double all_stages_s(const common::IndexedVector<int> &device_kind_by_stage) const;
		double catch_up_s(int stage, const common::IndexedVector<int> &device_kind_by_stage) const;
		int slowest_stage(const common::IndexedVector<int> &device_kind_by_stage) const;

		double max_log_s() const;  // of any stage
		double max_uplink_s() const;
	};
	struct Storage {
		double bytes_per_s = 0;  // reading or writing (0: no limit)
		double load_s = 0;       // to read a shard (0: no time)
	};

	double timeout_s = 0;
	double spread_s = 0;        // until one node's news has reached all
	double first_answer_s = 0;  // from an ask to the first piece of what it asks for

	// Bytes as they are sent: with the headers of each piece, and with lost pieces sent again.
	double shard_bytes = 0;    // of weights
	double range_bytes = 0;    // the same
	double table_bytes = 0;    // one stage's tables
	double range_retry_s = 0;  // at the end of a range: asking again until its last piece has come
	double tick_s = 0;  // a node scans the ranges that it holds for others this often (ReadsForPeers::range_held_s)

	double uplink_bytes_per_s = 0;
	double downlink_bytes_per_s = 0;
	int max_providers = 2;                                  // how many nodes a downlink takes from at once
	common::IndexedVector<Storage> storage_by_device_kind;  // device::Devices::kinds
	// The longest turn of a read or write on the slowest storage. A log's write waits for one under way.
	double max_storage_turn_s = 0;

	int stage_count = 1;
	Step token_step;
	Step chunk_step;  // of the prompt
	// With kept asks off (Settings::kept_asks), a stage output is asked of one candidate after another, and a value
	// that only one of them has comes half a round of asking late.
	double lone_value_delay_s = 0;
};

}  // namespace simulator
