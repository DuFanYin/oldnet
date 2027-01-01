// What sets the pace of a recovery, from the run's facts (rates_of, simulator/run/run_rates.h): how fast bytes move,
// and how long each thing takes when nothing else uses the links, the storages and the devices.
#pragma once
#include <cstddef>

#include "common/indexed_vector.h"

namespace simulator {

// By shard, what each of its nodes is or has.
template <class T> using NodesByShard = common::IndexedVector<common::IndexedVector<T>>;

struct RecoveryRates {
	struct Step {
		struct Stage {
			common::IndexedVector<double> compute_s;  // by kind of device (device::Devices::kinds)
			// To replay the step (planning::replay_step_s), by kind of device.
			common::IndexedVector<double> replay_s;
			double wait_for_others_s = 0;
			// On the slowest storage: to read the step's table rows as it begins, to write its log, and to
			// read of the log what a replay takes.
			double rows_s = 0, log_s = 0, read_s = 0;
			// What a node takes of others to make the step, as it is sent: its input, the output of the
			// stage before, and its sums. partial_sum_bytes: the shard's own of the handoff, if it is taken
			// too.
			double input_bytes = 0, sum_bytes = 0, partial_sum_bytes = 0;
			// What a node gives of the step to one node of every other shard that takes it, the same.
			double uplink_bytes = 0;
			// To have them of others' logs (formulas/replay.py, a step filled): the ask waits half a tick,
			// the largest value comes, lost pieces are asked for again, and the values are written.
			double fill_round_s = 0;
			// Of a nominal core: for the answers of the compute side and the storage in the step
			// (planning::step_calls_core), and in its replay.
			double calls_core_s = 0, replay_calls_core_s = 0;
			// The same for a step's values: the asks, the answers and the parities
			// (planning::step_asks_core), and the pieces (planning::step_pieces_core).
			struct ValuesCore {
				double taken_s = 0;           // by the node that makes the step
				double given_in_stage_s = 0;  // for its all-reduces, by a node of each other shard
				double given_on_s = 0;        // to it by the stage before, by a node of each shard

				ValuesCore operator+(const ValuesCore &other) const
				{
					return { taken_s + other.taken_s, given_in_stage_s + other.given_in_stage_s,
						given_on_s + other.given_on_s };
				}
			};
			ValuesCore asks_core = {}, pieces_core = {};
			// ... and for the head of a step that makes a token: by a node, and by all those that give to
			// it.
			double head_taken_core_s = 0, head_given_core_s = 0;

			// The step with the others of the stage, as the kind of device makes it.
			double step_s(int device_kind) const
			{
				return rows_s + compute_s[device_kind] + wait_for_others_s;
			}
		};
		common::IndexedVector<Stage> stages;
		common::IndexedVector<double> head_s;  // to compute the head's rows, by kind of device
		double head_waits_s = 0;  // for the ask for a row, and for the lost pieces of the head's input

		// By stage, the kind of device that sets its pace, given the kinds of the nodes on each shard, in the
		// order in which nodes are paired: the n-th of a shard takes its values from the n-th of each other,
		// counted round where that has fewer, however fast the others there are
		// (protocol::Placement::counterpart). A step is made once each shard of the last stage has a node that
		// has made it. A shard with no node does not count. A stage with no node at all has the nominal device.
		common::IndexedVector<int> pacing_device_kinds(const NodesByShard<int> &kinds) const;

		// device_kind_by_stage: what pacing_device_kinds returned. token_s: the head, which makes the token,
		// and its waits. all_stages_s: a step through every stage and the head. made_again_s: the step
		// made again on one stage with the others of the stage, or the write of its log if that is longer,
		// behind the read of its table rows. slowest_stage: where made_again_s is longest.
		double token_s(const common::IndexedVector<int> &device_kind_by_stage) const;
		double all_stages_s(const common::IndexedVector<int> &device_kind_by_stage) const;
		double made_again_s(int stage, const common::IndexedVector<int> &device_kind_by_stage) const;
		int slowest_stage(const common::IndexedVector<int> &device_kind_by_stage) const;

		double max_log_s() const;  // of any stage
	};
	struct Storage {
		double bytes_per_s = 0;  // reading or writing (0: no limit)
		double load_s = 0;       // to read a shard (0: no time)
	};

	// What a node's work takes of a nominal core: a share of its time, or seconds.
	// What arrives counts as often as the network brings it.
	struct CoreWork {
		double always_share = 0;  // its ticks, and its gossip
		// By stage: the asks that a node repeats, and those of the nodes paired with it, with the answers.
		common::IndexedVector<double> asks_share, asked_share;
		// How many times as often a node repeats them that waits for a value: every retry interval.
		double asks_while_waiting = 1;
		// By one requester, which asks a node that may have the next token for it every retry interval.
		double requester_asks_share = 0;
		// Of a node that pulls, for each node that it pulls from at once: the ask that it repeats, and its
		// answer. Of the other one as much.
		double pull_asks_share = 0;
		// The ask for a value and its answer, at either end; and where it is given, the storage's answer that
		// it has read it.
		double value_ask_s = 0, value_read_s = 0;
		double value_piece_taken_s = 0;
		double weights_piece_taken_s = 0, piece_given_s = 0;
		// Pieces that its giver sends for each piece of a value, the parities and those that are lost
		// included; and for each of weights.
		double sent_per_value_piece = 1, sent_per_weights_piece = 1;
	};
	CoreWork core_work;

	double timeout_s = 0;
	double spread_s = 0;        // until one node's news has reached all
	double first_answer_s = 0;  // from an ask to the first piece of what it asks for

	// Bytes as they are sent: with the headers of each piece, the parities, and lost pieces sent again.
	double shard_bytes = 0;    // of weights
	double range_bytes = 0;    // the same
	double table_bytes = 0;    // one stage's tables
	double range_retry_s = 0;  // at the end of a range: asking again until its last piece has come
	// Of its provider's uplink, what a range that is sent by itself leaves unused: its window waits for a lost
	// piece.
	double window_stall_share = 0;
	double sent_per_byte = 1;  // of anything else, without parities
	// Where links lose everything for a while: the longest that one such outage holds a step up (0: they do not).
	double longest_outage_s = 0;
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
