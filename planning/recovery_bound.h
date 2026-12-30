// The longest a recovery may take: from what a run is (its conditions and the numbers chosen), and from what was lost.
// A simulation's oracle holds each request against it while the run goes, and a run says it of itself (the event
// `bound`) for whoever judges the run by its record.
#pragma once
#include <cstdint>

#include "planning/numbers.h"
#include "planning/step_time.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace planning {

// The loss is found and nodes move to where they are needed. The nodes that lack their shard's weights pull them, all
// from one node, and load them. The shards behind make their missing steps again, each stage at another step, as in
// a pipeline.
struct RecoveryBound {
	double detect_s = 0;
	double pull_and_write_s = 0;  // to pull and write one shard's weights, for each node that pulls at once
	int max_pulls = 0;            // more pulls than this take no longer
	double load_s = 0;            // to load a shard
	double chunk_s = 0;           // a step of a prompt chunk, on the slowest stage
	double token_s = 0;           // a step of one token, on the slowest stage
	int stages = 1;
	// Until step `next` is made, if the shard furthest behind lacks the `behind` steps before it and `pulls` nodes
	// pull their shard's weights.
	double longest_s(const protocol::RequestSteps &steps, int32_t next, int32_t behind, int pulls) const;
};

// What the bound takes of a run besides its conditions. Whoever makes the bound reckons these by what it knows of
// the run: a simulation by its made-up model and network, a plan by plan_recovery_costs.
struct RecoveryCosts {
	// Of the datagrams: those lost, or so late that they are asked for again.
	double lost_share = 0;
	// Over one shard's weights: asking again until the last piece of each range has come.
	double range_retries_s = 0;
	double token_s = 0;  // RecoveryBound::token_s
	double chunk_s = 0;  // RecoveryBound::chunk_s
};

// Bounds, not estimates:
// - detect_s: the longest chain by which one loss is found and answered. Every node takes the lost nodes as failed
//   within a failure timeout of the loss. The node that moves to the shard says so, and its word reaches all in the
//   time a word spreads by gossip (gossip_spread_s). It may leave its own shard with no node: another follows once it
//   has heard, and its word spreads as long again. A further loss meanwhile is not counted here: the oracle counts a
//   stall from the last loss.
// - pull_and_write_s: a single node is left that has the shard. Lost pieces are sent again, and the shard is written
//   as fast as it is read.
// - load_s: the shard is read after the read that the storage is at.
RecoveryBound recovery_bound(
	const Conditions &conditions, const Chosen &chosen, int shards_per_node, const RecoveryCosts &costs);

// A plan's, of its model's demands alone. No datagram counts as late. The pieces of a range are lost each by itself, as
// often as the conditions say, and asked for again a retry interval apart (rounds_asked_again): no loss, no asking
// again. A step is taken too long rather than too short: sent again to each node of the shard that takes it, for as
// long as the whole step lasts.
RecoveryCosts plan_recovery_costs(
	const Demands &demands, const Conditions &conditions, const protocol::Settings &settings);

}  // namespace planning
