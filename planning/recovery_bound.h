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
	int max_pulls = 0;   // more pulls than this take no longer
	double load_s = 0;   // to load a shard
	double chunk_s = 0;  // a step of a prompt chunk, on the slowest stage
	double token_s = 0;  // a step of one token, on the slowest stage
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
// - detect_s: a shard is found lost a failure timeout after its nodes were last heard, and the node that moves to it
//   needs another node's word. It may leave its own shard with no node, and another has to follow. An unrelated node
//   may fail meanwhile, and every node has to be heard again. The numbers of timeouts and refresh intervals are taken
//   to cover all of this. They are chosen by hand.
// - pull_and_write_s: a single node is left that has the shard. Lost pieces are sent again, and the shard is written as
// fast
//   as it is read.
// - load_s: the shard is read after the read that the storage is at.
RecoveryBound recovery_bound(
	const Conditions &conditions, const Chosen &chosen, int shards_per_node, const RecoveryCosts &costs);

// A plan's, of its model's demands alone. Each is taken too long rather than too short: no datagram counts as late; a
// range's last piece is asked for again once, whatever the loss; and a step is sent again to each node of the shard
// that takes it for as long as the whole step lasts.
RecoveryCosts plan_recovery_costs(
	const Demands &demands, const Conditions &conditions, const protocol::Settings &settings);

}  // namespace planning
