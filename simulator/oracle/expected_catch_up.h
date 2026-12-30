// How long a catch-up is due to take: until every shard has a node at the last step, all of them catching up at once.
// It is reckoned for each node by itself, from its own KV cache, log, snapshots and device: a shard waits for the first
// of its nodes, a stage for the last of its shards, a request for the last of its stages. What a node does for a step:
// - Its own log has what the step takes: the node replays it, and waits for nobody.
// - The logs of other nodes have it: the node takes it from them. The next steps (fetch_ahead_steps) it makes as any
//   step, waiting for each value. The log of those behind them is filled meanwhile, so they are replayed, no sooner
//   than their values come.
// - No log has it: the whole stage makes the step again, at the pace of the slowest stage. If the stage before is
//   behind too, its last output comes only once that one is at the last step, and one more step follows.
// Where its storage lacks the stage's tables, the rows for the first step come from another node, asked for first.
// A node may go on from a snapshot instead, its own or another node's, once its log is whole through that step, and the
// step done that it makes meanwhile.
#pragma once
#include <cstdint>

#include "simulator/oracle/recovery_facts.h"

namespace simulator {

double catch_up_s(const RecoveryFacts &facts, uint32_t request, int32_t last_step);  // 0: no shard is behind

}  // namespace simulator
