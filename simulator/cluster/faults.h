// The faults a run is given (--fault SPEC), put on the event queue's queue as the cluster's (simulated_cluster.h: on the hosts,
// a node's power off, its restart, a node stopped and going on; on the network, Network's: cuts).
//   kill:NODES@T, restart:NODES@T1-T2 (off at T1, its process starts again at T2), stop:NODES@T1-T2 (its process does not
//   run; its kernel takes what comes), freeze:NODES@T1-T2 (nor its kernel: what comes is lost),
//   cut:SET@T1-T2 (SET from everything else), cut:SET|SET@T1-T2 (the two sets from each other, both
//   reach the rest; no T2: for good), oneway:SET|SET@T1-T2 (what the first set sends the second is
//   lost: a shard's ranges or a step's rows asked one way do not come back), killrand:F@T (kill of ~F x N nodes),
//   corrupt:NODES@T (the nodes' KV caches changed: the checks must say so), mute:NODES@T (the nodes' compute sides
//   give no snapshot they are asked for from then on: the checks must say so), hang:NODES@T (the nodes' compute sides
//   end no step from then on, their processes answering as ever: the same), forget:NODES@T (the nodes' storages lose
//   the logs they were given, the nodes not told: the checks must say so), unread:NODES@T (a read of the nodes' storages
//   fails: the step of the first value of a log read of each from T on is read no more, its node told so by the read),
//   wipe:NODES@T1-T2 (as restart, its storage wiped: its incarnation, its checkpoints, its shards and its tables gone)
//   SET: nodes and ranges of nodes, "c" for the node of each request's first coordinator (the first in the request's
//   order: protocol/base/names.h, at_order), "cI" for request I + 1's, "r" for every requester, "rI" for requester I:
//   0-15,40,c. NODES: a SET of nodes only, "c" and "cI" among them (each one the same at once: kill:0-3,7@60); of kill and
//   stop, requesters too (kill:r0@60: it goes away in the midst of its request, and does not come back). A SPEC whose
//   nodes or set do not parse is refused, not cut short. Of either, as the fault falls: "sQ", the nodes on shard Q then;
//   "~K", K nodes more, drawn of those not off. Whom such a one came to is said on the log's lines.
// NODES/feasible: each of them only if a request can still be computed without it (kill, killrand, a cut for good),
// without what its storage holds (wipe, unread) or has not written (restart), once every fault that ends has ended
// (SimulatedCluster::can_lose); of ~K, then, as many others in its place: kill:~22/feasible leaves the fewest that can do.
// A fault aimed at a decision (moments.h) has a moment before its times, which count from then: @before-recompute#2+0.3
// (as the coordinator has asked for 0.3 s what the second recomputation starts from), @after-leave#1+0.5-10.5; no #: the
// first; no +: at once. One whose moment never comes never falls. Its SET may say, of that moment, "self" (the node that decides
// or goes), "mates" (the others on the shard it is of), "holders" (whose storage holds that shard's weights or a checkpoint
// of it), "mate" and "holder" (one of them, drawn); of a moment that is of no one shard, of a shard drawn.
#pragma once
#include <string>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

// Puts fault f on sim's queue, or has it wait for its moment (SimulatedCluster::faults_until: when the last is due). False:
// f does not parse.
bool schedule(SimulatedCluster *sim, const std::string &f);

}	// namespace simulator
