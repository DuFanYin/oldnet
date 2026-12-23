// The faults a run is given (--fault SPEC), put on the event queue's queue as the cluster's (simulated_cluster.h: on the hosts,
// a node's power off, its restart, a node stopped and going on; on the network, Network's: cuts).
//   kill:NODES@T, restart:NODES@T1-T2 (off at T1, its process starts again at T2), stop:NODES@T1-T2,
//   cut:SET@T1-T2 (SET from everything else), cut:SET|SET@T1-T2 (the two sets from each other, both
//   reach the rest; no T2: for good), oneway:SET|SET@T1-T2 (what the first set sends the second is
//   lost: a shard's ranges or a step's rows asked one way do not come back), killrand:F@T (a fraction F of the nodes,
//   drawn then from those not off),
//   corrupt:NODES@T (the nodes' KV caches changed: the checks must say so), mute:NODES@T (the nodes' compute sides
//   give no snapshot they are asked for from then on: the checks must say so), wipe:NODES@T1-T2 (as restart, its
//   storage wiped: its incarnation, its checkpoints, its shards and its tables gone)
//   SET: nodes and ranges of nodes, "c" for the node of each request's first coordinator (the first in the request's
//   order: protocol/base/names.h, at_order), "cI" for request I + 1's, "r" for every requester, "rI" for requester I:
//   0-15,40,c. NODES: a SET of nodes only, "c" and "cI" among them (each one the same at once: kill:0-3,7@60). A SPEC
//   whose nodes or set do not parse is refused, not cut short.
#pragma once
#include <string>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

// Puts fault f on sim's queue; last is the latest time any fault given so far is due. False: f does not parse.
bool schedule(SimulatedCluster *sim, const std::string &f, double &last);

}	// namespace simulator
