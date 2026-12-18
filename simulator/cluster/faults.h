// The faults a run is given (--fault SPEC), put on the scheduler's queue as the cluster's (simulated_cluster.h: on the hosts,
// a node's power off, its restart, a node stopped and going on; on the network, FakeNetwork's: a switch down, cuts).
//   kill:NODES@T, restart:NODES@T1-T2 (off at T1, its process starts again at T2), stop:NODES@T1-T2,
//   cut:SET@T1-T2 (SET from everything else), cut:SET|SET@T1-T2 (the two sets from each other, both
//   reach the rest; no T2: for good), oneway:SET|SET@T1-T2 (what the first set sends the second is
//   lost; a connection between them does not work, its acknowledgements lost), rack:D@T1-T2 (rack D's
//   access switch down: its nodes reach none, nor one another; no T2: for good), core@T1-T2, killrand:F@T (a fraction F of the nodes, drawn then from those not off),
//   corrupt:NODES@T (the nodes' KV caches changed: the checks must say so), wipe:NODES@T1-T2 (as restart, its storage
//   wiped: its incarnation and checkpoints gone, its shards there again)
//   SET: nodes and ranges of nodes (a node's number is its device: its coordinator too), "c" for the node of each request's
//   first coordinator (layout_first_coordinator: the one the layout spares first in the request's order), "cI" for request
//   I + 1's, "r" for every requester, "rI" for requester I: 0-15,40,c. NODES: a SET of nodes only, "c" and "cI" among
//   them (each one the same at once: kill:0-3,7@60). A SPEC whose nodes or set do not parse is refused, not cut short.
#pragma once
#include <string>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

// Puts fault f on sim's queue; last is the latest time any fault given so far is due. False: f does not parse.
bool schedule(SimulatedCluster *sim, const std::string &f, double &last);

}	// namespace simulator
