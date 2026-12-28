// The faults of a run (--fault SPEC). SPEC is KIND:WHOM@WHEN. A spec that is not valid to its last character is
// refused.
//
// The kinds, with T, T1 and T2 in seconds of the run. A fault with T1-T2 begins at T1 and ends at T2, which must be
// later.
//   kill:NODES@T           the power goes off for good
//   restart:NODES@T1-T2    the power goes off at T1; the process starts again at T2
//   wipe:NODES@T1-T2       as restart, and the storage is emptied: incarnation, logs, weights and tables
//   stop:NODES@T1-T2       the process does not run; its kernel still queues what arrives
//   freeze:NODES@T1-T2     the kernel does not run either: what arrives is lost
//   killrand:F@T           a share F (0 to 1) of the nodes, drawn at random, is killed
//   cut:SET@T1-T2          SET cannot reach the others, nor they SET; without -T2 the cut is permanent
//   cut:SET|SET@T1-T2      the two sets cannot reach each other; both still reach the rest
//   oneway:SET|SET@T1-T2   only what the first set sends the second is lost
//   corrupt:NODES@T        the KV caches are changed; the run's checks must report it
//   hang:NODES@T           the compute side ends no more steps, while the process still answers; the checks must report
//                          it
//   forget:NODES@T         the storage loses its logs and the node is not told; the checks must report it
//   unread:NODES@T         a read of the storage fails: the first log value read from T on, and from then on every
//                          value of the same step of that log; the failed read tells the node
//
// SET is a list with commas of nodes, ranges of nodes and requesters: 0-15,40,r0. "r" is every requester, "rI"
// requester I. NODES is a SET without requesters, each node struck at the same time; only kill and stop also take
// requesters. A killed requester leaves in the middle of its request and does not come back.
// Two items are resolved when the fault falls. "sQ": the nodes then on shard Q. "~K": K more nodes, drawn from those
// that are not off; once per set. The run's events say which nodes they were.
//
// NODES/feasible strikes a node only if a request can still be computed afterwards, once every fault with an end has
// ended (SimulatedCluster::can_lose): for wipe and unread without what its storage holds, for restart without what it
// has not written yet, for the other kinds without the node. ~K then draws other nodes in place of those spared, so
// kill:~22/feasible leaves the fewest nodes that can compute.
//
// A fault may be aimed at a moment (moments.h). Its times then count from that moment: @after-leave#2+0.3 is 0.3 s
// after the second node left its shard; @after-replay#1+0.5-10.5 has an end. Without #, it is the first such moment;
// without +, at once. If the moment never comes, neither does the fault. Its sets may also name nodes by the moment:
//   self              the node that decides or moves; only at a moment of a node's (DecisionPoint::is_of_a_node), as
//                     no node decides at a requester's
//   mates, mate       the other nodes on the moment's shard; one of them, drawn
//   holders, holder   the other nodes whose storage holds the weights of the shard needed next; one of them, drawn
// If the moment belongs to no shard, a shard is drawn.
//
// The nodes start one by one within the first 0.1 s. A node that is off by then does not start until it is restarted
// (never with kill:4@0; at 0.05 s with restart:4@0-0.05). A stopped node starts when it resumes, and so does a request
// whose requester is stopped when it is to start.
#pragma once
#include <expected>
#include <string>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

// Queues the fault, or keeps it until its moment comes. If the spec is not valid, nothing is queued, and the error says
// which part of it is wrong.
std::expected<void, std::string> schedule_fault(SimulatedCluster *cluster, const std::string &spec);

}  // namespace simulator
