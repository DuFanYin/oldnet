# When a run passes

A run passes when all of these hold:

- every request gets its tokens, and they are those of the request computed in one place;
- nothing logged `WRONG` (the compute side checks that the protocol keeps to its contract);
- no node broke an invariant: after each event a node's process takes in, the simulation checks the node (`protocol/node/node_checks.h`: where it is, a request's life and KV cache on it) and that its device holds the coordinators the node holds the role of;
- every shard ends with a ready node, and every ready node holds every request's final KV cache, bit for bit;
- there was no recomputation that was not needed, no second recomputation of a request since the last fault (a node stopped or declared failed, a cut, a restart, a coordinator taking the role over), and no assignment that took away a shard's last KV cache that can progress;
- no node has a record of another newer than that node's own, and no node learnt its incarnation from others unless its storage was wiped;
- once a coordinator has every token, every node it can reach lets the request go within three and a half poll periods, keeping only the tokens;
- the simulation's own oracle agrees (below).

## The oracle

The oracle (`simulator/oracle/`) shares no code with the protocol. It reads only facts (who holds what, who can reach whom) and decides independently whether the protocol did the right thing: no shard's chain of states may break without a recomputation, and no unbroken chain may stall.

- **What a node may start from.** The oracle takes a KV cache as the protocol may: a node with no KV cache takes the attempt's start, the empty KV cache in an attempt from the beginning, else the checkpoint of the start's step, its own or one held by any node it can reach; a node takes a farther state of its shard from a node it can reach (`kv_cache_transfer`).
- **Who holds a KV cache that can progress** has one definition (`GroundTruth::held`), used both by the oracle and by the check of whether a recomputation was needed.
- **Who can reach whom** (`Network::reach`) is what the network and the relay settings allow, each way: a question directly or through a node the asker hears, and the answer back the way it came, or through a node the answerer hears, so that a question and its answer get there and back even across a one-way fault.
- **A recomputation was not needed** if the request could have finished in its attempt without it. The oracle learns of a recomputation from the coordinator's counts after the event it began in, before anything the coordinator sent reaches a node, and answers by running the same seed again with only the recomputations before it (`Coordinator::Simulation`, the one thing the simulation gives the coordinators besides holding back that they have every token until the checks at the end), the faults frozen from that event on. A recomputation needed only because the information was there but out of the coordinator's reach is shown as such ("information there"), not as a problem; so is one whose shard's farthest KV caches are on nodes the coordinator does not reach ("locations on the other side").
- **At most one recomputation after the last fault.** A fault is the simulation's (a node killed, stopped, restarted, cut off), a coordinator taking a node to have failed (`failure_timeout_ms` after it last heard of it, from its neighbours too), or a second coordinator of the request beginning. After the last one, a request is recomputed at most once. A recomputation is an attempt begun: two coordinators that begin the same attempt (the same count and start) make one, and the run's count of recomputations counts it once too.

## The oracle's times

They are not fixed numbers. Each is the longest a legitimate path can take, computed from the run's facts (`GroundTruth::times`): the protocol's periods, the links' rates and delays, the bursts that may be queued ahead, the storage's speed, the compute side's speed, and a node's core (a crossing's first datagram out and last in; a step pushed back by its values' datagrams and its ticks). An unbroken chain must move within the time to find a node gone, ask around it, get a KV cache (from a checkpoint or from a node of the same shard), pull a step's values, and recompute what was kept. A broken chain must be recomputed within the time to find the shard gone, load it on a node, and get the checkpoint the nodes wait for. So the times hold at any speed: at 0.02 MB/s of storage, a chain of a 160-token run has 176 s to move; at the default 20 MB/s, 19 s.

## When a run ends

A run ends when what is left could not change the verdict, not after a wait: every request is done, the protocol has had the time to see the last fault (to find a node failed, or that a fault has ended), and, looked at once a poll period, no node computes or loads a shard and every ready node has every request where its shard's best is (`Oracle::settled`). The checks are made then. The oracle's times bound a run only when that never comes (`--seconds`, by default: from the last fault, a broken chain recomputed, the requests computed once, and twice a chain moving). Then the coordinators say they have every token, and the nodes must let the requests go.

The simulator's unit tests (`simulator-tests`, `tests/simulator/oracle/ground_truth_test.cpp`) check each time against what it is made of, that a run's checkpoints fit the oracle's size, who holds a KV cache that can progress, and who reaches whom across one-way faults.
