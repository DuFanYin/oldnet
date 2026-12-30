# From a failure to the next token

A destroyed node that was one of several on its shard is not missed for long: the nodes that asked it turn to another, and the request goes on. This document is about the other case, a shard that has lost all its nodes. The request stands still at that shard's stage until a node serves the shard again and has caught up.

That time has three parts, and `experiments.record.recoveries` reports each of them for any recorded run.

## 1. Finding: the shard has no node, and nobody is on the way

The survivors must stop taking the lost nodes for alive. A node that is destroyed is judged failed once the last news of it is older than the failure timeout. News is already somewhat old when it arrives, so on average this takes less than the whole timeout, counted from the blow. Then a spare node finds itself matched to the vacant shard, asks for the word it needs before it may leave its own, and goes. That is one round trip more ([`membership.md`](membership.md)).

This part does not depend on how many shards were lost, because each has its own spare node and all move at once.

The timeout is a compromise between two costs. A short one finds a loss sooner. One shorter than the age that a live node's news can reach makes nodes take each other for failed when nothing has happened. So its lower bound follows from the number of nodes, the gossip interval and the network's delay. `planning/numbers.h` has that bound and those of the other chosen times. The program `plan` prints them for a layout.

## 2. Loading: a node is on the shard and gets its weights

If the node's storage holds the shard, it loads the weights from there. The matching prefers such nodes, so this is the usual case. After a loss so great that no such spare is left, the node pulls the weights from another node that stores them, over that node's uplink. This part is then by far the longest, because a shard's weights are large and an uplink is slow. If few nodes hold what many need, it is longer still, because they share the uplinks.

The first copy of a shard on which the request waits goes ahead of all other copies, and behind the values that steps wait for.

## 3. Catching up: the node makes the KV cache

The node has the weights, and its stage is through many steps that it has not made. It needs the KV cache after the last of them. There are two sources (`protocol/serving/lane_steps.cpp`, `lane_replay.cpp`).

- **Replay.** The node computes the steps again, each from its logged inputs. The stage's other nodes have logged what every node of a stage takes alike, which is the stage's input and the sum of each all-reduce. The node fetches these ahead of the steps that use them (backfill), and writes them in its own log. A replayed step waits for no other shard, because the sums are there already. So it is much faster than the step was at first.
- **A snapshot.** If the node's storage holds a snapshot of the shard's KV cache, the node starts from it and replays only the steps after it. That is an optimization ([`optimizations.md`](optimizations.md)). One condition of it belongs to the core. The node installs a snapshot only if its log is whole up to the snapshot's step, and on the last stage only if it also has the tokens up to there. Otherwise it would be past steps whose values it could neither give to others nor compute again.

If a whole stage was lost, the sums of its all-reduces are in no log. Its new nodes compute those steps together, from the stage before, whose outputs were logged there. So this case costs that stage the ordinary time of a step for each step since the request's start.

## What keeps the time short in all cases

- **No node that survived repeats a step.** Only the nodes that came compute old steps.
- **Shards recover side by side.** Several vacant shards are found, loaded and caught up at the same time. They share only the uplinks of the nodes that provide.
- **Backfill goes on at all times.** A node that is on a shard and behind in its log fills it in the background, so there is less to fetch when it is needed.
- **The storage comes in only to outlast a process.** A step does not wait for its log to be written, unless the storage is `max_unwritten_steps` steps behind.

## A node that comes back

A process that starts again finds its weights, logs, headers and snapshots in its storage. It goes to its home shard and goes on as above, replaying from its own log. With a wiped storage it has only its number. The others tell it which incarnation they knew of, so that its own is higher, and it pulls what the layout assigns it. What others said about its earlier process is told apart by the incarnation.

## How long it may take

`planning/recovery_bound.h` works out the longest a recovery may take from what was lost: how many steps the shard furthest behind lacks and how many nodes must pull weights. The simulator's oracle holds every run to it, part by part. A pause longer than the links, storages and cores account for is a fault of the protocol, even if the request completes in the end ([`experiments.md`](experiments.md)).
