# From a failure to the next token

A destroyed node that was one of several on its shard is not missed for long: the nodes that asked it turn to another, and the request goes on. This document is about the other case, a shard that has lost all its nodes. The request stands still at that shard's stage until a node serves the shard again and has caught up.

That time has three parts, and `experiments.record.recoveries` reports each of them for any recorded run.

## 1. Finding: the shard has no node, and nobody is on the way

The survivors must stop taking the lost nodes for alive. A node that is destroyed is judged failed once the last news of it is older than the failure timeout. News is already somewhat old when it arrives, so on average this takes less than the whole timeout, counted from the blow. Then a spare node finds itself matched to the vacant shard, asks for the word it needs before it may leave its own, and goes. That is one round trip more ([`membership.md`](membership.md)).

This part does not depend on how many shards were lost, because each has its own spare node and all move at once.

The timeout is a compromise between two costs. A short one finds a loss sooner. One shorter than the age that a live node's news can reach makes nodes take each other for failed when nothing has happened. So its lower bound follows from the number of nodes, the gossip interval and the network's delay. `planning/numbers.h` has that bound and those of the other chosen times. The program `plan` prints them for a layout.

## 2. Loading: a node is on the shard and gets its weights

If the node's storage holds the shard, it loads the weights from there. The matching prefers such nodes, so this is the usual case. After a loss so great that no such spare is left, the node pulls the weights from another node that stores them, over that node's uplink. This part is then by far the longest, because a shard's weights are large and an uplink is slow. If few nodes hold what many need, it is longer still, because they share the uplinks.

The first copy of a shard that no other node serves is itself something that every step waits for, so it is asked for at the highest priority, `step`, from as many nodes at once as there are provider slots ([`values.md`](values.md)). Any other copy goes last.

## 3. Catching up: the node makes the KV cache

The node has the weights, and its stage is through many steps that it has not made. It needs the KV cache after the last of them. There are two sources (`protocol/serving/lane_steps.cpp`, `lane_replay.cpp`).

- **Replay.** The node computes the steps again, each from its logged inputs. The stage's other nodes have logged what every node of a stage takes alike, which is the stage's input and the sum of each all-reduce. Nodes that left the stage have them too, and so have nodes that keep the stage's log along with their snapshots. The node fetches these values ahead of the steps that use them (backfill), and writes them in its own log. A replayed step waits for no other shard, because the sums are there already. So it is much faster than the step was at first.
- **A snapshot.** If the node's storage holds a snapshot of the shard's KV cache, the node starts from it and replays only the steps after it. That is an optimization ([`optimizations.md`](optimizations.md)). One condition of it belongs to the core (`RequestRun::install_snapshot`). The node installs a snapshot only if its log is whole up to the snapshot's step, both in what all nodes of the stage log alike and in the shard's own partial sums of the handoff, and on the last stage only if it also has the tokens up to there. Otherwise it would be past steps whose values it could neither give to others nor compute again.

### Why a stop does not grow with the steps made

A snapshot alone would not bound the way back. The node that comes to a shard often comes from another stage, so its log of the new stage would be empty. It would have to fetch the values of every step of the request before it could install the snapshot, and the stop would grow with the request.

So a node that stores a shard keeps, with the shard's snapshot, all that installing it takes. When it is sent to the shard, it installs the snapshot at once and has only the steps after it to replay. With a snapshot every `E` steps (`snapshot_every`), that is at most `E - 1` steps from the latest one, and `2E - 1` if only the one before it has been copied. Neither number depends on how far the request is.

The bound does not hold where there is no such copy: before the first snapshot has been copied, with snapshots off, and for a node whose storage was emptied or that has to pull the shard. Then the node fetches what it lacks, and the stop grows with the steps it lacks.

### When a whole stage is lost

The sums of a stage's all-reduces are in the logs of its own nodes, and with snapshots also, up to the latest snapshot copied, in those of the nodes elsewhere that store its shards. If such nodes survive, the new nodes of the stage go on from there, and only the steps after it have sums that are in no log. The nodes compute those steps together, from the outputs of the stage before, which were logged there. Each costs the stage the ordinary time of a step. Without snapshots, or if no such node survives, they do so from the request's start.

## What keeps the time short in all cases

- **No node that survived repeats a step.** Only the nodes that came compute old steps.
- **Shards recover side by side.** Several vacant shards are found, loaded and caught up at the same time. They share only the uplinks of the nodes that provide.
- **Backfill goes on at all times.** A node that is on a shard and behind in its log fills it in the background, so there is less to fetch when it is needed. If all the others on its shard have said that they are no farther, the request waits for it, and it fills its log at the priority of a step.
- **The storage comes in only to outlast a process.** A step does not wait for its log to be written, unless the storage is `max_unwritten_steps` steps behind.

## A node that comes back

A process that starts again finds its weights, logs, headers and snapshots in its storage. It goes to its home shard and goes on as above, replaying from its own log. With a wiped storage it has only its number. The others tell it which incarnation they knew of, so that its own is higher, and it pulls what the layout assigns it. What others said about its earlier process is told apart by the incarnation.

## How long it may take

`planning/recovery_bound.h` works out the longest a recovery may take from what was lost: how many steps the shard furthest behind lacks and how many nodes must pull weights. The simulator's oracle holds every request to it: one that stands still longer is a fault of the protocol, even if it completes in the end.

The parts are judged in two ways. The time until a node is sent to a vacant shard has a bound of its own, and each run is held to it. How long the weights take to arrive, the load, and the catching up are compared with what the links, storages and cores can give, and that is an average: a run reports it, and only many runs together are judged by it. The oracle also reports a node that has stopped asking for a value that the node it last asked could give it at once ([`overview.md`](../verification/overview.md), [`simulator.md`](../verification/simulator.md)).
