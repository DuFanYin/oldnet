# Many nodes killed at once: the odds, the simulation, and 256 to 512 emulated nodes

N nodes serve 224 shards (14 stages of 16). Node n's home shard is n mod 224, and its storage holds c shards: the home and the next c − 1. A fraction of the nodes, drawn at random, is killed at once. Can the requests still be completed, bit for bit, and how long do they stop? This page gives three answers: the exact odds (`survival-odds`, [experiments.md](../experiments.md#predictions)), the protocol in the simulator (260 runs), and the real runtime's processes on 256, 448 and 512 emulated Milk-V Duo 256M boards (`experiments.run --emulate duo256m --stages 14 --P 16 --store 5 --storage-mbs 20`, see [experiments.md](../experiments.md); the device is the one in [runtime-240-nodes.md](runtime-240-nodes.md)). Every token any of these runs gave, simulated or real, was the reference's, and no node's compute side ever caught the protocol breaking its contract (a `WRONG` line in its log).

This page is the record of those runs, with the placement they had: each node storing its home and the next c − 1, a ring of overlapping sets of storers, on the rack's network. The layout now stores the shards in blocks (`block_layout`, [protocol.md](../protocol.md)): the homes in blocks of at most c consecutive ones, each node storing its home's block, so that the sets of storers do not overlap and fewer kill sets take all of one. Its odds are higher; `survival-odds` gives them, and the figure below is drawn from it for 20 × 16. The table and the runs are of the ring, as they were.

## When it can be done

The requests can be completed exactly when at least 224 nodes are left and every shard is still stored by some node left. A node that does not store a shard fetches it from one that does, so any 224 nodes left can be given the 224 shards. A shard is lost only when every node of the c homes that store it is killed. `survival-odds` counts the kill sets exactly, with a dynamic program around the ring of homes. It is checked against every kill set of small layouts (4, 5 and 7 stages) and against 20000 random draws in six layouts; a wrong count fails the check.

![The odds of completing, and the fraction that can be killed](../figures/survival_odds.svg)

| c | N | 10% killed | 25% | 50% | 75% | killed with odds 90% | with odds 50% | 1 − 224/N |
|---|---|---|---|---|---|---|---|---|
| 3 | 448 | 1.000 | 0.954 | 0.052 | 0 | 28.6% | 39.1% | 50.0% |
| 3 | 512 | 1.000 | 0.967 | 0.116 | 0 | 30.1% | 41.4% | 56.2% |
| 3 | 1024 | 1.000 | 1.000 | 0.976 | 0.021 | 56.3% | 65.5% | 78.1% |
| 5 | 256 | 0.999 | 0 | 0 | 0 | 12.5% | 12.5% | 12.5% |
| 5 | 448 | 1.000 | 1.000 | 0.858 | 0 | 48.0% | 50.0% | 50.0% |
| 5 | 512 | 1.000 | 1.000 | 0.896 | 0 | 49.6% | 56.2% | 56.2% |
| 5 | 1024 | 1.000 | 1.000 | 1.000 | 0.763 | 71.6% | 78.1% | 78.1% |
| 8 | 512 | 1.000 | 1.000 | 0.999 | 0 | 56.2% | 56.2% | 56.2% |

The last column is the most that could ever be killed: the count of nodes alone allows no more. From 448 to 1024 nodes, the fraction that can be killed with odds 90% is that bound itself with c = 8, 2-8 points below it with c = 5, and 21-26 points below it with c = 3, where storage runs out first. What c costs: a checkpoint goes from a shard's pushing node to the nodes off the shard that store it, about (N/224)(c − 1) of them (8-12 at 512 nodes with c = 5, 0.5 MB each, every 16 tokens), and each node stores c shards.

## The protocol in the simulator

250 runs varied the size, the storage and the fraction killed:

- N 256, 448, 512, 768 and 1024 nodes: one copy of each shard and 32 more nodes; two copies; two and 64 more; three and 96 more; four and 128 more.
- c 3 and 5.
- 10%, 25%, 50% and 75% killed, and the fraction with odds 50%, all at 100 s.
- Seeds 1-5; one request, a 7-token prompt and 64 tokens; 1% of datagrams lost.
- A step of 225 ms, a shard read from storage in 6.9 s and fetched from another node in 11.6 s (`--load-ms 6900 --fetch-ms 11600`, as measured in [runtime-240-nodes.md](runtime-240-nodes.md)).

10 more runs had the network fail: 512 nodes, c 5, 32 leaf switches; a leaf or the core switch down for 30 s; half the nodes cut off for 60 s; 25% killed and then a leaf down. In these runs a link did not queue (except in the run of the bullet that says so): a message's bytes took no time from other messages. The simulator's links now always queue; these runs were made before that and have not been repeated.

- No wrong token. Every run completed exactly when its kill set allowed it, and the number of runs that could complete agrees with the odds: 160 against 153.3 expected (z = +1.7).
- The longest pause of a run that could complete: median 18.1 s, 90th percentile 38.3 s, the most 51.7 s (1024 nodes, 78% killed, 75 shards given a new node). Every network-failure run completed; its longest pause was at most the outage plus 8 s.
- Without loss a token takes the same time at every N (3.31 s). With 1% loss, more nodes are faster (4.34 s at 256, 3.91 s at 1024): when a node has to pull a value, the shard's other nodes start pushing it too, and with more copies a lost push is more often covered by another (2% of the pushes at 256, 58% at 1024).
- With links that queue (`--queue`), the checkpoints taken at the end of the prompt do not delay the first token: 6.82-6.84 s with and without them at 256, 448, 512, 768 and 1024 nodes (seed 1). They add only their own messages, one to each node that stores the shard (4104 at 256 to 16424 at 1024; 1807 to 7231 MB), and no value has to be pushed again.
- A larger `datagram_max`, 2100 instead of 1200 (as in the real runs at 448 and 512, below), changes no outcome in 20 runs at 448 and 512 nodes, c 5, 25% and 50% killed; the pauses differ by −3.2 to +11.2 s, +0.9 s on average.

What the simulator does not see: it fetches every shard in the same time. A stage-0 shard is 0.11 GiB of weights plus 11.23 GiB read on demand (the n-gram table and the token embeddings), and a fetch moves all of it: 1022 s on the 100 Mbit link, not 11.6 s. Among the runs at 448 and 512 nodes with c 5 and 25% or 50% killed that could complete, 5 of 20 gave a stage-0 shard to a node that had to fetch it; on real devices their pause would be about 1000 s.

## Real processes

The runtime's processes, each node a Duo 256M, on 45 hardware threads (how the emulator places them and what that costs: [experiments.md](../experiments.md)). One request, a 7-token prompt and 64 generated tokens, a checkpoint every 16 tokens. The nodes were killed 150 s after the coordinator started, at token 28-43.

| N | at 150 s | shards given a node | fetched | result | the pause | s a token before, after (medians) |
|---|---|---|---|---|---|---|
| 256 | 26 killed (10%) | 20 | 20, 11.5-11.8 s each | completed | 31.2 s | 3.17, 4.16 |
| 448 | 112 killed (25%) | — | — | failed before the kill: no threads left (below) | — | — |
| 448 | the same, larger datagrams, 600 s allowed | 10 | 2; a stage-0 shard not fetched in time | failed: 34 of 64 tokens in 600 s | — | 3.99, — |
| 448 | the same, 1800 s allowed | 10 | 2 | completed | 24.1 s | 4.13, 4.75 |
| 512 | 128 killed (25%) | 6 | 1 | completed | 18.4 s | 4.68, 5.13 |
| 512 | 256 killed (50%) | 37 | 12, two of them stage-0 shards, 1022 s each | completed | 1014 s | 4.56, 4.58 |
| 512 | 256 killed, chosen so that no node left stores one shard | 48 | 19 | 29 tokens, all correct, then nothing, as it must be | — | 4.73, — |
| 512 | 280 killed (55%; 232 left) | 49 | 17, two of them stage-0 shards, 1022 s each | completed | 1012 s | 4.67, 4.93 |
| 512 | 128 stopped for 60 s, then continued | 11 | 1 | completed | 17.2 s | 5.46, 4.76 |
| 512 | 128 killed (25%), 3 requests at once | 11 | 0 | all three completed | at most 29.2 s | 13-18, 14.8-16.0 |

Every run after the first at 448 nodes used `--set datagram_max=2100` (below). The last at 448 and those at 512 were allowed 1800 s of requests (`--timeout`) for the stage-0 fetches, except the one with a shard stored by no node left (300 s). A stopped node continued without a `WRONG` line. Memory, each node's anonymous, socket and kernel memory at one look: at most 160.2 MiB with one request and 171.7 MiB with three or with nodes stopped, of the 200; no node reached its memory limit. With three requests at once several stages compute at once, which the emulator times as an upper bound ([runtime-240-nodes.md](runtime-240-nodes.md)).

### A node's threads grew with N

In the first run at 448 nodes, 186 nodes ended 42 s into the request with "Resource temporarily unavailable": no thread could be made, the container's 100000 all taken. Every poll period a node tells a node drawn at random the versions of all the records it has ([protocol.md](../protocol.md#records-and-the-directory)), 4 bytes a node: 1792 bytes at 448 nodes. That is more than `datagram_max` (1200), so it goes by TCP (`protocol/node.cpp`), where at 256 nodes (1024 bytes) it is a datagram. The runtime gives each TCP connection a thread at each end and closes it only when it breaks (`runtime/net.cpp`, `runtime/endpoint.cpp`), so each node gains about one connection a second each way and keeps them. A run of 448 nodes with no fault, counting every process's threads every 5 s, measured it: a node's median went from 30 to 194 threads in 62 s, 2.65 a second, and the container's count from 12357 to 87134. Each thread also costs the node kernel memory: at 448 nodes the median rose from 5 to 18 MiB over 600 s and was still rising, against about 1 MiB at 256, on nodes that otherwise use 148-155 MiB of their 200.

With `datagram_max` 2100 the message is a datagram again (IP fragmented, as multicast already is), and a node's threads reach a level and stay there: with one request a node's median is 30-38, the most of any node 117, the container's count at most 20307 at 512 nodes; with three requests, or after nodes were stopped, a median of 71-81 and at most 165 (the container's 46527). Kernel memory median 1.5-3.3 MiB. The only other messages of 1201-2100 bytes are answers that pass on 75-131 records. This is a setting, not a fix: the versions grow with N, and a node keeps a thread for every node it has sent to by TCP.

### A stage-0 shard fetched takes 1022 s

When every node of a shard has failed, the coordinator gives the shard a new node, one shard at a time: a node that already stores the shard if one can be spared, else the lowest-numbered node that can, which then fetches the shard from a node that stores it ([protocol.md](../protocol.md#assign)). In the 448-node run allowed 600 s, the coordinator saw stage 0's shard 4 empty one poll after eight others. Nodes 226 and 227, which store shard 4 and could have failed, had just been given two other shards, which they fetched anyway; shard 4 went to node 229 with a fetch of 11.34 GiB, which 600 s did not hold. Run again with 1800 s allowed, the coordinator saw the ten shards in one poll, gave shard 4 to node 226, fetched only two shards of stages 1 and 7, and the request completed with a 24.1 s pause. In the 512-node runs with 50% and 55% killed, no node that stores stage 0's shards 10 and 11 could be spared (the two left that store them were each the last node of another stage-0 shard, and every node that stores them belongs to stage 0), so both were fetched, 1022 s each, side by side. The new nodes then caught up from the checkpoint at step 16 without recomputing, and the requests completed.

### The emulator at 448 and 512 nodes

Before the kill a token took 3.99-4.27 s at 448 nodes and 4.56-5.46 s at 512 (medians), against 3.17 s at 256 (3.20 s at 240: [runtime-240-nodes.md](runtime-240-nodes.md)); without loss the simulator gives the same time at every N. The first node of each stage, which makes every token and has a core of its own, computed a step 18% slower at 448 than at 256 (0.183 s against 0.155 s; stage 13 0.276 against 0.225 s), while the all-reduces took no longer. At 448 every stage has 32 nodes computing each step, at 256 16 (32 in stages 0 and 1). Why the first nodes are slower is not known: the cores' clock with more of them busy, the caches and memory they share, or the emulator's turns. The times at 448 and 512 are an upper bound of what the devices would take.

## Not fixed here

- The versions a node tells grow with N and go by TCP from about 300 nodes on; idle connections are never closed.
- The coordinator's choice of a new node does not weigh what a fetch costs, and a stage-0 shard's fetch carries the 11.23 GiB read on demand.
- The simulator fetches every shard in the same time.
- Why the emulator slows down with more nodes per hardware thread.
