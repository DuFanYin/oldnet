# Many nodes killed at once: the odds, the simulation, and 256 to 512 emulated nodes

N nodes serve 224 shards (14 stages of 16). Node n's home shard is n mod 224 and its storage holds c shards, the home and the next c − 1. A fraction of the nodes, drawn at random, is killed at once. Can the requests still be completed, bit for bit, and how long do they stop? Three answers, 2026-12-11: the exact odds (`src/analysis/survival_odds.py`), the protocol in the simulation (260 runs), and the runtime's processes on 256, 448 and 512 emulated Milk-V Duo 256M (`experiments.run --emulate duo256m --stages 14 --P 16 --store 5 --storage-mbs 20`, [experiments.md](../experiments.md); the device as in [runtime-240-nodes.md](runtime-240-nodes.md)). Every token any run here gave, simulated or real, was the reference's, and no node logged a WRONG line.

## When it can be done

The requests can be completed exactly when at least 224 nodes are left and every shard is still stored by a node left: a node that does not store a shard fetches it from one that does, so any 224 nodes left can be given the 224 shards. A shard is lost only when every node of the c homes that store it is killed. `survival_odds` counts the kill sets exactly (a dynamic program around the ring of homes), checked against every kill set of small layouts (S 4, 5 and 7) and against 20000 random draws in six layouts; a broken count fails the check.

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

The fraction that can be killed with odds 90%, against the bound the count alone sets (1 − 224/N), from 448 to 1024 nodes: with c = 8 the bound itself, with c = 5 2-8 points below it, with c = 3 21-26 points below: the storage fails first. What c costs: a checkpoint goes from a shard's pusher to the nodes off the shard that store it, about (N/224)(c − 1) of them (8-12 at 512 with c = 5, 0.5 MB each, every 16 tokens), and each node stores c shards.

## The protocol in the simulation

250 runs: N 256, 448, 512, 768 and 1024 (one copy of each shard and 32 more nodes, two copies, two and 64, three and 96, four and 128); c 3 and 5; 10%, 25%, 50%, 75% and the fraction with odds 50% killed at 100 s; seeds 1-5; one request, a 7-token prompt and 64 tokens; 1% of datagrams lost; a step 225 ms, a shard read in 6.9 s and fetched in 11.6 s (`--load-ms 6900 --fetch-ms 11600`, as measured in [runtime-240-nodes.md](runtime-240-nodes.md)). And 10 with the network failing: 512 nodes, c 5, 32 leaf switches, a leaf or the core down for 30 s, half the nodes cut off for 60 s, 25% killed and then a leaf down. Their links did not queue (but those of the line that says they did): a message's bytes took no other message's time. The simulator's links always queue since 2026-12-13; these runs are not made again yet.

- No wrong token. Every run completed exactly when the kill set allowed it, and the feasible runs agree with the odds: 160 against 153.3 expected (z = +1.7).
- The longest pause of a feasible run: median 18.1 s, 90th percentile 38.3 s, the most 51.7 s (1024 nodes, 78% killed, 75 shards given a new node). Every network run completed; its longest pause was at most the outage and 8 s.
- Without loss a token takes the same time at every N (3.31 s). With 1% loss, more nodes are faster (4.34 s at 256, 3.91 s at 1024): a pulled value makes the shard's other nodes push too (rule L), and with more copies a lost push is more often covered (2% of the pushes at 256, 58% at 1024).
- When the links queue (`--queue` then), the checkpoints of the prompt's end do not delay the first token: 6.82-6.84 s with them and without at 256, 448, 512, 768 and 1024 (seed 1), and they add only their own pushes, one message to each node that stores the shard (4104 at 256 to 16424 at 1024; 1807 to 7231 MB), no partial sum pushed again by rule L. Corrected 2026-12-12: this line said they delayed it by 0.2 s at 256, 1.9 s at 512, 2.8 s at 768 and 13.9 s at 1024, with 2.4 times the bytes at 1024. That came from the simulator, not the protocol: it took a receiver's link down for a message when the message was sent, not when it reached the receiver's switch, so a message waiting on its sender's link behind that node's checkpoint copies held the receiver's link, idle, for every message that reached the switch meanwhile (654 ms behind 20 copies at 1024); a stage's all-reduces came late, rule L pushed again, and the bytes grew ([simulation.md](../simulation.md)).
- `datagram_max` 2100 instead of 1200 (the real runs at 448 and 512, below) changes no outcome in the 20 runs at 448 and 512, c 5, 25% and 50% killed; the pauses differ by −3.2 to +11.2 s, by +0.9 s on average.

What the simulation does not see: one fetch time for every shard. A stage-0 shard is 0.11 GiB of weights and 11.23 GiB read on demand (the n-gram table and the token embeddings), and a fetch moves all of it: 1022 s on the 100 Mbit link, not 11.6 s. In the feasible runs at 448 and 512 with c 5 and 25% or 50% killed, 5 of 20 assigned a stage-0 shard to a node that had to fetch it; their real pause would be about 1000 s.

## Real processes

The runtime's processes, each node a Duo 256M, on the 45 hardware threads of CCD 0-2 (the emulator's placement and what it costs: [experiments.md](../experiments.md)). One request, p0 (7 tokens), 64 generated, a checkpoint every 16 tokens; the nodes killed 150 s after the client starts (at token 28-43); `--timeout` the most seconds of requests. Raw output under `runs/runtime/`, by the run's name.

| run | N | at 150 s | shards given a node | fetched | result | the pause | s a token: before, after (medians) |
|---|---|---|---|---|---|---|---|
| `1211-022554-s5-256-k10` | 256 | 26 killed (10%) | 20 | 20, 11.5-11.8 s each | PASS | 31.2 s | 3.17, 4.16 |
| `1211-023155-s5-448-k25` | 448 | 112 killed (25%) | — | — | FAIL: no threads to be had, before the kill (below) | — | — |
| `1211-025532-s5-448-k25-dg` | 448 | the same | 10 | 2; shard 4 of stage 0 not done in 600 s | FAIL: 34 of 64 tokens in its 600 s | — | 3.99, — |
| `1211-031111-s5-448-k25-long` | 448 | the same | 10 | 2 | PASS | 24.1 s | 4.13, 4.75 |
| `1211-032746-s5-512-k25` | 512 | 128 killed (25%) | 6 | 1 | PASS | 18.4 s | 4.68, 5.13 |
| `1211-033507-s5-512-k50` | 512 | 256 killed (50%) | 37 | 12, of them shards 10 and 11 of stage 0 in 1022 s | PASS | 1014 s | 4.56, 4.58 |
| `1211-035900-s5-512-k50x` | 512 | 256 killed, shard 77 stored by none left | 48 | 19 | 29 tokens, all the reference's, then nothing, as it must be | — | 4.73, — |
| `1211-040522-s5-512-k55` | 512 | 280 killed (55%; 232 left) | 49 | 17, of them shards 10 and 11 of stage 0 in 1022 s | PASS | 1012 s | 4.67, 4.93 |
| `1211-042934-s5-512-stop25` | 512 | 128 stopped for 60 s, then continued | 11 | 1 | PASS | 17.2 s | 5.46, 4.76 |
| `1211-043733-s5-512-k25-3req` | 512 | 128 killed (25%), 3 requests (p0, p1, p2) | 11 | 0 | PASS, all three | at most 29.2 s | 13-18, 14.8-16.0 |

`1211-025354-s5-448-short` (448 nodes, no fault, 30 s of requests) measured the threads below. `448-k25-dg`, `448-k25-long` and the 512 runs went with `--set datagram_max=2100` (below); `448-k25-long` and the 512 runs with `--timeout 1800`, for the stage-0 fetches (512-k50x: 300 s). A stopped node continued without a WRONG line. Memory, each node's anonymous, socket and kernel memory at one look: at most 160.2 MiB with one request and 171.7 MiB with three or with nodes stopped, of the 200; no cgroup reached `memory.max`. Three requests at once have several stages computing at once, which the emulator times as an upper bound ([runtime-240-nodes.md](runtime-240-nodes.md)).

### A node's threads grew with N

At 448 nodes, 186 nodes ended 42 s into the request with "Resource temporarily unavailable": no thread could be made, the container's 100000 taken. Every poll period a node tells a node drawn at random the versions of all the records it has ([protocol.md](../protocol.md)), 4 bytes a node: 1792 bytes at 448, more than `datagram_max` (1200), so it goes by TCP (`protocol/node.cpp`), where at 256 (1024 bytes) it is a datagram. The runtime gives each connection a thread at each end and closes it only when it breaks (`runtime/net.cpp`, `runtime/endpoint.cpp`), so each node gains about one connection a second each way and keeps them. Measured with the default (`1211-025354-s5-448-short`, threads of every process every 5 s): a node's median went from 30 to 194 threads in 62 s, 2.65 a second, the container's count from 12357 to 87134. Each thread also costs the node's cgroup kernel memory: at 448 its median rose from 5 to 18 MiB over 600 s and was still rising, against about 1 MiB at 256, on nodes that otherwise use 148-155 MiB of their 200.

With `datagram_max` 2100 the message is a datagram again (IP fragmented, as multicast already is), and a node's threads reach a level and stay there: with one request a node's median 30-38, the most of any node 117, the container's count at most 20307 at 512; with three requests, or after nodes were stopped, a median of 71-81 and at most 165 (the container's 46527). Kernel memory median 1.5-3.3 MiB. Messages of 1201-2100 bytes are otherwise only the answers that pass on 75-131 records. This is a setting, not a fix: the versions grow with N, and a node keeps a thread for every node it has sent to by TCP.

### A stage-0 shard fetched takes 1022 s

R9 gives each shard that has lost all its nodes a node, one shard at a time: a node that stores the shard first, else the lowest-numbered that may go, with a fetch from a node that stores it. In `1211-025532-s5-448-k25-dg` the client saw shard 4 empty one poll after eight others; nodes 226 and 227, which store shard 4 and could have gone, had just been given shards 17 and 119, each fetched anyway; shard 4 went to node 229 with a fetch of 11.34 GiB, which the 600 s did not hold. Run again with a longer timeout (`1211-031111-s5-448-k25-long`) the client saw the ten shards in one poll, gave shard 4 to node 226, fetched only two stage-1 and stage-7 shards, and the request passed with a 24.1 s pause. In `1211-033507-s5-512-k50` and `1211-040522-s5-512-k55` no node that stores shards 10 and 11 could go (the two left that store them, 233 and 455, were each the last node of a stage-0 shard, and every node that stores them is stage 0's), so they were fetched, 1022 s each, side by side; the new nodes then caught up from the checkpoint at step 16 without a recomputation, and the requests passed.

### The emulator at 448 and 512

Before the kill a token took 3.99-4.27 s at 448 and 4.56-5.46 s at 512 (medians), against 3.17 s at 256 (3.20 s at 240: [runtime-240-nodes.md](runtime-240-nodes.md)); without loss the simulation gives the same time at every N. The stages' first nodes, which make every token and are each alone on a core, computed a step 18% slower at 448 than at 256 (0.183 s against 0.155 s; stage 13, 0.276 against 0.225 s), while the all-reduces took no longer. At 448 every stage has 32 nodes computing each step, at 256 16 (32 in stages 0 and 1). Why the first nodes are slower is not known (the cores' clock with more of them busy, the caches and memory they share, the emulator's turns); the times at 448 and 512 are an upper bound of what the devices would take.

## Not fixed here

- The versions a node tells grow with N and go by TCP from about 300 nodes on; connections are never closed when idle.
- R9 does not weigh what a fetch costs, and a stage-0 shard's fetch carries the 11.23 GiB read on demand.
- The simulation fetches every shard in `fetch_ms`.
- Why the emulator slows with more nodes on a thread.
