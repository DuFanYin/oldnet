# The runtime on 240 compute nodes: a prompt's chunks, requests at once, recomputing, fetching shards

The runtime ([system.md](../system.md)) on 240 compute nodes of 200 MiB of memory, 0.4 GB/s of memory bandwidth, one core 22.4 times slower than a host thread, a 100 Mbit link and storage read at 20 MB/s, performing close to a Milk-V Duo 256M (the spec of that time, as in [fewest-nodes.md](fewest-nodes.md)): 224 shards (14 stages of 16) and 16 more nodes, the second nodes of shards 0-15, 240 processes on the 45 hardware threads of CCD 0-2, all on one switch. `experiments.run --emulate duo256m --stages 14 --P 16 --nodes 240 --store 5 --storage-mbs 20` ([experiments.md](../experiments.md)); 2026-12-10; raw output under `runs/rt/` (each section names its runs). Every run here gave the same tokens as the reference computed in one process, and no node logged a WRONG line.

These runs set the defaults of the settings that the nodes' memory and the links decide (`Settings`, `protocol/settings.h`): the length of a prompt's chunk, the chunks in flight, the requests in their prompt at once, the checkpoint interval, the waits before pulling, the pushing nodes of a shard. They change no rule.

## How far the emulation can be trusted here

240 processes share 45 threads, so each stage of 16 nodes is placed on threads of its own (`experiments.run`, `placement`) and nothing else computes on them while it steps. That is faithful whenever one stage computes at a time: one request decoding, or a prompt with one chunk in flight. When several stages compute at once (several requests, several chunks in flight, recomputing with steps in flight) their nodes share threads: the padding is counted in each thread's CPU time (`model/pad.cpp`), so a node that shares a thread computes slower, and its stage waits for it at every all-reduce.

How much that costs, measured on decoding requests (p0 and p1, 32 tokens each):

| runs | layout | requests | s per token, each | tokens per s, together |
|---|---|---|---|---|
| `1210-081133-b` | 14 × 16, 240 nodes on 45 threads | 1 | 3.20 | 0.31 |
| `1210-103814` | the same | 2, started together | 5.64, 5.56 | 0.36 |
| `1210-104305` | the same | 2, the second 1.6 s later | 5.82, 5.78 | 0.34 |
| `1210-110942-s3a` | 2 × 8, a core each (CPUs 0-15) | 1 | 3.09 | 0.32 |
| `1210-111058-s3b` | the same | 2, one stage step apart | 3.38, 3.43 | 0.59 |

With a core for each node two requests go side by side in different stages and lose 10% each; at 240 nodes the shared threads take almost all of it. So below, anything with several stages computing at once is an upper bound from the emulator, and what the nodes would take is computed from the time of one stage step, measured where one stage computes at a time.

## One request

`1210-081133-b`, p0 (7 tokens), 64 generated: 3.20 s a token, the first after 12.2 s. Summed over the 14 stages, a token is 2.21 s of computing and 0.92 s at all-reduces. Nodes pulled values by name about 1660 times a token (inputs 1154, tokens 506, partial sums none), nearly all answered "not yet": a node waiting for its turn asks every `wait_in_ms`. Rule L sent nothing.

Memory, the most of any node: 147.2 MiB of anonymous, socket and kernel memory at one look; the cgroup's peak, which counts reading the shard, 153.0 MiB. A node's process peaks at 199.7 MiB (node 235): file pages of the n-gram tables it maps, outside its cgroup's charge.

## A prompt's chunks

long0 (256 tokens), 8 generated, nodes of 320 MiB so that memory is measured, not hit.

With one chunk in flight (`chunks_in_flight` 1) only one stage computes at a time:

| `chunk_len` C | runs | s per prompt token | computing | at all-reduces | memory at one look, most | values kept |
|---|---|---|---|---|---|---|
| 8 | `1210-081747-e2-L8` | 1.90 | 0.66 | 1.19 | 149.8 MiB | 2.49 MB |
| 16 | `1210-082701-e2-L16` | 1.69 | 0.47 | 1.17 | 153.9 | 4.33 |
| 32 | `1210-083521-e2-L32` | 1.73 | 0.49 | 1.19 | 161.9 | 8.13 |
| 64 | `1210-084355-e2-L64` | 1.84 | 0.57 | 1.21 | 180.5 | 16.25 |

- The tokens do not depend on C (the four references are the same tokens).
- A prompt is the links' bill: at C ≥ 8 a partial sum is larger than a multicast datagram and goes by TCP to the 15 others, and the all-reduces take 70% of the time whatever C is. Computing gains from C 8 to 16 and not after; why C 64 computes slower is not known.
- Stage 0's nodes hold the most socket memory (20.3 MiB at C 64): its pushing nodes send to the 31 other nodes of their stage, twice as many as elsewhere.

More chunks in flight let several stages work on the prompt at once:

| C, `chunks_in_flight` | runs | first token | memory at one look, most | values kept |
|---|---|---|---|---|
| 16, 1 | `1210-082701-e2-L16` | 431.7 s | 153.9 MiB | 4.33 MB |
| 16, 2 | `1210-085424-e2c-w2` | 233.2 | 154.4 | 5.51 |
| 16, 4 | `1210-093503-e2d-w4` | 163.8 | 157.0 | 8.00 |
| 16, 14 | `1210-093841-e2d-w14` | 145.7 | 167.4 | 20.58 |
| 8, 14 | `1210-094433-e2e-l8w14` | 155.7 | 156.6 | 10.62 |

Each chunk more in flight keeps 1.25 MB more values at C 16. Past two chunks in flight the emulator shares threads (above), so the nodes' time comes from a stage step, t(C) = a + b·C, fitted on the runs with one chunk in flight (C 8: 1.086 s, C 16: 1.93 s; a = 0.242 s, b = 0.106 s). With M = prompt / C chunks, a prompt takes about (M + 13)·t(C) once `chunks_in_flight` reaches the 14 stages, and `chunks_in_flight` chunks every 14 stage steps below that. The formula gives 218 s for C 16 with two chunks in flight, against 233 s measured (where two stages share only three threads).

| C, `chunks_in_flight` | 256 tokens | 2048 tokens |
|---|---|---|
| 16, 1 | 432 s | 3459 s |
| 16, 4 | 114 | 880 |
| 16, 8 | 68 | 446 |
| 16, 14 | 56 | 272 |
| 8, 14 | 49 | 292 |

What a node keeps in flight is about C × `chunks_in_flight` tokens' values, and what fills the pipeline is `chunks_in_flight` reaching the stages: the two are chosen together. 16 with 14 in flight comes to about 183 MiB with the requests below (167.2 measured with one chunk in flight, plus 1.25 MB for each chunk more), over the memory line; 8 with 14 is the fastest under it for 256 tokens and within 7% of the fastest for 2048. **`chunk_len` 8, `chunks_in_flight` 14.**

The memory line: a node's anonymous, socket and kernel memory at one look (sampled every 0.5 s), the most of any node, plus two requests decoding (6 MiB each) and 10 MiB to spare, within the 200 MiB: 178 MiB with one prompt alone. Several requests at once are measured directly below and must stay under it too.

## Requests at once

p1 from the start and two 256-token prompts 5 s later (long0, long1), 32 tokens each, nodes of 200 MiB:

| C, `chunks_in_flight`, `n_pre` | runs | memory at one look, most | cgroup peak | values kept |
|---|---|---|---|---|
| 16, 1, 1 | `1210-085935-e3-pre1` | 167.2 MiB | 169.2 | 7.24 MB |
| 16, 1, 2 | `1210-091756-e3-pre2` | 165.3 | 168.0 | 8.21 |
| 8, 14, 1 | `1210-094827-e3b-pre1` | 168.2 | 171.1 | 11.45 |
| 8, 14, 2 | `1210-095830-e3b-pre2` | 170.9 | 173.2 | 16.12 |
| 8, 14, 2 | `1210-101237-e3b-pre2-q` | 172.1 | 176.0 | 16.84 |

No node was killed and all are under the line. Their times are the emulator's upper bound (several stages at once), so `n_pre` is set by the formula: with 14 chunks in flight one prompt already fills the pipeline, two prefilled at once take as long as one after the other, and one after the other gives the first its token sooner. **`n_pre` 1.**

In the simulation (3 stages of 3 shards, two requests of 20 tokens, the second 0.4 s later: `simulate --stages 3 --P 3 --replication 2 --spares 4 --store 3 --n-gen 40 --requests 2 --stagger 0.4`), `n_pre` 1 lets the second request start when the first is through its prompt (its last stage past step M − 1 + `retention_chunks`): just when the first comes back to stage 0. From there the two are in the same stage at every step and shard its nodes at the all-reduces: 1.31 s a token each, for the whole request, against 0.81 s with no limit, where they go half a ring apart. Two requests decoding in the emulator (the first section) lost as much, put down to the shared threads; how much of that was the same locking was not taken apart. When the second request starts on nodes that share no threads, and in what phase, was not measured.

### A prompt's prefill slows the requests decoding

Measured where every node has a core (2 × 8 nodes, `chunk_len` 8): p0 decoding, long0 starting 8 s later.

| `chunks_in_flight` | runs | long0's first token | p0 meanwhile, s per token |
|---|---|---|---|
| 1 | `1210-111327-s4-w1` | 326.5 s | 9.19 |
| 2 (the pipeline full) | `1210-112021-s4-w2` | 178.9 | 10.42 |

p0 alone takes 3.09 s a token. While a prompt is prefilled it takes three times as long, nearly whatever `chunks_in_flight` is; more chunks in flight make that time shorter. The cause is in the protocol, not the emulator: a node gives its CPU to another request only at an all-reduce (`runtime/compute.h`), and a chunk's computing between two all-reduces is much longer than a decode step's. A decode step's all-reduces (0.64 s a token alone) wait for the nodes still in a chunk's piece (3.3-3.9 s). Letting a decode step go first changes how a node shards its CPU; left for later.

## A shard lost: fetching it, recomputing

Node 117 is killed (shard 117 in stage 7, the shard's only node). The 16 nodes beyond the shards store stage 0's shards, so the coordinator's new node for the shard fetches the shard first, from a node that stores it (node 113): 0.13 GiB over the 100 Mbit link in 11.6 s (12 MB/s), then read into memory at the storage's 20 MB/s in 6.9 s. With `failure_timeout_ms` (4 s) before the coordinator takes the shard for gone, about 22.7 s pass before the shard can compute again, whatever comes after. p0 (7 tokens) generating 32 or 120 tokens before the kill, or long0 (256 tokens, `chunk_len` 8, `chunks_in_flight` 14) and 8 generated:

| runs | killed after | checkpoints every | the request | longest pause | computed |
|---|---|---|---|---|---|
| `1210-112545-e4-n32` | token 32 | none | recomputed from nothing | 85.4 s | about 33 s |
| `1210-113040-e4-n120` | token 120 | none | recomputed from nothing | 224.7 | about 53 |
| `1210-114221-e4-n120-c16` | token 120 | 16 tokens | caught up, no recomputation | 21.1 | 21 |
| `1210-115134-e4-n120-c32` | token 120 | 32 tokens | recomputed from the checkpoint at token 96 | 57.4 | about 32 |
| `1210-120115-e4-long` | token 8 | none | recomputed from nothing | 198.0 | about 77 |
| `1210-120829-e4-long-c16` | token 8 | 16 tokens | caught up, no recomputation | 25.2 | 25 |

Recomputing has every stage computing at once, so its emulated time is an upper bound (above); the computed column adds 0.225 s for each stage step on the critical path (a decode stage step) and the prompt formula above to the 22.7 s. A node that catches up computes alone, which the emulator times faithfully.

A shard that loses its node costs a recomputation unless every shard has a checkpoint no more than `retention_steps` steps back (16: the inputs further back are gone): with checkpoints at most every `retention_steps` tokens the pause is the fetch, the read and catching up, about 21-25 s on these nodes whatever the request's length; without them it grows with the request, 53 s at 127 positions and about 77 s for a 256-token prompt.

Shards fetched at once (p0, 48 generated, killed after token 21, no checkpoints):

| runs | killed | fetched | recomputed | longest pause | computed |
|---|---|---|---|---|---|
| `1210-124520-e5-8` | 8 shards in 8 stages (21, 40, 59, 78, 97, 136, 155, 174) | from 8 different nodes, 11.6-11.8 s each | 20.1 s after the shards were assigned | 72.4 s | about 32 s |
| `1210-124954-e5-src` | nodes 116, 120, 121 | 116 from node 112 in 11.6 s; 120 and 121 both from node 117, in 21.3 and 23.0 s | 31.2 s after | 78.8 | about 43 |

Fetches from different nodes go side by side at the link's speed. These runs chose a source by its number, not by what it was already sending: two fetches from one source took twice as long, and the recomputation came 11 s later. Since commit 4d697d3 a coordinator copies from a ready node that stores the shard, the one it has the fewest copies going from first (in the simulation, seed 1006 of the random faults: 61.0 s to 52.0 s); not run again here.

## Checkpoints

With `checkpoint_every` C ([protocol.md](../protocol.md#checkpoints)), every shard's KV cache is checkpointed at the prompt's last step and every C generated tokens after it; the node writes it to its storage and its pushing node sends it to the 4 nodes that store the shard. A checkpoint holds the positions the request has used (commit 407957c): a shard's recurrent layers are 268 KiB whatever the length, its attention layer (10 of the 14 stages have one) 1344 B a position; a stage without one, 402 KiB. Before, a checkpoint held all 2048 positions: 2.95 MiB, 2.2 MB on average. p0, 64 generated, no fault:

| C | runs | s per token | first token | longest pause | memory at one look, most / median | checkpoints pushed |
|---|---|---|---|---|---|---|
| none | `1210-155110-r-e6-c0` | 3.21 | 12.3 s | 3.4 s | 147.3 / 146.7 MiB | 0 |
| 16 | `1210-155518-r-e6-c16` | 3.16 | 12.4 | 3.7 | 150.3 / 147.5 | 3856 (1.4 GB) |
| 16, all positions (before) | `1210-135838-e6-c16` | 3.56 | 14.8 | 7.6 | 180.9 / 166.4 | 3872 (8.4 GB) |
| 8, all positions | `1210-123907-e6-c8f` | 3.83 | 14.2 | 7.5 | 183.2 / 168.1 | 7691 (16.8 GB) |

- A checkpoint step costs about 0.37 s: the gaps before and after tokens 16, 32 and 48 against the median gap, 3.14 s (5.2 s with all positions; 0.02 s, counted the same way, without checkpoints). The two runs differ less than runs do: the checkpoint steps add 0.5% to the request. The bytes are 6 times fewer and the cost 14 times less; besides the bytes, a node's storage now all-reduces a checkpoint and drops its pages from the page cache (commit 5408659), and a checkpoint is packed in one allocation and not copied unless a snapshot is asked for too (407957c). What each gives was not taken apart.
- The three requests of "Requests at once" with checkpoints every 16 (`1210-155922-r-e3s-c16`, 0.50 MB a checkpoint): no node killed, no cgroup at memory.max, 173.2 MiB at one look, the cgroups' peak at most 175.2 MiB. Without checkpoints (`1210-144209-e3d-defaults`) 167.9 and 170.0; with all positions (`1210-134737-e3s-pre1-c16`) the cgroup killed node 226 at 431.6 s and 160 of the 240 cgroups reached memory.max. The tokens' times are within 1.4% of the run without checkpoints.
- A 256-token prompt (long0, no fault, 2 generated), with checkpoints every 16 and without, in turn: first token 164.0 and 167.4 s with (`1210-162451-ab-c16-1`, `1210-163135-ab-c16-2`), 168.2 and 164.4 without (`1210-162810-ab-c0-1`, `1210-163500-ab-c0-2`). The prompt's checkpoint does not delay the prompt.
- A shard lost with checkpoints every 16 (node 117, as in the section above). `1210-160956-r-e4-n120-c16`: the new node went on from the checkpoint at token 112; 25.8 s from the kill to the next token (27.4 s with all positions, `1210-114221-e4-n120-c16`). Its longest pause, 25.2 s, is longer than that run's 21.1 s only because the kill fell just after a token: there a token still came 6.4 s after the kill, and the pause counts from it. `1210-161824-r-e4-long-c16`: from the prompt's checkpoint, a pause of 26.2 s. Without checkpoints both recompute: 224.7 and 198.0 s.
- Before checkpoints were written by a thread of their own (commit 2f7c6d6), a node's loop wrote them and the kernel held it for up to 2.8 s for its cgroup's dirty pages: `1210-121758` (C 8) assigned 27 shards whose nodes were there, at 4.16 s a token.

**`checkpoint_every` 16** (it was 0, as checkpoints of all positions did not fit with several requests). Checkpoints of the positions used fit with three requests, with 24.8 MiB left on the tightest node, and cost about 0.37 s a checkpoint step. With them a lost shard costs the copy, the read and catching up, about 21-25 s on these nodes whatever the request's length; without them a recomputation, 33-53 s for a short request and 77 s for a 256-token prompt (above). 16 is `retention_steps`, the most that never recomputes.

## Waits before pulling, pushing nodes

No loss, p0, 64 generated (pulls by name per token generated):

| setting | runs | s per token | pulls by name: partial sums, inputs, tokens |
|---|---|---|---|
| the defaults (`partial_timeout_ms` 50, `wait_in_ms` 500) | `1210-081133-b` | 3.20 | 0, 1154, 506 |
| `wait_in_ms` 2000 | `1210-125841-e7-in2000` | 3.19 | 1, 234, 100 |
| `partial_timeout_ms` 20 | `1210-140308-e7-p20` | 3.20 | 3, 1155, 511 |
| `pushing nodes` 2 | `1210-130246-e8-push2` | 3.20 | 0, 1157, 518 |

Without loss the waits cost nothing but pulls of a few tens of bytes, nearly all answered "not yet". A second pushing node on stage 0's shards (the only shards with a second node) pushes 6% more values and is never needed; where it would help, a pushing node lost, was not measured.

With 1% loss on every link, each way (`--loss 1%`), p0, 32 generated:

| setting | runs | s per token | first token | at all-reduces, a token | pulls by name | shards assigned |
|---|---|---|---|---|---|---|
| the defaults (`partial_timeout_ms` 50, `wait_in_ms` 500) | `1210-130653-e7-loss-p50` | 10.84 | 95.2 s | 8.46 s | 367321 | 35 |
| `partial_timeout_ms` 20 | `1210-131436-e7-loss-p20` | 8.04 | 97.9 | 5.67 | 350210 | 38 |
| `wait_in_ms` 100 | `1210-132055-e7-loss-in100` | 10.49 | 86.2 | 8.15 | 1090890 | 28 |
| `partial_timeout_ms` 20, the relay feature fixed (below) | `1210-142909-e7-loss-p20-f` | 7.42 | 83.1 | 5.06 | 315746 | 0 |

Under loss a token's time goes at the all-reduces. A decode step's partial sum (8 KB) is 6 IP fragments and a prompt step's (35 KB) about 25, so a sum often lacks a fragment and its stage waits at the all-reduce until it pulls it by name (an estimate from the sizes, not measured). Pulling after 20 ms instead of 50 gains 2.8 s a token, all of it at the all-reduces. Pulling a missing input after 100 ms instead of 500 gains 0.35 s at three times the pulls: a node that lacks its input waits for the stage before it anyway. **`partial_timeout_ms` 20, `wait_in_ms` 500, `pushing nodes` 1.**

Without loss, a prompt is where `partial_timeout_ms` 20 costs something. A 256-token prompt alone (long0, chunks of 8, 14 in flight, no checkpoints), in turn twice each: the first token after 167.2 and 166.7 s with 20 (`1210-164246-ab2-new-1`, `1210-165249-ab2-new-2`), 161.6 and 159.7 s with 50 (`1210-164611-ab2-wp50-1`, `1210-165613-ab2-wp50-2`): 3.8% later with 20, which pulled partial sums by name 46178 and 52465 times against 37615 and 37354. In the three requests of "Requests at once" the difference was within the runs' spread. Under loss 20 is 26% faster a token; the default stays 20, the prompt's cost is noted. Why asking sooner slows a prompt was not taken apart.

### The relay feature did not work in the runtime

The first runs under loss assigned 27-39 shards a run though no node failed (four runs, `1210-130653` to `1210-141519`): each time the coordinator had not heard the node for 4.0 s. Neither side's socket buffers dropped anything (`/proc/net/snmp` of every namespace, every second), nor the host's receive queues (`/proc/net/softnet_stat`, every 0.1 s). Captured at the coordinator and at nodes 44 and 89 (`1210-141519-e7-loss-p20-t`): one direct poll of node 44 was lost, so the coordinator, not having heard the node directly for two periods, also asked it through 4 other nodes (the relay feature). Node 44 got the direct poll and the 4 passed on, and sent all 5 answers to node 144, the last node that passed one on; the next period, all 5 to node 7. The coordinator heard none and took the node for gone.

A node passed a relayed message on as it came, its sender still the coordinator's id, and a runtime learns a coordinator's address from the datagrams that say they are from it: the receiver took the relay's address for the coordinator's. And it took the message's sender for the node that passed it on, so it answered directly, not the way the question came, and counted the asker as heard directly. The simulation never saw it: its network wrote each hop's sender into the header. A node now sends everything, what it passes on too, as its own, and the simulation reports a message whose sender is not the one that sends it (commit 3ae1d7e). The same run with the fix assigned no shard and was 5-8% faster a token than the four before it. The nodes on the coordinator's CPU had about half of the assignments: the coordinator's burst of polls delays them, so they read the direct and the relayed copies before answering any (inferred from the captures' timing; not captured on other CPUs).

## Rule L

Whether rule L (a value pushed again to a node that seems behind) should look at the frontmost step only was left to be measured here. What it sent, of all the values pushed:

| runs | what | values by rule L | of the bytes pushed |
|---|---|---|---|
| `1210-081133-b`, the `-e6`, `-e7` and `-e8` runs above | one request decoding | 0-37 | at most 0.04% |
| `1210-081747-e2-L8` ... `1210-084355-e2-L64` | a 256-token prompt, one chunk in flight | 1-108 | at most 0.06% |
| `1210-093503-e2d-w4` | the same, 4 chunks in flight (C 16) | 4416 (593 MB) | 1.3% |
| `1210-093841-e2d-w14` | the same, 14 in flight (C 16) | 8922 (1186 MB) | 2.6% |
| `1210-094433-e2e-l8w14` | the same, 14 in flight (C 8) | 9771 (662 MB) | 1.5% |
| `1210-094827-e3b-pre1` and five more | the three requests, C 8, 14 in flight | 39596-65271 (2.7-4.4 GB) | 2.8-4.6% |
| the loss runs above | 1% loss on every link | 1672-1792 (30-32 MB) | 4.4-4.6% |
| `1210-112545-e4-n32`, `1210-113040-e4-n120` | a recomputation of a short request | 699, 1617 | 0.4-0.6% |
| `1210-120115-e4-long` | a recomputation of a 256-token prompt | 39880 (2.6 GB) | 2.9% |

Rule L sends nothing when one stage computes at a time and nothing is lost. It grows with the stages computing at once, where the emulator shares threads and nodes fall behind one another (an upper bound for these nodes), and with loss. At most 5% of the bytes pushed: **rule L stays as it is.**

## The settings

| setting | was | now | why |
|---|---|---|---|
| `chunk_len` | 64 | 8 | the fastest prompt under the memory line with 14 chunks in flight |
| `chunks_in_flight` | 1 | 14 | one chunk in flight for each stage: a prompt fills the pipeline |
| `n_pre` | 0 (no limit) | 1 | with the pipeline full a second prompt at once gains nothing |
| `checkpoint_every` | 0 | 16 | checkpoints of the positions used fit with three requests and cost 0.37 s a checkpoint step; a lost shard goes on from a checkpoint |
| `partial_timeout_ms` | 50 | 20 | 26% faster under loss, a few pulls more without |
| `wait_in_ms` | 500 | 500 | 100 gains 3% under loss at three times the pulls |
| `pushing nodes` | 1 | 1 | a second one is not needed without faults |
| `failure_timeout_ms` | 4000 | 4000 | no node was taken as failed wrongly once the relay feature and the checkpoints' writes were fixed |

These are now `Settings`' defaults; `experiments.run --chunk-len` and `model-check --chunk-len` follow `chunk_len`. With nothing set, the three requests of "Requests at once" (`1210-144209-e3d-defaults`): the same tokens, no shard assigned, 167.9 MiB at one look, the first tokens and the tokens' times within 0-5% of `1210-094827-e3b-pre1` (set by hand, `partial_timeout_ms` 50). There `partial_timeout_ms` 20 pulls partial sums 2.7 times as often (528559 pulls against 195276; a sum is often more than 20 ms late while several stages compute at once) and gains nothing.

The simulation runs with the defaults too, but its scenarios set `checkpoint_every` 0: they are written for a shard lost being computed again from the start. Three of them were written for the old defaults (`simulator/suite.cpp` says how): q's range is derived again (a prompt of three chunks in flight is computed again 3.6 s sooner), x2 sets `n_pre` 0 (it needs both prompts in stage 0 at once, which `n_pre` 1 orders), and p is a prompt of 40 chunks, not five.

## Not settled

In the three runs with two prompts prefilled at once (`n_pre` 2, no loss, no checkpoints), `1210-095830-e3b-pre2` assigned 8 shards at one moment (139.5 s: shards 86, 138, 139, 141, 157, 182, 183, 184) though their nodes ran on. Their nodes were on CPUs 12, 18-20, 22 and 48, none a coordinator's, unlike the assignments of the relay bug above (one at a time, half of them on the coordinator's CPU); that run recorded nothing more. Of the 4 shards assigned in `1210-101237-e3b-pre2-q`, two had their nodes on a coordinator's CPU, as with the relay bug; `1210-133719-e3b-pre2-w`, sampled, assigned none. This combination was not run again after the relay fix.
