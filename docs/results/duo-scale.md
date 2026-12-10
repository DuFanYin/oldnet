# Results at the Duo's scale: segments, conversations at once, recomputing, copies

The runtime ([system.md](../system.md)) on 240 real processes: 224 seats (14 groups of 16) and 16 more nodes, the second nodes of seats 0-15, emulated Milk-V Duo 256M nodes as in [fewest-nodes.md](fewest-nodes.md) (200 MiB each, a 100 Mbit port, the CPU padded and memory bandwidth capped) on the 45 hardware threads of CCD 0-2, all on one switch. `lab/rt.py --emulate duo256m --groups 14 --P 16 --nodes 240 --store 5 --storage-mbs 20` ([lab.md](../lab.md)); 2026-12-10; raw output under `runs/rt/` (each section names its runs). Every run here gave the same tokens as the reference made without swarm, and no node logged a WRONG line.

These runs set the defaults of the settings that the nodes' memory and the links decide (`Settings`, `swarm/core/layout.h`): the length of a prompt's segment, the segments in flight, the conversations filling a prompt at once, the save interval, the waits before asking, the pushers of a seat. They change no rule.

## How far the emulation can be trusted here

240 processes share 45 threads, so each group of 16 nodes is placed on threads of its own (`lab/rt.py`, `placement`) and nothing else computes on them while it steps. That is faithful whenever one group computes at a time: one conversation decoding, or a prompt with one segment in flight. When several groups compute at once (several conversations, several segments in flight, recomputing with steps in flight) their nodes share threads: the padding is counted in each thread's CPU time (`model/pad.cpp`), so a node that shares a thread computes slower, and its group waits for it at every sync.

How much that costs, measured on decoding conversations (p0 and p1, 32 tokens each):

| runs | layout | conversations | s per token, each | tokens per s, together |
|---|---|---|---|---|
| `1210-081133-b` | 14 × 16, 240 nodes on 45 threads | 1 | 3.20 | 0.31 |
| `1210-103814` | the same | 2, started together | 5.64, 5.56 | 0.36 |
| `1210-104305` | the same | 2, the second 1.6 s later | 5.82, 5.78 | 0.34 |
| `1210-110942-s3a` | 2 × 8, a core each (CPUs 0-15) | 1 | 3.09 | 0.32 |
| `1210-111058-s3b` | the same | 2, one group step apart | 3.38, 3.43 | 0.59 |

With a core for each node two conversations go side by side in different groups and lose 10% each; at 240 nodes the shared threads take almost all of it. So below, anything with several groups computing at once is an upper bound from the emulator, and the Duo's time is computed from the time of one group step, measured where one group computes at a time.

## One conversation

`1210-081133-b`, p0 (7 tokens), 64 generated: 3.20 s a token, the first after 12.2 s. Summed over the 14 groups, a token is 2.21 s of computing and 0.92 s at syncs. Nodes asked for values by name about 1660 times a token (inputs 1154, tokens 506, partial sums none), nearly all answered "not yet": a node waiting for its turn asks every `wait_in_ms`. Rule L sent nothing.

Memory, the most of any node: 147.2 MiB of anonymous, socket and kernel memory at one look; the cgroup's peak, which counts reading the share, 153.0 MiB. A node's process peaks at 199.7 MiB (node 235): file pages of the n-gram tables it maps, outside its cgroup's charge.

## A prompt's segments

long0 (256 tokens), 8 generated, nodes of 320 MiB so that memory is measured, not hit.

With one segment in flight (`W_seg` 1) only one group computes at a time:

| `seg_len` L | runs | s per prompt token | computing | at syncs | memory at one look, most | values kept |
|---|---|---|---|---|---|---|
| 8 | `1210-081747-e2-L8` | 1.90 | 0.66 | 1.19 | 149.8 MiB | 2.49 MB |
| 16 | `1210-082701-e2-L16` | 1.69 | 0.47 | 1.17 | 153.9 | 4.33 |
| 32 | `1210-083521-e2-L32` | 1.73 | 0.49 | 1.19 | 161.9 | 8.13 |
| 64 | `1210-084355-e2-L64` | 1.84 | 0.57 | 1.21 | 180.5 | 16.25 |

- The tokens do not depend on L (the four references are the same tokens).
- A prompt is the links' bill: at L ≥ 8 a partial sum is larger than a multicast datagram and goes by TCP to the 15 others, and the syncs take 70% of the time whatever L is. Computing gains from L 8 to 16 and not after; why L 64 computes slower is not known.
- Group 0's nodes hold the most socket memory (20.3 MiB at L 64): its pushers send to the 31 other nodes of their group, twice as many as elsewhere.

More segments in flight let several groups work on the prompt at once:

| L, `W_seg` | runs | first token | memory at one look, most | values kept |
|---|---|---|---|---|
| 16, 1 | `1210-082701-e2-L16` | 431.7 s | 153.9 MiB | 4.33 MB |
| 16, 2 | `1210-085424-e2c-w2` | 233.2 | 154.4 | 5.51 |
| 16, 4 | `1210-093503-e2d-w4` | 163.8 | 157.0 | 8.00 |
| 16, 14 | `1210-093841-e2d-w14` | 145.7 | 167.4 | 20.58 |
| 8, 14 | `1210-094433-e2e-l8w14` | 155.7 | 156.6 | 10.62 |

Each segment more in flight keeps 1.25 MB more values at L 16. Past two segments in flight the emulator shares threads (above), so the Duo's time comes from a group step, t(L) = a + b·L, fitted on the runs with one segment in flight (L 8: 1.086 s, L 16: 1.93 s; a = 0.242 s, b = 0.106 s). With S = prompt / L segments, a prompt takes about (S + 13)·t(L) once `W_seg` reaches the 14 groups, and w segments every 14 group steps below that. The formula gives 218 s for L 16 with two segments in flight, against 233 s measured (where two groups share only three threads).

| L, `W_seg` | 256 tokens | 2048 tokens |
|---|---|---|
| 16, 1 | 432 s | 3459 s |
| 16, 4 | 114 | 880 |
| 16, 8 | 68 | 446 |
| 16, 14 | 56 | 272 |
| 8, 14 | 49 | 292 |

What a node keeps in flight is about L × `W_seg` tokens' values, and what fills the pipeline is `W_seg` reaching the groups: the two are chosen together. 16 with 14 in flight comes to about 183 MiB with the conversations below (167.2 measured with one segment in flight, plus 1.25 MB for each segment more), over the memory line; 8 with 14 is the fastest under it for 256 tokens and within 7% of the fastest for 2048. **`seg_len` 8, `W_seg` 14.**

The memory line: a node's anonymous, socket and kernel memory at one look (sampled every 0.5 s), the most of any node, plus two conversations decoding (6 MiB each) and 10 MiB to spare, within the 200 MiB: 178 MiB with one prompt alone. Several conversations at once are measured directly below and must stay under it too.

## Conversations at once

p1 from the start and two 256-token prompts 5 s later (long0, long1), 32 tokens each, nodes of 200 MiB:

| L, `W_seg`, `n_pre` | runs | memory at one look, most | cgroup peak | values kept |
|---|---|---|---|---|
| 16, 1, 1 | `1210-085935-e3-pre1` | 167.2 MiB | 169.2 | 7.24 MB |
| 16, 1, 2 | `1210-091756-e3-pre2` | 165.3 | 168.0 | 8.21 |
| 8, 14, 1 | `1210-094827-e3b-pre1` | 168.2 | 171.1 | 11.45 |
| 8, 14, 2 | `1210-095830-e3b-pre2` | 170.9 | 173.2 | 16.12 |
| 8, 14, 2 | `1210-101237-e3b-pre2-q` | 172.1 | 176.0 | 16.84 |

No node was killed and all are under the line. Their times are the emulator's upper bound (several groups at once), so `n_pre` is set by the formula: with 14 segments in flight one prompt already fills the pipeline, two filled at once take as long as one after the other, and one after the other gives the first its token sooner. **`n_pre` 1.**

In the drill (3 groups of 3 seats, two conversations of 20 tokens, the second 0.4 s later: `swarm-drill --groups 3 --P 3 --copies 2 --spares 4 --store 3 --n-gen 40 --convs 2 --stagger 0.4`), `n_pre` 1 lets the second conversation start when the first is through its prompt (its last group past step M − 1 + `K_seg`): just when the first comes back to group 0. From there the two are in the same group at every step and share its nodes at the syncs: 1.31 s a token each, for the whole conversation, against 0.81 s with no limit, where they go half a ring apart. Two conversations decoding in the emulator (the first section) lost as much, put down to the shared threads; how much of that was the same locking was not taken apart. When the Duo's second conversation starts, and in what phase, was not measured.

### A prompt being filled slows the conversations decoding

Measured where every node has a core (2 × 8 nodes, `seg_len` 8): p0 decoding, long0 starting 8 s later.

| `W_seg` | runs | long0's first token | p0 meanwhile, s per token |
|---|---|---|---|
| 1 | `1210-111327-s4-w1` | 326.5 s | 9.19 |
| 2 (the pipeline full) | `1210-112021-s4-w2` | 178.9 | 10.42 |

p0 alone takes 3.09 s a token. While a prompt is filled it takes three times as long, nearly whatever `W_seg` is; more segments in flight make that time shorter. The cause is in the protocol, not the emulator: a node gives its CPU to another conversation only at a sync (`swarm/runtime/compute.h`), and a segment's computing between two syncs is much longer than a decode step's. A decode step's syncs (0.64 s a token alone) wait for the nodes still in a segment's piece (3.3-3.9 s). Letting a decode step go first changes how a node shares its CPU; left for later.

## A seat lost: copying its share, recomputing

Node 117 is killed (seat 117 in group 7, the seat's only node). The 16 nodes beyond the seats store group 0's shares, so the client's new node for the seat copies the share first, from a node that stores it (node 113): 0.13 GiB over the 100 Mbit link in 11.6 s (12 MB/s), then read into memory at the storage's 20 MB/s in 6.9 s. With `gone_ms` (4 s) before the client takes the seat for gone, about 22.7 s pass before the seat can compute again, whatever comes after. p0 (7 tokens) generating 32 or 120 tokens before the kill, or long0 (256 tokens, `seg_len` 8, `W_seg` 14) and 8 generated:

| runs | killed after | saves every | the conversation | longest pause | the Duo |
|---|---|---|---|---|---|
| `1210-112545-e4-n32` | token 32 | none | started over from nothing | 85.4 s | about 33 s |
| `1210-113040-e4-n120` | token 120 | none | started over from nothing | 224.7 | about 53 |
| `1210-114221-e4-n120-c16` | token 120 | 16 tokens | caught up, no start-over | 21.1 | 21 |
| `1210-115134-e4-n120-c32` | token 120 | 32 tokens | started over from the save at token 96 | 57.4 | about 32 |
| `1210-120115-e4-long` | token 8 | none | started over from nothing | 198.0 | about 77 |
| `1210-120829-e4-long-c16` | token 8 | 16 tokens | caught up, no start-over | 25.2 | 25 |

Recomputing has every group computing at once, so its emulated time is an upper bound (above); the Duo's column adds 0.225 s for each group step on the critical path (a decode group step) and the prompt formula above to the 22.7 s. A node that catches up computes alone, which the emulator times faithfully.

A seat that loses its node costs a start-over unless every seat has a save no more than `K` steps back (`K` = 16: the inputs further back are gone): with saves every C ≤ K tokens the pause is the copy, the read and catching up, about 21-25 s on the Duo whatever the conversation's length; without them it grows with the conversation, 53 s at 127 positions and about 77 s for a 256-token prompt.

Shares copied at once (p0, 48 generated, killed after token 21, no saves):

| runs | killed | copied | started over | longest pause | the Duo |
|---|---|---|---|---|---|
| `1210-124520-e5-8` | 8 seats in 8 groups (21, 40, 59, 78, 97, 136, 155, 174) | from 8 different nodes, 11.6-11.8 s each | 20.1 s after the seats were filled | 72.4 s | about 32 s |
| `1210-124954-e5-src` | nodes 116, 120, 121 | 116 from node 112 in 11.6 s; 120 and 121 both from node 117, in 21.3 and 23.0 s | 31.2 s after | 78.8 | about 43 |

Copies from different nodes go side by side at the link's speed. These runs chose a source by its number, not by what it was already sending: two copies from one source took twice as long, and the start-over came 11 s later. Since commit 4d697d3 a client copies from a ready node that stores the share, the one it has the fewest copies going from first (in the drill, seed 1006 of the random faults: 61.0 s to 52.0 s); not run again here.

## Saves

M45: with `save_every` C, every seat's state is saved at the prompt's last step and every C generated tokens after it; the node writes it to its storage and its pusher sends it to the 4 nodes that store the seat's share. A save holds the positions the conversation has used (commit 407957c): a seat's recurrent layers are 268 KiB whatever the length, its attention layer (10 of the 14 groups have one) 1344 B a position; a group without one, 402 KiB. Before, a save held all 2048 positions: 2.95 MiB, 2.2 MB on average. p0, 64 generated, no fault:

| C | runs | s per token | first token | longest pause | memory at one look, most / median | saves pushed |
|---|---|---|---|---|---|---|
| none | `1210-155110-r-e6-c0` | 3.21 | 12.3 s | 3.4 s | 147.3 / 146.7 MiB | 0 |
| 16 | `1210-155518-r-e6-c16` | 3.16 | 12.4 | 3.7 | 150.3 / 147.5 | 3856 (1.4 GB) |
| 16, all positions (before) | `1210-135838-e6-c16` | 3.56 | 14.8 | 7.6 | 180.9 / 166.4 | 3872 (8.4 GB) |
| 8, all positions | `1210-123907-e6-c8f` | 3.83 | 14.2 | 7.5 | 183.2 / 168.1 | 7691 (16.8 GB) |

- A save step costs about 0.37 s: the gaps before and after tokens 16, 32 and 48 against the median gap, 3.14 s (5.2 s with all positions; 0.02 s, counted the same way, without saves). The two runs differ less than runs do: the save steps add 0.5% to the conversation. The bytes are 6 times fewer and the cost 14 times less; besides the bytes, a node's storage now syncs a save and drops its pages from the page cache (commit 5408659), and a save is packed in one allocation and not copied unless a snapshot is asked for too (407957c). What each gives was not taken apart.
- The three conversations of "Conversations at once" with saves every 16 (`1210-155922-r-e3s-c16`, 0.50 MB a save): no node killed, no cgroup at memory.max, 173.2 MiB at one look, the cgroups' peak at most 175.2 MiB. Without saves (`1210-144209-e3d-defaults`) 167.9 and 170.0; with all positions (`1210-134737-e3s-pre1-c16`) the cgroup killed node 226 at 431.6 s and 160 of the 240 cgroups reached memory.max. The tokens' times are within 1.4% of the run without saves.
- A 256-token prompt (long0, no fault, 2 generated), with saves every 16 and without, in turn: first token 164.0 and 167.4 s with (`1210-162451-ab-c16-1`, `1210-163135-ab-c16-2`), 168.2 and 164.4 without (`1210-162810-ab-c0-1`, `1210-163500-ab-c0-2`). The prompt's save does not delay the prompt.
- A seat lost with saves every 16 (node 117, as in the section above). `1210-160956-r-e4-n120-c16`: the new node went on from the save at token 112; 25.8 s from the kill to the next token (27.4 s with all positions, `1210-114221-e4-n120-c16`). Its longest pause, 25.2 s, is longer than that run's 21.1 s only because the kill fell just after a token: there a token still came 6.4 s after the kill, and the pause counts from it. `1210-161824-r-e4-long-c16`: from the prompt's save, a pause of 26.2 s. Without saves both start over: 224.7 and 198.0 s.
- Before saves were written by a thread of their own (commit 2f7c6d6), a node's loop wrote them and the kernel held it for up to 2.8 s for its cgroup's dirty pages: `1210-121758` (C 8) filled 27 seats whose nodes were there, at 4.16 s a token.

**`save_every` 16** (M53; it was 0, as saves of all positions did not fit with several conversations). Saves of the positions used fit with three conversations, with 24.8 MiB left on the tightest node, and cost about 0.37 s a save step. With them a lost seat costs the copy, the read and catching up, about 21-25 s on the Duo whatever the conversation's length; without them a start-over, 33-53 s for a short conversation and 77 s for a 256-token prompt (above). 16 is `K`, the most that never starts over.

## Waits before asking, pushers

No loss, p0, 64 generated (asks by name per token generated):

| setting | runs | s per token | asks by name: parts, inputs, tokens |
|---|---|---|---|
| the defaults (`wait_part_ms` 50, `wait_in_ms` 500) | `1210-081133-b` | 3.20 | 0, 1154, 506 |
| `wait_in_ms` 2000 | `1210-125841-e7-in2000` | 3.19 | 1, 234, 100 |
| `wait_part_ms` 20 | `1210-140308-e7-p20` | 3.20 | 3, 1155, 511 |
| `pushers` 2 | `1210-130246-e8-push2` | 3.20 | 0, 1157, 518 |

Without loss the waits cost nothing but asks of a few tens of bytes, nearly all answered "not yet". A second pusher on group 0's seats (the only seats with a second node) pushes 6% more values and is never needed; where it would help, a pusher lost, was not measured.

With 1% loss on every link, each way (`--loss 1%`), p0, 32 generated:

| setting | runs | s per token | first token | at syncs, a token | asks by name | seats filled |
|---|---|---|---|---|---|---|
| the defaults (`wait_part_ms` 50, `wait_in_ms` 500) | `1210-130653-e7-loss-p50` | 10.84 | 95.2 s | 8.46 s | 367321 | 35 |
| `wait_part_ms` 20 | `1210-131436-e7-loss-p20` | 8.04 | 97.9 | 5.67 | 350210 | 38 |
| `wait_in_ms` 100 | `1210-132055-e7-loss-in100` | 10.49 | 86.2 | 8.15 | 1090890 | 28 |
| `wait_part_ms` 20, the relay layer fixed (below) | `1210-142909-e7-loss-p20-f` | 7.42 | 83.1 | 5.06 | 315746 | 0 |

Under loss a token's time goes at the syncs. A decode step's partial sum (8 KB) is 6 IP fragments and a prompt step's (35 KB) about 25, so a sum often lacks a fragment and its group waits at the sync until it asks for it by name (an estimate from the sizes, not measured). Asking after 20 ms instead of 50 gains 2.8 s a token, all of it at the syncs. Asking for a missing input after 100 ms instead of 500 gains 0.35 s at three times the asks: a node that lacks its input waits for the group before it anyway. **`wait_part_ms` 20, `wait_in_ms` 500, `pushers` 1.**

Without loss, a prompt is where `wait_part_ms` 20 costs something. A 256-token prompt alone (long0, segments of 8, 14 in flight, no saves), in turn twice each: the first token after 167.2 and 166.7 s with 20 (`1210-164246-ab2-new-1`, `1210-165249-ab2-new-2`), 161.6 and 159.7 s with 50 (`1210-164611-ab2-wp50-1`, `1210-165613-ab2-wp50-2`): 3.8% later with 20, which asked for partial sums by name 46178 and 52465 times against 37615 and 37354. In the three conversations of "Conversations at once" the difference was within the runs' spread. Under loss 20 is 26% faster a token; the default stays 20, the prompt's cost is noted. Why asking sooner slows a prompt was not taken apart.

### The relay layer did not work in the runtime

The first runs under loss filled 27-39 seats a run though no node failed (four runs, `1210-130653` to `1210-141519`): each time the client had not heard the node for 4.0 s. Neither side's socket buffers dropped anything (`/proc/net/snmp` of every namespace, every second), nor the host's receive queues (`/proc/net/softnet_stat`, every 0.1 s). Captured at the client and at nodes 44 and 89 (`1210-141519-e7-loss-p20-t`): one direct poll of node 44 was lost, so the client, not having heard the node directly for two periods, also asked it through 4 other nodes (the relay layer, M47). Node 44 got the direct poll and the 4 passed on, and sent all 5 answers to node 144, the last node that passed one on; the next period, all 5 to node 7. The client heard none and took the node for gone.

A node passed a relayed message on as it came, its sender still the client's id, and a runtime learns a client's address from the datagrams that say they are from it: the receiver took the relay's address for the client's. And it took the message's sender for the node that passed it on, so it answered directly, not the way the question came, and counted the asker as heard directly. The drill never saw it: its network wrote each hop's sender into the header. A node now sends everything, what it passes on too, as its own, and the drill reports a message whose sender is not the one that sends it (commit 3ae1d7e). The same run with the fix filled no seat and was 5-8% faster a token than the four before it. The nodes on the client's CPU had about half of the fills: the client's burst of polls delays them, so they read the direct and the relayed copies before answering any (inferred from the captures' timing; not captured on other CPUs).

## Rule L

M50 left rule L (a value pushed again to a node that seems behind) to be measured here before deciding whether it should look at the frontmost step only. What it sent, of all the values pushed:

| runs | what | values by rule L | of the bytes pushed |
|---|---|---|---|
| `1210-081133-b`, the E6-E8 runs above | one conversation decoding | 0-37 | at most 0.04% |
| `1210-081747-e2-L8` ... `1210-084355-e2-L64` | a 256-token prompt, one segment in flight | 1-108 | at most 0.06% |
| `1210-093503-e2d-w4` | the same, 4 segments in flight (L 16) | 4416 (593 MB) | 1.3% |
| `1210-093841-e2d-w14` | the same, 14 in flight (L 16) | 8922 (1186 MB) | 2.6% |
| `1210-094433-e2e-l8w14` | the same, 14 in flight (L 8) | 9771 (662 MB) | 1.5% |
| `1210-094827-e3b-pre1` and five more | the three conversations, L 8, 14 in flight | 39596-65271 (2.7-4.4 GB) | 2.8-4.6% |
| the loss runs above | 1% loss on every link | 1672-1792 (30-32 MB) | 4.4-4.6% |
| `1210-112545-e4-n32`, `1210-113040-e4-n120` | a start-over of a short conversation | 699, 1617 | 0.4-0.6% |
| `1210-120115-e4-long` | a start-over of a 256-token prompt | 39880 (2.6 GB) | 2.9% |

Rule L sends nothing when one group computes at a time and nothing is lost. It grows with the groups computing at once, where the emulator shares threads and nodes fall behind one another (an upper bound for the Duo), and with loss. At most 5% of the bytes pushed: **rule L stays as it is.**

## The settings

| setting | was | now | why |
|---|---|---|---|
| `seg_len` | 64 | 8 | the fastest prompt under the memory line with 14 segments in flight |
| `W_seg` | 1 | 14 | one segment in flight for each group: a prompt fills the pipeline |
| `n_pre` | 0 (no limit) | 1 | with the pipeline full a second prompt at once gains nothing |
| `save_every` | 0 | 16 | saves of the positions used fit with three conversations and cost 0.37 s a save step; a lost seat goes on from a save (M53) |
| `wait_part_ms` | 50 | 20 | 26% faster under loss, a few asks more without |
| `wait_in_ms` | 500 | 500 | 100 gains 3% under loss at three times the asks |
| `pushers` | 1 | 1 | a second one is not needed without faults |
| `gone_ms` | 4000 | 4000 | no node was taken for gone wrongly once the relay layer and the saves' writes were fixed |

These are now `Settings`' defaults; `lab/rt.py --seg` and `swarm-check --seg` follow `seg_len`. With nothing set, the three conversations of "Conversations at once" (`1210-144209-e3d-defaults`): the same tokens, no seat filled, 167.9 MiB at one look, the first tokens and the tokens' times within 0-5% of `1210-094827-e3b-pre1` (set by hand, `wait_part_ms` 50). There `wait_part_ms` 20 asks for partial sums 2.7 times as often (528559 asks against 195276; a sum is often more than 20 ms late while several groups compute at once) and gains nothing.

The drill runs with the defaults too, but its scenarios set `save_every` 0: they are written for a seat lost being computed again from the start. Three of them were written for the old defaults (`swarm/drill/suite.cpp` says how): q's range is derived again (a prompt of three segments in flight is computed again 3.6 s sooner), x2 sets `n_pre` 0 (it needs both prompts in group 0 at once, which M46 now orders), and p is a prompt of 40 segments, not five.

## Not settled

In the three runs with two prompts filling at once (`n_pre` 2, no loss, no saves), `1210-095830-e3b-pre2` filled 8 seats at one moment (139.5 s: seats 86, 138, 139, 141, 157, 182, 183, 184) though their nodes ran on. Their nodes were on CPUs 12, 18-20, 22 and 48, none a client's, unlike the fills of the relay bug above (one at a time, half of them on the client's CPU); that run recorded nothing more. Of the 4 seats filled in `1210-101237-e3b-pre2-q`, two had their nodes on a client's CPU, as with the relay bug; `1210-133719-e3b-pre2-w`, sampled, filled none. This combination was not run again after the relay fix.
