# The fastest layout for one stream

The first part of the project ([README](../../README.md)): on compute nodes each equivalent to a Milk-V Duo 256M, Qwen4-35B-A3B is fastest for one stream on 224 nodes, 14 stages of 16. Measured against one such node with enough memory to hold the whole model, the 224 nodes were 3.5 times as fast in the first phase's runs, and every layout of more nodes was slower. When these runs were made the 224 were also the fewest nodes that held the model; since then a node holds its share of the hyper-connection mixes and the router ([compute.md](../compute.md#split-layers)) and every shard its rows of the output head ([compute.md](../compute.md#the-output-head)), 160 nodes hold it (10 stages of 16 with two chunks of a prompt in flight, 20 of 8 with nine, or 40 of 4 with fourteen; 168 as 21 of 8, 176 as 22 of 8 or 11 of 16 with eight in flight), and a stage costs about nothing besides its layers. Measured again with that runtime, 176 nodes decode as fast and take a prompt slower, 320 decode and take a prompt no faster; with the runtime of the evening of 2026-12-14, 320 nodes (20 x 16) decode as fast, take a long prompt 4-7% faster and a short one 4% slower: [Why 224](#why-224).

![seconds per token against the number of nodes](../figures/fewest_nodes.svg)

## Setup

- **Nodes**: each equivalent to a Milk-V Duo 256M on its Arm core ([emulator.md](../emulator.md), `src/emulator/devices.py`): memory bandwidth capped at 0.4 GB/s by resctrl, the CPU padded to 22.4 times slower than a host thread, 200 MiB of memory (`memory.max`: a node that needs more is killed), a 100 Mbit port with 0.2 ms of delay, all on one switch; time dilation 1 (the cap's steps of 1/8 GB/s do not fit 0.4 GB/s divided by 4).
- **Host**: CCD 0-2, 15 threads of each (45 threads, one resctrl group each: a group's cap holds for whichever of its nodes runs). Nodes take turns on threads (`--placement interleave`: node i on thread i mod 45, cores first), so that the 16 nodes of a stage, which compute at once, are on 16 different cores, and the stages, which compute one after another, share them. With CCD 0-1 alone (16 cores) a stage would land on both threads of a core; the runs checked this before they started the nodes.
- **Layouts** (`src/analysis/layouts.py`): split layers in stages of 16, the most a layer splits over (QSA has 16 query heads, Gated DeltaNet 16 key heads), each stage a range of whole layers. 640 nodes = 40 stages of one layer each is the most nodes a layout without copies can use; beyond it, nodes can only be replicas or spare nodes (the second part), which compute nothing for one stream.
- **Runs**: one request, the first reference prompt, 32 tokens, every token checked against the same split in one process, bit for bit; the single machine against llama.cpp's tokens. Per-token times are the decode's mean, emulated time (equal to wall clock at dilation 1). Each layout was run two or three times.

The runs are the first phase's, under `runs/engine/emu*-duo256m-*` (2026-12-08, 19:16 to 20:14).

## The fewest nodes

In these runs a node's anonymous memory, once loaded, was its share of its layers plus about 28 MiB (the runtime of the time, its graphs and buffers): 76 MiB for one layer, 141 for two, 164-167 for three, all under 200 MiB. Four layers would have been about 211 MiB:

| nodes | stages | most layers a stage | most memory a node | |
|---|---|---|---|---|
| 208 | 13 x 16 | 4 | - | a node of 4 layers was killed loading its fourth |
| **224** | **14 x 16** | **3** | **167 MiB** | **the fewest that fit** |
| 256 | 16 x 16 | 3 | 167 MiB | |
| 256 | 32 x 8 | 2 | 181 MiB (300 MiB a node) | with 200 MiB a node was killed loading: about 170 MiB once loaded, and the loader's read buffer (an eighth of a layer's routed experts, 18 MiB, held until the load ended) took it past 200 |

Narrower stages needed more nodes, not fewer: in stages of 8 a node of two layers did not load in 200 MiB, so a layer a stage, 320 nodes at least; in stages of 4 or 2 a node of one layer holds up to 270 or 514 MiB of weights alone (the last stage's, with its rows of the head).

What loading takes has changed since. The loader now sets the routed experts a window of at most 4 MiB at a time, and a node's memory while it loads is its weights and about 4.5 MiB, whatever the stage's width; besides its weights, a node of today's runtime holds about 2 MiB once loaded. A node of 24 x 8 (192 nodes) of two layers loads in 200 MiB. With the layers divided by bytes rather than by count (the PLE layer, 19 MiB a node more than the others at 8 a stage, in a stage of its own), its heaviest node holds 149 MiB of weights. What it holds while it runs is bounded by the plan ([compute.md](../compute.md#memory)), and the chunks of a prompt in flight are what fits that bound. With the mixes and router split as well (a node holds 13.4 MiB a layer less at 16 a stage): 224 nodes (14 x 16) fit with the settings' 14 chunks in flight (175.1 MiB), as the runs above had them; 24 x 8 and 22 x 8 (176 nodes) with 14 too; 13 x 16 down to 11 x 16 (176 nodes) with 10 (199.2 MiB, its stages of four layers); 21 x 8 (168 nodes) with two (199.9 MiB). With every shard holding its rows of the head as well (2.3 MiB a node at 224, the last stage no longer the heaviest): 224 nodes fit with 14 (172.0 MiB); 13 x 16 with nine, 12 x 16 and 11 x 16 with eight; 10 x 16 (160 nodes) with two, 20 x 8 with nine, 40 x 4 with 14 (a node of one layer, its last stage without a quarter of the head now); 21 x 8 with 14. 11 x 16 runs in 200 MiB: [Why 224](#why-224). 21 x 8 and 20 x 8 would be slower still: each node reads twice its share, as at 32 x 8 above; and 10 x 16, with two chunks in flight, takes a 128-token prompt through its 10 stages eight times.

## Results

| nodes | layout | s per token (mean) | runs | vs one node | first token |
|---|---|---|---|---|---|
| 1 | the whole model (20 GiB) | 12.82 | 12.82 | 1.0x | 30.7 s |
| **224** | **14 x 16** | **3.68** | 3.61, 3.74 | **3.5x** | 21.0-21.8 s |
| 240 | 15 x 16 | 3.74 | 3.76, 3.71 | 3.4x | 21.1-21.3 s |
| 256 | 16 x 16 | 3.89 | 3.79, 3.97, 3.92 | 3.3x | 21.0-22.0 s |
| 384 | 24 x 16 | 4.25 | 4.13, 4.37 | 3.0x | 23.3 s |
| 512 | 32 x 16 | 4.76 | 4.85, 4.67 | 2.7x | 24.2 s |
| 640 | 40 x 16 | 5.22 | 5.10, 5.24, 5.32 | 2.5x | 25.1 s |
| 256 | 32 x 8 (300 MiB a node) | 4.31 | 4.31 | 3.0x | 16.0 s |

Every run is bit for bit. Runs of a layout differ by up to 5.5%; a stage more costs about 1.6% (below), so 224 and 240 are within the runs' spread of each other, while every 224 run is faster than every 256 run, and from there each layout is slower than the one before. 32 x 8, given the memory to run, is 11% slower than 16 x 16 at the same 256 nodes: each node reads its share of 1/8 rather than 1/16.

The single machine reads its 3.05 GiB per token at 0.4 GB/s (8.6 s) and spends 4.2 s more of its slow CPU on everything else; the 224 nodes read 16 shards at once in each stage.

## Where the time goes

![a token's time split into reading weights, the rest of the CPU, and all-reduces and passes](../figures/fewest_nodes_time.svg)

A token goes through the stages one after another; within a stage the 16 nodes compute at once and sum their partial results twice a layer (in these runs; six times since a node holds its share of the mixes and router, [compute.md](../compute.md#split-layers)). Its time (`analysis.analyze` of each layout's newest run, each stage's nodes averaged, summed over the stages):

| nodes | stages | total | reading weights | the rest of the CPU | waiting on all-reduces | passes between stages |
|---|---|---|---|---|---|---|
| 224 | 14 | 3.75 s | 1.21 | 1.29 | 1.16 | 0.09 |
| 240 | 15 | 3.72 s | 1.19 | 1.29 | 1.14 | 0.10 |
| 256 | 16 | 3.92 s | 1.22 | 1.40 | 1.20 | 0.11 |
| 384 | 24 | 4.37 s | 1.21 | 1.72 | 1.29 | 0.15 |
| 512 | 32 | 4.67 s | 1.14 | 1.95 | 1.38 | 0.20 |
| 640 | 40 | 5.32 s | 1.17 | 2.35 | 1.56 | 0.25 |

- **Reading the weights does not shrink with more nodes** (1.1-1.2 s): the bytes a token reads are fixed, and every node reads whole the parts of its layers that are not split (the hyper-connection mixing, the router, the norms, the indexer, the PLE layer: 0.61 GiB a token over the 40 layers). Only the rest, 1.93 GiB, is split, and at 16 nodes a stage it is split as far as it goes.
- **The CPU grows with the stages**: 39.9 ms a stage plus 18.1 ms a layer per step (fitted over the six layouts, within 54 ms), on a CPU 22 times slower than the host's: every stage's step builds and runs its graphs, takes in the hidden state, sums its partial results and passes them on, however few layers it holds. From 14 stages to 40 that is 1.06 s more a token.
- **Passes between stages** take about 6.3 ms each (the 32 KB hidden state on 100 Mbit and the link's delay), one per stage: 0.16 s more at 40 stages.
- **Waiting on all-reduces** grows too, although a token has 80 all-reduces in every layout: the wait for a stage's slowest node goes from 11.7 to 16.2 ms an all-reduce, and partial sums lost on the multicast and pulled again over TCP from 277 to 886 a run. Part of this may be the emulator's: the 640 nodes' network runs in one host kernel and one bridge. Leaving all of it out, the two parts that follow from the layout alone make 640 nodes 1.22 s (33%) slower than 224.

So the curve rose because each stage added a fixed cost while the bytes stayed the same; the runtime since has no such cost (below). It started at 224 because a node held a slice of at most three layers, and it cannot go past 640, since a stage holds a whole layer at least and splits it 16 ways at most.

## Why 224

The runs above rose with every stage because a stage then cost a fixed time besides its layers. With the runtime of 2026-12-14 (a node holding its share of the four hyper-connection mixes and the router, [compute.md](../compute.md#split-layers)) a stage costs about nothing besides its layers, so 224 was measured again against the layouts on either side of it.

**Setup.** Nodes as above but for the host: CPUs 1-23 (one thread of each core of CCD 0-2 but the first), a stage's nodes at most one on a thread, a burner on each. One node a shard, no spare nodes; a node's storage holds its own shard (store 1) unless said, or five (store 5: what the second part's 224 x 5 nodes need). Two requests, run apart and alternated layout by layout: the first reference prompt and 32 tokens (a token's time), and the first 128 tokens of the first long prompt and 4 (the first token of a prompt of 16 chunks of 8). The chunks in flight are the settings' 14, or what fits a node's 200 MiB: 10 at 11 x 16 (2 at store 5); 20 at 20 x 16 (`--set chunks_in_flight=20`, 171.4 MiB; 182.5 at store 5). Runs `runs/runtime/1214-0311*` to `1214-0330*` (`lay-*`).

| nodes | layout | layers a stage | s per token | first token, 7 tokens | first token, 128 tokens | the same, store 5 |
|---|---|---|---|---|---|---|
| 176 | 11 x 16 | 3, 4 (x 9), 1 | 2.03, 2.03 | 5.25, 5.20 s | 14.71, 14.77 s | 45.10 s |
| **224** | **14 x 16** | **2, 3 (x 12), 2** | **2.06, 2.01, 2.04** | **5.44, 5.26, 5.41 s** | **12.81, 12.84, 12.79 s** | **14.58 s** |
| 320 | 20 x 16 | 2 | 2.08, 2.04 | 5.60, 5.53 s | 12.95, 12.88 s (14 in flight: 13.12) | 14.50 s |

Every run is bit for bit; no node was killed for its memory.

- **A token's time does not depend on the stages.** Summed over the stages, a decode step computed 0.92-0.93 s and waited 1.04-1.09 s at the all-reduces in all three layouts, and the rest was 0.04 s. Within the runs' spread a stage costs 0-3 ms besides its layers. (Predicted beforehand: 11 x 16 0.03-0.12 s a token faster, by a fit of each stage's computing to the bytes it reads over 14 x 16's stages, whose intercept, 19.4 ms, was taken for a stage's own; it was its layers' cost besides their bytes, as all but two of the stages hold three.)
- **A prompt goes at its slowest stage.** A prompt's chunks go through the stages as a pipeline. Stage 0 (layers 0-1: the token embeddings' rows, the PLE layer and its table's rows) takes a chunk's step in 440 ms in every layout (computing 256, at the all-reduces 182); at 14 x 16 the stages of three layers take 410-440 ms, at 20 x 16 the stages of two 260-290, at 11 x 16 the stages of four 530-560. 14 x 16 and 20 x 16, each with a chunk in flight for each stage, both go at stage 0's pace: the same first token (predicted beforehand: 20 x 16 8-20% faster, by the stages of two; stage 0 was not looked at). 11 x 16's stages of four go slower still, and its nodes hold 10 chunks in flight, fewer than its 11 stages, so stage 0 waits for the last stage before it starts a chunk: 15% slower, and with two chunks in flight at store 5, 3.1 times.
- **Fewer than 224 nodes take a prompt slower and decode no faster; more decode no faster and take a prompt no faster** while stage 0 is the slowest stage. In these runs 224 nodes, 14 stages of 16, were the fewest that are fastest, and they hold the settings' 14 chunks in flight and 16 kept with the storage the second part needs (199.68 MiB at store 5).

Stages of 16, since 16 is the most a layer splits over and a narrower stage reads twice its share (32 x 8 was 11% slower than 16 x 16 above). One thing stays open: if stage 0's step came down to a stage of two layers' (about 280 ms; decoding too it computes 103 ms where another stage of two computes 30-45), 20 x 16 would take a 128-token prompt about 18% faster than 14 x 16, whose stages of three would then bound it, decoding 1% slower: the layouts are to be compared again then. Storing five shards cost 14 x 16's long prompt 14% (12.8 to 14.6 s), until a prompt took fewer checkpoints (below): the checkpoints pushed to the five storing nodes during the prefill (its all-reduces 0.55 s a prompt token against 0.46). They are the cost, by their bytes: a prompt takes a checkpoint after every chunk (`prompt_checkpoints`, so that a shard lost in it goes on from at most a chunk back), a stage of three layers' checkpoint is mostly its Gated DeltaNet layers' recurrent state (128 KiB a layer on a node of 16), which every step rewrites whole and so goes whole every time, and a node, one a shard, sends it to its four storers and takes four shards' as one: 1.46 MB a chunk, about a quarter of its link down while the prompt's all-reduces need the rest. Without checkpoints in the prompt it goes as fast as at store 1; the link's reckoning, how much a taker asks at once and how a giver queues what it is asked each changed it by under 1% (runs `runs/runtime/1214-06*` and `1214-07*`). Measured once more after the PLE layer's split below: 11.41 and 11.44 s at store 1, 12.77 and 12.81 at store 5 (12%). Since then, stage 0 holds its share of the PLE layer's products ([compute.md](../compute.md#split-layers)): at 14 x 16 its chunk step is 356-367 ms, under the stages of three layers (390-398), and a 128-token prompt takes 11.4-11.6 s (runs `runs/runtime/1214-0537*` to `1214-0555*`); 20 x 16 was measured again after the head's change and the prompt checkpoints below. Then a prompt took a checkpoint after every 16 chunks, as decoding takes one every 16 tokens, and kept its values 16 chunks, so that a shard lost in it goes on from the newest (`chunks_kept`, [protocol.md](../protocol.md) D1: as many as a node's memory holds, up to 16; 14 x 16 storing five shards holds 16 in 199.68 MiB): a prompt of up to 128 tokens takes none before its last chunk, a longer one a sixteenth as many, and a shard lost in a prompt computes at most 16 chunks of its own again (it was one). Alternated in one session, the first token of a 128-token prompt at store 5 with a checkpoint after every chunk, after every 16, and at store 1: 12.94 and 12.75 s, 11.37 and 11.22, 11.21 and 11.41; of 512 tokens 41.75 and 43.15, 38.42 and 39.60, 38.67 and 38.89 (store 5 0.6% over store 1, within the runs' spread; runs `runs/runtime/1214-1254*` to `1214-1302*`).

**Measured again, 14 x 16 against 20 x 16** (the evening of 2026-12-14: stage 0 holding its share of the PLE layer's products, every shard its rows of the head, a prompt checkpoint every 16 chunks). 14 x 16 with its budget's 14 chunks in flight, 20 x 16 with 20 (`--set chunks_in_flight=20`: 162.0 MiB at store 1, 173.4 at store 5, 16 chunks kept in both); the two requests above and a third, the first 512 tokens of the first long prompt and 4; store 1 and store 5; each alternated two and two in one session (runs `runs/runtime/1214-1342*` to `1214-1405*`, `l94-*`; every run bit for bit, no node at its memory's limit). Means, store 1 / store 5:

| | 14 x 16 (224 nodes) | 20 x 16 (320 nodes) | 20 x 16 against 14 x 16 |
|---|---|---|---|
| s per token | 1.79 / 1.80 | 1.81 / 1.79 | +0.8% / -0.3% |
| first token, 7 tokens | 4.59 / 4.58 s | 4.79 / 4.78 s | +4.2% / +4.4% |
| first token, 128 tokens | 11.35 / 11.65 s | 10.85 / 11.04 s | -4.4% / -5.3% |
| first token, 512 tokens | 38.62 / 39.42 s | 35.83 / 37.18 s | -7.2% / -5.7% |
| bytes all nodes sent | | | +7% to +12% |

- **A token's time is the same.** Summed over the stages, a decode step computes 0.80 s and waits 0.94-0.95 s at the all-reduces in both layouts; 20 x 16's six more passes between stages cost about 3 ms each.
- **A prompt goes at its slowest stage**, which at 14 x 16 is now a stage of three layers (342-393 ms a chunk's step at 128 tokens; stage 0 355-357) and at 20 x 16 stage 0 (359-365 ms: 204 computing, 155-161 at the all-reduces; its stages of two 226-259). 14 x 16 with 20 chunks in flight takes the 512-token prompt as with 14 (38.83 and 38.43 s against 38.95 and 38.29): its chunks in flight do not hold it. At 512 tokens every stage of both layouts waits longer at its all-reduces than at 128, computing the same, and 20 x 16's stage 0 the most (250-255 ms a step, against 205-210 for the same layers at 14 x 16); the host was busier then (the busiest thread's nodes 60-67% busy, against 27-29%; 2.6-2.9% of the padding woke late, against 0.9-1.3%). Why the waits grow is not known.
- **Stage 0 computes 204 ms a chunk, a stage of two layers 84-107**: the difference is about its PLE table's rows, read from storage (69 ms a chunk), and the PLE layer's convolution (38.5 ms; `pad-bench --ops`, 2026-12-14). Neither costs 14 x 16 anything, its stages of three being slower. At 20 x 16, were the rows read behind the compute and the convolution an op of its own, a 128-token prompt would go at its stages of two: about 9.2 s by these numbers (estimated). Both are done since (the rows read a chunk ahead, the convolution one op): pad-bench on 20 x 16's shard 0, one core, the device's time, took a chunk step after the first 193-210 ms before and 102-115 ms after; the runtime has not been measured again.
- Store 5 against store 1 is not compared here: the store-5 runs came later, with more of the host's other users on the nodes' threads.

So 320 nodes decode as fast as 224, take a 7-token prompt 4% slower and a 128- or 512-token one 4-7% faster, for 96 more nodes and 7-12% more bytes. The layout in use stays 14 x 16.

## The performance model

The model fitted on Pi 5 runs ([performance-model.md](performance-model.md)), moved to these nodes' bandwidth, CPU and port, predicts 3.55 s at 224 nodes (measured 3.68, 4% less) and an almost flat line to 640 (3.65 s, measured 5.22). Its CPU is a cost per layer; the per-stage cost above is missing. It is to be fitted again on these runs with that term, before it gives the Raspberry Pi 4 and Zero 2 W by calculation.

## What the emulation leaves out

- The nodes' kernels: the network of all nodes runs in the host's kernel, on the experiment's CPUs (other users and the kernel took up to 24-35% of a node's thread at times); see waiting on all-reduces above.
- The Duo's numbers are from public benchmarks, not a device at hand (`src/emulator/devices.py`); the conclusions rest on the structure (bytes fixed, a cost per stage, at most 16 nodes a layer, a slice of at most three layers a node), which holds for any device, while the seconds would move with them.
- One stream only: with several requests in flight more stages would work on different requests at once, and throughput would grow with the nodes.
