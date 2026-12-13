# The fewest nodes are the fastest

The first part of the project ([README](../../README.md)): on compute nodes each equivalent to a Milk-V Duo 256M, the fewest nodes that can hold Qwen4-35B-A3B (224) are already the fastest for one stream, and more nodes make it slower, not faster. Measured against one such node with enough memory to hold the whole model, the 224 nodes are 3.5 times as fast.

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

What loading takes has changed since. The loader now sets the routed experts a window of at most 4 MiB at a time, and a node's memory while it loads is its weights and about 4.5 MiB, whatever the stage's width; besides its weights, a node of today's runtime holds about 2 MiB once loaded. A node of 24 x 8 (192 nodes) of two layers loads in 200 MiB. With the layers divided by bytes rather than by count (the PLE layer, 19 MiB a node more than the others at 8 a stage, in a stage of its own), its heaviest node holds 149 MiB of weights. What it holds while it runs is bounded by the plan ([compute.md](../compute.md#memory)), and the chunks of a prompt in flight are what fits that bound: 224 nodes (14 x 16) fit with 11 of the settings' 14 chunks in flight (199.7 MiB; the runs above had 14, whose bound, counted today, is 202.4 MiB, while their nodes held 164-167 MiB at most); 24 x 8 does not fit even with one (200.8 MiB), and with a graph cap of 8 MiB fits with 8. Whether 192 nodes run in 200 MiB, and how fast, is for a run of 192 nodes, not made yet; until it is, 224 stays the fewest measured.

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

A token goes through the stages one after another; within a stage the 16 nodes compute at once and sum their partial results twice a layer. Its time (`analysis.analyze` of each layout's newest run, each stage's nodes averaged, summed over the stages):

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

So the curve rises because each stage adds a fixed cost while the bytes stay the same. It starts at 224 because a node holds a slice of at most three layers, and it cannot go past 640, since a stage holds a whole layer at least and splits it 16 ways at most.

## The performance model

The model fitted on Pi 5 runs ([performance-model.md](performance-model.md)), moved to these nodes' bandwidth, CPU and port, predicts 3.55 s at 224 nodes (measured 3.68, 4% less) and an almost flat line to 640 (3.65 s, measured 5.22). Its CPU is a cost per layer; the per-stage cost above is missing. It is to be fitted again on these runs with that term, before it gives the Raspberry Pi 4 and Zero 2 W by calculation.

## What the emulation leaves out

- The nodes' kernels: the network of all nodes runs in the host's kernel, on the experiment's CPUs (other users and the kernel took up to 24-35% of a node's thread at times); see waiting on all-reduces above.
- The Duo's numbers are from public benchmarks, not a device at hand (`src/emulator/devices.py`); the conclusions rest on the structure (bytes fixed, a cost per stage, at most 16 nodes a layer, a slice of at most three layers a node), which holds for any device, while the seconds would move with them.
- One stream only: with several requests in flight more stages would work on different requests at once, and throughput would grow with the nodes.
