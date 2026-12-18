# The fastest layout for one stream

**The question.** On compute nodes performing close to a Milk-V Duo 256M, how should Qwen4-35B-A3B be laid out so that one request runs as fast as possible, and how many nodes does that take?

**The answer.** 224 nodes, in 14 stages of 16. With the current system they generate a token in 1.73 s, 5.4 times as fast as a single such node with enough memory for the whole model (9.31 s), and give the first token of a 7-token prompt in 4.5 s and of a 128-token prompt in 10.7 s ([The current system](#the-current-system)). Fewer nodes take a prompt slower. More nodes generate tokens no faster: 320 (20 stages of 16) take a long prompt 4–7% faster and a short one 4% slower, for 43% more nodes. Narrower stages make each node read more of each layer: 20 stages of 8 would take about a fifth longer a token ([Why 224](#why-224)).

## Setup

- **Nodes:** compute nodes ([emulator.md](../emulator.md)) of 200 MiB of memory (a node that needs more is killed), a CPU 22.4 times slower than a host thread, 0.4 GB/s of memory bandwidth, and a 100 Mbit port with 0.2 ms of delay, all on one switch; close to a Milk-V Duo 256M on its Arm core. (The spec of that time; the current one is in [compute.md](../compute.md#nodes-as-devices).)
- **Layouts:** each layer split 16 ways, the most it splits (QSA has 16 query heads, Gated DeltaNet 16 key heads), with each stage a range of whole layers. 640 nodes, 40 stages of one layer each, is the most a layout without copies can use; any more nodes can only be copies or spares, which compute nothing for one request.
- **Runs:** every token checked bit for bit against the same split computed in one process; the single node against llama.cpp. Time per token is the mean over the decoding.

## The fewest nodes

A node holds about 2 MiB besides its weights, loads in small windows, splits the hyper-connection mixes and the router, and holds only its share of the output head. So 160 nodes is the fewest that fit 200 MiB (10 × 16, 20 × 8 or 40 × 4), and 224 nodes fit with room to spare; the budgets are in [compute.md](../compute.md#memory). The fewest nodes is not the fastest.

## Why 224

A stage costs almost nothing besides its layers, so the question is whether more nodes, in more stages, are faster. (These two rounds ran before the device's core was charged for the network; [The current system](#the-current-system) has the numbers since.)

### With stages almost free

Nodes as above, one node per shard, no spares. Two requests, each layout run two or three times: the first reference prompt with 32 tokens (to time decoding), and the first 128 tokens of a long prompt with 4 more (to time the prompt). Each layout had as many chunks of the prompt in flight as fit its nodes' memory.

| nodes | layout | layers per stage | s per token | first token, 7-token prompt | first token, 128-token prompt |
|---|---|---|---|---|---|
| 176 | 11 × 16 | 3, then 4 (× 9), then 1 | 2.03, 2.03 | 5.25, 5.20 s | 14.71, 14.77 s |
| **224** | **14 × 16** | **2, then 3 (× 12), then 2** | **2.06, 2.01, 2.04** | **5.44, 5.26, 5.41 s** | **12.81, 12.84, 12.79 s** |
| 320 | 20 × 16 | 2 | 2.08, 2.04 | 5.60, 5.53 s | 12.95, 12.88 s |

- **A token's time does not depend on the number of stages.** In all three layouts, a decode step spent 0.92–0.93 s computing and 1.04–1.09 s waiting at all-reduces, summed over the stages. A stage now costs 0–3 ms besides its layers.
- **A prompt moves at its slowest stage.** A prompt's chunks go through the stages as a pipeline. Stage 0, which reads the token embeddings and the PLE layer's large table from storage, took about 440 ms per chunk in every layout. At 14 × 16 the stages of three layers were about as slow; at 20 × 16 the stages of two took only 260–290 ms, but stage 0 still set the pace, so the two layouts took a prompt equally fast. At 11 × 16 the stages of four layers were slower, and the nodes could hold only 10 chunks in flight for 11 stages, so the prompt was 15% slower.
- So **fewer than 224 nodes take a prompt slower, and more nodes are no faster** while stage 0 is the slowest stage.

### After stage 0 got faster

Stage 0 was then made faster (it now holds only its share of the PLE layer's large products), and every shard took a slice of the output head. The two layouts were compared again, each run twice and alternated, with a third request of 512 prompt tokens. 14 × 16 had 14 chunks in flight, 20 × 16 had 20. Means, with each node storing one shard / five shards:

| | 14 × 16 (224 nodes) | 20 × 16 (320 nodes) | 20 × 16 against 14 × 16 |
|---|---|---|---|
| s per token | 1.79 / 1.80 | 1.81 / 1.79 | +0.8% / −0.3% |
| first token, 7-token prompt | 4.59 / 4.58 s | 4.79 / 4.78 s | +4.2% / +4.4% |
| first token, 128-token prompt | 11.35 / 11.65 s | 10.85 / 11.04 s | −4.4% / −5.3% |
| first token, 512-token prompt | 38.62 / 39.42 s | 35.83 / 37.18 s | −7.2% / −5.7% |
| bytes sent by all nodes | | | +7% to +12% |

- **A token's time is the same.** In both layouts a decode step computes 0.80 s and waits 0.94–0.95 s at all-reduces, summed over the stages. 20 × 16's six extra passes between stages cost about 3 ms each.
- **A prompt still moves at its slowest stage.** At 14 × 16 that is now a stage of three layers (342–393 ms per chunk); at 20 × 16 it is still stage 0 (359–365 ms; its stages of two take 226–259 ms). Giving 14 × 16 more chunks in flight did not make it faster, so its chunks in flight are not what holds it back.
- **At 512 tokens every stage waits longer at its all-reduces** than at 128 tokens, while computing the same, and 20 × 16's stage 0 waits the most. The host was busier during those runs. Why the waits grow is not known.
- **What makes stage 0 slow.** Stage 0 computes 204 ms per chunk, against 84–107 ms for a stage of two layers. The difference is about the PLE table's rows, read from storage (69 ms per chunk), and the PLE layer's convolution (38.5 ms). Both have since been addressed: the rows are now read one chunk ahead, behind the computing, and the convolution is one op of its own. On one node, stage 0's chunk step went from 193–210 ms to 102–115 ms. The whole system has not been measured with this yet; by the numbers above, 20 × 16 could then take a 128-token prompt in about 9.2 s, while 14 × 16 would gain nothing.
- **Storing five shards per node** at first cost the long prompt 12–14%, because a prompt took a checkpoint after every chunk, and each node sent its KV cache to four other nodes. A prompt now takes a checkpoint every 16 chunks, and storing five shards costs under 1%. The single-shard and five-shard columns above are not compared with each other, since the five-shard runs had more of the host's other users on the nodes' threads.

So 320 nodes generate tokens as fast as 224, take a 7-token prompt 4% slower and a 128- or 512-token prompt 4–7% faster, for 96 more nodes and 7–12% more bytes. The layout in use stays 14 × 16. Stages are 16 shards wide because 16 is the most a layer splits, and a narrower stage makes each node read twice its share ([The current system](#the-current-system)).

## The current system

Since those rounds, the device's model has grown, and the protocol with it. The device's one core is charged for each datagram it takes in (60.3 µs) and sends (26.4 µs) ([The core's network work](../compute.md#the-cores-network-work)); the ops other than matrix products are charged by the instructions they retire, not by the host's CPU time ([Other ops](../compute.md#other-ops)); a value of one datagram is sent once; and an all-reduce goes in slices only where that ends it sooner on its busiest node, its core's datagrams and the trips counted ([Slices](../protocol.md#slices)). With all of these, at 14 × 16, one node a shard (one run each, every token right; `runs/runtime/1216-071748-t134-p0` and `1216-073734-t123-k128`):

| | 224 nodes, 14 × 16 | one node, the whole model | 224 nodes against one |
|---|---|---|---|
| s per token | 1.73 (1.76 after the 128-token prompt) | 9.31 | 5.4× |
| first token, 7-token prompt | 4.49 s | 15.7 s | 3.5× |
| first token, 128-token prompt | 10.7 s | | |

The single node was timed with pad-bench, which charges a shard's steps as a node does, here with the whole model as one shard: the same device, no network.

- **A decode token at 224 nodes** spends 0.78 s computing and 0.91 s at all-reduces, each stage's nodes averaged and the stages summed. More than half of the waiting is the core taking in and sending the all-reduces' datagrams: a node of a stage of three layers takes in about 510 and sends about 240 a decode step, 37 ms of its core, 0.52 s over the 14 stages ([compute.md](../compute.md#the-cores-network-work)).
- **The single node** reads its weights at 0.4 GB/s: 7.8 s for the layers and 1.35 s for the output head a token. Its CPU's other work hides behind that reading, 0.16 s beyond it.
- **The layout still holds.** A token has the same all-reduces whatever the number of stages (six a layer), and what the core spends on one depends on the stage's width, not on how many stages there are; a stage more adds a pass between stages, about 3 ms. So 14, 20 and 40 stages of 16 decode alike, as they did before the core was charged, and a prompt's trade is the one above (20 × 16's advantage there has not been measured since). A stage of 8 shards takes half the datagrams an all-reduce, but each node reads twice its share of each layer: on two stages, a step computed 1.72 times as long at 8 shards as at 16 (pad-bench), which outweighs the core's saving, and 20 × 8 would take about a fifth longer a token. It was not run.

## What the emulation leaves out

- **The nodes' kernels.** The network of all nodes runs in the host's kernel, on the experiment's CPUs; other users and the kernel took up to 24–35% of a node's thread at times. Since the core is charged, what a device's kernel and protocol spend on each datagram is charged to it by calibrated constants, and the host's kernel only makes a node late, which each run reports.
- **The device's numbers** come from public benchmarks, not from a device at hand. The conclusions rest on the structure (the bytes per token are fixed, at most 16 nodes per layer, a stage holds whole layers), which holds for any device; the seconds would move with the numbers.
