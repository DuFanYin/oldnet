# Emulator results: how faithful the emulation is

Measurements of the emulator described in [emulator.md](../emulator.md), at 8-32 nodes, 2026-12-07. The container ran on CCD 0 of a Threadripper PRO 9975WX (16 threads, 32 MB L3). Raw output is under `runs/` (not tracked); the paths below name it. Every run comes from the emulator's checks (`python -m emulator.validate <check>`, [src/emulator/validate/](../../src/emulator/validate)); each section names its check. The runs predate the checks' names: they sit under `runs/stage0/` as `cgroup`, `v1`-`v5`, `rdt`, `burst`, `calib` and `dilation`. All nodes start together at one `CLOCK_MONOTONIC` time.

The probes the checks run in the nodes (`src/emulator/validate/probes/`):

- `matvec`: Q4_0 × Q8_0 matrix-vector products in ggml's layout, AVX2 (bit-identical to a scalar version), about 23 GB/s of weights on one thread.
- `scheduling`: pauses of a spinning task, and wake-up delay of a task sleeping to 1 ms deadlines.
- `stream`: STREAM triad and a streaming read.
- `latency`: every node sends a 4 KB UDP message to every other node each period, in a rotating order (no queueing at senders, no incast); one-way delays from the shared clock, both at the kernel receive timestamp and when the receiving process gets the message.

## Host noise

The container's cpuset confines OldNet, not the rest of the host: other users' processes (vLLM, Python, not pinned) also run on CPUs 0-7 and 32-39. Every run records the CPU time on its CPUs that no node cgroup accounts for (other users, interrupts, softirq): 4-15% on average per test, 30% at most in the cpu, scheduling, bandwidth, cache and network checks, up to 87% during the dilation run. Results below carry this noise; it explains the pauses seen with one node per CPU in the scheduling check and the outliers in ping maxima.

## Functional checks (`isolation`)

- Placement: in `src/emulator/topologies/tree32.toml` (32 pi5 nodes, 0.5 CPU and 1 GiB each, two per thread) every node runs in its own cgroup under `/nodes/` on the CPU listed in `hosts.tsv`, and sees one CPU (`runs/stage0/cgroup-20261207-092910/`).
- Memory: a node allocating 1.5 GiB over a 1 GiB `memory.max` is OOM-killed (exit 137); no other node's `oom_kill` moves, and the other nodes keep running.
  - With `memory.high` at 90% as well, the same node was not killed: it sat in `mem_cgroup_handle_over_high` in D state for over 4 minutes at about 94% PSI full, with 13476 `high` events and no `max` or `oom`. Without swap its anonymous memory cannot be reclaimed, so the throttling never ends. The emulator therefore sets no `memory.high`.
- Slice: the slice `launch -s` sets is the one the process runs with (`se.slice`: 300 us, 1000 us; 2800 us by default). Two busy tasks sharing a CPU are switched only on the 1 ms tick (HZ=1000, HRTICK off):
  - default slice: 173-175 switches per second per task, about 2.9 ms per turn;
  - 1 ms: 288 per second, about 1.7 ms;
  - 0.3 ms: 499-500 per second, about 1.0 ms.
- Bring-up: 8 nodes in 0.03-0.05 s, 32 nodes in a tree in 0.11-0.16 s.

## CPU share (`cpu`)

Q4 matvec with 1, 2, 4 or 8 nodes per CPU on CPUs 0-3 (four cores, one thread each), 5 s per run (`runs/stage0/v1-20261207-093521/`). Expected throughput per node is the one-node-per-CPU result for the same size and mode, divided by the nodes per CPU. Mean error per node:

| nodes per CPU | share 0.5 MB | share 48 MB | quota 0.5 MB | quota 48 MB |
|---|---|---|---|---|
| 1 | baseline 22.40 GB/s | baseline 13.86 GB/s | −0.1% | −9.5% |
| 2 | +0.4% | −6.0% | −1.2% | −12.0% |
| 4 | −0.9% | −17.8% | −2.2% | −11.0% |
| 8 | −1.3% | −8.8% | −4.2% | −8.7% |

![CPU share](../figures/cpu_share.svg)

- Compute-bound (0.5 MB, fits in L2): `share` is within 1.3% (worst single node −2.7%), `quota` within 4.2% (worst −6.1%). Both pass the 10% criterion; the scheduling check shows the CPU fraction itself is right to 0.001.
- Memory-bound (48 MB, above L3): four nodes running at once already saturate the CCD (13.9 GB/s each, 55 GB/s in all, see the bandwidth check). Time-sharing a CPU among several such nodes costs another 6-18%: caches and TLB refill after every switch, and other users shard the CCD's bandwidth. This is outside the criterion, and the cause is on the memory side, not in the shard.
- `quota` is worse and lets nodes migrate; `share` is the default.
- SMT, one node per logical CPU on CCD 0:
  - `spread`, 8 nodes on 8 cores: 21.95 GB/s per node compute-bound, 7.01 memory-bound;
  - `pack`, 8 nodes on 4 cores (both threads): 12.48 and 6.48;
  - 16 nodes on all 16 threads: 11.78 and 3.46.

  A node whose SMT sibling is busy has 57% of a free core's compute, and both threads together give only 7% more than one. In the pi5 profile every thread holds two nodes, so siblings are always busy.

## Scheduling pauses and wake-up delay (`scheduling`)

1, 2 or 4 nodes per CPU on CPUs 0-7 (one thread per core), 5 s per run (`runs/stage0/v2-20261207-093757/`). A pause is a gap of more than 20 us between two clock reads of a spinning node. For wake-ups, one node per CPU sleeps to 1 ms deadlines while the others on its CPU spin.

| per CPU | slice | ran | pause p50 / p99 | wake-up p50 / p99.9 |
|---|---|---|---|---|
| 1 | default | 0.999 | 53 us / 1.2 ms | 2 us / 2.6 ms |
| 1 | 0.3 ms | 1.000 | 53 us / 0.9 ms | 2 us / 0.3 ms |
| 2 | default | 0.500 | 3.0 ms / 3.0 ms | 1 us / 9 us |
| 2 | 1 ms | 0.499 | 2.0 ms / 2.0 ms | 1 us / 0.9 ms |
| 2 | 0.3 ms | 0.499 | 1.0 ms / 1.0 ms | 1 us / 0.4 ms |
| 4 | default | 0.251 | 9.0 ms / 10.0 ms | 1 us / 5.8 ms |
| 4 | 0.3 ms | 0.250 | 3.0 ms / 4.0 ms | 1 us / 0.9 ms |

The 1 ms slice with one or four nodes per CPU is in the raw output and the figure.

![Scheduling](../figures/scheduling.svg)

- The fraction of time a node runs is right to 0.001.
- A busy node pauses for (other nodes on its CPU) × (turn length), and turns are whole ticks: 1 ms for a 0.3 ms slice, 2 ms for 1 ms, 3 ms for the default 2.8 ms.
- The criterion, p99 pause at most 2 ms with two nodes per thread, fails with the default slice (3.0 ms), is borderline at 1 ms (2.006 ms) and passes at 0.3 ms (1.008 ms). The emulator's default slice is 0.3 ms.
- A sleeping node gets the CPU almost at once when it wakes (p50 1-2 us), as EEVDF credits sleepers; the tail reaches 0.3-6 ms, longer with more nodes and longer slices. With one node per CPU the remaining pauses (about 4 per second, up to 2.8 ms) come from other users' processes.

## Memory bandwidth (`bandwidth`)

Nodes on CCD 0, `spread` placement, 5 s per run (`runs/stage0/v3-20261207-094005/`); triad on three 32 MB arrays, streaming read of 256 MB.

| nodes | CPU each | triad per node | read per node | read total |
|---|---|---|---|---|
| 1 | 1 | 50.7 GB/s | 38.4 GB/s | 38.4 GB/s |
| 2 | 1 | 26.5 | 22.7 | 45.4 |
| 4 | 1 | 12.7 | 12.5 | 50.0 |
| 8 | 1 | 6.9 | 6.9 | 55.4 |
| 16 | 1 | 3.3 | 3.5 | 55.8 |
| 32 | 0.5 | 1.7 | 1.75 | 56.1 |

![Memory bandwidth](../figures/memory_bandwidth.svg)

- A CCD tops out at 50-56 GB/s, reached with 2-4 nodes; beyond that each node gets about 55 GB/s ÷ nodes.
- A Raspberry Pi 5 has about 10 GB/s, so past about 5 nodes per CCD each node has less than a Pi 5. At the pi5 profile's density (32 nodes per CCD) a node gets 1.75 GB/s, about a sixth. The whole host (four CCDs, about 220 GB/s) gives 128 nodes the same 1.7 GB/s each.
- Emulated nodes are therefore slower than the machines they stand for, not faster, in the memory-bound work that dominates decode. Time dilation (below) corrects for it.

## What L3 adds (`cache`)

Q4 matvec with a working set of 0.5-64 MB per node, 1-32 nodes on CCD 0, 2 s per run (`runs/stage0/v4-20261207-094131/`). GB/s of weights per node per CPU-second:

![Q4 matvec vs working set](../figures/memory_l3.svg)

The x axis is the total working set of the nodes running at once (32 nodes on 16 threads run 16 at a time); the line marks the 32 MB L3.

- One node stays near 20 GB/s up to 64 MB: one thread cannot use up the bandwidth.
- With more nodes, throughput stays at the compute limit while the working set of the running nodes fits in L3 (about 20 GB/s for 8 nodes, about 11 for 16 and 32 because of SMT), then drops to the bandwidth-bound 3.5-7 GB/s.
- Fitting in L3 makes a node 3-6x faster. For Qwen4-35B-A3B at 128 nodes each node reads about 24 MB of weights per token (about 3 GiB per token spread over 128 nodes), far beyond L3 in total, so decode stays bandwidth-bound; smaller slices of the model could fall into the L3 regime and must be flagged.

## Network (`network`)

`src/emulator/topologies/tree32.toml` without dilation: access links 1 Gbit, 0.2 ms; fabric links (then called uplinks) 10 Gbit, 0.3 ms (`runs/stage0/v5-20261207-094340/`).

- Ping, 50 per pair, one pair at a time: under one access switch 0.812-0.891 ms on average (0.8 configured); across access switches 2.014-2.035 ms (2.0); no loss. One pair peaked at 4.0 ms while other users held 27% of the CPUs.
- iperf3, 16 TCP flows at once: 954-955 Mbit/s each under one access switch, 952-954 across access switches (TCP limit over 1 Gbit about 956).
- All-to-all 4 KB messages, expected one-way 446 us under one access switch and 1048 us across access switches (delay plus serialization); no message lost. Kernel-timestamp one-way delay:

| load per node | msgs/s, all nodes | one switch p50 / p99 | across p50 / p99 |
|---|---|---|---|
| 10 Mbit/s | 9.9K | 451 / 461 us | 1063 / 1101 us |
| 100 Mbit/s | 99K | 449 / 463 us | 1063 / 1088 us |
| 500 Mbit/s | 496K | 484 / 1893 us | 1073 / 2518 us |

![One-way delay](../figures/network_latency.svg)

- At light and medium load the p50 is 3-5 us (one switch) and 15 us (across) above the expected value and p99 within 60 us: inside the criterion of 5% of the configured delay plus 50 us. The receiving node waits for its CPU 5-13 us at p50 and 0.1-0.6 ms at p99 (it shares a thread with another node).
- At 500 Mbit/s per node (1.5 million fragments per second) p90 reaches 0.9 ms and p99 1.9-2.5 ms. Network processing then takes about 27% of CCD 0 (the nodes' kernel time plus softirq), against a criterion of 10%. Part of that is send and receive work a real machine does too; the veth, bridge and netem hops are the emulation's own shard.

## Time dilation (`calib`, `dilation`)

Calibration (`calib`): all 32 nodes of `src/emulator/topologies/tree32.toml` streaming at once get 1.75-1.76 GB/s each in three runs with 1-4% host noise (`runs/stage0/calib-20261207-101841/`, `-101856/`, `-101910/`), so f = 10 ÷ 1.76 = 5.7, which the config uses. A Q4 matvec over 64 MB per node gets the same, 1.73 GB/s of weights. An earlier run under 14% noise gave 1.71 GB/s (f = 5.86); the validation below used f = 6.

Validation (`runs/stage0/dilation-20261207-095135/`): the `network` checks on `src/emulator/topologies/tree32.toml` with f = 6, all times divided by 6.

| load per node | one switch p50 / p99 | across p50 / p99 | network CPU, f = 1 → 6 |
|---|---|---|---|
| 10 Mbit/s | 448 / 453 us | 1055 / 1064 us | 0.8% → 0.4% |
| 100 Mbit/s | 447 / 448 us | 1053 / 1059 us | 4.7% → 1.2% |
| 500 Mbit/s | 456 / 506 us | 1055 / 1101 us | 26.8% → 4.5% |

Network CPU is the node cgroups' kernel time plus softirq per wall second, as a share of CCD 0 (`/proc/stat`'s system column includes other users and is left out).

![time dilation](../figures/dilation.svg)

- At the heaviest load the p99 under one access switch drops from 1893 to 506 us and across access switches from 2518 to 1101 us; every load is inside the criterion, and the network emulation's own CPU drops from 27% to 4.5%, inside the 10% criterion.
- Ping: 0.810-0.967 ms under one access switch, 2.015-2.023 ms across; one pair peaked at 8.3 ms while other users held 70-87% of the CPUs. iperf3: 954-956 Mbit/s per flow after scaling.
- The cost is wall time: the same experiment takes 6x longer.

### Where a fixed dilation fails

The calibration above measures a node while all nodes stream at once. In a layer-by-layer pipeline only one node computes at a time, gets its whole thread and the whole CCD's bandwidth (about 20 GB/s instead of 1.75), and the dilation then makes it far faster than a Pi 5: llama.cpp RPC over 8 nodes decoded at 17.6 emulated tokens per second (`runs/baseline/rpc8-layer-20261207-105113/`), more than the whole CCD as one machine (14.7). A fixed f is only right for the concurrency it was calibrated with; per-node bandwidth caps (next section) remove that dependence.

## Memory bandwidth caps (`resctrl`)

The host's CPUs support AMD L3 QoS (`rdt_a`, `mba`, `cat_l3`, `cqm_mbm_total`): 16 classes of service, bandwidth limits in steps of 1/8 GB/s per CCD, 16 L3 ways of 2 MB, 4096 monitoring IDs.

The limit is shared by a group's threads on a CCD (`runs/stage0/mba-test-20261207-111306/`, limit 2 GB/s, one thread per node):

| nodes in the group | per node | total |
|---|---|---|
| 1, no group | 40.25 GB/s | 40.25 GB/s |
| 1 | 1.93 | 1.93 |
| 4 | 0.50 | 1.99 |
| 16 | 0.18 | 2.94 |
| 16, no group | 3.51 | 56.15 |

So the emulator puts each CPU set in its own group ([emulator.md](../emulator.md)). With 30 pi5 nodes on 15 threads, dilation 4 (a running node capped at 2.5 GB/s) and 2 MB of L3 each (`runs/stage0/rdt-20261207-111753/`):

| test | 1 node | 15 nodes, one per thread | 30 nodes, two per thread |
|---|---|---|---|
| read 256 MB | 2.49 GB/s | 2.42 | 1.21 |
| matvec 64 MB | 2.48 | 2.40 | |
| matvec 4 MB | 3.88 | 3.25 | |
| matvec 1 MB | 19.70 | 10.53 | |

- With one node per thread, a node's bandwidth is the same alone and with 14 others running (within 3%): the speed no longer depends on concurrency.
- Two busy nodes on one thread take turns, so each gets half.
- The L3 share works: a 4 MB working set runs 5x slower than 1 MB. Up to 2 MB a node is compute-bound (19.7 GB/s alone, about 11 with its SMT sibling busy), as a real node with a 2 MB L3 would be at its own compute speed.

### Bursts (`burst`)

The cap is enforced over some milliseconds: a node that reads in short bursts and sleeps between them reads faster than the cap while it reads. One pi5 node capped at 2.5 GB/s (10 GB/s emulated), reading 256 MB (`burst`, `runs/stage0/burst-20261207-230911/`):

| pattern (wall clock) | GB/s while reading | emulated |
|---|---|---|
| continuous | 2.55 | 10.2 |
| 180 ms on, 1300 ms off (a pipeline node per token) | 2.58 | 10.3 |
| 10 ms on, 10 ms off | 2.94 | 11.8 |
| 2.4 ms on, 3.1 ms off (a node of 8 split layers between all-reduces) | 4.24 | 17.0 |
| 1 ms on, 1 ms off | 3.58 | 14.3 |
| 0.3 ms on, 0.3 ms off | 3.34 | 13.4 |

Pipeline nodes read at the cap (their bandwidth while computing, from resctrl's monitoring counters: 10.0 GB/s emulated); nodes of split layers at 11.5-15.5 GB/s, the more and shorter their pieces, the faster. Their times are therefore also reported scaled to the cap ([speed.md](speed.md#split-layers)).

## Summary

| check | result |
|---|---|
| CPU share | compute-bound within 1.3% (pass); memory-bound 6-18% low with several nodes per CPU |
| Scheduling pauses | pass with the 0.3 ms slice (p99 1.0 ms); default slice fails (3.0 ms) |
| Memory bandwidth | 55 GB/s per CCD; under a Pi 5 per node beyond ~5 nodes per CCD |
| L3 | 3-6x faster while running working sets fit in 32 MB |
| Network | f = 1: pass up to 100 Mbit/s per node; f = 6: pass at every load |
| bandwidth caps | resctrl, one group per thread: same per-node speed alone and with 14 others (within 3%) |
| bursts | the cap holds for reads of 100 ms and more; bursts of 1-3 ms read 1.3-1.7x faster |

Open:

- Without resctrl, a fixed dilation is only right for the concurrency it was calibrated with.
- Dilation matches memory-bound work. Compute-bound phases such as prefill run faster than on the real machines in emulated time and need their own calibration.
- Host noise cannot be removed without host root; runs are recorded, flagged above 10%, and repeated.
- resctrl's cap lets short bursts of reading through: work that reads in pieces of a few milliseconds (split layers) needs its compute scaled with the measured bandwidth.
