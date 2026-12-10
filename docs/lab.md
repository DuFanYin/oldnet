# The lab

`lab/` is the experiments on swarm: it starts the runtime's node processes and clients, on this host or on the emulator, makes faults, checks the tokens against one process, and says where the memory and the time went; and the first stage's tools, kept for the results and figures they made. Everything runs inside the `swarm` container from the repository's root, as `uv run -m lab.<module>` (the emulated runs as root). The system itself is [system.md](system.md); the emulator under it, [emulator.md](emulator.md); the protocol core run in one process, [drill.md](drill.md).

| module | what |
|---|---|
| `rt` | one run of the runtime's node processes (`swarm/runtime/`) and clients, checked bit for bit against one process: on this host, or on the emulator (`--emulate duo256m`); faults; each node's memory, what it sent and asked, its steps' time, the shares copied and read |
| `check` | builds the C++, makes llama.cpp's reference outputs, runs `swarm-check`: the model on one node against llama.cpp |
| `plan` | the first stage's layouts (a pipeline's ranges of layers, the output head's rows, split groups) from the bytes each layer reads and stores (`model-info --costs`), for `speed_model`, `survival_odds` and `figures` |
| `analyze` | the first stage's runs (`lab.run`, removed with the old runtime in `fa609b0`): token rates, and where a token's time went from the nodes' traces |
| `baseline_llama` | llama.cpp's RPC over the same nodes, the baseline ([results/baseline.md](results/baseline.md)) |
| `speed_model` | the performance model fitted on the first stage's runs ([results/performance-model.md](results/performance-model.md)) |
| `survival_odds` | the odds that a layout survives a fraction of its nodes killed, computed |
| `figures`, `topologies_figure` | the figures in `docs/figures/` |

## Runs of the runtime (`lab.rt`)

```bash
docker exec swarm python3 -m lab.rt --groups 2 --P 2 --copies 2 --prompt p0 --prompt long0:150 --n-gen 32
docker exec -u root swarm uv run -m lab.rt --emulate duo256m --groups 14 --P 16 --nodes 240 --storage-mbs 20 --n-gen 32
```

The module's docstring has every option. A run lays G groups of P seats over N nodes (`--copies` a seat, or `--nodes`), writes the plan (`swarm/runtime/plan.h`), starts the nodes and waits until every one is ready, then starts one client a prompt, all at once (`--late K@T`: conversation K T seconds later). Faults are given in seconds after the clients start: `kill:I@T`, `restart:I@T` (its storage kept, its memory empty), `stop:I@T1-T2`; they are checked, with the other options, before anything starts.

Where the processes run:

- On this host every node is a process at the host's address: at most 32 without the owner's approval.
- With `--emulate DEVICE` every node and client is in a network namespace and cgroup of its own, with the device's memory (`--node-mem`), on one switch with the device's link (`--loss`), its CPU work padded to the device's (the plan's `pad` line). Only a device emulated in real time is taken (dilation 1: `duo256m`), or `host` (the network only). The hardware threads of `--cpus` (CCD 0-2's 45 by default) are shared in turn: a group's nodes are on different cores, and with more nodes than seats the nodes that compute at once are on different threads (the first nodes each alone on a core, the second ones on both threads of other cores; checked before the nodes start). Memory bandwidth is capped by resctrl, one group a set of threads: the nodes on the same threads take turns, so the group's cap holds for whichever of them runs (`sim/topo.py`, `rdt_groups`). `network.json` says which process runs in which of the emulator's nodes. At most 244 processes, nodes and clients: the owner approved about 240 for phase 2's step 4 (2026-12-10).

A share a node's storage does not hold is copied from a node that stores it over the network, as many bytes as the share has, the lazy tensors read on demand (the n-gram table, the token embeddings) included (`swarm/runtime/copy.h`); `--storage-mbs` bounds the read at load, which leaves them out. Every process's log counts from the same moment (the plan's `log_t0`); the faults' lines give that time too.

A run passes when every conversation got the tokens of the same model split over P ranks of one process (`swarm-check --gen`, `runs/ref/rt/`: every layer split as the nodes split it, the prompt cut into the same steps, each rank with a node's threads, since ggml's attention over 512 positions and more adds its pieces in an order that depends on the thread count), no node logged `WRONG` and none ended by itself. A run whose conversations end before one of its faults is due fails: it did not test what it was asked to. A node that ends before it is ready stops the run, with how it ended and, emulated, its cgroup's oom kills and most memory. `--break-sum 1|2` makes every node add a sync's parts in the reverse order, or each sum one unit in the last place off: a broken run, to check the check.

The run cleans up however it ends: Ctrl-C, SIGTERM or SIGHUP stop every node and client and take the emulator down, and a second signal does not cut that short. The nodes' saves are removed at the end; they can be large.

`runs/rt/<time>-<name>/`: the plan, every node's log and storage (`n<i>/`), the clients' tokens and times, `summary.txt`, `mem.tsv` (each node's memory over the run), `counts.tsv` (what each node sent and asked, and its steps' time).

## What a run measures

- Each conversation: the same tokens or not, the first token's time, the time a token, the longest pause and before which token, start-overs and seats filled.
- Memory, from when every node is ready: each process's peak resident memory (reset then), its resident memory over the run and once loaded; emulated, its cgroup's anonymous and socket memory too, and whether it was killed for memory.
- What the nodes sent (TCP, UDP, multicast; dropped going out), the values pushed, by rule L too, and answered, the saves pushed and answered, and how the nodes asked for values (each node's `counts` lines, which it writes when asked with SIGUSR1).
- Where a step's time goes (`StepTimes`, `swarm/runtime/compute.h`), for decode and prompt steps apart: computing, at the syncs waiting for the other ranks' parts, and waiting for the CPU while another conversation's step is on it. The summary gives a token's time so split, each group's nodes averaged and summed over the groups.
- Each share copied and read, and how long it took; emulated, the CPU others used on the run's threads meanwhile.

resctrl's cap does not hold for a node that reads in bursts of a few milliseconds ([results/emulator.md](results/emulator.md#bursts-burst)), as split layers' nodes do: an emulated node's memory-bound work can be faster than the device's. The first stage's `lab.analyze` corrected for it with each node's resctrl monitoring counter ("at the cap"); `lab.rt` does not.

## Checks

- `lab.rt`: the tokens, bit for bit, against one process split the same way (above).
- `lab.check`: the model on one node against llama.cpp's greedy tokens and saved tensors (`runs/ref/`): with the weights mapped, loaded as a node loads them, and layer by layer; `--split` also split layers in one process; `--long` long prompts.
- `ctest` in `build/`: `core-tests` (the protocol core's rules), `runtime-tests` (copying a share between nodes, a node's storage of saves) and `drill-suite` (`swarm-drill --suite`: the drill's scenarios, [drill.md](drill.md)).

## Figures

`docker exec swarm uv run --group plots -m lab.figures` draws `docs/figures/` from the first stage's runs under `runs/`: the emulator's checks, the baseline, the throughput, the first part's runs (`fewest_nodes*.svg`); `lab.speed_model` draws the performance model's (`model_*.svg`). Every figure names the runs it comes from in its footer.
