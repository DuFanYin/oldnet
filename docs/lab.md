# The lab

`lab/` is the experiments on swarm: it lays the model out, starts the nodes and a client, makes faults, checks what came out, and says where the time went. Everything runs inside the `swarm` container from the repository's root, as `uv run -m lab.<module>` (the emulated runs as root). The system itself is [system.md](system.md); the emulator under it, [emulator.md](emulator.md).

| module | what |
|---|---|
| `plan` | layouts (a pipeline's ranges of layers, the output head's rows, split groups) and the plan file every node reads, from the bytes each layer reads and stores (`model-info --costs`) |
| `run` | one run: node processes in the container (`--local N`) or emulated nodes (`--nodes N`), a client, faults, the checks |
| `scenario` | scenarios (`configs/scenarios/`): the run a test needs and its faults, injected while the client generates; on node processes here, on emulated nodes through `sim/faults.py` |
| `invariants` | the survival checks on the nodes' logs ([survival.md](survival.md#what-keeps-tokens-right)) |
| `check` | builds the C++, makes llama.cpp's reference outputs, runs `swarm-check`: the model on one node against llama.cpp |
| `analyze` | where a token's time goes, from the nodes' traces |
| `suite` | the regression runs: every scenario of `configs/scenarios/` |
| `baseline_llama` | llama.cpp's RPC over the same nodes, the baseline ([results/baseline.md](results/baseline.md)) |
| `speed_model` | the performance model fitted on runs ([results/performance-model.md](results/performance-model.md)) |
| `survival_odds` | the odds that a layout survives a fraction of its nodes killed, computed |
| `figures`, `topologies_figure` | the figures in `docs/figures/` |

## Runs

```bash
docker exec swarm uv run -m lab.run --local 8 --split-layers 2 --copies 2 --check --fault "at 2 kill 1"
docker exec -u root swarm uv run -m lab.run --nodes 32 --split-layers 4 --copies 2 --store 2 --topology tree --leaf-size 8 --check
```

- `--local N`: N node processes in the container, on 127.0.0.1: fast to try, no emulation. `--nodes N`: N emulated nodes (one hardware thread each, a resctrl cap at the device's bandwidth over the time dilation, 2 MB of L3, the device's memory, links of the device's rate); nothing may be up before, and the client runs in a node the faults leave alone.
- `--device pi5|pi4|zero2w|duo256m|host`: what the nodes are (`sim/devices.py`): bandwidth, CPU speed (the nodes pad their CPU work to it), memory, port. For what the nodes do rather than how fast a device would do it: `--device host --dilation 1 --no-rdt`.
- More nodes than hardware threads (`--nodes 256` and up): nodes take turns on threads, each with an equal share of one (`cpu = "1/k"`), placed `--placement interleave` (node i on thread i mod the threads, cores first) so that a split group's nodes, which compute at once, are on different cores; the run stops before starting the nodes if a group would share a core. `--node-overhead` (MiB, default 128) is what a node needs beyond its weights and cache, for the check that its share fits the device's memory. Example: [fewest-nodes.md](results/fewest-nodes.md).
- The layout: a pipeline by default (`--heads` nodes for the output head's rows), `--split-layers P` for groups of P nodes; `--copies R` nodes per seat, `--store C` shares in each node's storage, `--target` hot copies a seat should have.
- The network: `--topology star|tree|leaf-spine|ring`, `--leaf-size`, `--link`, `--fabric`, `--loss`; split groups multicast their partial sums (`--sync multicast`) under one access switch.
- Requests: `--requests`, `--concurrency`, `--n-gen`; request i gets `lab.check`'s prompt i mod 4 (`--prompts long`: prompts of 1.9K-13K tokens).
- Output: `runs/engine/<name>-<time>/`: the plan, each node's log and trace, the client's results, `summary.txt` and `summary.json`.

## Checks

- `--check`: every request's tokens must be llama.cpp's greedy tokens for its prompt (`runs/ref/`, made by `lab.check`), bit for bit; with split layers, those of the same split in one process (`swarm-check --split P --gen-out`), since the partial sums are added in another order than llama.cpp's.
- With copies or stored shares, also the survival invariants: every seat's members end each sequence with the same state, one primary per seat and generation, a node cut off and back fenced; after faults at random, every seat back to its copies and stored shares.
- `lab.check` checks the model on one node: every saved tensor of the prefill and the first decode steps, with the weights mapped, loaded as a node loads them, and layer by layer; `--split` also split layers in one process; `--long` long prompts.

## Scenarios

A scenario is one test, a TOML file in `configs/scenarios/<group>/`: what it checks (`description`), the cluster it needs (`[run]`: `lab/run.py`'s options by their long names, `-` as `_`), and what goes wrong, in seconds of wall clock from the client's start. `lab.run --scenario FILE` runs it (options given on the command line win over its `[run]`); `--fault "at 2 kill 3"` (repeatable) adds a fault by hand.

```toml
description = """
the owner (seat 0's primary) dies: its copy takes over and the client resumes with it"""

faults = [
  { at = 2.0, kill = 0 },
]

[run]
local = 8
split_layers = 2
copies = 2
threads = 2
check = true
```

The faults:

```toml
faults = [
  { at = 2.0, kill = 3 },                        # node 3's power off (local: SIGKILL; emulated: cgroup.kill)
  { at = 2.0, cut = 3 },                         # its link down, no FIN (local: SIGSTOP)
  { at = 6.0, heal = 3 },                        # back
  { at = 2.0, stop = 3, seconds = 0.5 },         # stopped for 0.5 s, then on (slow, not dead)
  { at = 2.0, kill_leaf = 1 },                   # every node under access switch 1 killed
  { at = 2.0, kill_switch = "leaf1" },           # every port of a switch down (emulated) ...
  { at = 4.0, heal_switch = "leaf1" },           # ... and up again
  { at = 2.0, cut_link = ["leaf0", "leaf1"] },   # a link between two switches down ...
  { at = 4.0, heal_link = ["leaf0", "leaf1"] },  # ... and up again
]
converge = 1.0     # seconds the switches take to route around a change (default 1)
client = 5         # the node the client runs in (emulated; default: one the faults leave alone)

[chaos]            # faults at random, drawn once the run's size is known, the same for the same seed
seed = 1
every = 4          # from 2 s to `until`, a fault about every `every` seconds
until = 60
kills = 2          # at most this many kills, of nodes of different seats
kinds = ["kill", "cut", "stop"]   # and "switch": a cut healed after 1-4 s, a stop of 0.1-2.5 s,
                                  # an access switch down for 1-4 s; never two at once on one node
```

On emulated nodes `sim/faults.py` makes them. A switch next to a link that went down stops using it at once (`ignore_routes_with_linkdown`); the others route around it only after the convergence time, when routes are computed again over what is left and replaced, as a routed network waits for its routing protocol.

## Regression

```bash
docker exec swarm uv run -m lab.suite                  # basics, faults, chaos
docker exec -u root swarm uv run -m lab.suite net      # 32 emulated nodes
docker exec swarm uv run -m lab.suite faults kill-copy # groups and scenarios by name
```

`lab.suite` runs every scenario of the groups asked for, one after another; the groups are the directories of `configs/scenarios/`:

- `basics`: no faults: a pipeline, split layers, split layers with 2 copies, 3 copies with stored shares and requests two at a time.
- `faults`: one fault or two at a time, on 8 node processes (2 groups of 2 seats, 2 copies): a primary dying in each group, the owner, during a prompt; a copy; two members of one group; every member of a seat and of seat 0 (stored shares); cuts that heal; stops short and long; on 12 processes with 3 copies, a copy added and a primary moved back.
- `chaos`: faults at random for a minute, 40 requests two at a time, on 12 processes (3 copies, 2 stored shares).
- `net`: 32 emulated nodes on four access switches of 8 at the host's speed: no faults, an access switch cut off, the tree's core down, a spine down, a ring's link down, a switch's nodes killed.

Each prints one line per run and exits 0 only if every run passes; each run's output stays in `runs/engine/`. Results: [results/survival.md](results/survival.md).

The protocol core (`swarm/core/`) is practised at 512 and 1024 nodes in one process, without the emulator, by `swarm-drill` and `lab.drill`: [drill.md](drill.md).

## Measuring

Every node writes a trace (`swarm/net/trace.h`): each message received and sent on the clock all nodes share, and per step its graph build, compute, graphs, time waiting for partial sums and, with the CPU padded, the padding and the memory-bound time (`StepTimes` in `model/runner.h`). `lab/analyze.py` puts them together: the critical path of a pipeline's token (computes, hops, waiting for a busy node), a split group's time and each sync's network and waiting for the slowest node.

resctrl's cap does not hold for a node that reads in bursts of a few milliseconds ([results/emulator.md](results/emulator.md#bursts-burst)), as nodes of split layers and nodes with the CPU padded do. Each node's resctrl monitoring counter gives the bandwidth it read at while computing; its memory-bound time is scaled to the cap and the time per token corrected ("at the cap").

## Figures

`docker exec swarm uv run --group plots -m lab.figures` draws `docs/figures/` from the runs under `runs/`: the emulator's checks, the baseline, the throughput, the first part's runs (`fewest_nodes*.svg`); `lab.speed_model` draws the performance model's (`model_*.svg`). Every figure names the runs it comes from in its footer.
