# The emulator

How OldNet emulates a network of small machines on one host, how a config describes one, and what the emulation cannot do. Measurements behind the choices here are in [emulator.md](results/emulator-checks.md).

## On the host

![the host as OldNet uses it](figures/hardware.svg)

One column per hardware thread, along the way a node's data takes. Every token the computing node reads its weights from DRAM through the I/O die, its CCD's link (where resctrl caps it), its own L3 way and its core's L2 and L1; then it sends its result along the bridge on top to the next node. A slot is a thread with its own bandwidth cap and L3 way: 15 per CCD, the 16th thread and way left to the rest of the host. Nodes that never compute at the same moment can share a slot. The model file comes once from nvme0 into memory.

## Nodes

A node is a set of processes that share:

- a network namespace `n<i>` with one interface, `eth0`;
- a cgroup `/nodes/n<i>` under the container's own cgroup, with `cpuset.cpus`, `memory.max`, `memory.swap.max 0` and `pids.max 4096`;
- with `[emulation] rdt`, a resctrl group that caps its memory bandwidth and its share of L3 (see below);
- an EEVDF scheduler slice, set with `sched_setattr` before the program starts.

`src/emulator/launch.c` enters all of them and execs the program, so its children inherit them; `emulator exec`, the emulator's checks and the experiments run everything through it.

All nodes share the host's clock: `CLOCK_MONOTONIC` readings from different nodes compare directly, so timing across nodes needs no clock sync.

## Network

![The four topologies, 32 nodes, 4 per access switch](figures/topologies.svg)

`src/emulator/network.py` turns the config into a graph of switches, links, addresses and routes; `uv run -m emulator check --graph <config>` prints it. Four topologies, all made of the same parts:

| topology | switches | links between switches |
|---|---|---|
| `star` | one access switch | none |
| `tree` | access switches of `leaf_size` nodes (or as `leaves` puts them) under a core switch | one from each access switch to the core |
| `leaf-spine` | access switches and `spines` spine switches | one from each access switch to each spine |
| `ring` | access switches (at least 3) | each to the next, the last to the first |

- Every node and every switch is a network namespace (`n<i>`; `leaf<l>`, `spine<k>`, `core`), every link a veth pair made with its two ends in their namespaces. A device is named after the namespace at its other end: in `leaf0`, `n3` leads to node 3 and `spine1` to spine 1.
- An access switch is one L2 segment: a bridge (`br`) whose address is the segment's gateway, with the nodes' ports. Between switches the links are routed (/31 from 10.2.0.0/16), with static routes over the paths of least delay, every one where several tie (ECMP, hashed on addresses with a fixed seed, so a pair of nodes takes the same path every run). No routing daemon, no STP: a topology with several paths has no L2 loops.
- Segments come from 10.1.0.0/16, one per access switch, all of the size the switch's nodes need; the gateway is the segment's last address, the querier's the one before. MAC addresses derive from the IP address; every namespace's neighbour table and every node's port in its bridge are written at bring-up (static entries: no ARP, and an idle node's forwarding entry does not age out). No IPv6 link-local addresses.
- Shaping: one netem qdisc on each end of every link, so each direction gets the link's rate, delay, jitter and loss once. A packet between two nodes of an access switch crosses two access links; between switches it also crosses the fabric links of its path.
- Bring-up feeds `ip -batch`, `bridge -batch` and `tc -batch`, one per namespace, up to 32 namespaces at once, then waits until every link is up (the kernel gives a device its carrier and qdisc up to a second later; until then it drops what it sends). 12 nodes come up in about 0.1 s.
- `uv run -m emulator verify` checks what is up against the graph: every namespace's routes, neighbours, qdiscs, bridge ports, addresses and MACs; a ping between every pair of nodes (beyond 15: each node to another of its access switch, and the access switches' first nodes to each other), whose TTL counts the routers and whose round trip the link delays; every fabric link; that multicast reaches only the nodes that joined its group; and on a leaf-spine that every spine carries traffic (`runs/emulator/topo-*`).

## CPU

- `pin` mode (default): each node is pinned with `cpuset.cpus`. With less than one CPU per node, 1/k of a CPU, k nodes share one logical CPU and the scheduler splits it between them. With n CPUs per node, a node gets n logical CPUs to itself.
- `quota` mode: every node may run on all the experiment's CPUs, and `cpu.max` caps it. The period is at least 1 ms / share, since cgroup v2 quotas are at least 1 ms. It is less accurate than `share` and lets nodes migrate.
- Placement: `ccd` and `pack` put both threads of a core next to each other, core after core; `spread` uses the first thread of every core before any second thread. A node on a busy SMT sibling has about 57% of a free core's compute.
- Slice: 0.3 ms by default. The host kernel has HZ=1000 and HRTICK off, so busy nodes on one CPU take turns of whole ticks: a 0.3 ms slice gives 1 ms turns, the kernel default (2.8 ms) gives 3 ms. `slice = "default"` keeps the kernel's.
- Compute speed: the emulator does not slow the CPU, and dilation divides wall-clock times, so in emulated time a node computes at several times a small machine's speed. The runtime charges its own work at the device's speed instead (the plan's `pad` line and the device's other numbers, [compute.md](compute.md#nodes-as-devices)): it charges each piece of work the device's time for it and sleeps until then, rather than throttling the cgroup, which keeps sub-millisecond timing intact (a CPU quota runs in slices of at least 1 ms, and would slow memory-bound work as much), and charges memory-bound work at the device's bandwidth itself: it needs its thread only a few percent of a step, and `[emulation] burn` keeps the thread busy meanwhile, so that the core does not clock down (one shard's step, padding 14.2 ms on a core left idle while the node slept, 8.0 ms spinning until the same moments, 7.6 ms slept beside a burner): a burner (`src/emulator/burn.c`, a PAUSE loop at `SCHED_IDLE`) on each of the nodes' CPUs, in `nodes/burn<cpu>` with `cpu.idle` 1, so that a node takes the thread from it at once. A burner starts in its cgroup (through `launch`) and sets `SCHED_IDLE` and its CPU itself before it spins. The burners' CPU is not counted as others' use. Even a PAUSE loop slows the core's other thread (7.8 to 11.4 ms of CPU for a node's step there): with burners, put nodes on one thread of each core.
- The clock and the other thread: a node's ops other than its products are charged a multiple of the host thread's CPU time, and its products a multiple of the host's cost in a table made once for the run, on an idle core before the nodes start (`experiments.run`), so a node is as fast as its core's clock and its core's other thread let it be: anything on the other thread slows its CPU work (a prompt step of a 14 x 16 node took 23-25% more charged time with every other thread busy, nothing with them idle), and so did a busy other thread while each node calibrated its own table. A run records, for each node thread, how busy its core's other thread was, and flags any over 10% (`src/emulator/harness.py`, `noise_lines`). The clock follows the host's load (the governor is `powersave` with boost up to 5.49 GHz). For a timed run the experiment's cores are locked to one clock with `tools/freq_lock.sh`, on the host as root (the container's `/sys` is read only); it does not touch the boost, keeps what it changed under `/run` and puts it back however it ends:

  ```bash
  tools/freq_lock.sh check                              # locks left from before (exit 1 if any)
  sudo tools/freq_lock.sh --dry-run lock 1-23 KHZ       # what it would write, nothing written
  sudo tools/freq_lock.sh lock 1-23 KHZ -- docker exec -u root oldnet uv run -m experiments.run ...
  sudo tools/freq_lock.sh lock 1-23 KHZ                 # or held until Ctrl-C, the run in another shell
  sudo tools/freq_lock.sh restore                       # a lock whose script was killed outright
  ```

  Each CPU given and its core's other thread take `scaling_min_freq` = `scaling_max_freq` = the clock in kHz. Which clock is to be chosen from what the cores hold with all of them busy.

## Memory

- `memory.max` per node from the profile, no swap. A node over its limit is OOM-killed, and no other node is.
- No `memory.high`. Without swap a task over `memory.high` cannot reclaim its anonymous memory: it stays throttled in `mem_cgroup_handle_over_high` and never reaches `memory.max`. A swapless small machine gets OOM-killed instead.

## Memory bandwidth and L3 (resctrl)

LLM decode is bound by memory bandwidth, and the nodes share the host's: one CCD supplies about 55 GB/s in all, and a node running alone takes 40 GB/s while 32 running together get 1.75 GB/s each. Left alone, a node's speed depends on how many other nodes run at the same moment. A padded node charges the device's memory itself and needs no cap ([compute.md](compute.md#nodes-as-devices)); for nodes that are not padded (llama.cpp's, the baseline), `[emulation] rdt = true` has the hardware cap it instead (AMD L3 QoS through resctrl, mounted at `/sys/fs/resctrl`):

- A resctrl group has a memory bandwidth limit and an L3 way mask per CCD. The limit applies to all the threads of the group on that CCD together: 1, 4 and 16 nodes in a group capped at 2 GB/s got 1.93, 0.50 and 0.18 GB/s each.
- Nodes pinned to the same logical CPU never run at the same moment, so one group per CPU set caps whichever node runs on it. Group k holds the k-th CPU set of every CCD, with a limit on each of them.
- The limit is the profile's `mem_bw` ÷ the dilation, and each group gets `l3_ways` ways of L3 (2 MB each), one by default.
- There are 16 classes of service and the root group keeps one, so at most 15 CPU sets per CCD carry nodes. The caps of a CCD's groups together must stay under 50 GB/s, so that they never compete: `check` refuses a config otherwise.
- The emulator only creates its own groups (`oldnet-g<k>`) and puts only node processes in them. The root group, where every other process on the host lives, keeps unlimited bandwidth and all of L3. resctrl is the whole host's, and another OldNet on it names its groups the same way: `up` refuses to start if one of its groups is there already, and `down` removes the groups its state names (with no state, every `oldnet-g<k>`, and it says so).

With one node per logical CPU and a 2.5 GB/s cap, a node streamed 2.49 GB/s alone and 2.42 GB/s with 14 others running; a Q4 matvec over 64 MB ran at 2.48 and 2.40 GB/s. Two nodes per logical CPU that are both busy take turns on it, so each gets half (1.21 GB/s): give each node its own thread when all of them may run at once.

The cap holds for a node that reads for a long while, not for one that reads in short bursts: reading 2.4 ms and sleeping 3.1 ms, a node capped at 2.5 GB/s read at 4.24 GB/s while reading, 1 ms on and off at 3.58, 10 ms at 2.94; 180 ms on and 1.3 s off (a pipeline node's pattern) at 2.58, continuously at 2.55 ([emulator.md](results/emulator-checks.md#bursts-burst)). A node of split layers computes in short pieces between all-reduces, so it reads faster than the profile; the first phase's runs measured each node's bandwidth with resctrl's monitoring counters, and `src/analysis/analyze.py` reports split layers' times also scaled to the cap.

## Time dilation

At Pi 5 speed (10 GB/s), 15 nodes would draw 150 GB/s, nearly three times what a CCD supplies. `[emulation] dilation = f` slows the whole emulated system instead: link delays and jitter × f, link rates ÷ f, and with `rdt` every node's bandwidth cap 10 GB/s ÷ f. Every measured duration ÷ f is then emulated time, and `state.json` records `dilation` for the programs that need it.

- Choose f so that the caps fit: one CCD's 15 groups at 10 ÷ f GB/s stay under 50 GB/s for f ≥ 3; the baseline uses 4.
- The host does f times fewer packets per wall second for the same emulated load, so the network emulation's own CPU cost and its latency tail shrink by f in emulated time.
- Without `rdt`, a fixed f is only right for the pattern it was calibrated with. `python -m emulator.validate calib` measures what a node gets when all nodes stream at once (1.76 GB/s for 32 pi5 nodes on CCD 0, so f = 5.7), but in a layer-by-layer pipeline only one node runs at a time and takes the whole CCD: llama.cpp over 8 such nodes then decoded at 17.6 emulated tokens per second, faster than the whole CCD as one machine (14.7). With `rdt` the cap holds whatever the pattern: 2.43 tokens per second ([baseline.md](results/baseline.md)).
- Dilation scales compute too: work bound by CPU rather than memory (prefill) runs faster in emulated time than on the real machines.

## Configuration

A TOML file per experiment. `uv run -m emulator check <config>` validates one against the container's CPUs and memory without changing anything.

```toml
name = "tree32"

[nodes]
count = 32
profile = "pi5"            # pi4, pi5, laptop, or one defined under [profiles]
placement = "ccd"          # ccd, pack, spread, interleave (node i on thread i mod threads, for more nodes than threads)
head = "laptop"            # optional: node 0 uses this profile (whole CPUs, its own)
cpus = "0-7,32-39"         # optional; default: the container's cpuset

[profiles]                 # optional extra profiles
mine = { cpu = 1, memory = "4G", device = "pi5" }   # or mem_bw = <GB/s> for a machine not in src/emulator/devices.py

[network]
impl = "netem"
topology = "tree"          # star, tree, leaf-spine, ring
leaf_size = 8              # not for a star: nodes per access switch, consecutive ones; must divide count
# leaves = [0, 0, 1, 1]    # or instead: each node's access switch (0, 1, ..., every one with a node)
spines = 2                 # leaf-spine only
access = { rate = "1gbit", delay = "0.2ms", jitter = "0ms", loss = "0%" }
fabric = { rate = "10gbit", delay = "0.3ms" }   # not for a star: links between switches
initcwnd = 64              # optional: TCP's initial congestion and receive window, in segments; default Linux's 10

[cpu]
mode = "pin"               # pin, quota
slice = "0.3ms"            # default 0.3ms; "default" keeps the kernel's
period = "10ms"            # quota mode only

[emulation]
dilation = 4               # default 1
rdt = true                 # cap memory bandwidth and L3 per node with resctrl; default false
l3_ways = 1                # with rdt: ways of L3 per node, 2 MB each; default 1
burn = false               # a burner on each of the nodes' CPUs, for padded nodes (needs pin); default false
```

Built-in profiles (`cpu` is the share of one logical CPU, `device` the machine it stands for, from `src/emulator/devices.py`, whose memory bandwidth resctrl caps):

- `pi4`: cpu 0.25, memory 900M, device `pi4` (a Raspberry Pi 4 with 1 GB: 4 GB/s)
- `zero2w`: cpu 0.25, memory 350M, device `zero2w` (a Raspberry Pi Zero 2 W: 1.5 GB/s)
- `duo256m`: cpu 0.25, memory 200M, device `duo256m` (a Milk-V Duo 256M on its Arm core: 0.4 GB/s, bound by its one core)
- `pi5`: cpu 0.5, memory 1G, device `pi5` (10 GB/s)
- `laptop`: cpu 1, memory 2G, device `laptop` (20 GB/s)

`src/emulator/devices.py` also has each device's CPU speed against one of the host's threads, which the runtime pads its CPU work to ([compute.md](compute.md#nodes-as-devices)), its network port (1 Gbit for the Pis 4 and 5, 100 Mbit for the Zero 2 W, through a USB adapter, and the Duo 256M), the memory a node gets on it, its kernel's socket limits (`net.core.rmem_max` and `wmem_max` of the OS image the spec assumes: 4 MiB for every device, where a stock Linux kernel has 208 KiB; on the host, the host's own), and the time dilation its nodes use (1 for the Duo 256M: resctrl caps in steps of 1/8 GB/s, too coarse for 0.4 / 4). The numbers come from public benchmarks; the emulator itself does not slow the CPU.

With `rdt`, give nodes a whole CPU (`cpu = 1`) when they may all run at once; two nodes on one CPU take turns.

The access switches' bridges snoop IGMP, as managed switches do: multicast goes only to the ports of nodes that joined its group, and no switch routes it, so the nodes under one access switch are a domain of the protocol's ([protocol.md](protocol.md#domains); `experiments.run --topology` puts a domain of `--domain-size` nodes under each, a stage of a replica by default, [experiments.md](experiments.md)), and a node of the stage under another gets its partial sums from the shard's pusher in its domain, or in datagrams of their own (the protocol knows each node's domain from the plan). Each access switch has its querier on a bridge of its own (`q`, joined to `br` by a veth; a bridge that is its own querier floods all multicast in this kernel), whose port on `br` is not a multicast router port, so it gets no copy of the groups' traffic; it sends its first queries a second apart, and the bridges trust the reports after one second, so a run's multicast is confined well before its nodes have loaded. `verify` checks it: a node that did not join, under the same switch or another, gets the queries and nothing else, and nothing reaches the bridge itself or the fabric links.

`check` and `up` refuse a config whose nodes need more CPUs or memory than the container has, or CPUs outside its cpuset.

## Commands

Run as root in the container from the repository's root: `docker exec -u root oldnet uv run -m emulator <command>`. Experiments bring configs up and down in their own process through `src/emulator/harness.py` (bring a config up, start programs in nodes, record noise and results); `src/emulator/lifecycle.py` does the work of `up` and `down` for both. Neither is cut short by Ctrl-C, SIGTERM or SIGHUP: the signal waits until it is over (and the `ip` and `tc` processes are out of the terminal's reach). The experiments and checks all end the same way on those signals (`harness.end_on`): through their cleanup, the emulator brought down.

- `cginit --test 30`: once per container. Remounts the container's cgroupfs read-write, moves its processes into `/init` and delegates cpu, cpuset, memory and pids to `/nodes`. With `--test`, the change is undone unless a new `docker exec` still works within 30 s.
- `check [--graph] <config>`: validates a config, changes nothing; says what it would make, the resctrl groups and the burners among it; `--graph` prints the switches, fabric links, routes and nodes.
- `up <config>`: namespaces, links, bridges, routes, shaping, cgroups, the burners with `burn`, and resctrl groups with `rdt` (it mounts resctrl if needed). What is up goes to `runs/emulator-up/active.json`, the config's state to `runs/emulator-up/<name>/state.json`, addresses to `runs/emulator-up/<name>/hosts.tsv` (id, namespace, address, access switch, CPUs). A bring-up that fails, however, is taken down again before the error is reported.
- `verify`: checks the network that is up against its graph (above).
- `exec <all|id|nN|a-b> [--print] -- <command>`: runs a command in nodes through `launch`; several nodes run in parallel, their output goes to `runs/emulator-up/<name>/exec/<time>/`.
- `status`: what is up, the namespaces there are of it, and the burners running.
- `down`: kills what runs in the nodes and the burners and removes everything by name, even without the state file (the resctrl groups: above). It goes on past a node cgroup whose processes do not die, removes the rest, and says what is left; `active.json` stays until nothing is, so that `down` can be run again.

## What it cannot emulate

- Compute speed per node: a node computes at the speed of its host thread (57% of it when the SMT sibling is busy), and dilation multiplies that. Memory-bound work matches the profile under `rdt`; compute-bound work does not, unless the program pads it (the runtime does, to the device's speed from published benchmarks, and charges its storage too; the kernel's network work on other CPUs and thread wake-ups stay at the host's speed).
- Nodes sharing a core: placement `ccd` (and `pack`) puts nodes on both threads of a core. Two such nodes decoding at once computed 1-4% slower than alone; with `spread` (one thread of every core first) not at all ([speed.md](results/speed.md)). When there are no more nodes than cores, prefer `spread` for work where nodes run at the same time.
- Without `rdt`, memory bandwidth and L3 per node: they are shared, and a node's speed depends on what the other nodes do.
- With `rdt`, the bandwidth of a node that reads in bursts of a few milliseconds: up to 1.7 times the cap (above). Work of that shape needs its compute times scaled with the measured bandwidth.
- Isolation from the rest of the host: other users' processes are not pinned and run on the experiment's CPUs too, 4-15% of the time on average in the runs so far. The harness (`src/emulator/harness.py`) records this for every run, and per thread that nodes are pinned to (how busy it was, by our nodes, by its burner and by others, and how busy the other thread of its core was), and flags runs above 10%.
- Network processing cost: most softirq time is not charged to the node cgroups, so a node's packet processing partly comes free, unlike on a real machine.
