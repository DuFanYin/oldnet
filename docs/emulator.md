# The emulator

The emulator turns one large host into a network of small machines. This page explains how it does that, how a configuration file describes a network, and what the emulation cannot do. The measurements behind these choices are in [results/emulator-checks.md](results/emulator-checks.md).

## On the host

The host is a single server with several CCDs (groups of cores that share an L3 cache and a link to memory). Each emulated node is a set of ordinary processes, confined to its own network namespace, memory limit and CPUs. Nodes talk to each other over virtual network links that are shaped to the speed, delay and loss of the real network. The model's files are read once from disk into memory and shared from there.

## Nodes

A node is a set of processes that share:

- a network namespace `n<i>` with one interface, `eth0`;
- a cgroup `/nodes/n<i>` with its CPUs (`cpuset.cpus`), its memory limit (`memory.max`), no swap, and at most 4096 tasks;
- optionally (`[emulation] rdt`), a resctrl group that caps its memory bandwidth and its share of L3 (see below);
- a scheduler time slice, set before the program starts.

`emulator/launch.c` enters all of these and then runs the program, so the program's children inherit them. Everything that runs in a node goes through it.

All nodes share the host's clock, so times read on different nodes can be compared directly, with no clock synchronization.

## Network

![The two topologies, 32 nodes, 4 per access switch](figures/topologies.svg)

`emulator/network.py` turns a configuration into a graph of switches, links, addresses and routes; `uv run -m emulator check --graph [<config>]` prints it. There are two topologies:

| topology | switches | links between switches |
|---|---|---|
| `star` | one access switch | none |
| `tree` | access switches of `leaf_size` nodes (or as `leaves` assigns them) under a core switch | one from each access switch to the core |

How it is built:

- **Namespaces and links.** Every node and every switch is a network namespace, and every link is a virtual Ethernet pair with one end in each.
- **Switches.** An access switch is one Ethernet segment: a bridge with the nodes' ports. Between switches, traffic is routed by static routes: an access switch's default route goes to the core, and the core has a route to each access switch's subnet, so two switches have one path between them. There is no routing daemon and no spanning tree, and neither topology has a loop.
- **Addresses.** Each access switch gets one subnet of 10.1.0.0/16. Neighbour tables and bridge entries are written once at bring-up, so there is no ARP and nothing ages out.
- **Shaping.** Each end of every link has one netem queue, so each direction gets the link's rate, delay, jitter and loss once. A packet between two nodes of one switch crosses two access links; between switches it also crosses the links of its path.
- **Multicast.** The access switches snoop IGMP, as managed switches do: a multicast goes only to the nodes that joined its group, and no switch routes it. So the nodes under one access switch form one of the protocol's racks ([protocol.md](protocol.md#racks)).
- **Speed.** Bring-up runs one batch of `ip`, `bridge` and `tc` commands per namespace, 32 namespaces at a time, and waits until every link is up. 12 nodes come up in about 0.1 s.

`uv run -m emulator verify` checks what is up against the graph: routes, neighbours, queues, bridge ports and addresses in every namespace; pings between nodes, whose hop count and round trip must match the graph; every link between switches; and that multicast reaches only the nodes that joined.

## CPU

- **Pinning.** By default (`pin` mode) each node is pinned to its CPUs. Several nodes can share one CPU, and the scheduler splits it between them. The alternative, `quota` mode, lets every node run on all of the experiment's CPUs under a time quota; it is less accurate and lets nodes migrate.
- **Placement.** `ccd` and `pack` fill both hardware threads of a core before moving to the next core; `spread` uses one thread of every core before any second thread; `interleave` puts node i on thread i mod the number of threads. A node whose core's other thread is busy gets about 57% of a free core's speed.
- **Time slice.** 0.3 ms by default. The host's kernel ticks at 1000 Hz, so busy nodes sharing a CPU take turns of whole milliseconds.

### Making a node as slow as the device

The emulator itself does not slow the CPU: a node computes at the host's speed. Instead, the system's nodes charge themselves the time the device would take, and sleep until then ([compute.md](compute.md#nodes-as-devices)). Sleeping keeps sub-millisecond timing intact, which a CPU quota, running in slices of at least 1 ms, would not.

A sleeping node leaves its core idle, and an idle core clocks down, which would slow the node when it wakes. So with `[emulation] burn`, a **burner** runs on each of the nodes' CPUs: a tight loop at the lowest scheduling priority (`emulator/burn.c`), which keeps the core busy and gives the thread back to a node at once. On one measured step, the charged time was 14.2 ms with the core left idle, 8.0 ms with the node spinning, and 7.6 ms with a burner (when the CPU was charged by its time). Even a burner slows the core's other hardware thread: a node there is not charged more, but it is more likely to finish late.

### The clock and the other hardware thread

A node's matrix products are charged from a table measured once per run on an idle core, and its other ops and work by the instructions they retire, at costs measured with that table ([compute.md](compute.md#other-ops)). So what a node is charged depends on neither its core's clock nor its core's other thread; they decide only whether the host keeps up, and a node that does not wakes late. (When the ops were charged as a multiple of the host's CPU time, a prompt step was charged 23–25% more with every other thread busy, and no more with them idle.) Each run records, for each node thread, how busy its core's other thread was, and flags any above 10% (`noise_lines` in `emulator/harness.py`).

The clock also follows the host's load. For a timed run, the experiment's cores are locked to one clock with `emulator/freq_lock.sh`, run on the host as root (the container cannot change the clock). It keeps a record of what it changed and puts it back however it ends:

```bash
emulator/freq_lock.sh check                              # locks left from before (exit 1 if any)
sudo emulator/freq_lock.sh --dry-run lock 1-23 KHZ       # what it would write, nothing written
sudo emulator/freq_lock.sh lock 1-23 KHZ -- docker exec -u root oldnet uv run -m experiments.run ...
sudo emulator/freq_lock.sh lock 1-23 KHZ                 # or held until Ctrl-C, with the run in another shell
sudo emulator/freq_lock.sh restore                       # undo a lock whose script was killed outright
```

Each CPU given, and its core's other thread, is held at the given clock in kHz. Choose the clock from what the cores sustain with all of them busy.

## Memory

- Each node gets `memory.max` from its profile, and no swap. A node over its limit is killed by the kernel, and no other node is.
- There is deliberately no `memory.high`: without swap, a task over `memory.high` cannot reclaim its memory, so it would be throttled forever instead of being killed. A small machine without swap gets killed, so the emulated node does too.

## Memory bandwidth and L3 (resctrl)

Decoding a language model is limited by memory bandwidth, and the nodes share the host's. One CCD supplies about 55 GB/s in all: a node running alone takes 40 GB/s, while 32 running together get 1.75 GB/s each. So without a cap, a node's speed depends on how many others run at the same moment.

The system's own nodes charge the device's memory time themselves and need no cap ([compute.md](compute.md#nodes-as-devices)). For programs that do not, such as llama.cpp in the baseline, `[emulation] rdt = true` has the hardware cap each node's bandwidth and L3 instead, using AMD's L3 QoS through resctrl:

- A resctrl group has a bandwidth limit and an L3 way mask per CCD. The limit applies to all of the group's threads on that CCD together.
- Nodes pinned to the same CPU never run at the same moment, so one group per CPU caps whichever node is running. Group k holds the k-th CPU of every CCD.
- The limit is the profile's bandwidth divided by the dilation, and each group gets `l3_ways` ways of L3 (2 MB each).
- There are 15 usable groups per CCD, and the caps of a CCD's groups must add up to under 50 GB/s so that they never compete; `check` refuses a configuration otherwise.
- The emulator touches only its own groups (`oldnet-g<k>`) and puts only node processes in them. Everything else on the host keeps unlimited bandwidth and all of L3.

With one node per CPU and a 2.5 GB/s cap, a node streamed 2.49 GB/s alone and 2.42 GB/s with 14 others running. Two busy nodes on one CPU take turns, so each gets half: give each node its own thread when they may all run at once.

The cap holds for a node that reads for a long time, but not for one that reads in short bursts: reading 2.4 ms and sleeping 3.1 ms, a node capped at 2.5 GB/s read at 4.24 GB/s while reading ([results/emulator-checks.md](results/emulator-checks.md#bursts-burst)).

## Time dilation

At the speed of a Raspberry Pi 5 (10 GB/s), 15 nodes would draw 150 GB/s, nearly three times what a CCD supplies. `[emulation] dilation = f` slows the whole emulated system instead: link delays and jitter are multiplied by f, link rates divided by f, and with `rdt` every node's bandwidth cap is divided by f. Every measured duration divided by f is then emulated time.

- Choose f so that the caps fit: 15 groups at 10 ÷ f GB/s stay under 50 GB/s for f ≥ 3. The baseline uses 4.
- The host handles f times fewer packets per second for the same emulated load, so the network emulation's own cost shrinks too.
- Dilation speeds up compute as well: work limited by the CPU rather than memory runs faster in emulated time than on the real machines. The system's own nodes avoid this by charging their CPU time themselves.

**The system's nodes, dilated.** `experiments.run --dilation f` runs the system f times slower than its devices, so that a host too small for a run in real time can still run it: 1120 nodes with a long prompt need about five times the host's threads. The emulator dilates the links as above. Every node and requester keeps the device's clock: its clock runs f times slower than the host's `CLOCK_MONOTONIC`, from the run's origin (the plan's `log_t0` and `dilation` lines; `device/clock.h`, `RunClock`). So every time a process reads, waits for or logs is the device's. This covers the protocol's settings, its timers, the core's and the padding's charges, the storage's rate and the coordinators' timeout. None of them knows of f. A time is converted only where it crosses into the host's kernel: a wait's length (×f), an absolute deadline, a time the kernel stamped on a datagram, and the TCP timeouts and keepalives a socket is given. The work a node charges is measured on the host (its instructions and CPU time), and a step of the device's takes what it charges on the device's clock. The host has f times as long to do it, so fewer steps end late. The run's own times (faults, `--start`, `--timeout`, the summary) are the device's too.

Whether a run kept the device's time: the host keeps up, or not, in two ways, and each run's report says both. A node's compute: its padding woken after the work was due, against its computing. Its network work: its loop behind its core, from when the core sent a datagram to when it left (the spans' union, `runtime/device.h`), against the requests' time. Each must stay within 1% over the nodes (`HELD`, `experiments/run/report.py`); over it the run's times are not the device's, and it is run again at a larger f. The second shows where two nodes of a stage share a host thread: they take an all-reduce's datagrams at the same moment and one waits for the other, which a device with a core of its own would not.

Not covered: the kernel's own timers. TCP retransmits after at least 200 ms of the host's time, which is 200 ÷ f ms of the device's, and the scheduler's slices are the host's. `mem.tsv`'s times are the memory watch's own, the host's.

## Configuration

A configuration is a TOML file. Experiments make theirs in code (`emulator/harness.py`) and keep it in their run's directory. Without a file, `check` and `up` take the emulator's reference config, `tree32()` in `emulator/harness.py`, which the emulator's own checks (`emulator.validate`) use too: 32 pi5 nodes, 8 on each of 4 access switches under a core switch, at time dilation 5.7. `uv run -m emulator check [<config>]` checks a configuration against the container's CPUs and memory without changing anything. A configuration with every key:

```toml
name = "tree32"

[nodes]
count = 32
profile = "pi5"            # duo256m, pi5, or one defined under [profiles]
placement = "ccd"          # ccd, pack, spread, interleave (node i on thread i mod threads, for more nodes than threads)
cpus = "0-7,32-39"         # optional; default: the container's cpuset

[profiles]                 # optional extra profiles
mine = { cpu = 1, memory = "4G", device = "pi5" }   # or mem_bw = <GB/s> for a machine not in emulator/devices.py

[network]
impl = "netem"
topology = "tree"          # star, tree
leaf_size = 8              # not for a star: nodes per access switch, consecutive ones; must divide count
# leaves = [0, 0, 1, 1]    # or instead: each node's access switch (0, 1, ..., every one with a node)
access = { rate = "1gbit", delay = "0.2ms", jitter = "0ms", loss = "0%" }
fabric = { rate = "10gbit", delay = "0.3ms" }   # not for a star: links between switches

[cpu]
mode = "pin"               # pin, quota
slice = "0.3ms"            # default 0.3ms; "default" keeps the kernel's
period = "10ms"            # quota mode only

[emulation]
dilation = 4               # default 1
rdt = true                 # cap memory bandwidth and L3 per node with resctrl; default false
l3_ways = 1                # with rdt: ways of L3 per node, 2 MB each; default 1
burn = false               # a burner on each of the nodes' CPUs, for nodes that charge their own time (needs pin); default false
```

The built-in profiles (`cpu` is the share of one CPU; `device` is the machine it stands for, from `emulator/devices.py`):

| profile | cpu | memory | device |
|---|---|---|---|
| `duo256m` | 0.25 | 200M | the study's compute node: a core of 0.25 GHz, 0.5 GB/s, 2 MiB of cache; close to a Milk-V Duo 256M on its Arm core |
| `pi5` | 0.5 | 1G | a Raspberry Pi 5 (10 GB/s) |

`emulator/devices.py` also gives each device's core as a host core's clock (the node's CPU work is charged at the host's locked clock over it), its network port (1 Gbit for the Pi 5, 100 Mbit for the Duo 256M), its kernel's socket buffer limits (4 MiB in the OS image the device spec assumes), and the dilation its nodes use. The numbers come from public benchmarks, none of the devices being at hand. The compute node is one Cortex-A53 at 1 GHz, whose decoding is bound by its core at about 0.4 GB/s while its memory copies at 1.4 GB/s (sbc-bench on the Milk-V Duo S); its core was estimated at 22.4 times slower than a host thread at 5.49 GHz, 0.245 GHz, and is given as 0.25. Its microSD card takes 0.5 ms an access besides its bytes at 20 MB/s: a card of the SD Association's application performance class A1 does at least 1500 random reads of 4 KiB a second, 0.67 ms each, of which the 4 KiB at 20 MB/s is 0.2 ms. The Pi 5 scores 1600 multi-core and 770 single-core in Geekbench 6 against the host's 3350 single-core, so it is 2.1 times slower than a host thread for graph ops on its four cores and 4.35 times for single-threaded work, and it reads at 10 GB/s (Arm measured 11.8–13.8).

`check` and `up` refuse a configuration whose nodes need more CPUs or memory than the container has.

## Commands

Run as root in the container, from the repository's root: `docker exec -u root oldnet uv run -m emulator <command>`. Experiments bring networks up and down within their own process, through `emulator/harness.py`. Bringing a network up or down is never cut short by Ctrl-C or a termination signal: the signal waits until it is done, and experiments always take their network down on the way out.

| command | what it does |
|---|---|
| `cginit --test 30` | once per container: delegates the cgroup controllers to `/nodes`; with `--test`, undone unless a new `docker exec` still works within 30 s |
| `check [--graph] [<config>]` | checks a configuration (without one, the reference config) and says what it would build, changing nothing; `--graph` prints the switches, links, routes and nodes |
| `up [<config>]` | builds, for the configuration (without one, the reference config), the network, the nodes' cgroups, the burners and the resctrl groups. What is up is recorded under `runs/emulator-up/`. A bring-up that fails is taken down before the error is reported |
| `verify` | checks the network that is up against its graph |
| `exec <all\|id\|nN\|a-b> [--print] -- <command>` | runs a command in nodes; several run in parallel, with their output under `runs/emulator-up/` |
| `status` | what is up, and the burners running |
| `down` | stops everything in the nodes and removes the network, the cgroups and the groups by name, even without its record; it reports anything it could not remove, and can be run again |

## What it cannot emulate

- **Compute speed.** A node computes at the speed of its host thread (57% of it when the core's other thread is busy), and dilation multiplies that. Memory-bound work matches the profile under `rdt`; compute-bound work does not, unless the program charges its own time, as the system's nodes do. The kernel's network work and thread wake-ups stay at the host's speed.
- **Nodes sharing a core.** With `ccd` or `pack` placement, two nodes on one core decoding at once computed 1–4% slower than alone; with `spread`, not at all. When there are no more nodes than cores, prefer `spread`.
- **Bandwidth without `rdt`.** Memory bandwidth and L3 are shared, so a node's speed depends on what the others do.
- **Bandwidth in short bursts.** With `rdt`, a node that reads in bursts of a few milliseconds gets up to 1.7 times its cap.
- **Isolation from the rest of the host.** Other users' processes are not pinned and run on the experiment's CPUs too, 4–15% of the time on average so far. Each run records this per node thread and flags runs above 10%.
- **The cost of networking.** Most of the kernel's packet processing is not charged to the nodes' cgroups, so a node's networking partly comes free, unlike on a real machine.
