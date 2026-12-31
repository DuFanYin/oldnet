# The emulator

The emulator (`emulator/`) makes many small machines out of one host, and real processes run in them: the real `compute-node` and `requester`, the real model, real UDP. Each node is a network namespace and a cgroup of its own, and the links between the nodes are shaped with `tc netem`.

It stands beside the simulator ([`simulator.md`](simulator.md)), and the two divide the work.

| | simulator | emulator |
|---|---|---|
| the protocol | one code | the same code |
| the model | made up: its values are hashes | **real**: each token is compared with a reference, which one process computed with the same split of the layers |
| the network and the kernel | made up | **the real kernel and real sockets**, on links that are shaped |
| time | virtual: one seed, one run | the wall clock: no two runs are the same |
| size | one core for 1,600 nodes | a process for each node, and the host's memory and threads for all of them |
| what can be seen | the inside of every node | what the processes write, and the kernel's counters |

So the emulator answers two questions that the simulator cannot: whether the bits that are computed are right, and how far the simulated network, core and storage are from real ones.

## How each resource is made

| resource | how | what matters |
|---|---|---|
| **network** | One namespace, `wan`, stands for the network between the nodes, and each node is joined to it by a veth pair of its own. The node's end shapes the way up (delay, jitter, loss, rate), and the other end shapes the rate down | Every node reaches every other directly, as hosts across a wide-area network do. The numbers are those of `device/network.h`: 20 Mbit/s up, 100 down, 20 ms one way, 2 ms of jitter on average, one packet in a thousand lost |
| **core** | **The host is not slowed down.** A node computes at the host's speed, adds up when the device would have finished each piece of work, and sleeps until then (see "The half inside the process") | A sleeping node leaves its hardware thread to others, so many nodes can share one. A busy host can only make work end later than it was due, and the run's summary says by how much |
| **memory** | `memory.max` of the node's cgroup, without swap. It covers the node's memory and its storage together | If a node goes over, the kernel kills that node alone. If the whole container runs short, the processes that the emulator started are killed first |
| **storage** | A memory file system for each node. By default it has room for what the node's logs and snapshots can come to by the budget, and for the logs once more | A run asks one thing of a storage: that it is still there when the process is gone. How long a read or a write takes is the device's number, which the node keeps to by itself. A real disk underneath would add only the waits of all the nodes for one disk. The weights and the tables take no room (see "What a real run does not carry") |

- **The device** is `duo256m` of `device/spec.h`: one Cortex-A53 at 1 GHz with 256 MB of memory. A node may use 200 MiB of that. Its core counts as 0.25 GHz of the host's, its memory is read at 0.5 GB/s, its storage gives 20 MB/s with 0.5 ms for each access, and a socket's buffers are 4 MiB at the most. `--emulate host` emulates no CPU and no storage, and leaves the network.
- **The cost of computing is measured for each run.** Before the emulator comes up, a program, `calibrate`, measures on a quiet core what the matrix products and the other operations of this model cost on this host. Every node is charged by that table, not by the time its own work happened to take. The kernel's work on a datagram and the cycles of an instruction of the protocol are constants in `device/spec.h`.
- **A thread in use is kept busy.** Nodes sleep most of the time, and a core left idle would lower its frequency and be slow when a node wakes. So each hardware thread that has nodes also has a process that spins at the lowest priority. It slows the core's other hardware thread, which is why nodes go by default on one thread of each core.
- **Time can be slowed** (`--dilation D`). Every delay is multiplied by D and every rate divided by it, and each process reads a clock that runs D times slower. The whole run takes D times longer, and all times given to it and reported by it are the device's. Many nodes on a hardware thread need this, or they would not get the time that their work is due.
- **Nodes can differ.** `--kind NAME:NODES:WHAT=X,…` makes some nodes another kind of device: how many times slower it is, its memory and its memory's bandwidth, its storage's rate, latency and size. The simulator reads the same form. Only for `slow` it has an option of its own.
- **A node can also be slowed in fact.** resctrl can limit its memory bandwidth and its share of the last-level cache. Runs of OldNet do not use this. The comparison with llama.cpp does, because that program does not sleep by a reckoned time, and so do some of the emulator's own checks.

**Two differences from the simulator's network are known.** netem keeps the packets of a link in order, whoever each is for, and the simulator keeps only those of one path in order. For a burst that a node sends at once, the time until all of it has crossed is distributed alike in both, but one packet of it may cross later here, by up to twice the mean jitter. And a cut is made at `wan`: a packet that has passed it as the cut begins still arrives, where the simulator loses everything that is on its way.

## The half inside the process

A real process plays a small device in two halves. The half outside it is the emulator: how fast the network is and what it loses, how much memory there is, and which hardware thread the process runs on. The half inside is the time that the device's core, memory and storage would take.

One question decides where each thing belongs: **if a node were a real small board, would this still be there?**

| the answer | what the thing is | where it is |
|---|---|---|
| Yes, and it runs | the system | `protocol/`, `model/`, `planning/`, `runtime/` |
| Yes, as a few numbers | the facts of the machine and of its link; another board has other numbers | `device/` |
| No, because the board is that slow by itself | emulation: the time of a machine that is not there, made up | `runtime/emulated/`, `emulator/` |

The question keeps the code apart. Nothing here is meant for such boards, and deploying on them is outside the project. A device's time is reckoned by code and constants in `device/` that the simulator and the real processes share, and another device changes no line of the protocol.

For the core and the memory, the system keeps two seams, to which the emulation is attached from outside. With nothing attached, the process runs at the host's own speed.

| seam | where | with nothing attached | emulated |
|---|---|---|---|
| computing a step | `model::ComputeDevice` (`model/run/compute_device.h`) | ggml computes the step's graph, and no time is added | the graph is computed an operation at a time. Each operation is charged what its slowest resource would take, the device's core or its memory, and nothing that the step produced leaves before the device would have produced it |
| when an input of the protocol is handled | `runtime::InputGate` (`runtime/input_gate.h`) | at once | the input waits for the device's one core until the work before it is over, and is then charged by the instructions that it took |

Both charge one core. The protocol's work and the kernel's work on datagrams go first on it, and the computing behind them, as in the simulator. `runtime/emulated/` holds the two emulated sides, that core, the device's cache and the table of costs. It also holds a network that is put in front of the real one, through the protocol's own interface, and lets a datagram go only when the core has finished sending it. Whether a node is emulated is chosen in one place, where its process is put together (`runtime/node/node.cpp`). A requester has a node's place in the emulated network, but its core is never emulated.

The storage needs no seam. The node's storage is a queue served by one thread, in the order that the simulator uses too, and each job lasts as long as the device in the run's plan says (`runtime/node/storage_thread.h`). If the plan says no such device, a job lasts as long as the host takes.

**Why the seams are needed.** The device's time has to be made up in the middle of a step. Other nodes wait for values that the step gives partway through, and if the time were added at the step's end they would have them too early. Limiting the process's share of a CPU does not do it either, because the time would then follow whatever else the host is doing.

**Why this half is not in `emulator/`.** It works on the model's compute graph and inside the runtime's loop. If it were in `emulator/`, a program of the system would have to link the emulator, which is the wrong way round. The emulator knows nothing of the protocol, and that is why llama.cpp can be run on it for comparison.

## Its parts

| part | what it does |
|---|---|
| `host/` | reads the facts of the host: its hardware threads and memory, and which core and group of cores each thread belongs to |
| `cluster/` | works out the whole emulated network from a configuration and those facts: each node's thread, memory and address, both ends of each link, and every line by which a link is shaped or a path is cut |
| `kernel/` | makes and removes it all: namespaces, links, cgroups, storages, resctrl groups; starts programs inside a node |
| `lifecycle.py`, `state.py` | the order of bringing up and taking down, and the record of what is up |
| `guard/` | the two sides of the guard, and what each takes for trouble |
| `measure/` | whether the network that is up is the one worked out; how much of the CPU others on the host use; the delay that a link is due to have |
| `validate/` | the emulator's own checks |

`cluster/` is pure: it touches nothing. So what a configuration would build can be printed and compared without root (`emulator check --graph`), and `emulator verify` reads back what is up and compares it with that.

## Bringing it up and taking it down

An experiment brings the emulator up and takes it down inside its own process, however the run ends. The commands of `uv run -m emulator` do the same by hand ([`running.md`](../running.md)).

- **It refuses to come up** if it is not root, if the cgroups are not delegated to it, if the configuration does not fit the container, if an emulator or its resctrl groups are there already, if the nodes would leave the host less than 60 GiB of available memory, or if the guard is not ready.
- **An error while coming up** takes down what was already made, and is then reported.
- **Taking down** kills what runs in the nodes, then removes the cgroups, the storages, the resctrl groups and the namespaces. What cannot be removed, such as a process that will not die, is named, and everything else is still removed. The state is kept until all is gone, so the next `down` goes on from there.
- **Only a few nodes are set up or entered at once.** Each such step takes locks that the whole host shares, and more at once would only make the host's other users wait.

## The guard

A run of many real processes shares its host with others, and can harm it: a disk that stands still, or memory that runs out. So every run is watched from two sides, and neither relies on the watched run being in a fit state.

**Inside the container** (`emulator/guard/watchdog.py`). It is a process of its own, started before anything is built, and nothing is built until it says that it is ready. Once a second it looks for trouble:

- a write of 4 KiB to the repository's disk has not come back for 10 s;
- the side on the host has not looked for 20 s, or reports trouble;
- the host has less than 60 GiB of memory available;
- the container is within 8 GiB of its own memory limit.

On any of these it first gives the host its memory and CPUs back: it kills every process in the nodes, removes the cgroups and detaches the storages, which starts no program and reads no disk. Then it tells the experiment to stop, waits up to 120 s for it to take down the rest, and does so itself if anything is left. It also takes down what is left when the experiment's process is gone, however that came about. If the guard itself ends early, the experiment is ended. Its log is kept in memory while the run lasts, and ends up in the run's directory as `guard.log`.

**On the host** (`emulator/guard/host_watch.py`). It ends nothing. Every 5 s it writes down when it looked and what was wrong, for the side in the container to read: a container that is unhealthy or restarting, a Docker daemon that has not answered for 40 s, a write of 4 KiB to the root disk that has not come back for 10 s, or three or more processes that were waiting for a disk at each of six looks on end. **The emulator does not come up while it is not running, and what is up is taken down when it stops.** It is meant to run as a service of the host.

The memory and the storage of each single node are bounded by the kernel, and the guard does not watch them.

## A run of real processes

The program is `experiments.run`. In order, it:

1. reckons the budget: what each node needs in memory and in storage for this layout and device. A plan that does not fit is refused;
2. gets the reference: one process holds the whole model, split in the same way, and computes the tokens that are due. A reference is made once for all that its tokens follow from, such as the model, the split and the prompt;
3. places the nodes on hardware threads, the nodes of a stage spread evenly because they compute at the same time, and measures the costs of computing;
4. starts the guard, brings up the emulator, and writes the run's plan, which every process reads: the layout, the addresses, the device's numbers, the network's, and the protocol's settings;
5. starts each node's process, and waits until each has said that it is ready;
6. starts the requesters, and does each fault at its time;
7. waits until the requesters have ended and the nodes have let go of the requests, and collects the nodes' last counts;
8. kills every process, writes the summary and takes the emulator down. The processes and the emulator go however the run ends.

A small run can also be made without the emulator, as processes directly on the host.

**Faults** are written as for the simulator, so one fault can be given to both: `kill`, `restart`, `wipe` and `stop`, and on the emulator also `cut` and `oneway`. Their times are the device's seconds after the requesters start. A kill ends the process and not the machine: what it had handed to the kernel still leaves. Nodes are named by number only, and no fault can be aimed at a decision. Real processes do not have the faults that reach inside a node (`freeze`, `corrupt`, `hang`, `forget`, `unread`), nor `killrand`, nor datagrams made to arrive twice or late.

**Whether a run passed** is said by `experiments.record.verdict`, by the same rules as for a simulation. The bound on a recovery comes from the planning's budget, and is written at the start of the run as the event `bound`. What the experiment itself sees go wrong it writes as `problem` events: a process that ended by itself, a container that ran out of memory, a fault that never happened because the requests ended first. A run with `--stops` is the opposite case: its faults leave a shard that no node can serve, and it passes when every request ends at its time limit with fewer tokens than it asked for, each of them right.

**The run's directory**, under `runs/runtime/`, keeps all that the run was given and gave:

| what | files |
|---|---|
| what the run was | `plan.txt`, `budget.txt`, the emulator's configuration (`run<N>.toml`), `prompt<k>.txt`, `reference<k>.txt` |
| the run's record: what the experiment, each node and each requester wrote ([`playback.md`](playback.md)) | `run.log`, `node<i>.log`, `requester<k>.log` |
| readings of the nodes, the network and the host | `counts.tsv`, `mem.tsv`, `network.json`, `softirqs.tsv`, `probes.tsv`, `probe<k>.log`, `seen.json`, `guard.log` |
| the summary | `summary.txt`, which `--report RUN` can work out again from the files |

**The summary** has, for each request, whether its tokens are right, its first token, the time of a token and the longest pause. Then it has the nodes' memory against the budget, the bytes sent, a token's time divided into computing and waiting for all-reduces, what the devices' cores were charged, and the host's noise. It also says whether the device's time was held: a node that slept until its work was due may wake late, and its loop may fall behind the device's core. If either lateness is over 1%, the run is to be made again with a larger dilation.

## What a real run does not carry: the bytes of the weights

A node that lacks a shard's weights, or a stage's table, pulls them from another node in ranges. In a real process (`runtime/node/disk_storage.h`), the provider's storage takes the time of reading the range, and the provider sends filler bytes of the range's size. The receiver's storage takes the time of writing them, and does not keep them. When the node loads the shard, the weights come from the model's file on the host.

A snapshot of a KV cache is not handled so. Its ranges are its own bytes: written to the storage, read back, sent, and installed.

So a run of real processes verifies the asks and answers by which weights are pulled, their traffic, the time they take, and every bit computed afterwards. Snapshots it verifies from end to end. It does not verify that the weights a node pulled are the right bytes. Neither does the simulator, whose weights are made up as well.

To keep real weights in every node's storage would multiply the model by the number of its copies: in the target layout each node stores 32 of the 320 shards, a tenth of the model, and all of it would be the host's memory. This is one of the limits of what the experiments show.

## How its accuracy is known

- **The host's noise.** On the hardware threads of a run, the CPU time that belongs to no node and to no process that keeps a thread busy is that of other users and of interrupts. Every run records it, and marks it when it is over 10%. The costs of computing are measured only on a core whose two threads are both at most 10% busy.
- **Readings of the network.** Each hardware thread that has nodes also has a probe, on a link like theirs. The probes send each other small datagrams, and record every second how long these took one way and how long they waited for the probe's thread once the kernel had them. This tells a second in which the link was late or the thread did not run, which is the host's doing, from one in which the protocol was slow. The readings give no verdict.
- **The emulator's own checks** (`uv run -m emulator.validate NAME`). Each brings up the configuration it needs and runs probes in the nodes:

  | checks | what they look at |
  |---|---|
  | `isolation`, `storage` | each node is in its own cgroup and on its own threads, and going over its memory kills it alone; each storage is its node's own, and a full one stops only that node |
  | `cpu`, `scheduling` | the share of a CPU that a node gets; how long a node is kept off its CPU |
  | `bandwidth`, `cache`, `resctrl`, `burst`, `calib` | memory bandwidth and the cache, with resctrl's limits and without |
  | `network`, `dilation` | ping, one-way delay and throughput, at normal speed and with time slowed |
  | `cuts` | exactly the pairs that were cut do not hear each other |

  `emulator.validate.scale` brings up hundreds of idle nodes, to see that it can and that the network is as worked out.
- **Against the simulator.** The same layout with the same faults can be run on both, and the same programs read the two records: the first token, the time of a token, and each recovery part by part.

## Size

- A run on the emulator has at most 1,604 processes, nodes and requesters together, which is room for the largest layout. A run directly on the host has at most 32 nodes. The emulator by itself takes up to 4,096 nodes.
- A small layout is heavy for each node, because a shard is then a large part of the model: with two stages of two shards, about a quarter of it. Such a node does not fit the device's 200 MiB. The target layout has 320 shards so that each does.
- Every node loads its shard from the model's file. Emulated nodes read it by default from a memory file system, so that loading does not wait on a disk shared with others.
