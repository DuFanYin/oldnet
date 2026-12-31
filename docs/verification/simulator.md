# The simulator

The simulator (`simulator/`, the program `simulate`) carries out a whole run in one process, on one thread and in virtual time. The protocol's code is the real one. Around it are a stand-in for the model, a simulated network, simulated devices, the faults, and an oracle that knows the truth and judges the run.

There are three reasons for it.

- **Size.** The largest layout, 1,600 nodes, is one run on one core. As real processes it takes a process for each node and a large part of a host.
- **The moment of a fault can be chosen.** A fault can be placed a chosen time, down to less than a millisecond, after one particular decision of one node. Real processes cannot be struck that exactly.
- **An observer that knows the truth.** The oracle reads the inside of every node and checks the run as it goes. Of a real process there is only what it writes.

Every random draw comes from the run's seed, so the same seed gives the same run. The line that ends a run carries a hash of every tick and every datagram that a node or a requester took, in order. `--twice` runs a seed twice and compares the two hashes.

What a simulation shows is worth as much as the simulated surroundings are true. Their numbers therefore come from the device's description and from a profile of the real model, and the same layout with the same faults can also be run as real processes ([`emulator.md`](emulator.md)), whose record has the same form and is read by the same programs.

## What is real and what is made up

| | in the simulator | what follows |
|---|---|---|
| the protocol (`protocol/`) | **real**: the code that a real process runs | A simulated node is put together as the real process is. It gives the protocol the same inputs, and implements the same interfaces for the network, the storage and the compute side |
| the requester | **real** (`protocol/requester/`) | It has a link, but no device: its own work takes no time |
| time | made up: one queue of events, in the order of their times, and in the order they were added where the times are equal | Each node also has a clock of its own, which starts anew whenever its process does. The protocol is given that clock |
| the network | made up: a datagram queues on its sender's uplink, takes the one-way delay and a jitter, and queues on its receiver's downlink | A datagram always fits one packet (`min_mtu`, 1280 bytes), so it is lost whole or not at all. Losses are independent, or come in bursts (`--burst-ms`). A datagram can also arrive twice, or seconds late (`--dup`, `--late`) |
| the device's core | made up: one core. The protocol's work and the kernel's work on each datagram go first, and the model's computing runs when neither has the core | An input of the protocol is charged the average number of instructions counted for inputs of its kind, so virtual time does not depend on the host |
| the storage | made up: one queue for every read and write, by priority, with a rate and a latency for each access | The storage outlives the process. What is not written yet is lost with the process |
| memory | made up: the process, the compute graph and the KV cache by constants, and what the protocol holds by its own count | Checked only if the device's memory is given (`--mem-mb`). A node over its memory is switched off, and the run has failed |
| the model | made up: every value that a step gives is a hash of the step's inputs | Whoever computes a step of a shard gets the same bits, and a KV cache that lacks anything, or has anything wrong, gives other bits from then on. With a profile, the sizes of the values, the all-reduces that a step waits for and the time it takes are the real model's |
| the reference | the made-up request, computed in one place that holds every shard | Every token, and every node's KV cache after every step, is compared with it |

## Its parts

The code is in eight parts. Each uses only those before it.

| part | what it holds |
|---|---|
| `base/` | virtual time and the queue of events; the random numbers, in a stream for each use, so that one more draw for one use moves no other; the run's record: its hash, its events, the checks that failed |
| `model/` | the stand-in model; the same laid out on this run's stages and shards; the reference |
| `network/` | the links, the delay, the jitter, the losses, the cuts |
| `node/` | one node: its device (power, clock, core, the storage's queue), its storage, its compute side, and what the protocol's work is charged |
| `cluster/` | the world of one run: all nodes, the requesters and the network; the faults; the moments at which a fault can be aimed |
| `oracle/` | the truth, read from that world; the judgements; how long each part of a recovery took and was due to take |
| `run/` | the options; a run built from them, run to its end, judged and reported |
| `scenarios/` | the scenarios, written by hand, each with the outcome predicted for it; the runs with random faults |

Beside them, `profiles/` holds no code, but the real model's numbers on a layout.

## Faults

A fault is given as `--fault KIND:WHOM@WHEN`, with times in seconds of the run. A run takes any number of them. `simulator/cluster/faults.h` has the exact form.

| kind | what happens |
|---|---|
| `kill:NODES@T` | The power goes off for good. Datagrams that have left the uplink still arrive, and those still queued on it are gone |
| `restart:NODES@T1-T2` | The power goes off at T1, and the process starts again at T2 with its storage |
| `wipe:NODES@T1-T2` | As `restart`, with the storage wiped: the logs, the weights, the tables, and the count of the node's incarnations |
| `stop:NODES@T1-T2` | The process does not run. Its kernel still queues what arrives |
| `freeze:NODES@T1-T2` | The kernel does not run either: what arrives is lost |
| `cut:SET@T1-T2` | The set cannot reach the others, nor they the set. `cut:SET\|SET@…` cuts two sets from each other only. Without T2 the cut is for good |
| `oneway:SET\|SET@T1-T2` | Only what the first set sends the second is lost |
| `killrand:F@T` | A share F of the nodes, drawn at random, is killed |
| `unread:NODES@T` | The first value that is read from the node's logs from T on cannot be read, nor can any other value of the same step of that log. The node is told, and treats its storage as lost |
| `corrupt`, `hang`, `forget` (`:NODES@T`) | Damage that the protocol is not built to withstand: the KV caches are changed; the compute side computes nothing more; the storage loses its logs and the node is not told. **The oracle must report each** |

**Whom.** A set lists nodes, ranges and requesters: `0-15,40,r0`. Requesters can be killed, stopped and cut off. Some of a set can be left open until the fault falls: `s4` is the nodes then on shard 4, and `~3` is three more nodes, drawn from those that are not off. The run's events say which nodes were struck.

**`/feasible`** after a set strikes a node only if a request can still be computed without what the fault takes from it. The oracle judges by the same definition of what can be computed: as many nodes as there are shards, and every shard's weights, and the tables of every stage that reads them, in the storage of one of those nodes. It goes by what the storages hold at that moment, not by what the layout gave them.

**Aimed at a decision.** What the protocol must withstand above all is a decision that cannot be taken back, made on something that was true a moment before. A fault can therefore be timed from a decision instead of from the start: `@after-leave#2+0.3` is 0.3 s after the second time that a node left its shard.

| the decision | when it is made |
|---|---|
| `begin` | the first node begins to compute a request |
| `evict` | the first node puts an unfinished request off for an earlier one |
| `replay` | a node without a KV cache begins to compute the steps in its log again |
| `leave` | a node leaves its shard for another |
| `done` | a requester has its last token |
| `token` | a requester has one more token |

Each takes `after-`. `begin` and `done` also take `before-`: the requester starts to ask, and it has all tokens but the last. Such a fault can name its nodes by the decision: `self` is the node that decides, `mate` and `mates` are one or all of the other nodes on its shard, and `holder` and `holders` are one or all of the other nodes whose storage holds the weights needed next.

The moments are recognised from outside, by comparing a node's state before and after each input and by counting a requester's tokens. The protocol is not asked and is not told.

## The oracle

The oracle reads the world and never writes to it. Its truth is the simulation's own state of every node and link, and it uses none of the protocol's judgements. It judges four things.

| | what must hold |
|---|---|
| **correct** | Every token, at the requesters and in the nodes' logs, and every KV cache after a step is the reference's. A node has what its record says it has, begins no step of a request that its storage says has ended, and has at most one KV cache |
| **complete** | While the running nodes that all reach one another can compute a request, and have it or are reached by its requester, the request whose turn it is makes progress within the longest time that a recovery may take, until its requester has every token. That time depends only on what was lost |
| **sparing** | A KV cache goes back only because its own node failed or moved. Only a failure leaves a shard without a node. Nothing is kept of a request that is over. A node that has everything for its next step begins it |
| **in time** | No part of a recovery that is due at a bound takes longer. No node stops asking for a value that the node it asked last could give it at once |

**The time of a recovery** is taken apart: a vacant shard gets a node, the weights are pulled, they are loaded, the node catches up, the request goes a step on, and the storages take in what they lack. The prompt, the steady steps, and the work of the protocol and the kernel on the cores are timed as well. For each part the oracle works out how long it was due to take from the facts of this run: who used whose uplink, storage and core, and what went ahead. Two of them are due at a bound, and one beyond it fails the run: the time until a vacant shard gets a node, and the protocol's share of a core while a request goes on undisturbed. The others are due an average. They are recorded and fail no run, because one run says nothing of an average. `experiments.record.parts` compares a whole batch of runs with what was due.

**A run has two judges.** The oracle judges from inside, as the run goes. Each thing it finds wrong is written as an event, `problem`, and `ok=` in the result line is its verdict. The other judge, `experiments.record.verdict`, reads only the run's record, and is the same for a simulation and for a run of real processes. It has eight rules:

| rule | what it asks |
|---|---|
| `answers`, `finished` | the tokens are right; every request that was to end did |
| `checks`, `steps` | no process said that a check failed; the steps that a node's events tell agree with those that its compute side counted |
| `rollbacks`, `released` | no KV cache went back for another node's sake; nothing is held once the requests are over |
| `recoveries` | the request never stood still in a recovery for longer than its bound |
| `problems` | the run itself reports no `problem` |

What no record can tell is left to the oracle alone, and `simulator/oracle/oracle.h` lists it. Tests hold the two judges to the same verdict.

The oracle also ties the code to the [specifications](../../spec/README.md). On every simulated run it checks those of their properties that a run can show, such as that a move leaves no shard vacant and that nothing is kept of a request that is over.

**The oracle is checked too.** Some scenarios are broken on purpose: a KV cache is changed, a log is lost, a shard computes nothing more, a loss is never noticed. The oracle must report the problem named for each, so that a check that no longer sees anything shows up.

## Three ways to run

| | command | what it gives |
|---|---|---|
| one run | `simulate [layout and options] --fault kill:4@10` | its result line, `simulation-result:` |
| the scenarios | `simulate --suite [--only NAME]` | for each scenario: what was predicted, what was measured, and whether the two agree |
| random faults | `simulate --random N --first SEED [--hard]` | a summary: how many runs had problems, how the longest pause and the first token are distributed, in how many runs each kind of fault and condition was drawn; and for a run that failed, the options that give it again |

A run with random faults draws its conditions from its seed: bursts of loss, duplicated and late datagrams, a compute side that answers late or answers for a step already dropped, a limit on memory, a slow storage, one request or two. Then it draws a few faults. Each is as likely to fall anywhere, spread evenly over the request's tokens, as to be aimed at a decision. Those that take a node or its storage away do so only where a request can still be computed. `--hard` adds loss, jitter and two slow nodes.

**The result line** has, among others, `ok` (the verdict, after every check), `done` (whether every request came to its end), `first`, `total` and `pause` (the first token, the last token, and the longest time between two tokens, in seconds, each the largest over the requests), `moves` (how often a node went to another shard), `wrong` (failed checks and wrong tokens), `possible` (whether the nodes left could still compute a request), `pieces_unused` (pieces that were not asked for or already there), and `hash`.

**The events** go to a file with `--events FILE`, and to the screen with `--verbose`. They have the form that real processes write, and [`playback.md`](playback.md) describes them and the programs that read them. Further reports can be asked for: what each endpoint sent, by kind of value (`--account`); how long the nodes' rosters differ (`--roster-convergence`); how old the nodes' news of each other is (`--liveness-ages`); and how many instructions the protocol's code took on the host for each kind of input (`--protocol-cost PERCENT`, which also fails a run whose average is above that share of a core).

## Where its numbers come from

- **The device** is `duo256m` (`device/spec.h`): one core counted as 0.25 GHz of the host's, memory read at 0.5 GB/s, and a storage of 32 GB at 20 MB/s with 0.5 ms for each access. Some nodes can be another kind of device (`--kind`), or three times slower (`--slow`).
- **The network** is the one in `device/network.h`: 20 Mbit/s up and 100 down, 20 ms one way, 2 ms of jitter on average, and one datagram in a thousand lost. Each can be given otherwise.
- **The model** is by default a set of test constants for small layouts, on which the real model's shards would not fit a node. The real model takes a profile (`--profile`): the time of a step, the bytes of each all-reduce, the sizes of a shard's weights and of the tables, and the instructions of each kind of input.
- **The plan** is checked if the planning's data are given (`--model-data`). A layout whose nodes would not fit their memory or storage is then refused, for the reason a real node would refuse it.
- **The protocol's settings** are given with `--set NAME=VALUE`. Those about time and rate that are not given follow from the network, and the failure timeout from the run's conditions, by the same code in `planning/` that plans a real run. If one that was not given does not suit the conditions, the run is refused.

## What it leaves out

- **The real model.** Nothing here says that the computed bits are right, nor that the weights a node pulled are the right bytes: they are filler of the right size.
- **Differences within a kind of device.** All nodes of one kind are equally fast.
- **A full buffer.** A node that was stopped is given everything that arrived meanwhile, where a real kernel drops what does not fit its buffer. An uplink's queue has no limit either.
- **Congestion.** Loss does not depend on how much the nodes send.
- **Reordering** on one path, other than by datagrams that are late or duplicated.
- **Most ways a storage fails.** A value can be unreadable, and a whole storage can be wiped with its process. A write never fails, and a storage never gets full.

## Its part in the checks

Because a run repeats exactly, the output of a fixed batch of runs can be kept and compared byte for byte: the scenarios, runs with random faults under several layouts and conditions, and single requests. A change of the code's structure alone must leave every byte as it was. A change of behaviour must account for each run that differs.
