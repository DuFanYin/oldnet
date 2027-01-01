# What shows that it works

Two things are claimed. Every token is the right one, whatever fails. And once faults stop, a request completes as long as the surviving nodes are at least as many as the shards and still store all of the weights. No single check shows that. To try every order of events takes a very small world. To see what many failures do to a layout, the layout must be whole. To know that nothing was left out of the picture, real processes must compute the real model. And to tell whether a result is good or only looks good, one must know beforehand what it should have been. So one protocol is examined in four ways, and what matters most is how they are tied to one another.

| | what it is | what it shows | what it cannot show |
|---|---|---|---|
| **specifications** (`spec/`) | the rules, as TLA+ models of a few nodes | a rule holds in every order of events in a small world, faults included | anything about time, size or the code; anything of a larger world |
| **the mathematical model** (`formulas/`) | the layout, the device, the network and the rules, as formulas | what each number should be: the odds of survival, the time of a token and of a recovery, what memory and links must carry | that the program does what the formulas say |
| **the simulator** (`simulator/`) | the protocol's code for a whole network in one process, on a simulated network, storage, core and model | what the code does at full size under chosen faults, repeatably, judged by an observer that knows the truth | that the simulated surroundings leave nothing out; that the real model's bits are right |
| **the emulator** (`emulator/`, `runtime/`) | a process for each node, computing the real model, each with the memory, the link and the time of the device | that real weights, processes and sockets give the right tokens, and whether the times agree with the simulator's | every order of events; the same run twice; separate machines |

## Specifications

Each model takes a few rules and a world of a few nodes, and the model checker TLC tries every order in which things can happen. The models are in layers: evidence (what a node may believe of another, and when it takes it as failed), the exchange (how a value is got, and the roster), decisions (moves, replay, the queue of requests), and what the requester observes. A layer takes for granted, as one written sentence, what the layer below it is checked for. For instance, the exchange is checked for "a value that a running node within reach goes on holding comes to whoever lacks it", and the models of replay assume just that.

The rules also have broken variants, each with one thing changed, and a named property must fail for each. A property that nothing can break would show nothing. [`spec/README.md`](../../spec/README.md) has the models and the sentences between them.

## The mathematical model

Each section of the model is a program that works out some numbers from the facts of the layout, the device and the network. The odds that a request can still be completed after a random loss are counted exactly. The time of a token, the parts of a recovery, the bytes on a link and in a memory follow from formulas. One section works out how little time the devices and the network would leave for a token by the best way found, with nothing of the protocol's own work in it. So a run is compared with a number that does not come from it, and one that completes but takes longer than its formula says has something to explain.

Not every number is derived. Some, the time of a token among them, are also measured in simulation, and sections that build on such a number say so. [`../design/formulas.md`](../design/formulas.md) has the sections.

## The simulator

The simulator runs the same `Node` and `Requester` as a real process, and gives them simulated surroundings in virtual time. Values are hashes of their inputs in place of tensors, so a wrong or stale input anywhere shows in every later value. Their sizes and times are the real model's when a run is given its profile (`simulator/profiles/`). A run follows from its seed and can be repeated byte for byte.

An **oracle** watches every run (`simulator/oracle/oracle.h`). It knows the truth, which no node knows, and judges four things: that the run is **correct** (every token and KV cache is the reference's, and no node says it has what it does not), **complete** (a request that can be computed goes on), **sparing** (nobody's KV cache goes back for another's sake, no move empties a shard, no node stands idle that could compute) and **in time** (no part of a recovery that has a bound exceeds it). The last two find what the first two cannot: a protocol that completes every request, but wastefully. [`simulator.md`](simulator.md) has what is real in it, the faults and the judgements.

## The emulator

Each node is a `compute-node` process in a network namespace and a memory-limited cgroup of its own. It computes its shard of the real model, keeps its logs in files and talks over shaped links. The host is faster than the device, so a node reckons how long the device's core and memory would have taken for each piece of work and waits until then (`runtime/emulated/`). Its storage is a queue of its own, in which each read or write lasts as long as the device in the run's plan says (`runtime/node/storage_thread.h`).

The tokens are compared with a reference: the same split of the layers, computed in one process. The model itself is held to llama.cpp separately (`experiments.llama.model_check`). Unsplit, every saved tensor and every token must match bit for bit. With split layers the additions round differently, and each layer must agree within a small tolerance. [`emulator.md`](emulator.md) has how each resource is made and how its accuracy is known.

## What ties them together

- **One code.** `protocol/` does no input or output and reads no clock, so the simulator and the real processes run the same rules. What differs lies behind the interfaces in `protocol/io/`.
- **One record.** Both write their events in one form, and the same programs read them: whether a run passed, where the time went, each recovery part by part. A simulation and an emulation of the same layout and faults can be laid side by side ([`playback.md`](playback.md)).
- **One set of facts.** The device and the network are described once (`device/`), and the simulator, the planning, the emulator and the formulas take them from there. The formulas also take the plan of a layout from the program that makes it, and where a formula reckons a number that a program computes too, it asserts that the two agree.
- **The formulas against runs.** `experiments.record.measured` reads from the records of runs the numbers that the formulas are held against. `tests/cited_numbers.py` runs every section and checks that it still prints each number listed in `formulas/cited.tsv`, so a changed fact cannot pass unseen.
- **From the specifications to the code** there is no proof. Comments in the code name the model that a rule comes from, and the oracle checks on every simulated run those of the specifications' properties that a run can show.
- **The checks are checked.** `tests/mutations/` holds changes that break the program on purpose, and `tests/check.py` makes sure that a unit test, the oracle, a recovery's time or a run's tokens give each of them away.

## What none of them shows

Everything runs on one host. Nothing here has been on separate machines or on a real wide-area network, and there is no congestion control. The specifications' worlds are small, and nothing is proved of larger ones. Nodes are destroyed at random or as a scenario says, not by an adversary who knows the layout. And no run checks the bytes of weights that one node pulls from another: the simulator's weights are made up, and a real process loads its shard from the model's file, so of a pull only the asking, the traffic and the time are real.
