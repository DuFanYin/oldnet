# What shows that it works

The claim is that a request completes, with the right tokens and in the time that the surviving devices allow, whatever is destroyed. No single experiment shows that. To try every order of events takes a very small world. To see the time a layout takes, the layout must be whole. To know that nothing was left out of the model, real processes must compute the real model. So there are three experiments, and what matters most is how they are tied to one another.

| | what runs | what it shows | what it cannot show |
|---|---|---|---|
| **specification** (`spec/`) | the rules, as TLA+ models of a few nodes | a rule holds in every order of events in a small world, faults included | anything about time, size or the code |
| **simulation** (`simulator/`) | the protocol's code for a whole network in one process, on a simulated network, storage and compute side | what the code does at full size under any fault, repeatably, and how long it takes by the model of the devices | that the devices' model leaves nothing out; that the real model's bits are right |
| **emulation** (`runtime/`, `emulator/`) | a process for each node, computing the real model, each with the memory and the link of the device | whether it works with real weights, processes, sockets and storage, and whether the times agree with the simulation's | every order of events; separate machines |

Besides these there is a **mathematical model** (`formulas/`), which works out what should come out: the odds of survival, the least time a token can take, how long a recovery is due to take. An experiment is compared with a number that was known before it ran.

## Specification

Each model takes a few rules and a world of a few nodes, and the model checker TLC tries every order in which things can happen. The models are in layers that follow the documents here: evidence (records and liveness), exchange (how a value is got, the roster), decisions (moves, replay, the queue of requests), and what the requester observes. A layer takes for granted, as one written sentence, what the layer below it is checked for. For instance, the exchange is checked for "a value that a running node goes on holding comes to whoever lacks it", and the models of replay assume just that.

Each rule also has broken variants, in which it is changed, and a named property that must fail for each. A property that nothing can break would show nothing. [`spec/README.md`](../spec/README.md) has the models, the sentences between them, and what each run must give.

## Simulation

The simulator runs the same `Node` and `Requester` as a real process, and gives them simulated surroundings. Values are hashes of their inputs in place of tensors, with the real model's sizes and times (`simulator/profiles/`), so a wrong or stale input anywhere shows in every later value. A run follows from its seed and can be repeated byte for byte.

An **oracle** watches every run (`simulator/oracle/oracle.h`). It knows the truth, which no node knows, and asks four things:

- **correct**: every token and KV cache is the reference's, and no node says it has what it does not;
- **complete**: as long as the surviving nodes can compute the request, it goes on within the longest time a recovery may take;
- **sparing**: no KV cache goes back but for its own node's failure or move, no move empties a shard, no node with everything its next step needs stands idle, and nothing is kept of a request that is over;
- **in time**: no part of a recovery takes much longer than the links, storages and cores account for.

The last two find what the first two cannot: a protocol that completes every request, but wastefully.

## Emulation

Each node is a `compute-node` process in a network namespace and a memory-limited cgroup of its own. It computes its shard of the real model, keeps its logs in files and talks over shaped links. The host is faster than the device, so a node reckons how long the device's core, memory and storage would have taken for each piece of work and waits until then (`runtime/emulated/`). When many nodes share a host, time as a whole is slowed down by a factor, for every process and link alike (`--dilation`).

The tokens are compared with a reference that one process computed. That one computation is held to llama.cpp, tensor by tensor (`experiments.llama.model_check`).

## What ties them together

- **One code.** `protocol/` does no input or output and reads no clock, so the simulator and the real processes run the same rules. What differs lies behind the interfaces in `protocol/io/`.
- **One record.** Both write the same events in the same form (`common/line.h`). The same programs read them: `experiments.record.verdict` says whether a run passed, `recoveries` and `steps` where the time went, `table` a run in one row. A simulation and an emulation of the same layout and faults can be laid side by side.
- **One set of facts.** The device and the network are described once (`device/`), and the simulator, the planning, the emulator and the formulas take them from there. `tests/cited_numbers.py` holds the formulas to the numbers that are cited of them.
- **From the specification to the code** there is no proof. The code names the model that a rule comes from, and the oracle checks on every simulated run those of the specification's properties that a run can show.
- **The checks are checked.** `tests/mutations/` holds changes that break the protocol, and `tests/check.sh` makes sure that the tests or the oracle catch each of them.

## What none of them shows

Everything runs on one host. Nothing here has been on separate machines or on a real wide-area network, and there is no congestion control. The specifications' worlds are small, and nothing is proved of larger ones. Nodes are destroyed at random or as a scenario says, not by an adversary who knows the layout.
