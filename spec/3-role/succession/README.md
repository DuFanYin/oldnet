# spec/3-role/succession/

`Succession.tla` checks who holds the coordinator's role. The role is a device's: it outlives requests, so a request comes with any nodes holding it, or none.

The coordinator is a role that a node takes on. It is not a program outside the network. Taking it needs no request, so any node can become the coordinator. The nodes are in one order, the greatest id first. A node takes the role over when two things hold: it can be spared from its shard, and it hears no coordinator. A coordinator that hears another coordinator earlier in the order steps down: it stops and goes back to being a node. Taking the role gives nothing up, so it is decided by silence alone. A wrong judgement makes a second coordinator for a while, and two coordinators are safe (an assignment is a wish, and a node leaves its shard by its own rule; a request may come to be given two rows, and is computed once in their order).

This module checks only that the role settles, from any holders. What the protocol does while one coordinator stops and another takes over is in `../../2-decisions/`: of who leaves its shard, `whole/`; of what is admitted, `head/` and `queue/`. Each has `TakeOver` and `StepDown`, and worlds with a cut, a coordinator on either side.

## The model

There is no time and no messages:

- `hears[a][b]` says whether node `a` hears node `b`'s polls now.
- The order is the nodes' numbers, the greatest first. Any permutation of them gives the same check.
- At the start every node is up and hears every other, and any nodes hold the role.
- `spare[n]` says whether node `n` can leave its shard: its memory is empty, or a node of its shard that comes before it in the guard's order is there. The world may change it (`Pin`), a bounded number of times.

The protocol's acts:

| action | what it does |
|---|---|
| `TakeOver(n)` | an up, spare node that hears no coordinator becomes the coordinator |
| `MisTakeOver(n)` | the same while it hears a coordinator: a misjudged silence (at most `MIS` times) |
| `StepDown(c)` | a coordinator that hears a coordinator before it in the order goes back to being a node, with an empty memory, so it is spare |

The world's acts: `Stop(n)` (at most `F`), `Cut(a, b)` (`a` stops hearing `b`, at most `CUTS` times), `Heal(a, b)`, and `Pin(n)` (at most `PINS` times). `TakeOver`, `StepDown` and `Heal` are weakly fair.

The protocol makes a node wait by its place in the order: a node waits longer the more spare nodes come before it. That only makes a second coordinator rarer, so it is not modelled here. A node may take the role over as soon as it hears no coordinator.

## Properties

| property | what it says |
|---|---|
| `Settles` | once the faults stop and some node that can hold the role stays up, exactly one node holds it from some time on |
| `Refilled` | whenever no node holds the role and a spare node is up, a node holds it later (or no spare node is up any longer) |

## Results

`worlds/n4`: 4 nodes, one stop, two cuts, one misjudged silence and two changes of being spare. Every property holds: 634483 distinct states, 1 min 15 s on 2 workers.

Each broken variant, in `broken/SuccessionBroken.tla` (which extends `Succession`), swapped in by a configuration in `broken/` named for it, fails `Settles`:

| configuration | swapped in | result |
|---|---|---|
| `step-down-never` | `StepDown <- StepDownNever`: a coordinator never steps down | `Settles` violated: two coordinators (held as the request comes, or made by a misjudged silence) stay two |
| `take-over-deaf` | `TakeOver <- TakeOverDeaf`: a spare node takes the role over whatever it hears | `Settles` violated: a node takes the role over, steps down for a coordinator it hears, and takes it again, for ever |

## Running

```
docker exec -w $PWD oldnet spec/run.sh 3-role/succession/worlds/n4
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS` (default `8-15,40-47`, one whole CCD).
