# spec/3-role/sides/

`Sides.tla` checks what two coordinators decide apart, and what the nodes are told once the two hear one another. `../../2-decisions/integrated` cannot say it: there the attempt, its start, the low watermark and the completed checkpoint are each one for the whole world, so two coordinators' decisions are one decision.

## The model

- A cut parts the nodes into two sides (`A` and the rest), once; it heals, once. Each side has a coordinator; the second is there from the cut on (who holds the role is `../succession`'s).
- Every node and each coordinator has what it is told: the attempt and its start, the low watermark in the attempt, the completed checkpoint. Two that hear one another join it by the protocol's rule (`Join`): the greater (attempt, start) is taken whole; of one attempt, the greater low watermark; the greater completed checkpoint whatever the attempt. So what is told after the cut heals may be what neither coordinator decided: one side's attempt with the other's completed checkpoint.
- A request is only its KV caches' steps (no values: `../../2-decisions/integrated` has them). The shards are of one stage: a node's step waits for the other shards' parts of it, which a node keeps while the step is in retention. A node that comes to a greater attempt drops its KV cache and takes the attempt's start, from storage within its reach or of a node of its shard that holds it. Storage keeps the completed checkpoint and later ones, and the attempt's start, as the node is told them.
- A coordinator sees the nodes within its reach as they are. It tells the lowest progress it sees and moves the completed checkpoint up whenever it can: these say that something is there. A new attempt says that something is not (a shard none of whose nodes can go on), and needs two things:

| what | why |
|---|---|
| the coordinator has heard everyone within its reach (`Settled`) | what it was not told may be a decision of the other coordinator's |
| what it reaches is feasible: every shard has a node there (`Feasible`) | it cannot tell nodes that are gone from nodes it is cut off from. Where a shard is out of reach the request could not be answered anyway, and an attempt started there only takes the other side back to its start once the cut heals |

Two sides that are both feasible each go on, and each may start an attempt: neither knows of the other. That is the price of needing no majority, and it is bounded.

Not modelled: nodes that stop or move to another shard (so a side is feasible by the nodes on its shards alone), the datagrams (what a node is told is as old as the last time it heard a coordinator), checkpoints kept off their shard.

## Properties

| property | what it says |
|---|---|
| `OneASide` | with no fault there is no new attempt, and the cut costs each side one at most |
| `OneMoreOnceHealed` | what is told once the two sides hear one another costs one more at most |
| `NoneTakenBack` | no node drops its KV cache for an attempt started where a shard was out of reach |
| `NoStall` | while the nodes all hear one another, the request is answered or something more can be done |

## Results

TLC with 16 workers, breadth first; two shards, 3 steps, retention 1, a checkpoint at step 0. No violation; the first two worlds checked whole, the third (both sides feasible, each may start an attempt) to depth 26 only: every behaviour of up to 26 steps, none longer.

| world | what it is | distinct states | depth | time |
|---|---|---:|---:|---:|
| `worlds/n3-one` | 3 nodes: one side with a node of each shard, the other with one node | 1649069 | 38 | 1 min |
| `worlds/n4-neither` | 4 nodes: each side with the two nodes of one shard | 17819799 | 29 | 13 min |
| `worlds/n4-both` | 4 nodes: each side with a node of each shard | 63574186 (not whole) | 26 (not whole) | stopped after 47 min |

The broken variant, in `broken/SidesBroken.tla` (which extends `Sides`), swapped in by a configuration in `broken/` named for it:

| configuration | world | swapped in | result |
|---|---|---|---|
| `recompute-short-of-a-shard` | `n3-one` | `Recompute <- RecomputeShortOfAShard`: a coordinator starts a new attempt whether or not every shard is within its reach | `NoneTakenBack` violated: the side of one node starts an attempt, and once the cut heals the nodes of the other side drop their KV caches for it (8424 distinct states by then) |

Two rules of the model have no broken variant: a coordinator has heard everyone within its reach before it starts an attempt (`Settled`), and storage keeps the attempt's start. Left out, each leaves `n3-one` with the states it has, to the state (1649069): nothing there depends on them. Whether `n4-both` tells is not known, the world not being checked whole.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 3-role/sides/worlds/n3-one
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`.
