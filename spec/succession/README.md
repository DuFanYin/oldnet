# spec/succession/

`Succession.tla` checks who holds a request's client role.

The client is a role that a node takes on. It is not a program outside the network. Every node holds the request and its tokens, so any node can become the client. The nodes are in one order, fixed by the request's name. A node takes the role over when two things hold: it can be spared from its shard, and it hears no client. A client that hears another client earlier in the order yields: it stops and goes back to being a node. Taking the role gives nothing up, so it is decided by silence alone. A wrong judgement makes a second client for a while, and two clients are safe (the guard keeps the farthest node of a shard where it is, and a client follows the greatest attempt it sees).

This module checks only that the role settles. What the protocol does while one client stops and another takes over is checked in `../integrated` (its `TakeOver`, `EarlyTakeOver` and `Yield` actions, in the world `r-g2n4`).

## The model

There is no time and no messages:

- `hears[a][b]` says whether node `a` hears node `b`'s polls now.
- The order is the nodes' numbers. Any permutation of them gives the same check.
- `spare[n]` says whether node `n` can leave its shard: its memory is empty, or a node of its shard that comes before it in the guard's order is there. The world may change it (`Pin`), a bounded number of times.

The protocol's acts:

| action | what it does |
|---|---|
| `TakeOver(n)` | an up, spare node that hears no client becomes the client |
| `MisTakeOver(n)` | the same while it hears a client: a misjudged silence (at most `MIS` times) |
| `Yield(c)` | a client that hears a client before it in the order goes back to being a node, with an empty memory, so it is spare |

The world's acts: `Stop(n)` (at most `F`), `Cut(a, b)` (`a` stops hearing `b`, at most `CUTS` times), `Heal(a, b)`, and `Pin(n)` (at most `PINS` times). `TakeOver`, `Yield` and `Heal` are weakly fair.

The protocol makes a node wait by its place in the order: a node waits longer the more spare nodes come before it. That only makes a second client rarer, so it is not modelled here. A node may take the role over as soon as it hears no client.

## Properties

| property | what it says |
|---|---|
| `Settles` | once the faults stop and some node that can hold the role stays up, exactly one node holds it from some time on |
| `Refilled` | whenever no node holds the role and a spare node is up, a node holds it later (or no spare node is up any longer) |

## Results

`s-n4`: 4 nodes, one stop, two cuts, one misjudged silence and two changes of being spare. Every property holds: 165669 distinct states, 15 s on 2 workers.

Each broken variant fails `Settles`:

| cfg | swapped in | result |
|---|---|---|
| `brk-noyield` | `Yield <- YieldNever`: a client never yields | `Settles` violated: two clients made by a misjudged silence stay two |
| `brk-deaf` | `TakeOver <- TakeOverDeaf`: a spare node takes the role over whatever it hears | `Settles` violated |

## Running

```
docker exec -w $PWD oldnet ./run.sh s-n4
```

`run.sh` runs TLC at `nice 19` on the CPUs in `TLC_CPUS` (default `8-15,40-47`, one whole CCD).
