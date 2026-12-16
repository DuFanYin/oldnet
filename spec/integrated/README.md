# spec/integrated/

`Integrated.tla` is the integrated model of the protocol (`the design notes`, item
125), first layer. It covers one request with values, what is needed, the two rules and the
client's three acts. It includes faults and a memory that holds at most `M` states per node.

The model has none of these:
- rounds;
- dead ends;
- a restart decision;
- a kept line;
- the ten hardening rules as rules of their own.

A value that is missing is made again by its group, from the newest state the group can get. At
worst that is the empty state, which everyone has; the client keeps every token.

## What this layer models

- **Shards.** One shard per group (`P = 1`) and one sync per step.
- **Values.** `S(g, i)` is a state and `H(g, i)` is what step `i` of group `g` hands on (for the
  last group, the token `T(i)`). A node holds:
  - states of its group in memory (`sts`, at most `M`);
  - outputs in memory (`outs`);
  - checkpoints in storage (`sto`, which survive a stop).
- **Knowledge.** Every node and the client know the same thing. It is stale in one way only:
  a stopped node that is not yet judged gone is still believed to hold what it held. This is the
  "just gone" window.
- **Not yet in this layer.** Connectivity (who hears whom, one-way cuts, relays) and several
  shards per group are the next layers.

### What is needed

- The tokens the client lacks.
- The checkpoints from the frontier on.
- Each group's front, its newest state anywhere.
- `H(g, i)`, while either holds:
  - the next group's front is before step `i`;
  - a step `j >= i` of the next group must be made again, and it can only start from a state
    before step `i`.

  The second case is the need going back along the dependencies.

### The two rules

**Rule 1: a node makes its group's needed values held.**

- **Compute** a step from the state it holds. This is allowed on the way to a wanted step of its
  group, or to catch up to the front. Earlier steps go first: a node does not compute while an
  earlier step of its group is wanted.
- **CatchUp**: a node behind the front takes the front state.
- **Rebuild**: when no node can compute the earliest wanted step, a node takes the newest state
  before it that it can get. If its memory is full, it first drops its newest state, which can
  always be made again.
- **PullOut**: a node pulls its group's needed outputs from another node.

**Rule 2: drop only what is not needed, or what someone ranked before you holds.**

- `Settle` drops at once whatever is plainly not needed.
- A node may leave its group only if it holds nothing, or if a node of the same group ranks
  before it and holds every output it holds. Nodes rank by farther state, then lower id.
- An older state kept for making an earlier value goes once the node itself holds a nearer one.

### The client

- `Tok`: takes the next token.
- `Advance`: moves the frontier to a checkpoint that some believed node stores for every group.
- `Fill`: assigns a node to a group that has no believed node.

### Properties

| property | what it says |
|---|---|
| `NoStall` | no end state short of tokens in a feasible world |
| `Live` | if the world stays feasible from some time on, every token arrives |
| `NoRedo` | after the last fault, no node makes the same value twice. This is the integrated model's form of "at most one restart after the last fault". |
| `NoMove` | an assignment never moves the farthest state of a group whose believed nodes are all up (the guard) |
| `IdealSafe`, `IdealLive` | the refinement of `../ideal/Ideal.tla`, with `delivered <- ct` |

## Running

```
docker exec -w $PWD oldnet ./run.sh <tag>
```

`run.sh` runs TLC at `nice 19` on `TLC_CPUS` (default `6,7,38,39`, agreed with the main session
on 12-16) with 4 workers.

## What writing it down found

The first runs found four places where `integrated-model-v2.md` was not exact. They are fixed in
the spec and are to go into the next draft of the design:

1. **Need goes back along the dependencies.** The next group's front is not enough. When a step
   of the next group must be made again from a state before step `i`, `H(g, i)` is needed.
   Without this, a value that is about to be asked for is dropped and made twice (`NoRedo`), or
   never made (`NoStall`, the variant `brk-frontonly`).
2. **Making a value means computing the steps on the way.** A node holding only an older state
   may compute the steps between it and the wanted step, not only the wanted step itself.
3. **Earlier steps first applies to computing forward.** Choosing which state to drop when memory
   is full does not cover it. Without it, a node computes ahead, then drops that work to make an
   earlier value (`NoRedo`, the variant `brk-anyorder`).
4. **Every node of a group holds the group's needed outputs.** Without this, two equally far
   nodes hold different outputs. Then neither may leave, and an empty group is never filled
   (`NoStall`, the variant `brk-nopull`).
5. **A node computes a step again when it lacks the output, even if it has the state.** For
   example, `H(g, i)` was lost while `S(g, i)` is still held.
6. **Relying on others has an order, and leaving protects only the farthest state.** A node keeps
   an older state it holds to make an earlier value again until it holds a nearer one itself. It
   does not rely on another node's nearer state, because that node may leave with it (`NoRedo`
   with `M = 2`). On leaving, only the farthest state and the outputs are protected. An older
   state can be made again from an earlier one. Protecting it as well left an empty group
   unfilled for ever: the group's next step waited for a token that only the empty group could
   make (`NoStall` with `M = 2`).
7. **Catching up starts from the node's newest state.** A node does not catch up from an older
   state it kept for making an earlier value, or it computes the same steps twice (`NoRedo` with
   `M = 2`).

## Results

All runs are with `G = 2`, `N = 3`, `L = 3`, `CP = {1}`, one stop and one restart. The correct
configurations check `NoStall NoRedo NoMove` and `IdealSafe`; no violation.

| cfg | memory `M` | distinct states | TLC time |
|---|---:|---:|---:|
| `i-g2n3-m1` | 1 | 2645184 | 6 min 34 s |
| `i-g2n3-m2` | 2 | 2682483 | 14 min 25 s |

The broken variants run with `M = 1`, and each is caught:

| cfg | swapped in | caught by |
|---|---|---|
| `brk-frontonly` | `NeededOut <- NeededOutFrontOnly`: need only by the next group's front | `NoStall` |
| `brk-anyorder` | `Compute <- ComputeAnyOrder`: not earlier steps first | `NoRedo` |
| `brk-nopull` | `PullOut <- NoPullOut`: the group's outputs are not pulled | `NoStall` |
| `brk-leave` | `LeaveOK <- LeaveUnchecked`: leaving unchecked | `NoMove` |

**Not run yet:**
- the liveness check (`i-g2n3-m1-live.cfg`: `Live`, `IdealLive` under `FairSpec`) on the
  current spec;
- three groups, where the middle group both consumes and produces;
- more stops;
- connectivity and several shards per group.
